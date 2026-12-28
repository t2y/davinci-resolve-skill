"""API は、失敗しても例外を出さずに None や False を返したり、成功と返しながら
一部だけを行ったりする。そのため、並べた結果は必ず読み戻して確かめる。
"""

import json
import sys
import time
import traceback


def connect():
    import DaVinciResolveScript as dvr

    resolve = dvr.scriptapp("Resolve")
    manager = resolve.GetProjectManager() if resolve else None
    if not manager or not manager.GetCurrentProject():
        raise RuntimeError("Resolve に接続できません")
    return resolve, manager


def ensure(ok, message):
    if not ok:
        raise RuntimeError(message)
    return ok


def new_project(manager, job):
    name = job["project"]
    ensure(name.startswith("drs-"), "この skill が作るプロジェクトの名前ではありません")
    if name in manager.GetProjectListInCurrentFolder():
        ensure(manager.DeleteProject(name), f"前回のプロジェクト {name} を消せません")
    project = ensure(manager.CreateProject(name), f"プロジェクト {name} を作れません")
    ensure(manager.GetCurrentProject().GetName() == name, "作ったプロジェクトに切り替わっていません")
    ensure(project.SetSettings({
        "timelineFrameRate": job["frame_rate"], "timelineResolutionWidth": str(job["width"]),
        "timelineResolutionHeight": str(job["height"]),
    }), "解像度と fps を設定できません")
    return project


def importer(pool):
    clips = {}

    def clip(path):
        if path not in clips:
            pool.ImportMedia([path])
            found = [c for c in pool.GetRootFolder().GetClipList() if c.GetClipProperty("File Path") == path]
            clips[path] = ensure(found, f"取り込めません: {path}")[0]
        return clips[path]

    return clip


def new_timeline(project):
    timeline = ensure(project.GetMediaPool().CreateEmptyTimeline("main"), "タイムラインを作れません")
    ensure(project.SetCurrentTimeline(timeline), "タイムラインを選べません")
    return timeline


def render(project, job):
    preset = job["preset"]
    ensure(preset in project.GetQuickExportRenderPresets(), f"書き出しの設定 {preset} がありません")
    status = project.RenderWithQuickExport(preset, {"TargetDir": job["target_dir"], "CustomName": job["name"]}) or {}
    moved, progress = time.monotonic(), -1
    while status.get("JobStatus") == "Rendering":
        time.sleep(0.5)
        status = project.GetRenderWithQuickExportStatus() or {}
        now = status.get("CompletionPercentage", progress)
        if now != progress:
            moved, progress = time.monotonic(), now
        if time.monotonic() - moved > 180:
            project.StopRendering()
            raise RuntimeError(f"書き出しが {progress}% から進みません")
    ensure(status.get("JobStatus") == "Render Complete", f"書き出しに失敗しました: {status}")
    return status.get("JobStatus")


def isolate(manager, job):
    project = new_project(manager, job)
    pool = project.GetMediaPool()
    clip, timeline = importer(pool), new_timeline(project)
    base, total = timeline.GetStartFrame(), sum(p["frames"] for p in job["parts"])
    # 音声だけのタイムラインでは、完了と返るのに、ファイルができない
    ensure(pool.AppendToTimeline([{"mediaPoolItem": clip(job["blank"]), "startFrame": 0, "endFrame": total, "mediaType": 1, "trackIndex": 1,
                                   "recordFrame": base}]), "黒い映像を並べられません")
    at = 0
    for i, part in enumerate(job["parts"], 1):
        placed = pool.AppendToTimeline([{"mediaPoolItem": clip(job["sound"]), "startFrame": at, "endFrame": at + part["frames"], "mediaType": 2,
                                         "trackIndex": 1, "recordFrame": base + at}]) or []
        ensure(len(placed) == 1, f"{i} 番目の音声を並べられません")
        got = (placed[0].GetStart() - base, placed[0].GetDuration())
        ensure(got == (at, part["frames"]), f"{i} 番目の音声の位置が違います: {got} / {(at, part['frames'])}")
        want = {"isEnabled": True, "amount": part["amount"]}
        placed[0].SetVoiceIsolationState(want)
        state = placed[0].GetVoiceIsolationState()
        ensure(state == want, f"{i} 番目の音声に、声の分離を設定できません: {state}")
        at += part["frames"]
    ensure(timeline.GetEndFrame() - base == total, "音声を並べた長さが違います")
    ensure(manager.SaveProject(), "プロジェクトを保存できません")
    return {"frames": total, "status": render(project, job)}


def build(resolve, manager, job):
    project = new_project(manager, job)
    pool = project.GetMediaPool()
    clip, timeline = importer(pool), new_timeline(project)
    base, at = timeline.GetStartFrame(), 0
    for scene in job["scenes"]:
        parts = [{"mediaPoolItem": clip(scene["video"]), "startFrame": scene["first"], "endFrame": scene["end"],
                  "mediaType": 1, "trackIndex": 1, "recordFrame": base + at},
                 {"mediaPoolItem": clip(scene["audio"]), "startFrame": 0, "endFrame": scene["out"],
                  "mediaType": 2, "trackIndex": 1, "recordFrame": base + at}]
        ensure(len(pool.AppendToTimeline(parts) or []) == 2, f"場面 {scene['id']} を並べられません")
        at += scene["out"]
    for kind in ("video", "audio"):
        items = timeline.GetItemListInTrack(kind, 1) or []
        ensure(len(items) == len(job["scenes"]), f"{kind} の場面の数が合いません: {len(items)} / {len(job['scenes'])}")
        want = 0
        for item, scene in zip(items, job["scenes"]):
            got = (item.GetStart() - base, item.GetDuration())
            ensure(got == (want, scene["out"]), f"場面 {scene['id']} の {kind} の位置が違います: {got} / {(want, scene['out'])}")
            want += scene["out"]
    # つなぎも、項目として数えられる
    items, faded = timeline.GetItemListInTrack("video", 1), 0
    for item, scene in zip(items, job["scenes"]):
        if scene.get("stabilize"):
            ensure(item.Stabilize(), f"場面 {scene['id']} を補正できません")
    for item, scene in zip(items, job["scenes"]):
        if scene.get("dissolve"):
            done = item.AddTransition({"type": "Cross Dissolve", "category": "simple", "position": "end", "alignment": "center", "duration": scene["dissolve"]})
            faded += bool(done)
    ensure(timeline.GetEndFrame() - base == at, "つなぎを加えると、全体の長さが変わりました")
    ensure(manager.SaveProject(), "プロジェクトを保存できません")
    status = render(project, job)
    if job.get("drp"):
        ensure(manager.ExportProject(job["project"], job["drp"]), "プロジェクトを書き出せません")
    return {"frames": at, "dissolves": faded, "status": status}


def main():
    with open(sys.argv[1], encoding="utf-8") as f:
        job = json.load(f)
    try:
        resolve, manager = connect()
        actions = {
            "ping": lambda: resolve.GetVersionString(),
            "projects": lambda: manager.GetProjectListInCurrentFolder(),
            "quit": lambda: resolve.Quit(),
            "build": lambda: build(resolve, manager, job),
            "isolate": lambda: isolate(manager, job),
        }
        out = {"value": actions[job["action"]]()}
        text = json.dumps(out, ensure_ascii=False)
    except Exception as e:
        text = json.dumps({"error": f"{e}\n{traceback.format_exc()[-1200:]}"}, ensure_ascii=False)
    with open(job["result"], "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
