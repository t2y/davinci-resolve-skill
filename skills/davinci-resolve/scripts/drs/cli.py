"""途中の知らせは標準エラーに出し、標準出力の結果に混ざらないようにする。"""

import argparse
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

from . import __version__, blur, build, check, environment, erase, estimate, overlay, preview, samples, scenes, session, sound, track
from .analyze import analyze, load_signals, voice_only
from .editplan import check_brief, check_objects, find_source, highlights
from .media import last_frame, probe, scan, scene_frames
from .ops import REGISTRY
from .ops.condense import suggest
from .params import load_profile, parse_set, resolve_params
from .project import STAGES, Project, need_space
from .util import SkillError, cache_root, digest, hms, info, parse_time, place, private_dir, read_json, run, write_json
from .verify import verify
from .video import Effects, measure_fix, motion_file, render_scene


def show(value) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def cmd_doctor(a):
    rows = environment.doctor()
    for state, item, text in rows:
        print(f"[{state}] {item}: {text}")
    if any(r[0] == "ng" for r in rows):
        print("足りないものの入れ方は、skill の references/setup.md にあります。")
        return 1
    return 0


def cmd_setup(a):
    environment.setup(a.yes, a.gpu)


def cmd_youtube(a):
    python = environment.youtube_python()
    if not python.is_file():
        raise SkillError("YouTube に上げるための道具が入っていません。`resolve-skill setup` を実行してください")
    os.execv(python, [str(python), str(environment.SCRIPTS / "youtube.py"), *a.rest])


def cmd_ops(a):
    show({op.name: {"summary": op.summary, "stage": op.stage, "preview": op.preview, "sample": op.sample,
                    "params": {k: {f: v for f, v in vars(p).items() if v not in (None, ()) and (f != "whole" or v)} for k, p in op.params.items()}}
          for op in REGISTRY.values()})


def cmd_scan(a):
    show(scan(a.paths))


def cmd_new(a):
    load_profile(a.profile)
    data = Project(a.work).create(a.paths, a.profile)
    show({"work": str(Path(a.work).expanduser().resolve()), "sources": len(data["sources"]),
          "length": hms(sum(s["duration"] for s in data["sources"])), "output": data["output"],
          "continues": data["continues"], "duplicates": data["duplicates"]})


def cmd_analyze(a):
    show(analyze(Project(a.work)))


def _inside(name, ranges, duration):
    for a, b in ranges:
        if a >= b or b > duration + 0.5:
            raise SkillError(f"{name} の {hms(a)} から {hms(b)} は、素材の長さ {hms(duration)} に合いません")


def _suggest(project, changes, overrides):
    profile = project.data["profile"]
    params = {"condense": {"target_seconds": project.brief()["target_seconds"]}}
    for op, values in changes.items():
        params.setdefault(op, {}).update(values)
    resolved = resolve_params(REGISTRY, load_profile(profile)["params"], params)
    chosen = {k: resolved["condense"][k] for k in ("keep", "skip") if resolved["condense"][k]}
    if chosen and len(project.sources()) > 1:
        raise SkillError("素材が複数あるときは、condense.keep と condense.skip の代わりに --keep と --skip で素材ごとに指定してください")
    if chosen:
        for kind, ranges in chosen.items():
            _inside(f"condense.{kind}", ranges, project.sources()[0]["duration"])
        merged = {k: chosen.get(k, []) + overrides.get("s01", {}).get(k, []) for k in ("keep", "skip")}
        overrides = {**overrides, "s01": merged}
    for h in highlights(project.brief(), project.sources()):
        o = overrides[h["source"]] = dict(overrides.get(h["source"], {}))
        o["keep"] = [*o.get("keep", []), [h["start"], h["end"]]]
        o["names"] = [*o.get("names", []), [h["start"], h["end"], h["name"]]]
    scenes = suggest([load_signals(project)[s["id"]] for s in project.sources()], resolved["condense"], overrides)
    return {"title": project.folder.name, "profile": profile, "params": params, "scenes": scenes}


def _own_order(project, plan):
    """どの動画も同じ曲で始まらないようにする。作り直しても、聞いてもらった順番を変えない。"""
    # 構成案に書くと、利用者がプロファイルで決めた番号が使われなくなる
    if "music_seed" not in load_profile(plan["profile"])["params"].get("audio", {}):
        plan["params"].setdefault("audio", {}).setdefault("music_seed", int(digest(str(project.folder)), 16) % 999999 + 1)
    return plan


def cmd_suggest(a):
    project = Project(a.work)
    path = project.folder / "edit.json"
    if path.exists() and not a.overwrite:
        raise SkillError(f"{path} がすでにあります。作り直すと手直しが消えます。よければ --overwrite を付けてください")
    project.require("brief")
    overrides: dict = {}
    for kind, items in (("keep", a.keep), ("skip", a.skip)):
        for item in items or []:
            name, _, span = item.rpartition("=")
            start, dash, end = span.partition("-")
            if not dash or not name:
                raise SkillError(f"--{kind} は s01=0:10:00-0:12:30 か A.mp4=0:10:00-0:12:30 の形で指定してください: {item}")
            source = find_source(project.sources(), name)["id"]
            overrides.setdefault(source, {}).setdefault(kind, []).append([parse_time(start), parse_time(end)])
    for s in project.sources():
        for kind, ranges in overrides.get(s["id"], {}).items():
            _inside(f"--{kind}", ranges, s["duration"])
    write_json(path, _own_order(project, _suggest(project, parse_set(a.set), overrides)))
    show(_table(project))


def _table(project):
    plan, files = project.plan(), {s["id"]: Path(s["path"]).name for s in project.sources()}
    target = plan["params"]["condense"]["target_seconds"]
    if abs(plan["seconds"] - target) > max(1, target * 0.03):
        info(f"注意: 全体の長さは {hms(plan['seconds'])} で、目標の {hms(target)} と違います")
    normal = sum(s["end"] - s["start"] for s in plan["scenes"] if s["kind"] == "normal")
    return {"title": plan["title"], "length": hms(plan["seconds"]), "target": hms(target), "normal": hms(normal), "fast": hms(plan["seconds"] - normal),
            "scenes": [{"id": s["id"], "source": s["source"], "file": files[s["source"]], "from": hms(s["start"]), "to": hms(s["end"]),
                        "kind": s["kind"], "speed": s["speed"], "length": hms((s["end"] - s["start"]) / s["speed"]), "reason": s["reason"]}
                       for s in plan["scenes"]]}


def cmd_plan(a):
    show(_table(Project(a.work)))


def cmd_approve(a):
    Project(a.work).approve(a.stage, a.quote)
    info(f"{STAGES[a.stage]}への同意を記録しました")


def cmd_status(a):
    project = Project(a.work)
    show({"work": str(project.folder), "cache": str(project.cache),
          "stages": {s: "同意あり" if project.approved(s) else "まだ" for s in STAGES}})


def cmd_preview(a):
    show(preview.preview(Project(a.work)))


def _places(items):
    out = []
    for item in items or []:
        scene, colon, at = item.partition("@")
        if not colon or not scene.isdigit():
            raise SkillError(f"--at は 場面の番号@素材の中の時刻 の形で指定してください: {item}")
        out.append((int(scene), parse_time(at)))
    return out


def cmd_sample(a):
    show(samples.sample(Project(a.work), _places(a.at), [parse_set(v.split(",")) for v in a.variant or []], a.length, a.speed))


def cmd_look(a):
    if a.file:
        if a.work or a.at or a.time is None:
            raise SkillError("動画を直接見るときは、`resolve-skill look 動画 --time 時刻 -o 画像.jpg` の形で指定してください")
    elif not a.work:
        raise SkillError("動画か、-w で作業フォルダーを指定してください")
    elif bool(a.at) == (a.time is not None):
        raise SkillError("--at 場面@素材の中の時刻 か --time 完成品の時刻 の、どちらか 1 つを指定してください")
    out = Path(a.output).expanduser().resolve()
    if out.suffix.lower() != ".jpg":
        raise SkillError("出力の名前は .jpg にしてください")
    if out.exists() and not a.overwrite:
        raise SkillError(f"{out} がすでにあります。置き換えてよければ --overwrite を付けてください")
    if a.file:
        source, t = probe(Path(a.file).expanduser()), parse_time(a.time)
        n = last_frame(source)
        if t > source["duration"]:
            raise SkillError(f"{hms(t)} は、動画の長さ {hms(source['duration'])} を超えています")
        scene = {"id": None, "first": 0, "end_frame": n, "out": n, "speed": 1, "fps": source["fps"], "file": source}
        show(blur.look(None, scene, scene, t, a.count, a.every, out))
        return
    places = _places([a.at]) if a.at else [None]
    show(preview.look(Project(a.work), out, places[0], None if a.time is None else parse_time(a.time), a.count, a.every))


def cmd_people(a):
    show(scenes.people(Project(a.work), a.all, a.scene))


def cmd_check(a):
    show(check.check(Project(a.work), a.all))


def cmd_build(a):
    show(build.build(Project(a.work), a.output, a.overwrite, a.drp))


def cmd_finish(a):
    bare = [str(s["id"]) for s in Project(a.work).plan()["scenes"] if s["params"]["blur"]["target"] == "off"]
    if bare:
        info(f"注意: 人をぼかしていない場面があります ({', '.join(bare)})。人の顔などが写っていれば、公開しないでください")
    show(build.finish(Project(a.work), a.overwrite))


def cmd_clean(a):
    info(f"{Project(a.work).clean() / 1e9:.1f} GB の中間ファイルを消しました")


def cmd_stop(a):
    how = session.stop()
    info({"none": "この skill が起動した Resolve はありません"}.get(how, f"Resolve を終了しました ({how})"))


def cmd_verify(a):
    show(verify(Path(a.file), a.seconds))


# 変換せずに mp4 に入れられ、広く再生できる形式
COPYABLE_VIDEO = {"h264", "hevc", "av1", "mpeg4", "mpeg2video", "vp9"}
COPYABLE_AUDIO = {"aac", "mp3", "ac3", "eac3", "alac"}


def _review_folder(out: Path) -> Path:
    return out.with_name(f"{out.stem}-review")


@contextmanager
def _single(a, op):
    """長い動画で待たせないように、解析を始める前に断る。"""
    changes = parse_set([f"{op}.{s}" if "." not in s.partition("=")[0] else s for s in a.set or []])
    out = Path(a.output).expanduser().resolve()
    settings = out.with_name(f"{out.stem}-settings.json")
    if out.suffix.lower() != ".mp4":
        raise SkillError("出力の名前は .mp4 にしてください")
    if out == Path(a.file).expanduser().resolve():
        raise SkillError("出力は、元の動画と別のファイルにしてください")
    for path in (out, settings, *([_review_folder(out)] if op in ("blur", "condense", "erase") else [])):
        if path.exists() and not a.overwrite:
            raise SkillError(f"{path} がすでにあります。置き換えてよいか利用者に確かめ、よければ --overwrite を付けてください")
    if set(changes) - {op}:
        raise SkillError(f"このコマンドで指定できるのは {op} だけです")
    params = resolve_params(REGISTRY, load_profile(a.profile)["params"], changes)
    if op == "blur" and "target" not in changes.get("blur", {}) and params["blur"]["target"] == "off":
        params["blur"]["target"] = "head"
    if op in ("audio", "condense"):
        sound.check_music([(kind, params["audio"]) for kind in (("normal",) if op == "audio" else ("normal", "fast"))])
    source, target = probe(Path(a.file).expanduser()), params["condense"]["target_seconds"]
    seconds = estimate.single_seconds(op, source, target, params)
    if seconds > estimate.SHORT_JOB:
        raise SkillError(f"{hms(source['duration'])} の動画なので、{hms(seconds)} かかる見込みです。"
                         "`resolve-skill new` から始めて、段階ごとに確かめながら作ってください")
    if op == "audio" and source["codec"] not in COPYABLE_VIDEO:
        raise SkillError(f"映像の形式 ({source['codec']}) は、そのままでは mp4 に入りません。先に変換してください: "
                         "ffmpeg -i 元の動画 -c:v libx264 -crf 16 -c:a copy 新しい動画.mkv")
    size = min(target, source["duration"]) * 45e6 / 8 if op == "condense" else max(source["size"] * 1.1, source["duration"] * 45e6 / 8)
    need_space(out.parent, size)
    # 完成品と同じ大きさのファイルを作るので、メモリー上に置かれることのある /tmp は使わない
    work = Path(tempfile.mkdtemp(prefix="single-", dir=private_dir(cache_root())))
    need_space(work, size * 3)
    project = Project(work / "work")
    try:
        project.create([a.file], a.profile)
        if op in ("audio", "condense"):
            (voice_only if op == "audio" else analyze)(project)
        yield SimpleNamespace(project=project, changes=changes, params=params, out=out, settings=settings)
    finally:
        project.clean()
        shutil.rmtree(work, ignore_errors=True)


def _deliver(job, op: str, checked: dict, saved: dict | None = None, shown: dict | None = None) -> None:
    saved = saved or {}
    write_json(job.settings, {"params": {op: job.params[op]}, "result": checked, **saved})
    show({"file": str(job.out), "settings": str(job.settings), **checked, **saved, **(shown or {})})


def cmd_audio(a):
    with _single(a, "audio") as job:
        project, params, out = job.project, job.params, job.out
        source = project.sources()[0]
        if not source["audio"]:
            raise SkillError("この動画には音声がありません")
        fps = source["fps"]
        n = scene_frames({"start": 0, "end": source["duration"], "speed": 1}, fps, fps)["out"]
        scene = {"id": 1, "kind": "normal", "start": 0, "end_frame": n, "out": n, "at": 0, "fps": fps, "file": source, "params": params}
        tracks = sound.scene_tracks(project, [scene], load_signals(project))
        [wav], events, audible = tracks["wavs"], tracks["events"], tracks["audible"]
        joined, ready = project.cache / "single.mkv", project.cache / "single.mp4"
        run(["ffmpeg", "-v", "error", "-y", "-i", source["path"], "-i", wav, "-map", "0:v:0", "-map", "1:a:0", "-c", "copy",
                   "-t", f"{source['duration']:.6f}", joined], timeout=1800)
        levels = sound.master(joined, ready, None, ["-c:v", "copy"], params["audio"]["true_peak"])
        checked = verify(ready, source["duration"], clean=True, sound=audible, track=True) | levels
        place(ready, out)
        _deliver(job, "audio", checked, shown={"music": tracks["music"], "other_voices": events})


def cmd_stabilize(a):
    with _single(a, "stabilize") as job:
        project, params, out = job.project, job.params, job.out
        if params["stabilize"]["method"] != "auto":
            raise SkillError("単独で使えるのは method=auto だけです。Resolve の補正は `resolve-skill new` から始めて使ってください")
        scene = _whole(project, params)
        fix = measure_fix(project, scene, scene["file"]["path"])
        if not fix:
            raise SkillError(f"揺れが小さいので、補正しませんでした。それでも補正するなら --set from_shake=0 を付けてください (今は {params['stabilize']['from_shake']:g})")
        checked = _picture(project, scene, out, Effects(fix=fix))
        [stable] = scenes.stable_table([scene], [fix])
        _deliver(job, "stabilize", checked, {"stabilized": stable})


def cmd_blur(a):
    with _single(a, "blur") as job:
        project, params, out = job.project, job.params, job.out
        scene = _whole(project, params)
        if not blur.wanted(scene):
            raise SkillError("blur.target が off で、blur.add もないので、ぼかす所がありません")
        for area in params["blur"]["add"]:
            if area["points"][-1][0] > scene["file"]["duration"]:
                raise SkillError(f"blur.add の時刻が、動画の長さを超えています: {area['points']}")
        found = blur.hidden(project, scene, motion_file(project, scene, scene["file"]["path"]))
        blur.check(found, out)
        checked = _picture(project, scene, out, Effects(hide=found))
        rows = blur.table([scene], [found])
        checks = blur.review(project, out, _review_folder(out), [scene], [scene], [found])
        _deliver(job, "blur", checked, {"blurred": rows}, {"review": checks})


def cmd_erase(a):
    with _single(a, "erase") as job:
        project, params, out = job.project, job.params, job.out
        if not params["erase"]["objects"]:
            raise SkillError("取り除く物を、--set 'objects=[…]' で指定してください。書き方は references/edit-plan.md にあります")
        scene = _whole(project, params)
        check_objects("この動画", params, project.sources(), scene["file"]["id"], 0, scene["file"]["duration"])
        size = {k: scene["file"][k] // 2 * 2 for k in ("width", "height")}
        # 元の動画をそのまま写すだけなので、人のぼかしは行わない
        found = erase.erased(project, {**scene, "params": {**params, "blur": {**params["blur"], "target": "off", "add": [], "drop": []}}}, size, scene["file"]["path"])
        if not found["any"]:
            raise SkillError("指定した物が見つからないので、動画は作りませんでした。手本の点が物の上にあるかを `resolve-skill look` で確かめてください")
        checked = _picture(project, scene, out, Effects(gone=found))
        checks = blur.review(project, out, _review_folder(out), [scene], [scene], [None], erase.points([scene], [scene], [found]))
        _deliver(job, "erase", checked, {"erased": erase.table([scene], [scene], [found])}, {"review": checks})


def cmd_map(a):
    with _single(a, "map") as job:
        project, params, out = job.project, job.params, job.out
        p = params["map"]
        if not p["track"]:
            raise SkillError("--set track=GPX のファイル を指定してください")
        scene = {**_whole(project, {**params, "map": {**p, "show": "on"}}), "kind": "normal"}
        scene["seconds"] = scene["out"] / float(Fraction(scene["fps"]))
        route, shown = track.choose([scene])
        if not shown:
            raise SkillError(f"動画が短すぎて、地図を出せません。{track.SHORTEST:g} 秒以上の動画を使ってください")
        size = {k: scene["file"][k] // 2 * 2 for k in ("width", "height")}
        made = overlay.card(project, scene, route, shown[1], size, scene["file"]["path"])
        checked = _picture(project, scene, out, Effects(card=made))
        _deliver(job, "map", checked, {"map": scenes.map_table([scene], [made])})


def _whole(project, params):
    source = project.sources()[0]
    n = min(scene_frames({"start": 0, "end": source["duration"], "speed": 1}, source["fps"], source["fps"])["out"], last_frame(source))
    return {"id": 1, "kind": "normal", "speed": 1, "start": 0, "stop": source["duration"], "at": 0, "first": 0, "end_frame": n, "out": n,
            "fps": source["fps"], "file": source, "params": params}


def _picture(project, scene, out, effects) -> dict:
    source, n = scene["file"], scene["out"]
    size = {k: source[k] // 2 * 2 for k in ("width", "height")}
    picture, ready = render_scene(project, scene, size, effects, mbps=45, share=True), project.cache / "single.mp4"
    sound = ["-i", source["path"], "-map", "0:v:0", "-map", "1:a:0"] if source["audio"] else ["-map", "0:v:0"]
    keep = [] if (source["audio"] or {}).get("codec") in COPYABLE_AUDIO else ["-c:a", "aac", "-b:a", "320k"]
    run(["ffmpeg", "-v", "error", "-y", "-i", picture, *sound, "-c", "copy", *keep, "-dn", "-sn", "-map_metadata", "-1", "-map_chapters", "-1",
         "-write_tmcd", "0", "-movflags", "+faststart", ready], timeout=1800)
    checked = verify(ready, float(n / Fraction(source["fps"])), tuple(size.values()), clean=True, sound=False, track=bool(source["audio"]),
                     audio_seconds=(source["audio"] or {}).get("duration"))
    place(ready, out)
    return checked


def cmd_condense(a):
    with _single(a, "condense") as job:
        project, params, out = job.project, job.params, job.out
        brief = {k: "単独の実行" for k in read_json(project.folder / "brief.json")} | {
            "highlights": [], "target_seconds": params["condense"]["target_seconds"]}
        write_json(project.folder / "brief.json", check_brief(brief))
        write_json(project.folder / "edit.json", _suggest(project, job.changes, {}))
        table = _table(project)
        folder = _review_folder(out)
        made = build.build(project, single=True, review=folder)
        place(Path(made["file"]), out)
        if made["review"]:
            # 作業用の draft は消えるので、渡す動画を指すようにする
            write_json(folder / "review.json", read_json(folder / "review.json") | {"file": str(out)})
        place(Path(made["file"]).with_name(f"{Path(made['file']).name.removesuffix('-draft.mp4')}-settings.json"), job.settings)
        show({**made, "file": str(out), "settings": str(job.settings), "scenes": table["scenes"]})


def parser():
    p = argparse.ArgumentParser(prog="resolve-skill", description="動画編集の汎用機能を、画面なしの DaVinci Resolve Studio で使う")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, func, text, work=False):
        q = sub.add_parser(name, help=text, description=text)
        q.set_defaults(func=func)
        if work:
            q.add_argument("-w", "--work", required=True, help="作業フォルダー")
        return q

    add("doctor", cmd_doctor, "前提の道具と版を確かめる")
    q = add("setup", cmd_setup, "追加の道具を専用の場所に入れる")
    q.add_argument("--yes", action="store_true", help="利用者の同意を得たあとに付ける")
    q.add_argument("--gpu", action="store_true", help="ぼかす人を NVIDIA の GPU で探すためのパッケージも入れる")
    # 続きの引数は youtube.py が読むので、- で始まるものもここでは解釈しない
    q = sub.add_parser("youtube", help="完成した動画を YouTube に非公開で上げる", add_help=False, prefix_chars="\0")
    q.set_defaults(func=cmd_youtube)
    q.add_argument("rest", nargs=argparse.REMAINDER)
    add("ops", cmd_ops, "機能とパラメーターの一覧")
    add("scan", cmd_scan, "動画の形式、続きのファイル、重複を調べる").add_argument("paths", nargs="+")
    q = add("new", cmd_new, "作業フォルダーを作る", True)
    q.add_argument("paths", nargs="+", help="動画か、動画のあるフォルダー")
    q.add_argument("--profile", default="default")
    add("analyze", cmd_analyze, "軽い写しと、場面選びの手がかりを作る", True)
    q = add("suggest", cmd_suggest, "構成案 edit.json の下書きを作る", True)
    q.add_argument("--set", action="append", metavar="機能.名前=値")
    q.add_argument("--keep", action="append", metavar="素材=開始-終了", help="必ず等速で残す時間。素材は番号 (s01) かファイル名")
    q.add_argument("--skip", action="append", metavar="素材=開始-終了", help="必ず除く時間")
    q.add_argument("--overwrite", action="store_true")
    add("plan", cmd_plan, "構成案を検査して一覧にする", True)
    q = add("approve", cmd_approve, "利用者の同意を記録する", True)
    q.add_argument("stage", choices=list(STAGES))
    q.add_argument("--quote", required=True, help="利用者の発言の引用")
    add("status", cmd_status, "段階ごとの同意を表示する", True)
    add("preview", cmd_preview, "軽い画質で全編の下見を作る", True)
    q = add("sample", cmd_sample, "本番の画質で短い見本を作る", True)
    q.add_argument("--at", action="append", metavar="場面@時刻")
    q.add_argument("--variant", action="append", metavar="機能.名前=値,…", help="設定を変えた案を足す")
    q.add_argument("--speed", action="append", type=float, metavar="倍", help="早送りの場面で比べる速さ")
    q.add_argument("--length", type=int, default=15, choices=range(5, 31), metavar="5-30")
    q = add("look", cmd_look, "ぼかす場所や取り除く物の場所を決めるために、目盛りを付けたコマを見る")
    q.add_argument("file", nargs="?", help="段階を踏む編集では使わず、1 本の動画を見るときに指定する")
    q.add_argument("-w", "--work", help="作業フォルダー")
    q.add_argument("--at", metavar="場面@時刻", help="素材の中の時刻")
    q.add_argument("--time", help="完成品の時刻。動画を指定したときは、その動画の時刻")
    q.add_argument("--count", type=int, default=4, choices=range(1, 13), metavar="1-12")
    q.add_argument("--every", type=float, default=0.5, metavar="秒")
    q.add_argument("-o", "--output", required=True)
    q.add_argument("--overwrite", action="store_true")
    q = add("people", cmd_people, "映像を作る前に、ぼかす人として見つけた所を、番号を付けて並べる", True)
    q.add_argument("--all", action="store_true", help="怪しくない人、小さく写る人、人か分からないのでぼかしていない所も、すべて並べる")
    q.add_argument("--scene", action="append", type=int, metavar="番号", help="この場面だけを並べる")
    q = add("check", cmd_check, "書き出す前に、ぼかしと取り除いた所の一覧を作る", True)
    q.add_argument("--all", action="store_true", help="前に確かめてから変わっていない場面も、一覧に入れる")
    q = add("build", cmd_build, "本番の draft を作る", True)
    q.add_argument("-o", "--output", help="書き出すフォルダー")
    q.add_argument("--overwrite", action="store_true")
    q.add_argument("--drp", action="store_true", help="Resolve で開けるプロジェクトも書き出す")
    add("finish", cmd_finish, "確かめ終わった draft を完成品にする", True).add_argument("--overwrite", action="store_true")
    add("clean", cmd_clean, "中間ファイルを消す", True)
    add("stop", cmd_stop, "この skill が起動した Resolve を終了する")
    q = add("verify", cmd_verify, "動画の長さ、映像、音量を確かめる")
    q.add_argument("file")
    q.add_argument("--seconds", type=float)
    for name, func, text in (("audio", cmd_audio, "1 本の動画の音声を整える"), ("stabilize", cmd_stabilize, "1 本の動画の揺れを抑える"),
                             ("erase", cmd_erase, "1 本の動画から、指示した物を取り除く"),
                             ("blur", cmd_blur, "1 本の動画に写る人をぼかす"), ("map", cmd_map, "1 本の動画に、GPX のルートと現在地の地図を出す"),
                             ("condense", cmd_condense, "1 本の動画を短くする")):
        q = add(name, func, text)
        q.add_argument("file")
        q.add_argument("-o", "--output", required=True)
        q.add_argument("--profile", default="default")
        q.add_argument("--set", action="append", metavar="名前=値", help=f"{name} の設定。{name}.名前=値 と書いてもよい。一覧は ops で見られる")
        q.add_argument("--overwrite", action="store_true")
    return p


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    try:
        return a.func(a) or 0
    except SkillError as e:
        info(f"エラー: {e}")
        return 1
    except KeyboardInterrupt:
        info("中断しました")
        return 130
