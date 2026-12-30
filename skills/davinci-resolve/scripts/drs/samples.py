import math
from fractions import Fraction
from pathlib import Path

from . import blur, erase, music, overlay, track
from .analyze import load_signals
from .editplan import check_areas, check_captions, check_objects
from .media import frames as frame_at
from .media import source_time
from .ops import REGISTRY
from .params import refused, resolve_params
from .project import RECORDS, Project, need_space
from .scenes import RESOLVE_NOTE, prepare, report, scene_card, widened
from .sound import check_music, isolate, master, scene_tracks, take
from .util import SkillError, digest, hms, info, private_dir, read_json, run
from .verify import verify
from .video import Effects, measure_fix, motion_file, render_scene, step_of


def pick_samples(scenes: list, signals: dict, count: int = 2, length: int = 15, crowd=()) -> list:
    """処理の良し悪しが出やすい所で、比べてもらう。"""
    talk, shake = [], []
    for s in scenes:
        sig, a, b = signals[s["source"]], math.ceil(s["start"]), int(source_time(s, s["end_frame"]))
        for t in range(a, max(a + 1, b - length), 5):
            voice = sum(sig["voice"][t:t + length]) / length
            motion = sum(sig["motion"][t:t + length]) / length
            if s["kind"] == "normal":
                # 会話の合間に息や足音が入る所
                talk.append((min(voice, 1 - voice) * (1 + motion / 20), s["id"], t))
            if s["params"]["stabilize"]["method"] != "off":
                shake.append((motion, s["id"], t))
    chosen = []
    for found, limit in ((talk, count), (shake, 1), (crowd, 2)):
        added = 0
        for score, sid, t in sorted(found, reverse=True):
            if added < limit and score > 0 and all(sid != c[0] for c in chosen):
                chosen.append((sid, t))
                added += 1
    return chosen


def sample_frames(scene: dict, t: float, speed: float, length: int) -> int:
    """早送りは速さを比べるものなので、場面の外まで使う。"""
    src, fps = scene["file"], Fraction(scene["fps"])
    if scene["kind"] == "fast":
        return int(min(length, (src["duration"] - t) / speed - 0.1) * fps)
    return int(min(length, source_time(scene, scene["end_frame"]) - t) * fps)


def sample(project: Project, at=None, variants=None, length: int = 15, speeds=None) -> dict:
    project.require("brief", "plan", "preview")
    plan, signals = project.plan(), load_signals(project)
    scenes = {s["id"]: s for s in prepare(project, plan)}
    folder, made = private_dir(project.folder / "samples"), []
    places = at or pick_samples(list(scenes.values()), signals, length=length, crowd=blur.crowded(project, list(scenes.values()), length))
    mapped = [s for s in scenes.values() if s["map"]]
    if not at and mapped and not {s["id"] for s in mapped} & {sid for sid, _ in places}:
        places.append((mapped[0]["id"], mapped[0]["start"]))  # 地図の大きさと位置も、見本で確かめてもらう
    if not at and (extra := erase.example(erase.seen(project, list(scenes.values())), places, length)):
        sid, t = extra
        places.append((sid, max(scenes[sid]["start"], t - 1)))  # 現れる所から見比べてもらう
    if not places:
        raise SkillError("見本に向く場面を選べません。`--at 場面の番号@素材の中の時刻` で指定してください (例: --at 3@0:12:30)")
    for speed in speeds or []:
        if not 1 <= speed <= 100:
            raise SkillError(f"見本の速さは 1 から 100 の倍率で指定してください: {speed:g}")
    for sid, t in places:
        if sid not in scenes:
            raise SkillError(f"場面 {sid} がありません")
        s = scenes[sid]
        if not s["start"] <= t < source_time(s, s["end_frame"]):
            raise SkillError(f"{hms(t)} は場面 {sid} の外です。素材の中の時刻で指定してください")
        if speeds and s["kind"] != "fast":
            raise SkillError(f"場面 {sid} は早送りの場面ではないので、速さを変えた見本は作れません")
        for speed in (speeds or [s["speed"]]) if s["kind"] == "fast" else [1]:
            if sample_frames(s, t, speed, length) < 1:
                raise SkillError(f"{hms(t)} から後ろが短すぎて、{speed:g} 倍の見本を作れません")
        for change in variants or []:
            _check_variant(change)
            changed = resolve_params(REGISTRY, s["params"], change)
            _check_map(s, change, changed)
            check_music([(s["kind"], changed["audio"])])
            check_areas(f"場面 {sid} の案", changed, s["start"], s["stop"])
            check_objects(f"場面 {sid} の案", changed, project.sources(), s["source"], s["start"], s["stop"])
    if any(scenes[sid]["params"]["stabilize"]["method"] == "resolve" for sid, _ in places):
        info(RESOLVE_NOTE)
    size = len(places) * (2 + len(variants or [])) * max(1, len(speeds or [])) * length * 45e6 / 8
    need_space(folder, size)
    need_space(project.cache, size)
    tried = [{**scenes[sid], "params": _changed(project, scenes[sid], v)} for sid, _ in places for v in variants or []]
    isolate(project, [*scenes.values(), *tried], signals)
    # 指定の誤りや、利用者の Resolve が起動中のときに、前の見本を失わせない
    previous = project.cache / RECORDS["sample"]
    if previous.is_file():
        old = read_json(previous)["samples"]
        # 途中で失敗しても、見本の無いまま同意できないようにする
        previous.unlink()
        for s in old:
            Path(s["file"]).unlink(missing_ok=True)
    # 音量は、全体で決まる
    balance = scene_tracks(project, list(scenes.values()), signals)["balance"]
    try:
        for sid, t in places:
            for speed in speeds or [scenes[sid]["speed"]]:
                _sample_place(project, plan, scenes[sid], t, speed, signals, variants or [], length, folder, made, balance)
    except BaseException:
        # 記録に残らない見本があると、次の聞き比べに古いものが混ざる
        for m in made:
            Path(m["file"]).unlink(missing_ok=True)
        raise
    project.mark("samples.json", {"plan": digest(plan), "file": str(folder), "samples": made})
    return {"samples": made}


def _changed(project: Project, scene: dict, change: dict) -> dict:
    params = resolve_params(REGISTRY, scene["params"], change)
    check_objects("見本の案", params, project.sources(), scene["source"])
    check_captions("見本の案", params, scene["start"], scene["stop"])
    return params


def _check_variant(change: dict) -> None:
    """違いが無いと、誤って判断されないようにする。"""
    if whole := refused(REGISTRY, change, sample=True):
        raise SkillError(f"{'、'.join(whole)} は全体で決まるので、見本では比べられません。構成案を変えて、下見で確かめてください。早送りの速さは --speed で比べられます")
    if change.get("stabilize", {}).get("method") == "resolve":
        raise SkillError("Resolve の補正は、見本では作れません。構成案で stabilize.method を resolve にし、本番の draft で確かめてください")


def _check_map(scene: dict, change: dict, changed: dict) -> None:
    if not change.get("map"):
        return
    wanted = change["map"].get("show")
    if wanted == "auto":
        raise SkillError("map.show の auto は全体で決まるので、見本では比べられません。構成案を変えて、下見で確かめてください")
    seen = bool(scene["map"] or wanted == "on")
    if seen and wanted != "off":
        seen = bool(track.choose([{**scene, "params": {**changed, "map": {**changed["map"], "show": "on"}}}])[1])
    if not seen:
        raise SkillError(f"場面 {scene['id']} には地図が出ないので、地図の案を比べられません。`--at` で、地図の出る場面を指定してください")


def _sample_place(project: Project, plan: dict, scene: dict, t: float, speed: float, signals: dict, variants: list, length: int, folder: Path, made: list,
                  balance: dict) -> None:
    source, fps, fast = scene["file"], Fraction(scene["fps"]), scene["kind"] == "fast"
    frames = sample_frames(scene, t, speed, length)
    first = frame_at(t, source["fps"])
    clip = {**scene, "speed": speed, "start": t, "out": frames, "first": first}
    if not fast:
        clip["take"] = take(scene)
    clip["end_frame"] = first + max(1, round(frames * step_of(clip)))
    now = scene["params"]
    before = {**now, "stabilize": {**now["stabilize"], "method": "off"}, "blur": {**now["blur"], "target": "off", "add": [], "drop": []},
              "erase": {**now["erase"], "objects": []}, "map": {**now["map"], "show": "off"},
              "caption": {**now["caption"], "lines": []}}
    if not fast:
        before["audio"] = {**now["audio"], "normal": "original", "mute": [], "music": None, "music_under_db": music.OFF}
    if now["stabilize"]["method"] == "resolve":
        now = {**now, "stabilize": {**now["stabilize"], "method": "auto"}}
    cases = {"before": before, "after": now} | {f"variant{i}": _changed(project, {**scene, "params": now}, v) for i, v in enumerate(variants, 1)}
    inside = speed == scene["speed"] and clip["end_frame"] <= scene["end_frame"]
    seconds = frames / float(fps)
    for name, params in cases.items():
        # 拡大率を、できるだけ本番と同じにする
        whole = {**(widened(plan, scene)[0] if inside else clip), "params": params}
        fix = measure_fix(project, whole, signals[scene["source"]]["proxy"])
        proxy, shift = signals[scene["source"]]["proxy"], first - whole["first"]
        if speed != scene["speed"] and params["blur"]["drop"]:
            # 速さを変えると探すコマも変わり、番号が合わない。外さずに、広めに隠しておく
            params = {**params, "blur": {**params["blur"], "drop": []}}
        shown = {**clip, "params": params}
        hide = None
        if blur.wanted(shown):
            # 早送りの見本は場面の外まで使うことがあり、場所の指定は場面の全体で決まる
            span = {**whole, "end_frame": max(whole["end_frame"], clip["end_frame"])}
            if not inside and (params["blur"]["add"] or params["blur"]["drop"]):
                wide = widened(plan, scene)[0]
                span = {**wide, "speed": speed, "params": params, "end_frame": max(wide["end_frame"], clip["end_frame"])}
            hide = blur.hidden(project, shown, motion_file(project, span, proxy), span)
        effects = Effects(fix, hide, _sample_card(project, shown, seconds, signals), erase.erased(project, shown, project.data["output"], proxy),
                          overlay.captions(project, shown, project.data["output"]))
        picture = render_scene(project, clip, project.data["output"], effects, offset=shift, mbps=40, share=True)
        [wav] = scene_tracks(project, [{**clip, "params": params}], signals, balance)["wavs"]
        label = f"x{speed:g}-{name}" if fast else name
        out, raw = folder / f"scene{scene['id']:03d}-{int(t):05d}s-{label}.mp4", project.cache / "sample-joined.mkv"
        made.append({"scene": scene["id"], "at": hms(t), "case": label, "file": str(out),
                     "settings": {k: params[k] for k in ("audio", "stabilize", "erase", "blur", "map", "caption")},
                     **report([({**shown, "at": 0}, shown, effects)])})
        run(["ffmpeg", "-v", "error", "-y", "-i", picture, "-i", wav, "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", "-t", f"{seconds:.6f}", raw], timeout=300)
        if fast or name != "before":
            # もう一度大きくすると、曲や環境音だけが大きくなり、本番とのつり合いが変わる
            level = None
        else:
            # 音量が違うと、大きい方が良く聞こえて判断を誤る
            [after] = scene_tracks(project, [{**clip, "params": now}], signals, balance)["wavs"]
            level = music.loudness(after)
            level = level if math.isfinite(level) else params["audio"]["target_lufs"]
        levels = master(raw, out, level, ["-c:v", "copy"], params["audio"]["true_peak"])
        raw.unlink()
        made[-1] |= verify(out, seconds, sound=False) | levels


def _sample_card(project: Project, scene: dict, seconds: float, signals: dict) -> dict | None:
    """どの隅に、どう出るかを確かめてもらう。"""
    p = scene["params"]["map"]
    if not scene.get("track") or p["show"] == "off" or not (scene["map"] or p["show"] == "on"):
        return None
    return scene_card(project, {**scene, "seconds": seconds, "map": min(p["seconds"], seconds)}, project.data["output"], signals)
