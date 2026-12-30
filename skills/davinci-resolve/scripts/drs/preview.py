from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import blur, erase
from .analyze import font, gpu, load_signals
from .media import fingerprint, probe, source_time
from .project import Project, need_space
from .scenes import Shot, prepare, report, shots, widened
from .sound import RATE, master, scene_tracks
from .util import SkillError, digest, hms, info, place, private_dir, run, write_json
from .verify import verify
from .video import concat, layer, threads, warp_proxy, written


def _labels(project: Project, scene: dict, start: float) -> str:
    """文字が、フィルターの記号と混ざらないようにする。"""
    folder = private_dir(project.cache / "labels")
    drawn = []
    # 時刻が、素材の中の時刻として進むようにする
    for name, text, x in (("scene", f"{'場面' if font() else 'scene'} {scene['id']}  {scene['source']} %{{pts:hms:{start:.3f}}}  x{scene['speed']:g}", "12"),
                          ("notice", "下見 公開しないこと" if font() else "PREVIEW - DO NOT PUBLISH", "w-tw-12")):
        path = folder / f"{digest(text)[:16]}-{name}.txt"
        path.write_text(text, encoding="utf-8")
        face = f"fontfile='{font()}':" if font() else ""
        drawn.append(f"drawtext={face}textfile='{path}':x={x}:y=12:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6")
    return ",".join(drawn)


def preview(project: Project) -> dict:
    project.require("brief", "plan")
    plan, signals = project.plan(), load_signals(project)
    scenes, parts = prepare(project, plan), []
    info(f"下見を作ります: {len(scenes)} 場面、{hms(plan['seconds'])}")
    # 場面ごとの写し、つないだもの、完成した下見の 3 つ分。音声は無圧縮
    need_space(project.cache, plan["seconds"] * (3 * 2.5e6 / 8 + RATE * 4 * 4))
    need_space(project.folder, plan["seconds"] * 2.5e6 / 8)
    tracks = scene_tracks(project, scenes, signals)
    wavs, others = tracks["wavs"], tracks["events"]
    size = project.data["output"]
    width, height = 960, round(size["height"] * 960 / size["width"] / 2) * 2
    # ぼかしは時間がかかるので、見本で確かめる
    made = shots(project, plan, scenes, signals, {"width": width, "height": height}, hide=False)
    with ThreadPoolExecutor(max(1, threads() // 3)) as pool:
        stable = list(pool.map(lambda m: _stable_proxy(project, m, signals), made))
    for shot, wav, steady in zip(made, wavs, stable):
        s, fix, shown = shot.scene, shot.effects.fix, shot.effects.card
        proxy = signals[s["source"]]["proxy"]
        start = seek = source_time(s, s["first"])
        if steady:
            proxy, seek = str(steady), 0.0
        graph = (f"{_labels(project, s, start)},setpts=(PTS-STARTPTS)/{s['speed']},fps={s['fps']},tpad=stop_mode=clone:stop_duration=1,"
                 f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:-1:-1,setsar=1")
        span = source_time(s, s["end_frame"] - s["first"])
        encode = ["-c:v", "h264_nvenc", "-preset", "p2", "-b:v", "2M"] if gpu() else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "26"]
        extra, over = layer(shown) if shown else ([], "")
        text = written(shot.effects.words)
        both = f"{over};[o]null{text}[p]" if text else over
        draw = (["-filter_complex", f"[0:v]{graph}[v];[2:v]{both}", "-map", "[p]" if text else "[o]"] if shown
                else ["-map", "0:v:0", "-vf", graph + text])
        key = [fingerprint(s["file"]), graph, s["out"], wav.name, Path(fix["file"]).name if fix else None, [Path(shown["file"]).name, over] if shown else None,
               *([text] if text else [])]
        parts.append(project.cached("preview", key, ".mkv", lambda out: run(
            ["ffmpeg", "-v", "error", "-y", "-ss", f"{seek:.6f}", "-t", f"{span:.6f}", "-i", proxy, "-i", wav, *extra, *draw, "-map", "1:a:0",
             *encode, "-pix_fmt", "yuv420p", "-g", "30", "-frames:v", s["out"], "-c:a", "pcm_s16le", "-t", f"{s['seconds']:.6f}", out], timeout=1800, nice=True)))
    joined = project.cache / "preview-joined.mkv"
    concat(parts, joined)
    out = project.folder / "preview.mp4"
    ready = project.cache / "preview-ready.mp4"
    levels = master(joined, ready, None, ["-c:v", "copy"], plan["params"]["audio"]["true_peak"])
    joined.unlink()
    total = sum(s["seconds"] for s in scenes)
    checked = verify(ready, seconds=total, sound=tracks["audible"], track=True) | levels
    place(ready, out)
    ready.unlink()
    project.mark("preview.json", {"plan": digest(plan), "file": str(out)})
    write_json(project.folder / "other_voices.json", others)
    shown = erase.seen(project, scenes)
    return {"file": str(out), **checked, "scenes": len(scenes), **report([(m.scene, m.whole, m.effects) for m in made]), "blurred": False,
            **({"to_erase": shown} if shown else {}), "music": tracks["music"],
            "other_voices": others}


def _stable_proxy(project: Project, shot: Shot, signals: dict) -> Path | None:
    scene, fix = shot.scene, shot.effects.fix
    if not fix:
        return None
    proxy = signals[scene["source"]]["proxy"]
    shape = probe(Path(proxy))
    return warp_proxy(project, scene, proxy, shape["width"], shape["height"], fix, scene["first"] - shot.whole["first"])


def look(project: Project, out: Path, at=None, time=None, count: int = 4, every: float = 0.5) -> dict:
    plan = project.plan()
    scenes = prepare(project, plan)
    if time is not None:
        scene, t = blur.at_output(scenes, time)
    else:
        scene, t = next((s for s in scenes if s["id"] == at[0]), None), at[1]
        if not scene or not scene["start"] <= t <= scene["stop"]:
            raise SkillError(f"場面 {at[0]} に、素材の時刻 {hms(t)} はありません")
    wide = widened(plan, scene)[0]
    return blur.look(project, scene, wide, t, count, every, out, erase.outline(project, wide) if erase.wanted(wide) else None)
