"""軽い写しで全編をつないだ下見と、ぼかす場所を決めるための画像。"""

from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

from . import blur
from .analyze import font, gpu, load_signals
from .media import fingerprint, probe
from .project import Project, need_space
from .scenes import all_fixes, map_table, prepare, scene_card, stable_table, widened
from .sound import RATE, master, scene_tracks
from .util import SkillError, digest, hms, info, place, private_dir, run, write_json
from .verify import verify
from .video import concat, layer, threads, warp_proxy


def _labels(project: Project, scene: dict, start: float) -> str:
    """場面の番号と元の時刻を入れる。文字はファイルで渡し、フィルターの記号と混ざらないようにする。"""
    folder = private_dir(project.cache / "labels")
    drawn = []
    # 早送りの前に入れるので、時刻は素材の中の時刻として進む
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
    wide, fixes = all_fixes(project, plan, scenes, signals)
    with ThreadPoolExecutor(max(1, threads() // 3)) as pool:
        stable = list(pool.map(lambda three: _stable_proxy(project, *three, signals), zip(scenes, wide, fixes)))
    cards = []
    for s, wav, fix, steady in zip(scenes, wavs, fixes, stable):
        proxy = signals[s["source"]]["proxy"]
        start = seek = s["first"] / float(Fraction(s["file"]["fps"]))
        if steady:
            proxy, seek = str(steady), 0.0
        size = project.data["output"]
        width, height = 960, round(size["height"] * 960 / size["width"] / 2) * 2
        graph = (f"{_labels(project, s, start)},setpts=(PTS-STARTPTS)/{s['speed']},fps={s['fps']},tpad=stop_mode=clone:stop_duration=1,"
                 f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:-1:-1,setsar=1")
        span = (s["end"] - s["first"]) / float(Fraction(s["file"]["fps"]))
        encode = ["-c:v", "h264_nvenc", "-preset", "p2", "-b:v", "2M"] if gpu() else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "26"]
        shown = scene_card(project, s, {"width": width, "height": height}, signals)
        cards.append(shown)
        extra, over = layer(shown) if shown else ([], "")
        draw = ["-filter_complex", f"[0:v]{graph}[v];[2:v]{over}", "-map", "[o]"] if shown else ["-map", "0:v:0", "-vf", graph]
        key = [fingerprint(s["file"]), graph, s["out"], wav.name, Path(fix["file"]).name if fix else None, [Path(shown["file"]).name, over] if shown else None]
        parts.append(project.cached("preview", key, ".mkv", lambda out: run(
            ["ffmpeg", "-v", "error", "-y", "-ss", f"{seek:.6f}", "-t", f"{span:.6f}", "-i", proxy, "-i", wav, *extra, *draw, "-map", "1:a:0",
             *encode, "-pix_fmt", "yuv420p", "-g", "30", "-frames:v", s["out"], "-c:a", "pcm_s16le", "-t", f"{s['seconds']:.6f}", out], timeout=1800, nice=True)))
    joined = project.cache / "preview-joined.mkv"
    concat(parts, joined)
    out = project.folder / "preview.mp4"
    ready = project.cache / "preview-ready.mp4"
    master(joined, ready, None, ["-c:v", "copy"])
    joined.unlink()
    total = sum(s["seconds"] for s in scenes)
    checked = verify(ready, seconds=total, sound=tracks["audible"], track=True)
    place(ready, out)
    ready.unlink()
    project.mark("preview.json", {"plan": digest(plan), "file": str(out)})
    write_json(project.folder / "other_voices.json", others)
    return {"file": str(out), **checked, "scenes": len(scenes), "stabilized": stable_table(scenes, fixes), "music": tracks["music"], "other_voices": others,
            "blurred": False, "map": map_table(scenes, cards)}


def _stable_proxy(project: Project, scene: dict, wide: dict, fix: dict | None, signals: dict) -> Path | None:
    if not fix:
        return None
    proxy = signals[scene["source"]]["proxy"]
    shape = probe(Path(proxy))
    return warp_proxy(project, scene, proxy, shape["width"], shape["height"], fix, scene["first"] - wide["first"])


def look(project: Project, out: Path, at=None, time=None, count: int = 4, every: float = 0.5) -> dict:
    """ぼかす場所を決めるための、目盛り付きの画像。at は (場面, 素材の時刻)、time は完成品の時刻。"""
    plan = project.plan()
    scenes = prepare(project, plan)
    if time is not None:
        scene, t = blur.at_output(scenes, time)
    else:
        scene, t = next((s for s in scenes if s["id"] == at[0]), None), at[1]
        if not scene or not scene["start"] <= t <= scene["stop"]:
            raise SkillError(f"場面 {at[0]} に、素材の時刻 {hms(t)} はありません")
    return blur.look(project, scene, widened(plan, scene)[0], t, count, every, out)
