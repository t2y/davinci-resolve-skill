"""画質を落とさないように、変換を 1 回の書き出しにまとめる。"""

import math
import os
import threading
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .analyze import gpu, gpu_reads, worker
from .media import fingerprint, frame_step, last_frame, probe
from .project import Project
from .util import digest, read_json, run, write_json

INTERMEDIATE_MBPS = 100
SMALL, SMALL_WIDTH = ".small.mp4", 960
SMALL_MBPS = 16  # 4 では、隠れていない小さい顔まで、ぼかしたように見えた
SMALL_ENCODE = ["-c:v", "h264_nvenc", "-preset", "p4", "-b:v", f"{SMALL_MBPS}M"]
MARGIN = 3  # これより遠くは、結果にほとんど影響しない


@dataclass(frozen=True)
class Effects:
    fix: dict | None = None
    hide: dict | None = None
    card: dict | None = None
    gone: dict | None = None
    words: list | None = None

    @property
    def warp(self) -> dict | None:
        return self.fix if self.fix and self.fix["method"] == "auto" else None

    @property
    def blur(self) -> dict | None:
        return self.hide if self.hide and self.hide["any"] else None

    @property
    def patch(self) -> dict | None:
        return self.gone if self.gone and self.gone["any"] else None

    def __bool__(self) -> bool:
        return bool(self.warp or self.blur or self.card or self.patch or self.words)


UNTOUCHED = Effects()


def threads() -> int:
    """ほかの作業ができるように、CPU を少し残す。"""
    return int(os.environ.get("DRS_THREADS") or max(2, (os.cpu_count() or 4) * 2 // 3))


def workers(beside: int) -> int:
    """本数で割ると、1 本ずつがスレッドを待つ。13 を 6 ずつに分けると 66 コマ/秒、10 ずつでは 72 コマ/秒だった。"""
    return max(2, threads() * 3 // 4) if beside > 1 else threads()


def frame_indexes(count: int, speed: float, source_fps: str, output_fps: str) -> list:
    return stepped(count, frame_step(speed, source_fps, output_fps))


def stepped(count: int, step: Fraction) -> list:
    # ffmpeg の数え方と 1 コマでも違うと、補正がずれて細かく震える
    return [int(i * step + Fraction(1, 2)) for i in range(count)]


def fitted(source: dict, width: int, height: int) -> tuple:
    scale = min(Fraction(width, source["width"]), Fraction(height, source["height"]))
    return int(source["width"] * scale) // 2 * 2, int(source["height"] * scale) // 2 * 2


def frame_reader(path, first: int, fps: str, count: int, step: Fraction, width: int, height: int, level: str, onboard: bool, tail: str = "") -> list:
    start = max(0.0, (first - 0.5) / float(Fraction(fps)))
    # 4K の画像を GPU から取り出す量を減らす
    pick = f"select='gte(n,round(selected_n*{step.numerator}/{step.denominator}))'" if step > 1 else "null"
    if onboard:
        head = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
        graph = f"{pick},scale_cuda={width}:{height}:format=p010le,hwdownload,format=p010le,{level}format=p010le,setsar=1"
    else:
        head, graph = [], f"{pick},{level}scale={width}:{height},format=p010le,setsar=1"
    return ["ffmpeg", "-v", "error", *head, "-ss", f"{start:.6f}", "-i", str(path), "-map", "0:v:0", "-an", "-dn", "-vf", graph + tail,
            "-fps_mode", "passthrough", "-frames:v", str(count)]


def encoder(mbps: float, share: bool, width: int, height: int) -> list:
    # NVENC の HEVC が受け付ける大きさには限りがある
    if gpu() and 160 <= width <= 8192 and 64 <= height <= 8192:
        return ["-pix_fmt", "p010le", "-c:v", "hevc_nvenc", "-preset", "p4", "-profile:v", "main10", "-b:v", f"{mbps:g}M", "-tag:v", "hvc1"]
    if share:
        return ["-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18"]
    return ["-pix_fmt", "yuv422p10le", "-c:v", "prores_ks", "-profile:v", "3"]


_shrinking = threading.Lock()


def small_copy() -> list:
    return ["-map", "[small]", *SMALL_ENCODE, "-g", "30", "-bf", "0", "-map_metadata", "-1"]


def small(video: Path) -> Path:
    """4K の途中の 1 コマを取り出すには、手前のキーフレームから読み直すので、1 枚に 1 秒前後かかる。"""
    video = Path(video)
    made = video.with_suffix(SMALL)
    with _shrinking:
        return made if made.is_file() else _shrunk(video, made)


def _shrunk(video: Path, made: Path) -> Path:
    part = made.with_name(f"part-{made.name}")
    onboard = gpu_reads({"path": str(video), "size": video.stat().st_size, "mtime_ns": video.stat().st_mtime_ns})
    read = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"] if onboard else []
    shrink = f"scale_cuda={SMALL_WIDTH}:-2:format=yuv420p" if onboard else f"scale={SMALL_WIDTH}:-2:flags=bicubic,format=yuv420p"
    write = SMALL_ENCODE if gpu() else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16"]
    try:
        run(["ffmpeg", "-v", "error", "-y", *read, "-i", video, "-map", "0:v:0", "-an", "-vf", shrink, *write, "-g", "30", "-bf", "0", part], timeout=3600, nice=True)
        part.replace(made)
    finally:
        part.unlink(missing_ok=True)
    return made


def step_of(scene: dict) -> Fraction:
    return frame_step(scene["speed"], scene["file"]["fps"], scene["fps"])


def color_filters(source: dict) -> tuple:
    """生の画像で受け渡すと、色の印が落ちる。ProRes は範囲の印も残せない。"""
    if source.get("matrix") == "gbr":
        # YUV に、gbr の印は無い
        return "scale=out_color_matrix=bt709:out_range=tv,", color_filters({**source, "matrix": "bt709", "full_range": False})[1]
    known = {"colorspace": source.get("matrix"), "color_primaries": source.get("primaries"), "color_trc": source.get("transfer")}
    marks = "".join(f":{k}={v}" for k, v in known.items() if v and v not in ("unknown", "reserved"))
    return ("scale=in_range=pc:out_range=tv," if source.get("full_range") else ""), f"setparams=range=tv{marks}"


def layer(shown: dict, lead: float = 0.0) -> tuple:
    return (["-itsoffset", f"{shown['at'] + lead:.6f}", "-i", shown["file"]],
            f"scale=out_color_matrix=bt709:out_range=tv,format=yuva420p10le[c];[v][c]overlay=x={shown['x']}:y={shown['y']}:eof_action=pass:format=yuv420p10[o]")


def written(words: list | None, lead: float = 0.0) -> str:
    """地図と重なったときに、文字の方が上に来るように、最後にかける。"""
    out = ""
    for w in words or []:
        a, b = w["at"] + lead, w["until"] + lead
        fade = min(w["fade"], (b - a) / 2)
        out += (f",drawtext={w['look']}:enable='between(t,{a:.4f},{b:.4f})'"
                f":alpha='clip(min((t-{a:.4f})/{fade:.4f},({b:.4f}-t)/{fade:.4f}),0,1)'")
    return out


def handles(scene: dict, wanted: int) -> tuple:
    step = step_of(scene)
    return min(wanted, int(scene["first"] / step)), min(wanted, max(0, int((last_frame(scene["file"]) - scene["end_frame"]) / step)))


def with_handles(scene: dict, before: int, after: int) -> dict:
    step = step_of(scene)
    first, out = scene["first"] - round(before * step), scene["out"] + before + after
    return {**scene, "first": first, "out": out, "end_frame": first + max(1, round(out * step))}


def strength(scene: dict) -> dict:
    """早送りでは、ゆっくりした揺れも速く見える。"""
    p, head = scene["params"]["stabilize"], "fast_" if scene["kind"] == "fast" else ""
    return {k: p[head + k] for k in ("smooth_seconds", "max_zoom")}


def motion_file(project: Project, scene: dict, video) -> Path:
    """補正をしなくても、ぼかす人を追うために要る。"""
    p, source = strength(scene), scene["file"]
    margin = math.ceil(MARGIN * p["smooth_seconds"] * scene["speed"] * Fraction(source["fps"]))
    job = {"first": scene["first"], "end": scene["end_frame"], "from": max(0, scene["first"] - margin), "to": min(last_frame(source), scene["end_frame"] + margin),
           "fps": float(Fraction(source["fps"])), "aspect": source["width"] / source["height"], "speed": scene["speed"], "step": float(step_of(scene)),
           "smooth_seconds": p["smooth_seconds"], "max_zoom": p["max_zoom"]}

    limit = max(300, (job["to"] - job["from"]) / 5)
    shot = {k: job[k] for k in ("from", "to", "fps", "aspect")}
    steps = project.cached("steps", [fingerprint(source), shot], ".npz",
                           lambda out: worker("motion.py", "measure", {**shot, "video": str(video), "out": str(out)}, timeout=limit))

    def make(out):
        found = worker("motion.py", "fix", {**job, "steps": str(steps), "out": str(out)}, timeout=limit)
        write_json(out.with_name(out.name.removeprefix("part-")).with_suffix(".json"), found)

    return project.cached("motion", [fingerprint(source), job], ".npz", make)


def measure_fix(project: Project, scene: dict, video) -> dict | None:
    p = scene["params"]["stabilize"]
    if p["method"] == "off":
        return None
    path = motion_file(project, scene, video)
    data = read_json(path.with_suffix(".json"))
    return None if data["shake"] < p["from_shake"] else {**data, "file": str(path), "method": p["method"]}


def warp_proxy(project: Project, scene: dict, proxy, width: int, height: int, fix: dict, offset: int) -> Path:
    count = scene["end_frame"] - scene["first"]
    start = max(0.0, (scene["first"] - 0.5) / float(Fraction(scene["file"]["fps"])))
    level, marks = color_filters(probe(Path(proxy)))
    read = ["ffmpeg", "-v", "error", "-ss", f"{start:.6f}", "-i", str(proxy), "-map", "0:v:0", "-frames:v", str(count), "-fps_mode", "passthrough",
            "-vf", f"{level}format=p010le", "-f", "rawvideo", "-"]

    def make(out):
        write = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "p010le", "-s", f"{width}x{height}", "-r", scene["file"]["fps"], "-i", "-",
                 "-vf", f"{marks},format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", str(out)]
        worker("motion.py", "render", {"fix": fix["file"], "offset": offset, "indexes": list(range(count)), "width": width, "height": height, "read": read, "write": write,
                                       "threads": 2}, timeout=max(600, count))

    return project.cached("preview-stable", [fingerprint(scene["file"]), scene["first"], scene["end_frame"], Path(fix["file"]).name, offset], ".mkv", make)


def patch_reader(path) -> list:
    return ["ffmpeg", "-v", "error", "-threads", "4", "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "p010le", "-f", "rawvideo", "-"]


def render_scene(project: Project, scene: dict, output: dict, effects: Effects = UNTOUCHED, offset: int = 0, mbps: float = INTERMEDIATE_MBPS,
                 share: bool = False, lead: float = 0.0, beside: int = 1) -> Path:
    source, count = scene["file"], scene["out"]
    size = {"width": output["width"], "height": output["height"]}
    width, height = fitted(source, **size)
    # 先に足すと、余白まで一緒に回る
    level, marks = color_filters(source)
    pad = f"{marks},pad={size['width']}:{size['height']}:-1:-1,setsar=1"
    warp, blur, card = effects.warp, effects.blur, effects.card
    onboard = gpu_reads(source)
    key = [fingerprint(source), scene["first"], scene["end_frame"], scene["speed"], count, scene["fps"], size, mbps, share, gpu(), onboard,
           [Path(warp["file"]).name, offset] if warp else None,
           [Path(blur["file"]).name, blur["cells"]] if blur else None]
    extra, over = layer(card, lead) if card else ([], "")
    if card:
        key.append([Path(card["file"]).name, over, extra[1]])
    text = written(effects.words, lead)
    if text:
        key.append(["caption", text])
    if patch := effects.patch:
        key.append(["erased", [[Path(q["file"]).name, q["indexes"][0]] for q in patch["parts"]], digest(patch["weights"])])
    indexes = frame_indexes(count, scene["speed"], source["fps"], scene["fps"])
    step = step_of(scene)
    read = frame_reader(source["path"], scene["first"], source["fps"], len(set(indexes)), step, width, height, level, onboard)
    limit = max(900, count)

    # 確かめるときに要る。同時に作れば、書き出しの時間はほとんど変わらない
    both = not share and gpu() and SMALL_WIDTH < size["width"]
    fork = f"split[p][s];[s]scale={SMALL_WIDTH}:-2:flags=bicubic,format=yuv420p[small]"

    def make(out):
        tiny = out.with_name(out.name.removeprefix("part-")).with_suffix(SMALL)
        part = tiny.with_name(f"part-{tiny.name}")
        extra_out = [*small_copy(), *(["-frames:v", str(count)] if not effects else []), str(part)] if both else []
        try:
            _write(out, extra_out)
            if both:
                part.replace(tiny)
        finally:
            part.unlink(missing_ok=True)

    def _write(out, also):
        if effects:
            if card:
                draw = ["-filter_complex", f"[0:v]{pad}[v];[1:v]{over};[o]{marks}{text}{',' + fork if also else '[p]'}", "-map", "[p]"]
            else:
                draw = ["-filter_complex", f"[0:v]{pad}{text},{fork}", "-map", "[p]"] if also else ["-vf", pad + text]
            write = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "p010le", "-s", f"{width}x{height}", "-r", scene["fps"],
                     "-i", "-", *extra, *draw, *encoder(mbps, share, **size), "-map_metadata", "-1", str(out), *also]
            job = {"fix": warp["file"] if warp else None, "offset": offset, "areas": blur["file"] if blur else None, "cells": blur["cells"] if blur else 6,
                   "indexes": indexes, "width": width, "height": height, "read": [*read, "-f", "rawvideo", "-"], "write": write, "threads": workers(beside),
                   "patch": {"parts": [{"read": patch_reader(q["file"]), "indexes": q["indexes"], "box": q["box"]} for q in patch["parts"]],
                             "weights": patch["weights"]} if patch else None}
            worker("motion.py", "render", job, timeout=limit)
            return
        graph = read[read.index("-vf") + 1]
        even = f"setpts=N/({scene['fps']})/TB" if step >= 1 else f"setpts=PTS-STARTPTS,fps={scene['fps']}"
        whole = f"{graph},{pad},{even},tpad=stop_mode=clone:stop_duration=1"
        # 入力の指定だけを使う。出力ごとの指定は、小さい映像にも要る
        start = read[:read.index("-map")]
        draw = ["-filter_complex", f"[0:v:0]{whole},{fork}", "-map", "[p]"] if also else ["-map", "0:v:0", "-an", "-dn", "-vf", whole]
        rate = ["-r", scene["fps"]]
        if also:
            also = [*also[:2], *rate, *also[2:]]
        run([*start, "-y", *draw, *rate, *encoder(mbps, share, **size), "-frames:v", count, "-map_metadata", "-1", out, *also], timeout=limit, nice=True)

    return project.cached("scene", key, ".mov", make)


def concat(parts: list, out: Path) -> None:
    listing = out.with_suffix(".txt")
    listing.write_text("".join("file '" + str(p).replace("'", "'\\''") + "'\n" for p in parts), encoding="utf-8")
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", listing, "-c", "copy", out], timeout=3600)
    listing.unlink()
