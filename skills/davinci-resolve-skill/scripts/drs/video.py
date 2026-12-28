"""場面の映像を中間ファイルにする。早送り、ぼかし、揺れの補正、地図、fps と大きさの変換を、1 回の書き出しで行う。"""

import math
import os
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .analyze import gpu, gpu_reads, worker
from .media import fingerprint, frame_step, last_frame, probe
from .project import Project
from .util import read_json, run, write_json

INTERMEDIATE_MBPS = 100
MARGIN = 3  # 滑らかにする時間の幅の何倍を、場面の前後も測るか。これより遠くは結果にほとんど影響しない


@dataclass(frozen=True)
class Effects:
    """1 つの場面の画素を変えるもの。1 回の書き出しで、ぼかし、揺れの補正、地図の順にかける。"""

    fix: dict | None = None  # measure_fix の結果
    hide: dict | None = None  # blur.hidden の結果
    card: dict | None = None  # overlay.card の結果

    @property
    def warp(self) -> dict | None:
        """この skill がかける補正。Resolve に任せるものは含まない。"""
        return self.fix if self.fix and self.fix["method"] == "auto" else None

    @property
    def blur(self) -> dict | None:
        return self.hide if self.hide and self.hide["any"] else None

    def __bool__(self) -> bool:
        return bool(self.warp or self.blur or self.card)


UNTOUCHED = Effects()


def threads() -> int:
    """ほかの作業ができるように、CPU を少し残す。"""
    return int(os.environ.get("DRS_THREADS") or max(2, (os.cpu_count() or 4) * 2 // 3))


def frame_indexes(count: int, speed: float, source_fps: str, output_fps: str) -> list:
    """完成品の各コマに使う、場面の始めから数えた素材のコマの番号。"""
    return stepped(count, frame_step(speed, source_fps, output_fps))


def stepped(count: int, step: Fraction) -> list:
    # ffmpeg の round と同じく、半分は切り上げる。1 コマでも違うと、補正がずれて細かく震える
    return [int(i * step + Fraction(1, 2)) for i in range(count)]


def fitted(source: dict, width: int, height: int) -> tuple:
    """縦横比を保って width x height に収めた大きさ。"""
    scale = min(Fraction(width, source["width"]), Fraction(height, source["height"]))
    return int(source["width"] * scale) // 2 * 2, int(source["height"] * scale) // 2 * 2


def frame_reader(path, first: int, fps: str, count: int, step: Fraction, width: int, height: int, level: str, onboard: bool, tail: str = "") -> list:
    """必要なコマだけを、指定の大きさで読む ffmpeg の引数。"""
    start = max(0.0, (first - 0.5) / float(Fraction(fps)))
    # 間引くコマを先に捨て、4K の画像を GPU から取り出す量を減らす
    pick = f"select='gte(n,round(selected_n*{step.numerator}/{step.denominator}))'" if step > 1 else "null"
    if onboard:
        head = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
        graph = f"{pick},scale_cuda={width}:{height}:format=p010le,hwdownload,format=p010le,{level}format=p010le,setsar=1"
    else:
        head, graph = [], f"{pick},{level}scale={width}:{height},format=p010le,setsar=1"
    return ["ffmpeg", "-v", "error", *head, "-ss", f"{start:.6f}", "-i", str(path), "-map", "0:v:0", "-an", "-dn", "-vf", graph + tail,
            "-fps_mode", "passthrough", "-frames:v", str(count)]


def encoder(mbps: float, share: bool, width: int, height: int) -> list:
    """share は、中間ファイルではなく、利用者がそのまま見る動画に使う。"""
    # NVENC の HEVC が受け付ける大きさには限りがある
    if gpu() and 160 <= width <= 8192 and 64 <= height <= 8192:
        return ["-pix_fmt", "p010le", "-c:v", "hevc_nvenc", "-preset", "p4", "-profile:v", "main10", "-b:v", f"{mbps:g}M", "-tag:v", "hvc1"]
    if share:
        return ["-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18"]
    return ["-pix_fmt", "yuv422p10le", "-c:v", "prores_ks", "-profile:v", "3"]


def step_of(scene: dict) -> Fraction:
    return frame_step(scene["speed"], scene["file"]["fps"], scene["fps"])


def color_filters(source: dict) -> tuple:
    """(範囲をそろえるフィルター, 色の印を付けるフィルター)。

    生の画像で受け渡すと、色の印が落ちる。ProRes は範囲の印も残せない。
    そこで、明るさの範囲は狭い方 (tv) にそろえ、色空間の印は元の動画のものを付け直す。
    """
    if source.get("matrix") == "gbr":
        # RGB は YUV に直して扱うので、YUV に無い gbr の印は付けない
        return "scale=out_color_matrix=bt709:out_range=tv,", color_filters({**source, "matrix": "bt709", "full_range": False})[1]
    known = {"colorspace": source.get("matrix"), "color_primaries": source.get("primaries"), "color_trc": source.get("transfer")}
    marks = "".join(f":{k}={v}" for k, v in known.items() if v and v not in ("unknown", "reserved"))
    return ("scale=in_range=pc:out_range=tv," if source.get("full_range") else ""), f"setparams=range=tv{marks}"


def layer(shown: dict, lead: float = 0.0) -> tuple:
    """カードを重ねるための (ffmpeg の入力の引数, 映像 [v] に重ねて [o] にするフィルター)。lead は、場面の前に余分に付けた秒数。"""
    return (["-itsoffset", f"{shown['at'] + lead:.6f}", "-i", shown["file"]],
            f"scale=out_color_matrix=bt709:out_range=tv,format=yuva420p10le[c];[v][c]overlay=x={shown['x']}:y={shown['y']}:eof_action=pass:format=yuv420p10[o]")


def handles(scene: dict, wanted: int) -> tuple:
    """つなぎの重ね合わせに使う、場面の前後の余りのコマ数 (完成品のコマ)。"""
    step = step_of(scene)
    return min(wanted, int(scene["first"] / step)), min(wanted, max(0, int((last_frame(scene["file"]) - scene["end_frame"]) / step)))


def with_handles(scene: dict, before: int, after: int) -> dict:
    step = step_of(scene)
    first, out = scene["first"] - round(before * step), scene["out"] + before + after
    return {**scene, "first": first, "out": out, "end_frame": first + max(1, round(out * step))}


def strength(scene: dict) -> dict:
    """場面の速さに合う補正の強さ。早送りでは、ゆっくりした揺れも速く見えるので、別の値を使う。"""
    p, head = scene["params"]["stabilize"], "fast_" if scene["kind"] == "fast" else ""
    return {k: p[head + k] for k in ("smooth_seconds", "max_zoom")}


def motion_file(project: Project, scene: dict, video) -> Path:
    """コマごとのカメラの動きと、揺れの補正の値のファイル。補正をしなくても、ぼかす人を追うために使う。"""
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
    """揺れを測り、補正が要る場面なら、補正の値のファイルと大きさを返す。"""
    p = scene["params"]["stabilize"]
    if p["method"] == "off":
        return None
    path = motion_file(project, scene, video)
    data = read_json(path.with_suffix(".json"))
    return None if data["shake"] < p["from_shake"] else {**data, "file": str(path), "method": p["method"]}


def warp_proxy(project: Project, scene: dict, proxy, width: int, height: int, fix: dict, offset: int) -> Path:
    """下見に使う軽い写しに、本番と同じ補正をかける。間引かずに、場面の全部のコマを残す。"""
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


def render_scene(project: Project, scene: dict, output: dict, effects: Effects = UNTOUCHED, offset: int = 0, mbps: float = INTERMEDIATE_MBPS,
                 share: bool = False, lead: float = 0.0) -> Path:
    """場面を中間ファイルにする。offset は補正を測った始まりから場面までのコマ数、lead は地図を出す前に余分に付けた秒数。"""
    source, count = scene["file"], scene["out"]
    size = {"width": output["width"], "height": output["height"]}
    width, height = fitted(source, **size)
    # 余白は補正のあとで足す。先に足すと、余白まで一緒に回る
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
    indexes = frame_indexes(count, scene["speed"], source["fps"], scene["fps"])
    step = step_of(scene)
    read = frame_reader(source["path"], scene["first"], source["fps"], len(set(indexes)), step, width, height, level, onboard)
    limit = max(900, count)

    def make(out):
        if effects:
            draw = ["-filter_complex", f"[0:v]{pad}[v];[1:v]{over};[o]{marks}[p]", "-map", "[p]"] if card else ["-vf", pad]
            write = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "p010le", "-s", f"{width}x{height}", "-r", scene["fps"],
                     "-i", "-", *extra, *draw, *encoder(mbps, share, **size), "-map_metadata", "-1", str(out)]
            job = {"fix": warp["file"] if warp else None, "offset": offset, "areas": blur["file"] if blur else None, "cells": blur["cells"] if blur else 6,
                   "indexes": indexes, "width": width, "height": height, "read": [*read, "-f", "rawvideo", "-"], "write": write, "threads": threads()}
            worker("motion.py", "render", job, timeout=limit)
            return
        graph = read[read.index("-vf") + 1]
        even = f"setpts=N/({scene['fps']})/TB" if step >= 1 else f"setpts=PTS-STARTPTS,fps={scene['fps']}"
        plain = [*read[:read.index("-vf")], "-vf", f"{graph},{pad},{even},tpad=stop_mode=clone:stop_duration=1", "-r", scene["fps"]]
        run([*plain, *encoder(mbps, share, **size), "-frames:v", count, "-map_metadata", "-1", "-y", out], timeout=limit, nice=True)

    return project.cached("scene", key, ".mov", make)


def concat(parts: list, out: Path) -> None:
    listing = out.with_suffix(".txt")
    listing.write_text("".join("file '" + str(p).replace("'", "'\\''") + "'\n" for p in parts), encoding="utf-8")
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", listing, "-c", "copy", out], timeout=3600)
    listing.unlink()
