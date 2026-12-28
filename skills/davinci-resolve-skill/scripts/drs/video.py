"""場面の映像を中間ファイルにする。早送り、揺れの補正、fps と大きさの変換を、1 回の書き出しで行う。"""

import math
import os
from fractions import Fraction
from pathlib import Path

from .analyze import gpu, worker
from .media import fingerprint
from .project import Project
from .util import read_json, run, write_json

INTERMEDIATE_MBPS = 100
MARGIN = 3  # 滑らかにする時間の幅の何倍を、場面の前後も測るか。これより遠くは結果にほとんど影響しない


def threads() -> int:
    """ほかの作業ができるように、CPU を少し残す。"""
    return int(os.environ.get("DRS_THREADS") or max(2, (os.cpu_count() or 4) * 2 // 3))


def frame_indexes(count: int, speed: float, source_fps: str, output_fps: str) -> list:
    """完成品の各コマに使う、場面の始めから数えた素材のコマの番号。"""
    step = Fraction(speed).limit_denominator(100000) * Fraction(source_fps) / Fraction(output_fps)
    # ffmpeg の round と同じく、半分は切り上げる。1 コマでも違うと、補正がずれて細かく震える
    return [int(i * step + Fraction(1, 2)) for i in range(count)]


def fitted(source: dict, width: int, height: int) -> tuple:
    """縦横比を保って width x height に収めた大きさ。"""
    scale = min(Fraction(width, source["width"]), Fraction(height, source["height"]))
    return int(source["width"] * scale) // 2 * 2, int(source["height"] * scale) // 2 * 2


def _reader(path, first: int, fps: str, indexes: list, step: Fraction, width: int, height: int) -> list:
    """必要なコマだけを、指定の大きさで読む ffmpeg の引数。"""
    start = max(0.0, (first - 0.5) / float(Fraction(fps)))
    # 間引くコマを先に捨て、4K の画像を GPU から取り出す量を減らす
    pick = f"select='gte(n,round(selected_n*{step.numerator}/{step.denominator}))'" if step > 1 else "null"
    if gpu():
        head = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
        graph = f"{pick},scale_cuda={width}:{height}:format=p010le,hwdownload,format=p010le,setsar=1"
    else:
        head, graph = [], f"{pick},scale={width}:{height},format=p010le,setsar=1"
    return ["ffmpeg", "-v", "error", *head, "-ss", f"{start:.6f}", "-i", str(path), "-map", "0:v:0", "-an", "-dn", "-vf", graph,
            "-fps_mode", "passthrough", "-frames:v", str(len(set(indexes)))]


def encoder(mbps: float = INTERMEDIATE_MBPS, share: bool = False) -> list:
    """share は、中間ファイルではなく、利用者がそのまま見る動画に使う。"""
    if gpu():
        return ["-pix_fmt", "p010le", "-c:v", "hevc_nvenc", "-preset", "p4", "-profile:v", "main10", "-b:v", f"{mbps:g}M", "-tag:v", "hvc1"]
    if share:
        return ["-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18"]
    return ["-pix_fmt", "yuv422p10le", "-c:v", "prores_ks", "-profile:v", "3"]


def frame_step(scene: dict) -> Fraction:
    """完成品の 1 コマが、素材の何コマに当たるか。"""
    return Fraction(scene["speed"]).limit_denominator(100000) * Fraction(scene["file"]["fps"]) / Fraction(scene["fps"])


def last_frame(source: dict) -> int:
    return int(Fraction(source["duration"]).limit_denominator(100000) * Fraction(source["fps"]))


def handles(scene: dict, wanted: int) -> tuple:
    """つなぎの重ね合わせに使う、場面の前後の余りのコマ数 (完成品のコマ)。"""
    step = frame_step(scene)
    return min(wanted, int(scene["first"] / step)), min(wanted, max(0, int((last_frame(scene["file"]) - scene["end"]) / step)))


def with_handles(scene: dict, before: int, after: int) -> dict:
    step = frame_step(scene)
    first, out = scene["first"] - round(before * step), scene["out"] + before + after
    return {**scene, "first": first, "out": out, "end": first + max(1, round(out * step))}


def measure_fix(project: Project, scene: dict, video) -> dict | None:
    """揺れを測り、補正が要る場面なら、補正の値のファイルと大きさを返す。"""
    p, source = scene["params"]["stabilize"], scene["file"]
    if p["method"] == "off":
        return None
    margin = math.ceil(MARGIN * p["smooth_seconds"] * scene["speed"] * Fraction(source["fps"]))
    job = {"first": scene["first"], "end": scene["end"], "from": max(0, scene["first"] - margin), "to": min(last_frame(source), scene["end"] + margin),
           "fps": float(Fraction(source["fps"])), "aspect": source["width"] / source["height"], "speed": scene["speed"], "step": float(frame_step(scene)),
           "smooth_seconds": p["smooth_seconds"], "max_zoom": p["max_zoom"]}

    def make(out):
        found = worker("motion.py", "fix", {**job, "video": str(video), "out": str(out)}, timeout=max(300, (job["to"] - job["from"]) / 10))
        write_json(out.with_name(out.name.removeprefix("part-")).with_suffix(".json"), found)

    path = project.cached("motion", [fingerprint(source), job], ".npz", make)
    data = read_json(path.with_suffix(".json"))
    return None if data["shake"] < p["from_shake"] else {**data, "file": str(path), "method": p["method"]}


def warp_proxy(project: Project, scene: dict, proxy, width: int, height: int, fix: dict, offset: int) -> Path:
    """下見に使う軽い写しに、本番と同じ補正をかける。間引かずに、場面の全部のコマを残す。"""
    count = scene["end"] - scene["first"]
    start = max(0.0, (scene["first"] - 0.5) / float(Fraction(scene["file"]["fps"])))
    read = ["ffmpeg", "-v", "error", "-ss", f"{start:.6f}", "-i", str(proxy), "-map", "0:v:0", "-frames:v", str(count), "-fps_mode", "passthrough",
            "-pix_fmt", "p010le", "-f", "rawvideo", "-"]

    def make(out):
        write = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "p010le", "-s", f"{width}x{height}", "-r", scene["file"]["fps"], "-i", "-",
                 "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", str(out)]
        worker("motion.py", "render", {"fix": fix["file"], "offset": offset, "indexes": list(range(count)), "width": width, "height": height, "read": read, "write": write,
                                       "threads": 2}, timeout=max(600, count))

    return project.cached("preview-stable", [fingerprint(scene["file"]), scene["first"], scene["end"], Path(fix["file"]).name, offset], ".mkv", make)


def render_scene(project: Project, scene: dict, output: dict, fix: dict | None, offset: int = 0, mbps: float = INTERMEDIATE_MBPS,
                 share: bool = False) -> Path:
    """場面を中間ファイルにする。fix があれば、補正もかける。offset は、fix を測った始まりから場面までのコマ数。"""
    source, count = scene["file"], scene["out"]
    size = {"width": output["width"], "height": output["height"]}
    width, height = fitted(source, **size)
    # 余白は補正のあとで足す。先に足すと、余白まで一緒に回る
    pad = f"pad={size['width']}:{size['height']}:-1:-1,setsar=1"
    warp = fix if fix and fix["method"] == "auto" else None
    key = [fingerprint(source), scene["first"], scene["end"], scene["speed"], count, scene["fps"], size, mbps, share, gpu(),
           [Path(warp["file"]).name, offset] if warp else None]
    indexes = frame_indexes(count, scene["speed"], source["fps"], scene["fps"])
    step = frame_step(scene)
    read = _reader(source["path"], scene["first"], source["fps"], indexes, step, width, height)
    limit = max(900, count)

    def make(out):
        if warp:
            write = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "p010le", "-s", f"{width}x{height}", "-r", scene["fps"],
                     "-i", "-", "-vf", pad, *encoder(mbps, share), "-map_metadata", "-1", str(out)]
            worker("motion.py", "render", {"fix": warp["file"], "offset": offset, "indexes": indexes, "width": width, "height": height,
                                           "read": [*read, "-f", "rawvideo", "-"], "write": write, "threads": threads()}, timeout=limit)
            return
        graph = read[read.index("-vf") + 1]
        even = f"setpts=N/({scene['fps']})/TB" if step >= 1 else f"setpts=PTS-STARTPTS,fps={scene['fps']}"
        plain = [*read[:read.index("-vf")], "-vf", f"{graph},{pad},{even},tpad=stop_mode=clone:stop_duration=1", "-r", scene["fps"]]
        run([*plain, *encoder(mbps, share), "-frames:v", count, "-map_metadata", "-1", "-y", out], timeout=limit, nice=True)

    return project.cached("scene", key, ".mov", make)
