"""かかる時間とディスクの見込み。GPU のある PC で測った速さを元にする。"""

import math
from fractions import Fraction

from . import blur
from .analyze import gpu
from .media import source_time
from .sound import RATE
from .video import INTERMEDIATE_MBPS, MARGIN, strength

SHORT_JOB = 300  # 秒。これより短く終わる見込みなら、段階を分けずに実行できる
MOVES = 1.1 / 30  # 1 コマの動きを測るのにかかる秒数。1 つの場面の中では、並べて測れない


def job_seconds(source: float, out: float, measured: bool, warp: bool, rendered: bool) -> float:
    """source 秒の素材を out 秒にする時間。測定、中間ファイル、Resolve での書き出しの合計。"""
    if gpu():
        return (source / 8 if measured else 0) + (out * 1.2 if warp else source / 12 if rendered else 0) + out / 3
    return (source / 8 if measured else 0) + (source * 2 if rendered else 0) + (out * 3 if warp else 0) + out * 4


def estimate(scenes: list) -> dict:
    """本番にかかる時間とディスクの見込み。GPU のある PC で測った速さを元にする。

    揺れは測るまで分からないので、補正を行う設定なら、すべての場面を補正するものとして見積もる。
    """
    seconds, video = 60.0, 0.0
    for s in scenes:
        source = source_time(s, s["end_frame"] - s["first"])
        blurred, method = blur.wanted(s), s["params"]["stabilize"]["method"]
        # 揺れは、滑らかにする幅に合わせて、場面の前後も測る
        around = 2 * MARGIN * strength(s)["smooth_seconds"] * s["speed"] if method != "off" or blurred else 0
        warp = method == "auto" or blurred
        rendered = warp or s["kind"] == "fast" or bool(s.get("map"))
        seconds += blur.look_seconds(s) / (1.5 if blur.on_gpu() else 1) + around / 8 + job_seconds(source, s["seconds"], method != "off" or blurred, warp, rendered)
        video += s["seconds"] * INTERMEDIATE_MBPS if rendered else 0
    total = sum(s["seconds"] for s in scenes)
    return {"seconds": seconds, "bytes": (video * 2 + total * 45 * 2) * 1e6 / 8 + total * RATE * 4 * 3, "output_bytes": total * 45e6 / 8}


def single_seconds(op: str, source: dict, target: float, params: dict) -> float:
    """単独の実行にかかる時間の見込み。動画を解析せずに、長さと fps、設定、GPU の有無から求める。"""
    length = source["duration"]
    if op == "audio":
        # 全体を一度にメモリーへ読むので、長い動画は時間が短くても断る
        return 10 + length / 6
    if op == "condense":
        return _condense_seconds(source, target, params)
    fps = float(Fraction(source["fps"]))
    moves, warp = length * fps * MOVES, job_seconds(length, length, True, True, True)
    if op == "map":
        return 20 + job_seconds(length, length, False, True, True)
    if op == "stabilize":
        return 10 + moves + warp
    whole = {"first": 0, "end_frame": math.ceil(length * fps), "speed": 1, "fps": source["fps"], "file": source, "params": params}
    return 20 + blur.look_seconds(whole) + moves + warp


def _condense_seconds(source: dict, target: float, params: dict) -> float:
    """短縮にかかる時間の見込み。場面は解析するまで決まらないので、人を探す時間と動きの測定は、長くなる場合の値を使う。"""
    length, out, fastest = source["duration"], min(target, source["duration"]), params["condense"]["max_speed"]
    fps, used = float(Fraction(source["fps"])), min(length, target * fastest)
    look = blur.most_looks(used, out, fps, params["blur"]) / blur.look_rate()
    moves = 0
    if params["stabilize"]["method"] != "off" or blur.wanted({"params": params}):
        # 等速の場面が選ばれず、全体が 1 つの早送りになる場合。等速の幅だけを長くした設定では、全体が 1 つの等速になる場合の方が長いことがある
        wide = lambda name, speed: (target + 2 * MARGIN * params["stabilize"][name]) * speed
        moves = fps * MOVES * min(length, max(wide("fast_smooth_seconds", fastest), wide("smooth_seconds", 1)))
    return 60 + look + moves + (length / 7 if gpu() else length) + job_seconds(length, out, True, True, True)
