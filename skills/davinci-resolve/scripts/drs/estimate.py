"""GPU のある PC で測った速さを元にする。"""

import math
from fractions import Fraction

from . import blur, erase, load
from .analyze import gpu
from .media import source_time
from .sound import RATE, isolate_seconds, isolates
from .video import INTERMEDIATE_MBPS, MARGIN, SMALL_MBPS, strength

SHORT_JOB = 300  # 秒。これより短く終わる見込みなら、段階を分けずに実行できる
IMAGE, SLOW_IMAGE = 0.3, 1.5  # 秒。確かめる画像 1 枚
MOVES = 1.1 / 30  # 1 コマの動きを測るのにかかる秒数。1 つの場面の中では、並べて測れない


def job_seconds(source: float, out: float, measured: bool, warp: bool, rendered: bool, beside: float = 1) -> float:
    if gpu():
        return (source / 8 if measured else 0) + (out * 1.2 if warp else source / 12 if rendered else 0) / beside + out / 3
    return (source / 8 if measured else 0) + (source * 2 if rendered else 0) + (out * 3 if warp else 0) + out * 4


def estimate(scenes: list, checked: bool = False, searched: frozenset = frozenset(), images: int = 0) -> dict:
    """揺れは測るまで分からないので、短く見積もらないように、補正するものとみなす。"""
    seconds, video = 60.0 + images * (IMAGE if gpu() else SLOW_IMAGE) + isolate_seconds(sum(s["seconds"] for s in scenes if isolates(s))), 0.0
    # 2 つ並べても、合計の速さは 2 倍にはならない
    beside = 1.5 if load.renders() > 1 else 1
    for s in scenes:
        source = source_time(s, s["end_frame"] - s["first"])
        blurred, method = blur.wanted(s), s["params"]["stabilize"]["method"]
        # 滑らかにするには、場面の前後の動きも要る
        around = 2 * MARGIN * strength(s)["smooth_seconds"] * s["speed"] if method != "off" or blurred else 0
        warp = method == "auto" or blurred
        rendered = warp or s["kind"] == "fast" or bool(s.get("map")) or erase.wanted(s)
        look = 0 if s["id"] in searched else blur.look_seconds(s)
        seconds += look / (1.5 if blur.on_gpu() else 1) + around / 8 + job_seconds(source, s["seconds"], method != "off" or blurred, warp, rendered, beside)
        # 取り除いた所は、劣化の無い形式で別に持つ
        video += s["seconds"] * (INTERMEDIATE_MBPS * (3 if erase.wanted(s) else 1) + SMALL_MBPS) if rendered else 0
    seconds += erase.seconds_for_all(scenes)
    total = sum(s["seconds"] for s in scenes)
    if checked:
        seconds = 60 + total * (0.6 if gpu() else 4)
    return {"seconds": seconds, "bytes": (video * 2 + total * 45 * 2) * 1e6 / 8 + total * RATE * 4 * 3, "output_bytes": total * 45e6 / 8}


def single_seconds(op: str, source: dict, target: float, params: dict) -> float:
    """長い動画を早く断るために、解析せずに求める。"""
    length = source["duration"]
    if op == "audio":
        # 全体を一度にメモリーへ読むので、長い動画は時間が短くても断る
        return 10 + length / 6 + _talk_seconds(length, params)
    if op == "condense":
        return _condense_seconds(source, target, params)
    fps = float(Fraction(source["fps"]))
    moves, warp = length * fps * MOVES, job_seconds(length, length, True, True, True)
    if op == "map":
        return 20 + job_seconds(length, length, False, True, True)
    if op == "stabilize":
        return 10 + moves + warp
    whole = {"first": 0, "end_frame": math.ceil(length * fps), "speed": 1, "fps": source["fps"], "file": source, "params": params}
    if op == "erase":
        return 20 + erase.seconds_for(whole) + warp
    return 20 + blur.look_seconds(whole) + moves + warp


def _talk_seconds(length: float, params: dict) -> float:
    return isolate_seconds(length) if params["audio"]["voice_isolation"] and params["audio"]["normal"] == "voice" else 0.0


def _condense_seconds(source: dict, target: float, params: dict) -> float:
    """場面は解析するまで決まらないので、長くなる場合に寄せて見積もる。"""
    length, out, fastest = source["duration"], min(target, source["duration"]), params["condense"]["max_speed"]
    fps, used = float(Fraction(source["fps"])), min(length, target * fastest)
    look = blur.most_looks(used, out, fps, params["blur"]) / blur.look_rate()
    moves = 0
    if params["stabilize"]["method"] != "off" or blur.wanted({"params": params}):
        # 等速の幅だけを長くした設定では、全体が 1 つの等速になる場合の方が、早送りより長いことがある
        wide = lambda name, speed: (target + 2 * MARGIN * params["stabilize"][name]) * speed
        moves = fps * MOVES * min(length, max(wide("fast_smooth_seconds", fastest), wide("smooth_seconds", 1)))
    gone = 0
    if erase.wanted({"params": params}):
        gone = erase.seconds_for({"first": 0, "end_frame": math.ceil(used * fps), "file": source, "params": params})
    return 60 + gone + _talk_seconds(out, params) + look + moves + (length / 7 if gpu() else length) + job_seconds(length, out, True, True, True)
