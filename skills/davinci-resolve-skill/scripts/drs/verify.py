"""出力の検証。API やコマンドが成功を返しても、できたファイルを測って確かめる。"""

import re
from pathlib import Path

from .media import probe
from .util import SkillError, run

SILENT_DB = -70


def mean_volume(path: Path) -> float:
    err = run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-map", "0:a:0", "-af", "volumedetect", "-f", "null", "-"], timeout=1800).stderr
    m = re.search(r"mean_volume: (-?[\d.]+|-inf) dB", err)
    return float(m.group(1)) if m else float("-inf")


def verify(path: Path, seconds: float | None = None, size=None, sound: bool = True, clean: bool = False) -> dict:
    """おかしな点があれば、すべて挙げて止まる。clean は、映像と音声以外の流れを許さない。"""
    info = probe(path)
    problems = []
    if seconds is not None and abs(info["duration"] - seconds) > max(0.2, seconds * 0.002):
        problems.append(f"長さが違います: {info['duration']:.2f} 秒 (期待は {seconds:.2f} 秒)")
    if size and (info["width"], info["height"]) != tuple(size):
        problems.append(f"解像度が違います: {info['width']}x{info['height']}")
    volume = None
    if sound:
        if not info["audio"]:
            problems.append("音声がありません")
        else:
            volume = mean_volume(path)
            if volume < SILENT_DB:
                problems.append(f"音声が無音です ({volume:.0f} dB)")
            length = run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=duration", "-of", "csv=p=0", path],
                         capture=True, timeout=60).stdout.strip()
            if length and length != "N/A" and abs(float(length) - info["duration"]) > 0.2:
                problems.append(f"映像と音声の長さが違います: {info['duration']:.2f} 秒と {float(length):.2f} 秒")
    if clean and set(info["streams"]) - {"video", "audio"}:
        problems.append(f"映像と音声以外の流れが残っています: {info['streams']}")
    if problems:
        raise SkillError(f"{path} の検証に通りません。" + "、".join(problems))
    return {"seconds": round(info["duration"], 3), "width": info["width"], "height": info["height"], "fps": info["fps"],
            "codec": info["codec"], "pix_fmt": info["pix_fmt"], "mean_volume": volume}
