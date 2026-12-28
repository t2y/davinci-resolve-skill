"""出力の検証。API やコマンドが成功を返しても、できたファイルを測って確かめる。"""

import re
from pathlib import Path

from .media import probe
from .util import SkillError, run

SILENT_DB = -70


def volumes(path: Path) -> tuple:
    """(平均, 最大) の音量。"""
    err = run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-map", "0:a:0", "-af", "volumedetect", "-f", "null", "-"], timeout=1800).stderr
    found = [re.search(rf"{name}_volume: (-?[\d.]+|-inf) dB", err) for name in ("mean", "max")]
    return tuple(float(m.group(1)) if m else float("-inf") for m in found)


def verify(path: Path, seconds: float | None = None, size=None, sound: bool = True, clean: bool = False,
           track: bool | None = None, audio_seconds: float | None = None) -> dict:
    """おかしな点があれば、すべて挙げて止まる。

    sound は音が鳴っていること、track は音声の流れがあることを求める (省くと sound と同じ)。
    audio_seconds は音声の長さの期待で、省くと映像と同じ長さを求める。元の音声をそのまま写すときに使う。
    clean は、映像と音声以外の流れを許さない。
    """
    info = probe(path)
    problems = []
    if seconds is not None and abs(info["duration"] - seconds) > max(0.2, seconds * 0.002):
        problems.append(f"長さが違います: {info['duration']:.2f} 秒 (期待は {seconds:.2f} 秒)")
    if size and (info["width"], info["height"]) != tuple(size):
        problems.append(f"解像度が違います: {info['width']}x{info['height']}")
    volume = None
    if sound or track:
        if not info["audio"]:
            problems.append("音声がありません")
        else:
            volume, loudest = volumes(path)
            if sound and loudest < SILENT_DB:
                problems.append(f"音声が無音です ({loudest:.0f} dB)")
            length, want = info["audio"]["duration"], info["duration"] if audio_seconds is None else audio_seconds
            if length is None:
                problems.append("音声の長さを測れません")
            elif abs(length - want) > 0.2:
                problems.append(f"音声の長さが違います: {length:.2f} 秒 (期待は {want:.2f} 秒)")
    if clean and set(info["streams"]) - {"video", "audio"}:
        problems.append(f"映像と音声以外の流れが残っています: {info['streams']}")
    if problems:
        raise SkillError(f"{path} の検証に通りません。" + "、".join(problems))
    return {"seconds": round(info["duration"], 3), "width": info["width"], "height": info["height"], "fps": info["fps"],
            "codec": info["codec"], "pix_fmt": info["pix_fmt"], "mean_volume": volume}
