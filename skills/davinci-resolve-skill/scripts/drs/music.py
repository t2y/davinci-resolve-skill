"""音楽。曲を同じ大きさにそろえて順番につなぎ、場面に合わせて音量を変えながら、完成品の全体に流す。"""

import json
import math
import wave
from fractions import Fraction
from pathlib import Path

from .util import SkillError, run

SUFFIXES = {".mp3", ".m4a", ".aac", ".wav", ".flac", ".ogg", ".opus"}
RATE = 48000
JOIN = 2.0  # 秒。曲と曲を重ねる長さ
OFF = -60  # これ以下は流さない
LEVEL = -20.0  # そろえた曲の大きさ (LUFS)
# 曲の頭と終わりの無音を除き、静かな部分と大きな部分の差を縮める。差が大きいと、小さく流したときに消えて聞こえる
CHAIN = ("silenceremove=start_periods=1:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_threshold=-45dB,areverse,"
         "acompressor=threshold=-24dB:ratio=3:attack=80:release=800")


def find(where: str | None) -> list:
    """曲のファイル。フォルダーなら、中の曲を名前の順に並べる。あとから足した曲も、次の実行から使われる。"""
    if not where:
        return []
    path = Path(where).expanduser()
    if path.is_dir():
        found = sorted((f for f in path.iterdir() if f.suffix.lower() in SUFFIXES and not f.name.startswith(".")), key=lambda f: f.name.lower())
        if not found:
            raise SkillError(f"{path} に曲がありません。使える形式: {', '.join(sorted(SUFFIXES))}")
        return found
    if not path.is_file():
        raise SkillError(f"音楽のファイルかフォルダーがありません: {path}")
    return [path]


def stamp(files: list) -> list:
    return [[str(f.resolve()), f.stat().st_size, f.stat().st_mtime_ns] for f in files]


def loudness(source: Path, chain: str = "") -> float:
    err = run(["ffmpeg", "-hide_banner", "-nostats", "-i", source, "-map", "0:a:0", "-af", f"{chain}loudnorm=print_format=json", "-f", "null", "-"], timeout=3600).stderr
    return float(json.loads(err[err.rindex("{"):err.rindex("}") + 1])["input_i"])


def _even(source: Path, out: Path) -> None:
    raw = loudness(source)
    # 録音の小さい曲を無音と間違えないように、先に大きさをそろえてから、無音を除く
    chain = f"volume={LEVEL - raw:.2f}dB,{CHAIN}" if math.isfinite(raw) else CHAIN
    measured = loudness(source, f"{chain},")
    if not math.isfinite(measured):
        raise SkillError(f"曲が無音か、短すぎます: {source}")
    run(["ffmpeg", "-v", "error", "-y", "-i", source, "-map", "0:a:0", "-af", f"{chain},volume={LEVEL - measured:.2f}dB,alimiter=limit=0.9:level=false",
         "-ac", "2", "-ar", RATE, "-c:a", "pcm_s16le", "-map_metadata", "-1", out], timeout=600, nice=True)


def _length(path: Path) -> int:
    with wave.open(str(path), "rb") as w:
        return w.getnframes()


def playlist(project, where: str | None) -> dict | None:
    """つないだ曲の並び。starts は、1 周の中で各曲が始まる位置 (サンプル)。"""
    files = find(where)
    if not files:
        return None
    waves = [project.cached("music", [stamp([f]), CHAIN, LEVEL], ".wav", lambda out, f=f: _even(f, out)) for f in files]
    counts = [_length(w) for w in waves]
    lap = min(int(JOIN * RATE), min(counts) // 3)
    starts, at = [], 0
    for n in counts:
        starts.append(at)
        at += n - lap
    return {"files": [str(w) for w in waves], "names": [f.name for f in files], "starts": starts, "counts": counts, "lap": lap, "loop": at}


def level(scene: dict) -> float:
    """場面での曲の音量 (会話との差、dB)。"""
    p = scene["params"]["audio"]
    treatment = p["normal" if scene["kind"] == "normal" else "fast"]
    return p["music_db"] if treatment == "music" else p["music_under_db"]


def plan_levels(scenes: list) -> list:
    """[終わりの位置 (サンプル), 音量] の並び。完成品の始めから数える。"""
    out, at = [], 0
    for s in scenes:
        at += round(s["out"] / Fraction(s["fps"]) * RATE)
        out.append([at, float(level(s))])
    return out


def wanted(scenes: list) -> bool:
    return any(level(s) > OFF for s in scenes)


def summary(songs: dict | None, seconds: float) -> dict | None:
    """利用者に示す、曲の順番と繰り返しの回数。"""
    if not songs:
        return None
    once = songs["loop"] / RATE
    return {"songs": songs["names"], "minutes": round(once / 60, 1), "times_played": round(seconds / once, 1)}
