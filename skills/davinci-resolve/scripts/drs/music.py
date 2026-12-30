import json
import math
import re
import wave
from fractions import Fraction
from pathlib import Path

from .util import SkillError, digest, run

SUFFIXES = {".mp3", ".m4a", ".aac", ".wav", ".flac", ".ogg", ".opus"}
RATE = 48000
JOIN = 2.0  # 秒
OFF = -60
LEVEL = -20.0  # LUFS
# 音量の差が大きい曲は、小さく流したときに消えて聞こえる
CHAIN = ("silenceremove=start_periods=1:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_threshold=-45dB,areverse,"
         "acompressor=threshold=-24dB:ratio=3:attack=80:release=800")


def find(where: str | None) -> list:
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


def levels(source: Path) -> tuple:
    """長い音声では、loudnorm で測るより 10 倍ほど速い。"""
    err = run(["ffmpeg", "-hide_banner", "-nostats", "-i", source, "-map", "0:a:0", "-af", "ebur128=peak=true:framelog=quiet", "-f", "null", "-"], timeout=3600).stderr
    found = err[err.rindex("Summary:"):]
    return tuple(float(re.search(rf"{name}:\s+(\S+) {unit}", found).group(1)) for name, unit in (("I", "LUFS"), ("Peak", "dBFS")))


def _even(source: Path, out: Path) -> None:
    raw = loudness(source)
    # 録音の小さい曲を、無音と間違えないようにする
    chain = f"volume={LEVEL - raw:.2f}dB,{CHAIN}" if math.isfinite(raw) else CHAIN
    measured = loudness(source, f"{chain},")
    if not math.isfinite(measured):
        raise SkillError(f"曲が無音か、短すぎます: {source}")
    run(["ffmpeg", "-v", "error", "-y", "-i", source, "-map", "0:a:0", "-af", f"{chain},volume={LEVEL - measured:.2f}dB,alimiter=limit=0.9:level=false",
         "-ac", "2", "-ar", RATE, "-c:a", "pcm_s16le", "-map_metadata", "-1", out], timeout=600, nice=True)


def _length(path: Path) -> int:
    with wave.open(str(path), "rb") as w:
        return w.getnframes()


def shuffled(names: list, seed: int, turn: int) -> list:
    """乱数の並べ替えは Python の版で変わることがあり、下見で聞いた順番が本番で変わりかねない。"""
    return sorted(range(len(names)), key=lambda i: digest([seed, turn, names[i]]))


def _order(names: list, seed: int, turns: int) -> list:
    order = []
    for turn in range(turns):
        one = shuffled(names, seed, turn)
        if order and len(one) > 1 and one[0] == order[-1]:
            one[:2] = one[1::-1]
        order += one
    return order


def playlist(project, where: str | None, seed: int = 0, seconds: float = 0) -> dict | None:
    files = find(where)
    if not files:
        return None
    waves = [project.cached("music", [stamp([f]), CHAIN, LEVEL], ".wav", lambda out, f=f: _even(f, out)) for f in files]
    counts = [_length(w) for w in waves]
    lap = min(int(JOIN * RATE), min(counts) // 3)
    once = sum(counts) - lap * len(counts)
    # 最後まで並べておかないと、終わりの近くで最初の並びに戻る
    order = _order([f.name for f in files], seed, int(seconds * RATE // once) + 1) if seed else range(len(files))
    starts, at = [], 0
    for i in order:
        starts.append(at)
        at += counts[i] - lap
    return {"files": [str(waves[i]) for i in order], "names": [files[i].name for i in order], "starts": starts, "counts": [counts[i] for i in order],
            "lap": lap, "loop": at, "once": once}


def level(scene: dict) -> float:
    p = scene["params"]["audio"]
    treatment = p["normal" if scene["kind"] == "normal" else "fast"]
    return p["music_db"] if treatment == "music" else p["music_under_db"]


def plan_levels(scenes: list) -> list:
    out, at = [], 0
    for s in scenes:
        at += round(s["out"] / Fraction(s["fps"]) * RATE)
        out.append([at, float(level(s))])
    return out


def wanted(scenes: list) -> bool:
    return any(level(s) > OFF for s in scenes)


def summary(songs: dict | None, seconds: float) -> dict | None:
    if not songs:
        return None
    once = songs["once"] / RATE
    played = [n for n, at in zip(songs["names"], songs["starts"]) if at < seconds * RATE]
    return {"songs": played, "minutes": round(once / 60, 1), "times_played": round(seconds / once, 1)}
