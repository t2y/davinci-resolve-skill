"""素材の形式を読み、続きのファイルと重複を見分ける。元のファイルは読むだけにする。"""

import json
import math
import re
import shlex
from datetime import datetime
from fractions import Fraction
from pathlib import Path

from .util import SkillError, run

# フォルダーから探す名前。扱えない入れ物も、見落とさずに知らせるために含める
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".mts", ".m2ts", ".ts", ".avi", ".mpg", ".wmv"}
CONTAINERS = {"mov", "mp4", "matroska"}
REPACK = "ffmpeg -fflags +genpts -i {source} -map 0:v:0 -map 0:a? -c copy{audio} {target}"
RATES = [Fraction(n, d) for n, d in ((24000, 1001), (24, 1), (25, 1), (30000, 1001), (30, 1), (48000, 1001), (48, 1), (50, 1), (60000, 1001), (60, 1),
                                     (100, 1), (120000, 1001), (120, 1), (240000, 1001), (240, 1))]


def _packets(path: Path, stream: int, interval: str | None) -> list:
    """(始まり, 終わり) の時刻。音声と映像の中身は復号しない。"""
    pick = ["-read_intervals", interval] if interval else []
    raw = run(["ffprobe", "-v", "error", *pick, "-select_streams", str(stream), "-show_entries", "packet=pts_time,duration_time", "-of", "csv=p=0", path],
              capture=True, timeout=1800).stdout
    out = []
    for line in raw.splitlines():
        cells = [c for c in line.split(",") if c]
        if cells and cells[0] != "N/A":
            start = float(cells[0])
            out.append((start, start + (float(cells[1]) if len(cells) > 1 and cells[1] != "N/A" else 0.0)))
    return out


def _length(path: Path, stream: dict, container: dict) -> float | None:
    """流れの実際の長さ。

    MKV は流れごとの長さを持たないので、始まりと終わりの近くの時刻から求める。
    """
    if {"mov", "mp4"} & set(container["format_name"].split(",")) and stream.get("duration"):
        return float(stream["duration"])
    index, begin = stream["index"], float(container.get("start_time") or 0)
    head = _packets(path, index, "%+#50")
    if not head:
        return None
    tail = _packets(path, index, f"{max(begin, begin + float(container.get('duration') or 0) - 10):.3f}%")
    # 音声だけが早く終わる動画では、終わりの近くに何も無いので、全体を読む
    if not tail:
        tail = _packets(path, index, None)
    return max(b for _, b in [*head, *tail]) - min(a for a, _ in head)


def standard_rate(text: str) -> str:
    """MKV は時刻を 1000 分の 1 秒に丸めるので、59.94 が 19001/317 と読める。ごく近い標準の値に直す。"""
    try:
        rate = Fraction(text)
    except (ValueError, ZeroDivisionError):
        return text
    for known in RATES:
        if abs(rate - known) / known < Fraction(1, 10000):
            return f"{known.numerator}/{known.denominator}"
    return text


def probe(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise SkillError(f"{path} がありません")
    raw = run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path], capture=True, timeout=60).stdout
    data = json.loads(raw)
    if not CONTAINERS & set(data["format"]["format_name"].split(",")):
        # MTS などは、読み方によって時刻の始まりが変わり、音と映像がずれる
        # LPCM は、カメラの形式のままでは MKV に入らない
        raw_sound = any(s["codec_type"] == "audio" and s["codec_name"].startswith("pcm_") for s in data["streams"])
        command = REPACK.format(audio=" -c:a pcm_s24le" if raw_sound else "", source=shlex.quote(str(path)), target=shlex.quote(path.with_suffix(".mkv").name))
        raise SkillError(f"{path} の形式 ({data['format']['format_name']}) は、そのままでは扱えません。画質を変えずに MKV に入れ替えてください: {command}")
    videos = [s for s in data["streams"] if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")]
    audios = [s for s in data["streams"] if s["codec_type"] == "audio"]
    if not videos:
        raise SkillError(f"{path} に映像がありません")
    v, stat = videos[0], path.stat()
    if any(int(d.get("rotation", 0)) % 360 for d in v.get("side_data_list", [])):
        # 回転の印は、読む道具によって効いたり効かなかったりするので、横倒しの結果を作る前に止める
        raise SkillError(f"{path} には、再生のときに回す印が付いています。先に、向きを直した動画を別のファイルに作ってください: "
                         "ffmpeg -i 元の動画 -c:v libx264 -crf 16 -c:a copy 新しい動画")
    begin = float(data["format"].get("start_time") or 0)
    return {
        "path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
        "duration": _length(path, v, data["format"]) or float(data["format"]["duration"]),
        "video_start": max(0.0, float(v.get("start_time") or begin) - begin),
        "width": v["width"], "height": v["height"], "fps": standard_rate(v["r_frame_rate"]), "avg_fps": v.get("avg_frame_rate"),
        "codec": v["codec_name"], "pix_fmt": v.get("pix_fmt"), "transfer": v.get("color_transfer"), "primaries": v.get("color_primaries"),
        "matrix": v.get("color_space"), "full_range": v.get("color_range") == "pc" or (v.get("pix_fmt") or "").startswith("yuvj"),
        "audio": {"codec": audios[0]["codec_name"], "channels": audios[0]["channels"], "rate": int(audios[0]["sample_rate"]),
                  "duration": _length(path, audios[0], data["format"])} if audios else None,
        "created": (v.get("tags", {}).get("creation_time") or data["format"].get("tags", {}).get("creation_time")),
        "streams": [s["codec_type"] for s in data["streams"]],
    }


def fingerprint(source: dict) -> list:
    return [source["path"], source["size"], source["mtime_ns"]]


def check_unchanged(sources: list) -> None:
    for s in sources:
        path = Path(s["path"])
        if not path.is_file():
            raise SkillError(f"素材が見つかりません: {path}")
        st = path.stat()
        if [st.st_size, st.st_mtime_ns] != [s["size"], s["mtime_ns"]]:
            raise SkillError(f"解析のあとに素材が変わっています: {path}。analyze からやり直してください")


def name_time(source: dict):
    """名前の中の撮影時刻。無ければ None。"""
    m = re.search(r"(20\d{6})[_-]?(\d{6})", Path(source["path"]).name)
    if m:
        try:
            return datetime.strptime("".join(m.groups()), "%Y%m%d%H%M%S")
        except ValueError:
            pass
    return None


def _shot_at(source: dict):
    """名前の中の撮影時刻。無ければ、埋め込まれた時刻を使う。"""
    if named := name_time(source):
        return named
    if source.get("created"):
        try:
            return datetime.fromisoformat(source["created"].replace("Z", "+00:00")).replace(tzinfo=None)
        except ValueError:
            pass
    return None


def relate(sources: list) -> dict:
    """撮影順に並べ、続きのファイルと、ほかをつないだだけのファイルを見つける。"""
    items = sorted(sources, key=lambda s: (_shot_at(s) or datetime.max, s["duration"], s["path"]))
    follows, duplicates = [], []
    for i, big in enumerate(items):
        start = _shot_at(big)
        for j in range(len(items)):
            for k in range(j + 1, len(items) + 1):
                parts = [s for s in items[j:k] if s is not big]
                if len(parts) < 2 or _shot_at(parts[0]) != start or start is None:
                    continue
                if abs(sum(p["duration"] for p in parts) - big["duration"]) < 1.0:
                    duplicates.append({"path": big["path"], "parts": [p["path"] for p in parts]})
                    break
            else:
                continue
            break
    joined = {d["path"] for d in duplicates}
    singles = [s for s in items if s["path"] not in joined]
    for a, b in zip(singles, singles[1:]):
        ta, tb = _shot_at(a), _shot_at(b)
        if ta and tb and abs((tb - ta).total_seconds() - a["duration"]) <= 3:
            follows.append([a["path"], b["path"]])
    return {"order": [s["path"] for s in singles], "continues": follows, "duplicates": duplicates}


def uneven(source: dict) -> bool:
    """コマの間隔が一定でない動画か。スマートフォンや画面の録画に多く、映像と音声がずれることがある。"""
    try:
        average, nominal = Fraction(source["avg_fps"]), Fraction(source["fps"])
    except (TypeError, ValueError, ZeroDivisionError):
        return False
    return average > 0 and abs(average - nominal) / nominal > Fraction(1, 200)


def scan(paths: list) -> dict:
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in VIDEO_SUFFIXES and not f.name.startswith("."))
        else:
            files.append(p)
    if not files:
        raise SkillError("動画が見つかりません")
    sources = [probe(f) for f in dict.fromkeys(f.resolve() for f in files)]
    rel = relate(sources)
    by_path = {s["path"]: s for s in sources}
    ordered = [dict(by_path[p], id=f"s{i:02d}") for i, p in enumerate(rel["order"], 1)]
    return {"sources": ordered, "continues": rel["continues"], "duplicates": rel["duplicates"],
            "uneven_fps": [s["path"] for s in ordered if uneven(s)], "output": choose_output(ordered)}


def choose_output(sources: list) -> dict:
    """解像度と fps を元の動画に合わせる。混在するときは、合計時間の長いものにする。"""
    def longest(key):
        total = {}
        for s in sources:
            total[key(s)] = total.get(key(s), 0) + s["duration"]
        return max(total, key=total.get), len(total) > 1

    fps, mixed_fps = longest(lambda s: s["fps"])
    size, mixed_size = longest(lambda s: (s["width"], s["height"]))
    return {"fps": fps, "width": size[0], "height": size[1], "mixed_fps": mixed_fps, "mixed_size": mixed_size}


def frame_count(path: Path) -> int:
    """映像のコマの数。MOV と MP4 では、読み通さずに分かる。"""
    text = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames", "-of", "default=nk=1:nw=1", path], capture=True, timeout=60).stdout
    return int(text.split()[0])


def frames(seconds: float, fps: str) -> int:
    return int(round(Fraction(seconds).limit_denominator(100000) * Fraction(fps)))


def source_time(scene: dict, frame: float) -> float:
    """場面の素材の、コマ番号に当たる時刻 (秒)。"""
    return frame / float(Fraction(scene["file"]["fps"]))


def frame_step(speed: float, source_fps: str, output_fps: str) -> Fraction:
    """完成品の 1 コマが、素材の何コマに当たるか。"""
    return Fraction(speed).limit_denominator(100000) * Fraction(source_fps) / Fraction(output_fps)


def last_frame(source: dict) -> int:
    # MKV の時刻は 1000 分の 1 秒に丸められていて、最後のコマの分がわずかに足りないことがある
    return math.floor(Fraction(source["duration"]).limit_denominator(100000) * Fraction(source["fps"]) + Fraction(1, 10))


def scene_frames(scene: dict, source_fps: str, output_fps: str) -> dict:
    """場面を、素材のコマ番号と完成品のコマ数に直す。end_frame のコマは含まない。"""
    out = max(1, frames((scene["end"] - scene["start"]) / scene["speed"], output_fps))
    first = frames(scene["start"], source_fps)
    span = round(out * frame_step(scene["speed"], source_fps, output_fps))
    return {"first": first, "end_frame": first + max(1, span), "out": out}
