"""4K の動画は、1 コマのためにも手前のキーフレームから読むので、1 コマずつ取り出すと、同じ所を何度も読み直すことになる。"""

import math
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .analyze import gpu_reads
from .util import hms, info, run

FAR = 5.0  # 秒。これより離れていれば、間を読むより、読み直す方が速い
MANY = 100  # 式が長くなりすぎないようにする
TELL = 30.0  # 秒
QUICK = ".small.mp4"  # キーフレームが 1 秒ごとにあるので、まとめて読むより、1 枚ずつ並べて取り出す方が速い


def _groups(items: list) -> list:
    out = []
    for i, (video, at) in sorted(enumerate(items), key=lambda q: (str(q[1][0]), q[1][1])):
        last = out[-1] if out else None
        same = last and last["video"] == str(video)
        near = same and at - last["at"][-1] <= FAR and not str(video).endswith(QUICK)
        if same and at == last["at"][-1]:
            last["ids"][-1].append(i)
        elif near and len(last["at"]) < MANY:
            last["at"].append(at)
            last["ids"].append([i])
        else:
            out.append({"video": str(video), "at": [at], "ids": [[i]]})
    return out


def _times(log: str) -> list:
    base = re.search(r"config in time_base: (\d+)/(\d+)", log)
    return [int(n) * int(base[1]) / int(base[2]) for n in re.findall(r"showinfo\S* @ \S+\] n: *\d+ pts: *(-?\d+)", log)] if base else []


def _read(group: dict, folder: Path, name: str, width: int, timeout: float) -> list:
    """違う時刻が同じコマに当たることがある。枚数で合わせると、1 組あるだけで、全部を取り出し直すことになる。"""
    first = group["at"][0]
    wanted = [at - first for at in group["at"]]
    pick = "+".join(["eq(n,0)"] + [f"gte(t,{t:.6f})*lt(prev_t,{t:.6f})" for t in wanted[1:]])
    onboard = gpu_reads({"path": group["video"], "size": Path(group["video"]).stat().st_size, "mtime_ns": Path(group["video"]).stat().st_mtime_ns})
    head = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"] if onboard else []
    small = f"scale_cuda={width}:-2:format=yuv420p,hwdownload,format=yuv420p" if onboard else f"scale={width}:-2"
    done = run(["ffmpeg", "-hide_banner", "-nostats", "-v", "info", "-y", *head, "-ss", f"{first:.6f}", "-i", group["video"], "-map", "0:v:0",
                # 1 枚でも選べないと、動画の最後まで読み続ける
                "-t", f"{wanted[-1] + 1:.3f}", "-frames:v", str(len(wanted)),
                "-vf", f"select='{pick}',{small},showinfo", "-fps_mode", "passthrough", "-q:v", "3", folder / f"{name}-%05d.jpg"], check=False, timeout=timeout)
    made, times = sorted(folder.glob(f"{name}-*.jpg")), _times(done.stderr)
    left, shown = [], {}
    for k, (t, ids) in enumerate(zip(wanted, group["ids"])):
        n = 0 if k == 0 else next((n for n, at in enumerate(times) if at >= t - 5e-7), None)
        if done.returncode or len(times) != len(made) or n is None or n >= len(made):
            left.append((group["at"][k], ids))
        else:
            shown.setdefault(n, []).extend(ids)
    for n, ids in shown.items():
        _place(made[n], ids, folder)
    for f in folder.glob(f"{name}-*.jpg"):
        f.unlink()
    return left


def _place(file: Path, ids: list, folder: Path) -> None:
    for i in ids[1:]:
        shutil.copyfile(file, folder / f"{i:05d}.jpg")
    file.replace(folder / f"{ids[0]:05d}.jpg")


def grab(items: list, folder: Path, width: int = 640) -> list:
    """時刻の並びが乱れた動画でも、頼まれた枚数を必ずそろえる。"""
    groups, began, told, count, again = _groups(items), time.monotonic(), time.monotonic(), 0, 0

    def one(job):
        k, group = job
        limit = 120 + (group["at"][-1] - group["at"][0]) * 5
        many = len(group["at"]) > 1
        left = _read(group, folder, f"part{k}", width, limit) if many else list(zip(group["at"], group["ids"]))
        for at, ids in left:
            alone = folder / f"part{k}-alone.jpg"
            run(["ffmpeg", "-v", "error", "-y", "-ss", f"{at:.6f}", "-i", group["video"], "-frames:v", "1", "-vf", f"scale={width}:-2", "-q:v", "3",
                 alone], timeout=120)
            _place(alone, ids, folder)
        return sum(map(len, group["ids"])), len(left) if many else 0

    with ThreadPoolExecutor(4) as pool:
        for n, slow in pool.map(one, enumerate(groups)):
            count, again = count + n, again + slow
            now = time.monotonic()
            if now - told >= TELL and count < len(items):
                told = now
                info(f"  画像: {count}/{len(items)} 枚。残りはおよそ {hms((now - began) / count * (len(items) - count))}")
    if again:
        info(f"  注意: まとめて取り出せなかった {again} 枚を、1 枚ずつ取り出しました")
    return [folder / f"{i:05d}.jpg" for i in range(len(items))]


def _shape(file: Path) -> tuple:
    """1 枚ごとに ffprobe を起動しないで、大きさを知る。"""
    data, at = file.read_bytes(), 2
    while data[at + 1] not in (0xC0, 0xC1, 0xC2):
        at += 2 + int.from_bytes(data[at + 2:at + 4], "big")
    return int.from_bytes(data[at + 7:at + 9], "big"), int.from_bytes(data[at + 5:at + 7], "big")


def sheets(files: list, texts: list, folder: Path, name: str, columns: int, rows: int, width: int, marks: list | None = None) -> int:
    """文字と枠は、並べるときに一緒に描く。1 枚ごとに描くと、その数だけ ffmpeg を起動することになる。"""
    each = columns * rows
    # 縦長の動画を横長の枠に収めると、顔が隠れているかを確かめられない大きさになる
    height = max((math.ceil(width * h / w / 2) * 2 for w, h in map(_shape, files)), default=2)

    def one(k):
        part = files[k:k + each]
        inputs, chains = [], []
        for j, f in enumerate(part):
            text = texts[k + j].replace(":", r"\:")
            box = f"{marks[k + j]}," if marks and marks[k + j] else ""
            inputs += ["-i", f]
            chains.append(f"[{j}:v]scale={width}:{height}:force_original_aspect_ratio=decrease,{box}pad={width}:{height}:-1:-1,setsar=1,format=yuv420p,"
                          f"drawtext=text='{text}':x=8:y=8:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.6[v{j}]")
        joined = "".join(f"[v{j}]" for j in range(len(part)))
        run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", f"{';'.join(chains)};{joined}concat=n={len(part)},tile={columns}x{rows}:padding=4",
             "-frames:v", "1", "-q:v", "3", folder / f"{name}-{k // each + 1:03d}.jpg"], timeout=120)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, range(0, len(files), each)))
    return -(-len(files) // each)
