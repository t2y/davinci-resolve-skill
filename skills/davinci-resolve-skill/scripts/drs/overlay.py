"""地図のカードを場面ごとに作り、出す隅を決める。"""

import tempfile
from fractions import Fraction
from pathlib import Path

from .analyze import font, worker
from .blur import detector, detector_python
from .media import fingerprint
from .project import Project
from .track import MAPS, SOURCE, Track, clock_at, frame, pixel, tiles
from .util import read_json, run, write_json

START = 0.3  # 秒。場面のつなぎの重ね合わせが終わってから出す
EDGE = 0.02  # 画面の端との間 (画面の幅に対する割合)
LOOKS = 5  # 隅を選ぶために調べるコマ数


def shape(area: dict, wide: float, size: dict, tall: bool) -> dict:
    """カードの大きさ (画素)。縦に長い地図では、画面からはみ出さないように幅を縮める。"""
    ratio = area["height"] / area["width"]
    parts = lambda w: {"width": w // 2 * 2, "map": round(w * ratio / 2) * 2, "graph": round(w * 0.22 / 2) * 2 if tall else 0, "foot": max(12, round(w * 0.055 / 2) * 2)}
    total = lambda c: c["map"] + c["graph"] + c["foot"]
    width = round(size["width"] * wide)
    room = size["height"] - 2 * EDGE * size["width"]
    if total(parts(width)) > room:
        width = int(width * room / total(parts(width)))
    made = parts(width)
    return {**made, "height": total(made)}


def positions(card: dict, size: dict) -> dict:
    """隅ごとの、カードの左上の位置 (画素)。"""
    edge = round(EDGE * size["width"])
    xs = {"left": edge, "right": size["width"] - card["width"] - edge}
    ys = {"top": edge, "bottom": size["height"] - card["height"] - edge}
    return {f"{v}-{h}": (xs[h], ys[v]) for v in ys for h in xs}


def _place(project: Project, scene: dict, seconds: float, proxy: str, card: dict, size: dict) -> str:
    """カードを出す間の映像から、空いている隅を選ぶ。下見と本番で同じになるように、どちらも軽い写しで調べる。"""
    wanted = scene["params"]["map"]["place"]
    if wanted != "auto":
        return wanted
    # 画素の違いで選ぶ隅が変わらないように、割合を丸めて使う
    boxes = {k: [round(x / size["width"], 3), round(y / size["height"], 3), round(card["width"] / size["width"], 3), round(card["height"] / size["height"], 3)]
             for k, (x, y) in positions(card, size).items()}
    begin = scene["first"] / float(Fraction(scene["file"]["fps"]))
    times = [round(begin + (START + seconds * (i + 0.5) / LOOKS) * scene["speed"], 3) for i in range(LOOKS)]

    def make(out):
        with tempfile.TemporaryDirectory(prefix="drs-") as tmp:
            files = [Path(tmp) / f"{i}.jpg" for i in range(LOOKS)]
            for t, file in zip(times, files):
                run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", proxy, "-frames:v", "1", "-q:v", "3", file], timeout=60, check=False)
            write_json(out, worker("card.py", "corners", {**detector(), "files": [str(f) for f in files if f.is_file()], "places": boxes}, timeout=300,
                                   python=detector_python()))

    return read_json(project.cached("corner", [fingerprint(scene["file"]), times, boxes], ".json", make))["place"]


def card(project: Project, scene: dict, track: Track, seconds: float, size: dict, proxy: str) -> dict:
    """場面に重ねるカード。at は、場面の始めからの秒。"""
    p, spec, fps = scene["params"]["map"], MAPS[SOURCE], float(Fraction(scene["fps"]))
    area = frame(track, p["hide_ends_m"])
    first, last = area["first"], area["last"]
    points = track.points[first:last + 1]
    spot = lambda lat, lon: [v - o for v, o in zip(pixel(lat, lon, area["zoom"], spec["tile"]), (area["x"], area["y"]))]
    heights = [q[3] for q in points] if all(q[3] is not None for q in points) else None
    made = shape(area, p["width"], size, bool(heights))
    at = min(START, max(0.0, scene["seconds"] - seconds))
    seconds = min(seconds, scene["seconds"] - at)
    places = []
    for i in range(max(1, int(seconds * fps))):
        here = track.at(clock_at(scene, at + i / fps))
        inside = here and track.metres[first] <= here["metres"] <= track.metres[last]
        x, y = spot(here["lat"], here["lon"]) if inside else (0, 0)
        places.append({"x": round(x, 2), "y": round(y, 2), "metres": round(here["metres"], 1), "ele": here["ele"], "index": here["index"] - first} if inside else None)
    corner = _place(project, scene, seconds, proxy, made, size)
    words, face = (spec["shown"], f"fontfile='{font()}':") if font() else (spec["plain"], "")
    job = {"width": area["width"], "height": area["height"], "route": [[round(v, 2) for v in spot(q[1], q[2])] for q in points],
           "metres": [round(m, 1) for m in track.metres[first:last + 1]], "heights": heights, "card": made, "places": places, "fps": fps}

    def make(out):
        text = f"drawtext={face}text='{words}':x=(w-tw)/2:y=h-{made['foot']}/2-th/2:fontsize={round(made['foot'] * 0.62)}:fontcolor=white"
        write = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{made['width']}x{made['height']}", "-r", scene["fps"], "-i", "-",
                 "-vf", text, "-c:v", "ffv1", "-pix_fmt", "bgra", str(out)]
        worker("card.py", "draw", {**job, "tiles": tiles(area), "write": write}, timeout=600)

    file = project.cached("card", [SOURCE, area["zoom"], words, bool(face), job], ".mkv", make)
    x, y = positions(made, size)[corner]
    return {"file": str(file), "x": x, "y": y, "at": at, "seconds": seconds, "place": corner}
