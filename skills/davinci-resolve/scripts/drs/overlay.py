import tempfile
import unicodedata
from fractions import Fraction
from pathlib import Path

from .analyze import font, worker
from .blur import detector, detector_python
from .media import fingerprint, source_time
from .project import Project
from .track import MAPS, SOURCE, Track, View, clock_at, frame, pixel, tiles
from .util import SkillError, digest, private_dir, read_json, run, write_json

START = 0.3  # 秒
EDGE = 0.02  # 画面の幅に対する割合
LOOKS = 5
FADE = 0.3  # 秒


def shape(area: dict, wide: float, size: dict, tall: bool) -> dict:
    """縦に長い地図でも、画面からはみ出さないようにする。"""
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
    edge = round(EDGE * size["width"])
    xs = {"left": edge, "right": size["width"] - card["width"] - edge}
    ys = {"top": edge, "bottom": size["height"] - card["height"] - edge}
    return {f"{v}-{h}": (xs[h], ys[v]) for v in ys for h in xs}


def _place(project: Project, scene: dict, at: float, seconds: float, proxy: str, card: dict, size: dict) -> str:
    """下見と本番で同じ隅になるように、どちらも軽い写しで調べる。"""
    wanted = scene["params"]["map"]["place"]
    if wanted != "auto":
        return wanted
    # 画素の違いで、選ぶ隅が変わらないようにする
    boxes = {k: [round(x / size["width"], 3), round(y / size["height"], 3), round(card["width"] / size["width"], 3), round(card["height"] / size["height"], 3)]
             for k, (x, y) in positions(card, size).items()}
    begin = source_time(scene, scene["first"])
    times = [round(begin + (at + seconds * (i + 0.5) / LOOKS) * scene["speed"], 3) for i in range(LOOKS)]

    def make(out):
        with tempfile.TemporaryDirectory(prefix="drs-") as tmp:
            files = [Path(tmp) / f"{i}.jpg" for i in range(LOOKS)]
            for t, file in zip(times, files):
                run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", proxy, "-frames:v", "1", "-q:v", "3", file], timeout=60, check=False)
            write_json(out, worker("card.py", "corners", {**detector(), "files": [str(f) for f in files if f.is_file()], "places": boxes}, timeout=300,
                                   python=detector_python()))

    return read_json(project.cached("corner", [fingerprint(scene["file"]), times, boxes], ".json", make))["place"]


def card(project: Project, scene: dict, track: Track, seconds: float, size: dict, proxy: str) -> dict:
    p, spec, fps = scene["params"]["map"], MAPS[SOURCE], float(Fraction(scene["fps"]))
    view = View(track, p["hide_ends_m"])
    area, points = frame(view), view.points
    spot = lambda lat, lon: [v - o for v, o in zip(pixel(lat, lon, area["zoom"], spec["tile"]), (area["x"], area["y"]))]
    heights = [q[3] for q in points] if all(q[3] is not None for q in points) else None
    made = shape(area, p["width"], size, bool(heights))
    # 前の場面と重なっている間は見づらい。ただし、短い場面では、読める長さを優先する
    clear = max(START, scene["params"]["condense"]["dissolve_seconds"] / 2)
    at = min(clear, max(0.0, scene["seconds"] - seconds))
    seconds = min(seconds, scene["seconds"] - at)
    places = []
    for i in range(max(1, int(seconds * fps))):
        here = view.find(track.at(clock_at(scene, at + i / fps)))
        x, y = spot(here["lat"], here["lon"]) if here else (0, 0)
        places.append({"x": round(x, 2), "y": round(y, 2), "metres": round(here["metres"], 1), "ele": here["ele"], "index": here["index"]} if here else None)
    corner = _place(project, scene, at, seconds, proxy, made, size)
    words, face = (spec["shown"], f"fontfile='{font()}':") if font() else (spec["plain"], "")
    job = {"width": area["width"], "height": area["height"], "route": [[round(v, 2) for v in spot(q[1], q[2])] for q in points],
           "breaks": view.breaks, "metres": [round(m, 1) for m in view.metres], "heights": heights, "card": made, "places": places, "fps": fps}

    def make(out):
        text = f"drawtext={face}text='{words}':x=(w-tw)/2:y=h-{made['foot']}/2-th/2:fontsize={round(made['foot'] * 0.62)}:fontcolor=white"
        write = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{made['width']}x{made['height']}", "-r", scene["fps"], "-i", "-",
                 "-vf", text, "-c:v", "ffv1", "-pix_fmt", "bgra", str(out)]
        worker("card.py", "draw", {**job, "tiles": tiles(area), "write": write}, timeout=600)

    file = project.cached("card", [SOURCE, area["zoom"], words, bool(face), job], ".mkv", make)
    x, y = positions(made, size)[corner]
    return {"file": str(file), "x": x, "y": y, "at": at, "seconds": seconds, "place": corner}


def captions(project: Project, scene: dict, size: dict) -> list:
    p, fps = scene["params"]["caption"], float(Fraction(scene["fps"]))
    if not p["lines"]:
        return []
    folder, out = private_dir(project.cache / "labels"), []
    face = f"fontfile='{font()}':" if font() else ""
    tall = round(p["size"] * size["height"])
    begin = source_time(scene, scene["first"])
    for line in p["lines"]:
        # 見本は、場面の一部だけを切り出す
        at, until = (max(0.0, min(scene["out"] / fps, (line[k] - begin) / scene["speed"])) for k in ("from", "to"))
        if until <= at:
            continue
        rows = [r.strip() for r in line["text"].splitlines() if r.strip()]
        wide = max(sum(1 if unicodedata.east_asian_width(c) in "WFA" else 0.7 for c in row) for row in rows) * tall
        if wide > size["width"] * 0.92:
            raise SkillError(f"caption の文字が画面の幅に収まりません。改行を入れるか、caption.size を小さくしてください: {line['text']}")
        if not font() and not line["text"].isascii():
            raise SkillError(f"日本語のフォントが無いので、caption の文字を出せません。Noto Sans CJK などを入れてください: {line['text']}")
        band, step = round((wide + tall) / 2) * 2, round(tall * 1.45)
        top = round(size["height"] * 0.94) - step * len(rows) if p["place"] == "bottom" else round(size["height"] * 0.06)
        # drawtext は改行の所に余計な記号を出すことがあるので、1 行ずつ描き、帯の幅をそろえてつなげる
        for i, row in enumerate(rows):
            # 文字が、フィルターの記号や時刻の書式と混ざらないようにする
            path = folder / f"{digest(row)[:16]}-caption.txt"
            path.write_text(row, encoding="utf-8")
            out.append({"at": at, "until": until, "fade": FADE, "x": (size["width"] - band) // 2, "y": top + step * i, "wide": band,
                        "look": f"{face}textfile='{path}':expansion=none:text_align=C+M:fontsize={tall}:fontcolor=white"
                                f":box=1:boxcolor=black@0.65:boxw={band}:boxh={step}:x={(size['width'] - band) // 2}:y={top + step * i}"})
    return out
