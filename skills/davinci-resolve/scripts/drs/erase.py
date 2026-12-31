import math
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path

from . import blur, load
from .analyze import gpu_reads, worker
from .media import fingerprint, last_frame
from .media import frames as frame_at
from .project import Project
from .util import digest, hms, info, read_json, write_json
from .video import color_filters, fitted, frame_indexes, frame_reader, motion_file, step_of, threads

FIND_WIDTH = 480
BEFORE, AFTER = 90, 45  # コマ。fill.py が、離れたコマから景色を借りられる範囲に合わせる
MARGIN = 0.12  # 物の周りの動きを測るための余白
WINDOW, FADE = 1.0, 0.3  # 秒
TOGETHER = 3  # 4K の区間を 3 つ並べると、合計の速さが 2 倍になった
FASTER = 1.3  # 区間の長さがそろわず、いつも 3 つ並ぶとは限らない。実際の動画の 10 場面では、1.4 倍だった
CLASH = 30  # 明るさ 0 から 255 の差。登山の動画では、自然な所の多くが 23 以下で、目立って崩れた 7 か所のうち 5 か所が 31 以上だった

# 登山の動画の 132 区間で、崩れた割合は、最も広いコマでも SMALL より狭い 30 区間で 0、長さが LONG 以上で最も広いコマが LARGE 以上の 10 区間で 7 割、ほかは 2 割 5 分だった
SMALL, LARGE, LONG = 0.03, 0.1, 3.0  # 画面に対する割合、割合、秒


def wanted(scene: dict) -> bool:
    return bool(scene["params"]["erase"]["objects"])


def seconds_for(scene: dict) -> float:
    """物が写っている長さは調べるまで分からないので、ずっと写っているものとみなす。"""
    if not wanted(scene):
        return 0.0
    fps, count = float(Fraction(scene["file"]["fps"])), scene["end_frame"] - scene["first"]
    spans = [(max(0, o.get("from", 0) * fps - scene["first"]), min(count, o.get("to", math.inf) * fps - scene["first"])) for o in scene["params"]["erase"]["objects"]]
    used = min(count, sum(max(0, b - a) for a, b in spans))
    return count * 0.02 + used * (0.15 + 0.35 * min(1, scene["file"]["width"] * scene["file"]["height"] / 8.3e6))


def seconds_for_all(scenes: list) -> float:
    """区間の数は調べるまで分からない。1 場面だけなら、1 区間しか無いものとみなす。"""
    each = [seconds_for(s) for s in scenes if wanted(s)]
    return sum(each) / (FASTER if len(each) > 1 else 1)


def _span(scene: dict) -> tuple:
    """場面の外でも、前後のコマには隠れた所の景色が写っている。"""
    first = max(0, scene["first"] - BEFORE)
    return first, max(scene["end_frame"], min(last_frame(scene["file"]), scene["end_frame"] + AFTER))


def marks(project: Project, scene: dict) -> tuple:
    source, (first, end) = scene["file"], _span(scene)
    rate = Fraction(source["fps"])
    width, height = FIND_WIDTH, max(2, round(source["height"] * FIND_WIDTH / source["width"] / 2) * 2)
    known = {s["id"]: s for s in project.sources()}
    read = lambda s, at, count: [*frame_reader(s["path"], at, s["fps"], count, Fraction(1), width, height, "", count > 1 and gpu_reads(s), ",format=bgr24"),
                                 "-f", "rawvideo", "-"]
    index = lambda t: frame_at(t, source["fps"]) - first
    objects = [{"area": o["area"], "from": max(scene["first"] - first, index(o["from"]) if "from" in o else 0),
                "to": min(scene["end_frame"] - first - 1, index(o["to"]) if "to" in o else math.inf),
                "samples": [{"at": min(last_frame(known[s["source"]]) - 1, frame_at(s["at"], known[s["source"]]["fps"])), "source": s["source"], "point": s["point"]}
                            for s in o["samples"]]} for o in scene["params"]["erase"]["objects"]]
    key = [fingerprint(source), first, end, [{**o, "samples": [[fingerprint(known[s["source"]]), s["at"], s["point"]] for s in o["samples"]]} for o in objects]]

    def make(out):
        jobs = [{**o, "samples": [{"point": s["point"], "read": read(known[s["source"]], s["at"], 1)} for s in o["samples"]]} for o in objects]
        found = worker("fill.py", "marks", {"width": width, "height": height, "count": end - first, "objects": jobs, "read": read(source, first, end - first),
                                            "threads": max(1, threads() // 2), "out": str(out)}, timeout=max(600, (end - first) / 2))
        write_json(out.with_name(out.name.removeprefix("part-")).with_suffix(".json"), found)

    path = project.cached("marks", key, ".npz", make)
    lead = scene["first"] - first
    return path, [i - lead for i in read_json(path.with_suffix(".json"))["found"]], rate


def outline(project: Project, scene: dict) -> dict:
    path, _, _ = marks(project, scene)
    return {"file": str(path), "lead": scene["first"] - _span(scene)[0]}


def _reach(low: float, high: float, size: int) -> tuple:
    """色の面は半分の大きさなので、偶数にそろえる。画面の端まで含めないと、端に物が線になって残る。"""
    start, end = int(max(0, low - MARGIN) * size) // 2 * 2, min(size, math.ceil((high + MARGIN) * size / 2) * 2)
    start = max(0, min(start, end - 64))
    return start, end - start


def _parts(found: list, low: int, high: int) -> list:
    out = []
    for i in found:
        a, b = max(low, i - BEFORE), min(high, i + 1 + AFTER)
        if out and a <= out[-1][1]:
            out[-1][1] = b
        else:
            out.append([a, b])
    return out


def _people(project: Project, scene: dict, first: int, end: int, video) -> str | None:
    """景色を借りるコマにも、まだぼかしていない人が写っている。場面の外は、ぼかす範囲をまだ調べていない。"""
    if not blur.wanted(scene):
        return None
    # 外した所を借りる景色から除いても困らず、番号は調べる範囲で変わる
    scene = {**scene, "params": {**scene["params"], "blur": {**scene["params"]["blur"], "drop": []}}}
    part = {**scene, "first": first, "end_frame": end, "out": end - first, "speed": 1, "fps": scene["file"]["fps"], "kind": "normal"}
    return blur.hidden(project, part, motion_file(project, part, video), {**part, "start": scene["start"], "stop": scene["stop"]})["file"]


def memory_for(count: int, box: dict) -> float:
    """fill.py が同時に持つコマの数は、長い区間でも増えない。4K の全面の 200 コマで、6.0 GB だった。"""
    return min(count, 195) * box["width"] * box["height"] * 3 * 1.12 + 0.5e9


def erased(project: Project, scene: dict, output: dict, video, crew: load.Crew | None = None) -> dict | None:
    if not wanted(scene):
        return None
    path, found, rate = marks(project, scene)
    if not found:
        return {"any": False, "rows": []}
    source, p = scene["file"], scene["params"]["erase"]
    width, height = fitted(source, output["width"], output["height"])
    first, end = _span(scene)
    low, high = first - scene["first"], end - scene["first"]
    level, _ = color_filters(source)
    marked = read_json(path.with_suffix(".json"))
    indexes = sorted(set(frame_indexes(scene["out"], scene["speed"], source["fps"], scene["fps"])))
    inside = lambda t: frame_at(t, source["fps"]) - scene["first"]
    def fill(span):
        a, b = span
        # この間に完成品で使うコマが無ければ、埋めても見えない
        if not (used := [i - a for i in indexes if a <= i < b]):
            return None
        shown = [i for i in found if a <= i < b]
        # ほかの時間の指示に合わせて範囲を決めると、それを直しただけで、この間も埋め直すことになる
        areas = sorted({tuple(o["area"]) for o in p["objects"]
                        if ("from" not in o or inside(o["from"]) <= shown[-1]) and ("to" not in o or shown[0] <= inside(o["to"]))})
        box = _box(areas, [q for q in marked["reach"][a - low:b - low] if q], width, height)
        look = {"width": width, "height": height, "crop": box, "areas": areas, "similar": p["fill"] == "similar"}
        at, count = scene["first"] + a, b - a
        with crew.look() if crew else nullcontext():
            people = _people(project, scene, scene["first"] + a, scene["first"] + b, video)
        read = frame_reader(source["path"], at, source["fps"], count, Fraction(1), width, height, level, gpu_reads(source),
                            f",crop={box['width']}:{box['height']}:{box['x']}:{box['y']}:exact=1")
        # 直していない時間を作り直さないように、場面の番号や設定ではなく、この間の中身で見分ける
        key = [fingerprint(source), at, count, used, look, digest(marked["prints"][a - low:b - low]), people and digest(read_json(Path(people))["areas"])]
        job = {**look, "marks": str(path), "first": a - low, "count": count, "indexes": used, "people": people, "read": [*read, "-f", "rawvideo", "-"]}
        paint = _painter(job, source["fps"], crew.take(memory_for(count, box)) if crew else nullcontext())
        patch = project.cached("erased", key, ".mkv", paint)
        return ({"file": str(patch), "indexes": [a + i for i in used], "box": [box[k] for k in ("x", "y", "width", "height")]},
                [[a + i, *rest] for i, *rest in read_json(patch.with_suffix(".json"))["log"]])

    spans = _parts(found, low, high)
    made = [m for m in (crew.run(fill, spans) if crew else map(fill, spans)) if m]
    parts, logs = [part for part, _ in made], [log for _, log in made]
    fps = float(rate)
    job = {"logs": logs, "lost": [i + low for i in marked["lost"]], "keep": [[inside(a), inside(b)] for a, b in p["keep"]], "least": p["least"],
           "window": max(1, round(WINDOW * fps)), "fade": max(1, round(FADE * fps))}
    made = read_json(project.cached("judged", job, ".json", lambda out: write_json(out, worker("fill.py", "judge", job, timeout=300))))
    return {"any": bool(parts), "parts": parts, **made}


def _box(areas: list, reach: list, width: int, height: int) -> dict:
    """物が範囲の外へ続いていても、その周りの景色の動きを測れるようにする。"""
    corners = [[x, y, x + w, y + h] for x, y, w, h in areas] + reach
    left, top = (min(c[k] for c in corners) for k in (0, 1))
    right, bottom = (max(c[k] for c in corners) for k in (2, 3))
    (x, wide), (y, tall) = _reach(left, right, width), _reach(top, bottom, height)
    return {"x": x, "y": y, "width": wide, "height": tall}


def _painter(job: dict, fps: str, turn):
    crop = job["crop"]

    def make(out):
        # 元の画素と混ざらないように、劣化の無い形式で渡す
        write = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "p010le", "-s", f"{crop['width']}x{crop['height']}", "-r", fps, "-i", "-",
                 "-c:v", "ffv1", "-level", "3", "-g", "1", "-slices", "4", "-threads", "4", "-pix_fmt", "yuv420p10le", str(out)]
        with turn:
            made = worker("fill.py", "paint", {**job, "write": write, "threads": max(1, threads() // 2)}, timeout=max(1800, job["count"] * 10))
        write_json(out.with_name(out.name.removeprefix("part-")).with_suffix(".json"), made)

    return make


def erase_all(project: Project, scenes: list, output: dict, videos: list) -> list:
    """1 つの区間で数 GB のメモリーを使うので、空きの半分までしか並べない。"""
    todo = seconds_for_all(scenes)
    if todo > 60:
        info(f"写り込んだ物を取り除きます。見込みは、長くて {hms(todo)} です")
    # 場面の側が区間の終わりを待つので、同じ組で動かすと、互いに待って止まる
    with ThreadPoolExecutor(TOGETHER) as pool, ThreadPoolExecutor(TOGETHER) as spans:
        crew = load.Crew(spans, load.free_memory() / 2, blur.LOOKS)
        return load.each(pool, lambda two: erased(project, two[0], output, two[1], crew), list(zip(scenes, videos)), crew.halt)


def times(scene: dict, whole: dict, row: dict) -> dict:
    """動画を見て確かめる人は完成品の時刻、構成案を直す人は素材の時刻を使う。"""
    fps, step = float(Fraction(scene["fps"])), step_of(scene)
    shift, rate = whole["first"] - scene["first"], float(Fraction(scene["file"]["fps"]))
    at = lambda i: (scene["at"] + min(scene["out"] - 1, max(0, round((i + shift) / step)))) / fps
    return {"seconds": (at(row["from"]), at(row["to"])), "source": [round((whole["first"] + row[k]) / rate, 2) for k in ("from", "to")]}


def table(scenes: list, wholes: list, found: list) -> list:
    out = []
    for s, w, f in zip(scenes, wholes, found):
        for row in f["rows"] if f else []:
            t = times(s, w, row)
            out.append({"scene": s["id"], "from": blur.clock(t["seconds"][0]), "to": blur.clock(t["seconds"][1]), "source_times": t["source"],
                        "real": row["real"], "result": "指示どおり残した" if row.get("asked") else "残した" if row["left"] else "取り除いた"})
    return out


def suspects(scenes: list, wholes: list, found: list) -> list:
    """長い動画では、並べた画像をすべて見ても見落とすので、崩れやすい順に示す。"""
    out = []
    for s, w, f in zip(scenes, wholes, found):
        for row in f["rows"] if f else []:
            if not row["left"] and row["clash"] >= CLASH:
                at = times(s, w, {"from": row["worst"], "to": row["worst"]})
                out.append({"scene": s["id"], "seconds": at["seconds"][0], "at": blur.clock(at["seconds"][0]), "source_time": at["source"][0], "clash": row["clash"]})
    return sorted(out, key=lambda r: -r["clash"])


def points(scenes: list, wholes: list, found: list) -> list:
    """出入りの所で、物の縁が残りやすい。"""
    out = []
    for s, w, f in zip(scenes, wholes, found):
        for row in f["rows"] if f else []:
            a, b = times(s, w, row)["seconds"]
            out += [(t, " x" if not row["left"] else " !") for t in sorted({a, (a + b) / 2, b})]
    return out


def example(shown: list, places: list, length: int) -> tuple | None:
    """選ばれた見本に取り除く所が無いと、利用者がそれを見ないまま同意することになる。"""
    runs = [(b - a, row["scene"], a) for row in shown for a, b in row["shown"]]
    if not runs or any(sid == row["scene"] and a < t + length and t <= b for sid, t in places for row in shown for a, b in row["shown"]):
        return None
    _, sid, at = max(runs)
    return sid, at


def difficulty(seconds: float, share: float) -> str:
    """埋めるのには時間がかかる。崩れてから切ると、その時間と、確かめ直しの往復が無駄になる。"""
    if share < SMALL:
        return "易しい"
    return "難しい" if share >= 1 or (share >= LARGE and seconds >= LONG) else "試す"


def seen(project: Project, scenes: list) -> list:
    with ThreadPoolExecutor(2) as pool:
        found = list(pool.map(lambda s: marks(project, s) if wanted(s) else None, scenes))
    out = []
    for s, f in zip(scenes, found):
        if not f:
            continue
        rate, runs = float(f[2]), []
        for i in f[1]:
            if runs and i - runs[-1][1] <= rate:
                runs[-1][1] = i
            else:
                runs.append([i, i])
        at = lambda i, s=s, rate=rate: round((s["first"] + i) / rate, 2)
        lead = s["first"] - _span(s)[0]
        spots = [{"from": at(a - lead), "to": at(b - lead), "share": share, "difficulty": difficulty((b - a + 1) / rate, share)}
                 for a, b, share in read_json(f[0].with_suffix(".json"))["spots"]]
        out.append({"scene": s["id"], "shown": [[at(a), at(b)] for a, b in runs], "spots": spots})
    return out
