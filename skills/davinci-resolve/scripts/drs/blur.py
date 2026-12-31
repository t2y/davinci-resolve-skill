import math
import threading
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

from .analyze import STILL_EVERY, gpu, gpu_reads, worker
from .environment import gpu_python, require_model
from .media import fingerprint
from .project import Project
from .stills import grab, sheets
from .util import SkillError, digest, hms, info, private_dir, read_json, write_json
from .video import frame_indexes, frame_reader, step_of, stepped, threads

LOOK_WIDTH = 1920  # 4K の遠くの人を落とさず、読み取りの量を減らせる大きさ
KEEP = 0.27  # 秒
PATIENCE = 1.0  # 秒
REVIEW_EVERY = 10  # 秒
REVIEW_DOUBTS = 240
GRID = 48  # 画面の幅の升目の数
CHANGED = 0.02  # 画面に対する割合
LARGE = 0.15  # 画面の幅に対する、人の高さ
SHEET = 12
REVIEW_ADDED = 5.0  # 秒
JOIN = 0.5  # 秒
SEEN = 0.01  # 画面に対する割合。これより小さい間違いは、ぼかしが残っても目立たない
GALLERY = 20


def on_gpu() -> bool:
    return gpu() and gpu_python().is_file()


def wanted(scene: dict) -> bool:
    p = scene["params"]["blur"]
    return p["target"] != "off" or bool(p["add"])


def looks(scene: dict) -> int:
    p = scene["params"]["blur"]
    return 0 if p["target"] == "off" else math.ceil((scene["end_frame"] - scene["first"]) / _stride(scene))


def searched(project: Project, scene: dict) -> bool:
    return not looks(scene) or project.cache_path("people", _detect_key(scene), ".json").is_file()


def images(scenes: list) -> int:
    """確かめる画像の、おおよその枚数。怪しい所の数は、探し終えるまで分からないので、上限を使う。"""
    wanting = [s for s in scenes if wanted(s)]
    if not wanting:
        return 0
    added = sum(len(_within(a, b)) for s in wanting for a, b in _spans(s["params"]["blur"]["add"]))
    return math.ceil(sum(s["seconds"] for s in scenes) / REVIEW_EVERY) + REVIEW_DOUBTS + added


def look_seconds(scene: dict) -> float:
    return looks(scene) / look_rate()


def look_rate() -> float:
    return 12 if on_gpu() else 1.2


def most_looks(source: float, out: float, fps: float, p: dict) -> float:
    """速さが決まる前の見積もりに使う。"""
    return 0 if p["target"] == "off" else min(2 * source / p["interval"] + out, out * fps + 1)


def _stride(scene: dict) -> Fraction:
    step = max(Fraction(1), step_of(scene))
    # 29.97 fps の 0.1 秒は 2.997 コマなので、切り捨てると 2 コマになる
    return step * max(1, int(scene["params"]["blur"]["interval"] * Fraction(scene["file"]["fps"]) / step + 0.05))


def detector() -> dict:
    return {"person": str(require_model("person")), "pose": str(require_model("pose")), "gpu": on_gpu(), "threads": threads()}


def detector_python() -> Path | None:
    return gpu_python() if on_gpu() else None


def _look_width(source: dict) -> int:
    return min(LOOK_WIDTH, source["width"]) // 2 * 2


def _detect_key(scene: dict) -> list:
    source, stride = scene["file"], _stride(scene)
    return [fingerprint(source), scene["first"], scene["end_frame"], [stride.numerator, stride.denominator], _look_width(source),
            scene["params"]["blur"]["score"], on_gpu()]


LOOKS = 2  # 検出は GPU のメモリーを使う
_looking = threading.BoundedSemaphore(LOOKS)


def _detect(project: Project, scene: dict) -> Path:
    source, stride = scene["file"], _stride(scene)
    span = scene["end_frame"] - scene["first"]
    count = math.ceil(span / stride)
    # 映像の書き出しと 1 コマでもずれると、速く動く人からぼかしが外れる
    indexes = [i for i in stepped(count, stride) if i < span]
    width = _look_width(source)
    height = round(source["height"] * width / source["width"] / 2) * 2
    read = frame_reader(source["path"], scene["first"], source["fps"], len(indexes), stride, width, height, "", gpu_reads(source), ",format=bgr24")
    def make(out):
        # 物を取り除く処理からも呼ばれるので、呼ぶ側だけで数を絞ると、GPU のメモリーが足りなくなる
        with _looking:
            found = worker("people.py", "detect", {**detector(), "read": [*read, "-f", "rawvideo", "-"], "indexes": indexes, "width": width, "height": height,
                                                    "score": scene["params"]["blur"]["score"]},
                           timeout=max(900, len(indexes) * (1 if on_gpu() else 10)), python=detector_python())
        if on_gpu() and not found["on_gpu"]:
            info("注意: GPU で人を探せず、CPU で処理しました。`resolve-skill doctor` で確かめてください")
        write_json(out, found)

    return project.cached("people", _detect_key(scene), ".json", make)


def hidden(project: Project, scene: dict, motion: Path, whole: dict | None = None) -> dict | None:
    whole = whole or scene
    if not wanted(scene):
        return None
    p, source, fps = scene["params"]["blur"], scene["file"], Fraction(scene["file"]["fps"])
    drops = p["drop"] if p["target"] != "off" else []
    # 番号は場面の全体を調べたときに決まるので、見本のように一部だけを調べると、合わなくなる
    base = whole if drops else scene
    shift = scene["first"] - base["first"]
    span, stride = base["end_frame"] - base["first"], float(_stride(scene))
    frames = _detect(project, base) if p["target"] != "off" else None
    ratio = source["height"] / source["width"]
    job = {"count": span, "indexes": sorted({i + shift for i in frame_indexes(scene["out"], scene["speed"], source["fps"], scene["fps"])}), "ratio": ratio,
           "offset": base["first"] - whole["first"],
           "every": stride, "hold": max(stride, KEEP * float(fps)), "patience": max(PATIENCE * float(fps), 3 * stride),
           "target": p["target"], "margin": p["margin"], "add": [_fixed(a, whole, ratio) for a in p["add"]]}
    if drops:
        job |= {"shift": shift, "drop": [_number(d, base) for d in drops]}

    def make(out):
        found = read_json(frames) if frames else {"frames": [], "ignored": []}
        full = {**job, "frames": found["frames"], "ignored": found["ignored"], "motion": str(motion)}
        made = worker("people.py", "regions", full, timeout=max(600, scene["out"], span))
        write_json(out, {**made, "areas": [[i - shift, a] for i, a in made["areas"]]})

    path = project.cached("areas", [frames.name if frames else None, motion.name, job], ".json", make)
    found = read_json(path)
    return {"file": str(path), "cells": p["cells"], "any": any(a for _, a in found["areas"]), "people": _named(found["people"], base["first"])}


def _number(drop: dict, scene: dict) -> dict:
    first, cell = drop["id"][1:].split("-", 1)
    at = lambda k: round(Fraction(drop[k]).limit_denominator(100000) * Fraction(scene["file"]["fps"])) - scene["first"] if k in drop else None
    return {"id": drop["id"], "first": int(first) - scene["first"], "cell": cell, "from": at("from"), "to": at("to")}


def _named(people: list, first: int) -> list:
    """元の動画のコマで名付け、場面の順番や完成品の時刻を変えても、同じ人を指せるようにする。"""
    return [p if p.get("ignored") else {**p, "id": f"p{first + p['from']}-{p['cell']}"} for p in people]


def _fixed(area: dict, scene: dict, ratio: float) -> dict:
    fps, last = Fraction(scene["file"]["fps"]), scene["end_frame"] - scene["first"] - 1
    index = lambda t: max(0, min(last, round(Fraction(t).limit_denominator(100000) * fps) - scene["first"]))
    points = {index(t): [x + w / 2, (y + h / 2) * ratio, w / 2, h / 2 * ratio] for t, x, y, w, h in area["points"]}
    # つなぎの重ね合わせで、隠したはずの物が見えないようにする
    start = 0 if area["from"] <= scene["start"] + 1 / fps else index(area["from"])
    end = last if area["to"] >= scene["stop"] - 1 / fps else index(area["to"])
    return {"points": [[i, *box] for i, box in sorted(points.items())], "from": start, "to": end}


def hide_all(project: Project, scenes: list, motions: list) -> list:
    """検出は GPU のメモリーを使うので、同時に動かす数を絞る。"""
    # 使い回せる分まで数えると、数分で終わる作業を、1 時間以上かかると伝えてしまう
    todo = sum(look_seconds(s) for s in scenes if not searched(project, s))
    if todo > 60:
        info(f"ぼかす人を探します。見込みは {hms(todo)} です" + ("" if on_gpu() else " (GPU があれば `resolve-skill setup --gpu` で 10 倍ほど速くなります)"))
    with ThreadPoolExecutor(LOOKS if on_gpu() else 1) as pool:
        return list(pool.map(lambda two: hidden(project, *two), zip(scenes, motions)))


def crowds(project: Project, source: dict) -> list:
    stills = sorted((project.cache / "analysis" / source["id"] / "stills").glob("*.jpg"))
    if not stills:
        return []

    def make(out):
        write_json(out, worker("people.py", "crowds", {**detector(), "files": [str(s) for s in stills]}, timeout=max(600, len(stills) * 5), python=detector_python()))

    return read_json(project.cached("crowds", [fingerprint(source), len(stills)], ".json", make))["counts"]


def crowded(project: Project, scenes: list, length: int) -> list:
    counts, out = {}, []
    for s in scenes:
        if s["params"]["blur"]["target"] == "off":
            continue
        source = s["file"]
        if source["id"] not in counts:
            counts[source["id"]] = crowds(project, source)
        end = s["end_frame"] / float(Fraction(source["fps"]))
        for i, n in enumerate(counts[source["id"]]):
            t = max(s["start"], min(i * STILL_EVERY - length / 2, end - length))
            if n and s["start"] <= i * STILL_EVERY < end:
                out.append((n, s["id"], t))
    return sorted(out, reverse=True)


def table(scenes: list, found: list) -> list:
    return [{"scene": s["id"], "people": sum(not p.get("ignored") for p in f["people"]), "doubtful": sum(bool(p["reasons"]) for p in f["people"]),
             "added": len(s["params"]["blur"]["add"]), "dropped": sum(p.get("dropped", 0) > 0 for p in f["people"]),
             "dropped_heads": sum(p.get("heads", 0) > 0 for p in f["people"])}
            for s, f in zip(scenes, found) if f]


def clock(seconds: float) -> str:
    """1 秒の中で写り方が変わるので、小数まで示す。"""
    tenths = int(seconds * 10 + 1e-6)
    return f"{hms(tenths // 10)}.{tenths % 10}"


def _spans(add: list) -> list:
    """細かく分けて指定した所も、見る人には一続きの 1 か所である。"""
    out = []
    for a, b in sorted((a["from"], a["to"]) for a in add):
        if out and a - out[-1][1] <= JOIN:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _within(a: float, b: float) -> list:
    count = max(2, math.ceil((b - a) / REVIEW_ADDED))
    return [a + (b - a) * i / count for i in range(count + 1)]


def review(project: Project, draft, folder: Path, scenes: list, wide: list, found: list, more: list = (), chosen: set | None = None) -> dict:
    find = draft if callable(draft) else lambda t: (draft, t)
    private_dir(folder)
    for old in folder.glob("sheet-*.jpg"):
        old.unlink()
    fps, doubts, removed = float(Fraction(scenes[0]["fps"])), [], []
    picked = [s for s in scenes if chosen is None or s["id"] in chosen]
    inside = lambda t: any(s["at"] <= int(t * fps + 1e-3) < s["at"] + s["out"] for s in picked)
    for s, w, f in zip(scenes, wide, found):
        if s not in picked:
            continue
        step, lead = step_of(s), (s["first"] - w["first"]) / step_of(s)
        for p in f["people"] if f else []:
            where = lambda i: (s["at"] + min(s["out"] - 1, max(0, round(i / step - lead)))) / fps
            # 人を外す間違いは、公開の事故になる。頭が見つかっていた所は、すべて見せる
            if p.get("heads"):
                removed.append((where(p["head_at"]), f" - {p['id']}"))
            if p["reasons"] and p.get("dropped", 0) < p["seen"]:
                doubts.append({"seconds": where(p["at"]), "scene": s["id"], "id": p.get("id"), "size": p["box"][3], "reasons": p["reasons"],
                               "ignored": p.get("ignored", False)})
    # 場所を指定した所は、始まりと終わりではみ出しやすい
    added = list(more)
    for s in picked:
        rate, step = Fraction(s["file"]["fps"]), step_of(s)
        for a, b in _spans(s["params"]["blur"]["add"]):
            for t in _within(a, b):
                at = round((Fraction(t).limit_denominator(100000) * rate - s["first"]) / step)
                added.append(((s["at"] + min(s["out"] - 1, max(0, at))) / fps, " +"))
    # 大きく写る人ほど、見落としたときに誰か分かりやすい
    kept = []
    for d in sorted(doubts, key=lambda d: (d["ignored"], -d["size"])):
        if len(kept) < REVIEW_DOUBTS and all(abs(d["seconds"] - k["seconds"]) >= 1 for k in kept):
            kept.append(d)
    total = sum(s["out"] for s in scenes) / fps
    marks = [(t, "") for t in range(0, math.ceil(total), REVIEW_EVERY)] + [(d["seconds"], f" ? {d['id'] or ''}".rstrip()) for d in kept] + added + removed
    marks = sorted((min(t, total - 1 / fps), m) for t, m in marks)
    # 重ね合わせの分だけ、隣の場面の時刻になることがある
    named = {}
    for t, m in [(t, m) for t, m in marks if inside(t)] or [(picked[0]["at"] / fps, "")]:
        named.setdefault(round(t * fps), (t, []))[1].append(m)
    # 同じコマは 1 枚にし、理由だけを並べる
    marks = [(t, "".join(dict.fromkeys(m))) for t, m in named.values()]
    info(f"確かめる画像を作ります: {len(marks)} 枚 (一覧は {math.ceil(len(marks) / SHEET)} 枚)")
    places = [find(t) for t, _ in marks]
    shots = private_dir(folder / "shots")
    files = grab([(file, max(0, at - 0.5 / fps)) for file, at in places], shots)
    sheets(files, [f"{clock(t)}{m}" for t, m in marks], folder, "sheet", 3, SHEET // 3, 640)
    for f in shots.glob("*.jpg"):
        f.unlink()
    shots.rmdir()
    rows = [{"at": clock(d["seconds"]), "scene": d["scene"], "id": d["id"], "reasons": d["reasons"]} for d in sorted(kept, key=lambda d: d["seconds"])]
    # 広くぼかしたのに人か怪しい所は、間違いなら目立ち、本物なら外せない
    large = [r for r, d in zip(rows, sorted(kept, key=lambda d: d["seconds"])) if d["size"] >= LARGE and not d["ignored"]]
    write_json(folder / "review.json", {"file": None if callable(draft) else str(draft), "every_seconds": REVIEW_EVERY, "doubtful": rows})
    return {"folder": str(folder), "sheets": math.ceil(len(marks) / SHEET), "images": len(marks), "doubtful_shown": len(kept), "doubtful_found": len(doubts),
            # 近い時刻の画像に写っている所を除く。0 でなければ、まだ誰も見ていない所がある
            "doubtful_unseen": sum(all(abs(d["seconds"] - k["seconds"]) >= 1 for k in kept) for d in doubts), "dropped_heads": len(removed),
            "large_doubtful": large}


def gallery(project: Project, scenes: list, wide: list, found: list, whole: bool = False) -> dict:
    """映像を作ったあとで間違いに気付くと、直した場面の映像をすべて作り直すことになる。"""
    folder, rows = private_dir(project.folder / "people"), []
    for old in folder.glob("people-*.jpg"):
        old.unlink()
    for s, w, f in zip(scenes, wide, found):
        rate, ratio = float(Fraction(s["file"]["fps"])), s["file"]["height"] / s["file"]["width"]
        for p in f["people"] if f else []:
            # 外した所は、人だと分かりやすいコマで確かめる
            x, y, across, tall = p.get("head_box") or p["box"]
            # 頭だけをぼかすときも、頭の場所が分からなければ、枠の上の部分を広くぼかす
            share = across * (tall if s["params"]["blur"]["target"] == "body" else min(tall, max(0.24 * tall, 0.5 * across))) / ratio
            at = lambda i: round((w["first"] + i) / rate, 3)
            rows.append({"scene": s["id"], "id": p.get("id"), "from": at(p["from"]), "to": at(p["to"]), "at": at(p.get("head_at", p["at"])), "score": p["score"], "seen": p["seen"],
                         "reasons": p["reasons"], "share": round(share, 4), "box": [x, round(y / ratio, 4), across, round(tall / ratio, 4)],
                         "dropped": p.get("dropped", 0), "dropped_heads": p.get("heads", 0), "file": s["file"]["path"], "half": 0.5 / rate})
    left = [r for r in rows if r["reasons"] and r["dropped"] < r["seen"]]
    # 番号の無い所はぼかしていないので、間違いを外すための一覧には要らない
    usual = lambda r: r["dropped_heads"] or r["reasons"] and r["id"] and r["share"] >= SEEN and r["dropped"] < r["seen"]
    shown = [r for r in rows if whole or usual(r)]
    if shown:
        info(f"見つけた人を並べます: {len(shown)} 件")
        shots = private_dir(folder / "shots")
        files = grab([(r["file"], max(0, r["at"] - r["half"])) for r in shown], shots, 960)
        boxes = ["drawbox=x=iw*{:.4f}:y=ih*{:.4f}:w=iw*{:.4f}:h=ih*{:.4f}:color=yellow:t=3".format(*r["box"]) for r in shown]
        texts = [f"{r['scene']}  {r['id'] or '?'}{' -' if r['dropped'] else ''}" for r in shown]
        sheets(files, texts, folder, "people", 4, GALLERY // 4, 480, boxes)
        for f in files:
            f.unlink()
        shots.rmdir()
    write_json(folder / "people.json", [{k: v for k, v in r.items() if k not in ("file", "half")} for r in rows])
    return {"folder": str(folder), "sheets": math.ceil(len(shown) / GALLERY), "shown": len(shown), "found": len(rows),
            "doubtful_not_shown": 0 if whole else sum(not usual(r) for r in left),
            "dropped": sum(r["dropped"] > 0 for r in rows), "dropped_heads": sum(r["dropped_heads"] > 0 for r in rows)}


def _hidden(areas: list, ratio: float) -> set:
    """重なった範囲を 2 度数えないように、升目で測る。"""
    out = set()
    for cx, cy, rx, ry, *square in areas:
        for col in range(max(0, int((cx - rx) * GRID)), min(GRID, int((cx + rx) * GRID) + 1)):
            for row in range(max(0, int((cy - ry) * GRID)), min(int(ratio * GRID), int((cy + ry) * GRID) + 1)):
                x, y = (col + 0.5) / GRID - cx, (row + 0.5) / GRID - cy
                if (abs(x) <= rx and abs(y) <= ry) if square and square[0] else (x / rx) ** 2 + (y / ry) ** 2 <= 1:
                    out.add((col, row))
    return out


def compare(project: Project, scenes: list, wide: list, found: list) -> list:
    """直した所だけを見ていると、同じ場面のほかのぼかしが広がったり外れたりしたことに気付けない。"""
    path = project.cache / "blur.json"
    known, out = read_json(path) if path.is_file() else {}, []
    for s, w, f in zip(scenes, wide, found):
        old = known.get(_place(w))
        if not old or not f or old == f["file"] or not Path(old).is_file():
            continue
        ratio, rate = s["file"]["height"] / s["file"]["width"], Fraction(s["fps"])
        before, now = (dict(read_json(Path(p))["areas"]) for p in (old, f["file"]))
        step, cells, runs = step_of(s), GRID * int(ratio * GRID), {"広がった": [], "狭くなった": []}
        for i in sorted(now):
            n = round((w["first"] + i - s["first"]) / step)
            if before.get(i) == now[i] or not 0 <= n < s["out"]:
                continue
            a, b = _hidden(before.get(i, []), ratio), _hidden(now[i], ratio)
            for name, share in (("広がった", len(b - a) / cells), ("狭くなった", len(a - b) / cells)):
                if share < CHANGED:
                    continue
                if runs[name] and n - runs[name][-1]["to"] <= rate / 2:
                    last = runs[name][-1]
                    last["to"] = n
                    if share > last["share"]:
                        last |= {"share": share, "worst": n}
                else:
                    runs[name].append({"from": n, "to": n, "share": share, "worst": n})
        for name, rows in runs.items():
            out += [{"scene": s["id"], "change": name, "seconds": float((s["at"] + r["worst"]) / rate), "share": round(r["share"], 2),
                     **{k: clock(float((s["at"] + r[k]) / rate)) for k in ("from", "to")}} for r in rows]
    return sorted(out, key=lambda r: r["seconds"])


def _place(scene: dict) -> str:
    return digest([fingerprint(scene["file"]), scene["first"], scene["end_frame"], scene["speed"]])


def remember(project: Project, wide: list, found: list) -> None:
    project.mark("blur.json", {_place(w): f["file"] for w, f in zip(wide, found) if f})


def look(project: Project | None, scene: dict, wide: dict, t: float, count: int, every: float, out: Path, marked: dict | None = None) -> dict:
    source, fps = scene["file"], Fraction(scene["file"]["fps"])
    used = sorted(set(frame_indexes(wide["out"], wide["speed"], source["fps"], wide["fps"])))
    path = project.cache / "blur.json" if project else None
    known = read_json(path).get(_place(wide)) if path and path.is_file() else None
    if known and not Path(known).is_file():
        known = None
    picked = []
    for k in range(count):
        want = (t + (k - (count - 1) / 2) * every) * float(fps) - wide["first"]
        index = min(used, key=lambda i: abs(i - want))
        if index not in picked:
            picked.append(index)
    width, height = 960, round(source["height"] * 960 / source["width"] / 2) * 2
    frames, times = [], []
    for i in picked:
        at = float((wide["first"] + i) / fps)
        times.append(round(at, 3))
        label = hms(int(at)) + f"{at % 1:.3f}"[1:]
        read = frame_reader(source["path"], wide["first"] + i, source["fps"], 1, Fraction(1), width, height, "", False, ",format=bgr24")
        frames.append([i, label, [*read, "-f", "rawvideo", "-"]])
    worker("people.py", "look", {"width": width, "height": height, "frames": frames, "areas": known, "marked": marked, "out": str(out)}, timeout=300)
    return {"file": str(out), "scene": scene["id"], "source": source.get("id") or source["path"], "times": times, "shows_blur": bool(known),
            **({"shows_erase": True} if marked else {})}


def at_output(scenes: list, seconds: float) -> tuple:
    fps = Fraction(scenes[0]["fps"])
    frame = int(Fraction(seconds).limit_denominator(100000) * fps)
    for s in scenes:
        if s["at"] <= frame < s["at"] + s["out"]:
            index = s["first"] + int((frame - s["at"]) * step_of(s) + Fraction(1, 2))
            return s, float(index / Fraction(s["file"]["fps"]))
    raise SkillError(f"{hms(seconds)} は、完成品の長さを超えています")


def check(found, out: Path) -> None:
    if not found or not found["any"]:
        raise SkillError(f"ぼかす人が見つからないので、{out.name} は作りませんでした。人が写っているなら、--set score=0.2 で探すか、blur.add で場所を指定してください")
