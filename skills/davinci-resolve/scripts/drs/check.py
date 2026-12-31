"""本番の書き出しのあとで直すと、全体の書き出しからやり直しになるので、その前にすべての場面を確かめる。"""

import math
import threading
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

from . import blur, erase, load
from .analyze import load_signals
from .estimate import estimate
from .media import fingerprint
from .project import Project, need_space
from .scenes import Shot, prepare, report, shots, widened
from .util import OutOfMemory, SkillError, digest, hms, info, private_dir, read_json, run
from .video import render_scene, small, step_of

RECORD = "check.json"
PAIR_EVERY = 1.2  # 秒。短く崩れた所も、1 組は入るようにする
PAIRS = 12


def pictures(project: Project, made: list, output: dict) -> list:
    beside, count, lock = load.renders(), 0, threading.Lock()

    def one(shot, beside=1):
        nonlocal count
        s = shot.scene
        video, first, end = s["file"]["path"], s["first"], s["end_frame"]
        if s["kind"] == "fast" or shot.effects:
            lead = shot.before / float(Fraction(s["fps"]))
            video, first = str(render_scene(project, shot.whole, output, shot.effects, lead=lead, beside=beside)), shot.before
            end = first + s["out"]
        with lock:
            count += 1
            info(f"  場面 {s['id']} の準備: 済み ({count}/{len(made)})")
        return video, first, end

    def tried(shot):
        try:
            return one(shot, beside)
        except OutOfMemory as e:
            if beside == 1:
                raise
            return e

    with ThreadPoolExecutor(beside) as pool:
        out = load.each(pool, tried, made)
    # 並べている間に、ほかのアプリが GPU のメモリーを使うと足りなくなる
    if again := [i for i, p in enumerate(out) if isinstance(p, OutOfMemory)]:
        info(f"  メモリーが足りず、{len(again)} 場面を書き出せなかったので、1 つずつやり直します")
        for i in again:
            out[i] = one(made[i])
    return out


def needed(scenes: list) -> bool:
    return any(blur.wanted(s) or erase.wanted(s) for s in scenes)


def done(project: Project, plan: dict) -> dict | None:
    path = project.cache / RECORD
    found = read_json(path) if path.is_file() else None
    return found if found and found["plan"] == digest(plan) else None


def require(project: Project, plan: dict, scenes: list) -> dict | None:
    found = done(project, plan)
    if not found and needed(scenes):
        raise SkillError("今の構成案で、ぼかしと取り除いた所をまだ確かめていません。"
                         "`resolve-skill check` を実行し、できた一覧をすべて見て、直す所が無くなってから `build` を実行してください")
    return found


def _finder(project: Project, made: list, places: list):
    """確認のためだけに全体をつなぐと、書き出しをもう一度するのと変わらない。"""
    fps, ours = Fraction(made[0].scene["fps"]), project.cache / "scene"

    def find(seconds: float) -> tuple:
        frame = int(seconds * float(fps) + 1e-3)
        shot, (video, first, _) = next((m, p) for m, p in reversed(list(zip(made, places))) if m.scene["at"] <= frame)
        s = shot.scene
        n = min(s["out"] - 1, frame - s["at"])
        plain = video == s["file"]["path"]
        rate = Fraction(s["file"]["fps"]) if plain else fps
        return str(small(video)) if Path(video).parent == ours else video, float((first + (int(n * step_of(s) + Fraction(1, 2)) if plain else n)) / rate)

    return find


def _pairs(folder: Path, made: list, find, chosen: set, output: dict, suspects: list, signals: dict) -> int:
    """崩れた所は、取り除く前と並べないと気付きにくい。"""
    by_id = {m.scene["id"]: m.scene for m in made}
    doubtful = [(by_id[r["scene"]], r["seconds"], " ?") for r in suspects]
    spots = []
    for m in made:
        if m.scene["id"] not in chosen or not m.effects.gone:
            continue
        for row in m.effects.gone["rows"]:
            if row["left"]:
                continue
            a, b = erase.times(m.scene, m.whole, row)["seconds"]
            count = max(1, math.ceil((b - a) / PAIR_EVERY))
            spots += [(m.scene, a + (b - a) * (i + 0.5) / count, "") for i in range(count)]
    for old in folder.glob("erase-*.jpg"):
        old.unlink()
    # 最初の画像から順に見れば、崩れやすい所を先に確かめられる
    spots = doubtful + spots
    if not spots:
        return 0
    shots = private_dir(folder / "pairs")
    width, height = 480, round(480 * output["height"] / output["width"] / 2) * 2
    fit = f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:-1:-1,setsar=1,format=yuv420p"

    def shot(item):
        i, (s, t, mark) = item
        text = f"{blur.clock(t)}  {s['id']}{mark}".replace(":", r"\:")
        rate, n = Fraction(s["file"]["fps"]), min(s["out"] - 1, int(t * float(Fraction(s["fps"])) + 1e-3) - s["at"])
        origin = float((s["first"] + int(n * step_of(s) + Fraction(1, 2))) / rate)
        video, at = find(t)
        run(["ffmpeg", "-v", "error", "-y", "-ss", f"{max(0, origin - 0.5 / float(rate)):.6f}", "-i", signals[s["source"]]["proxy"],
             "-ss", f"{max(0, at - 0.5 / float(Fraction(s['fps']))):.6f}", "-i", video, "-frames:v", "1", "-filter_complex",
             f"[0:v]{fit}[a];[1:v]{fit}[b];[a][b]vstack,drawtext=text='{text}':x=8:y=8:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6",
             "-q:v", "3", shots / f"{i:05d}.jpg"], timeout=120)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(shot, enumerate(spots)))
    run(["ffmpeg", "-v", "error", "-y", "-start_number", "0", "-i", shots / "%05d.jpg", "-vf", f"tile=4x{PAIRS // 4}:padding=6", "-q:v", "3",
         folder / "erase-%03d.jpg"], timeout=600)
    for f in shots.glob("*.jpg"):
        f.unlink()
    shots.rmdir()
    return math.ceil(len(spots) / PAIRS)


def check(project: Project, whole: bool = False) -> dict:
    project.require("brief", "plan", "preview", "sample")
    plan, signals = project.plan(), load_signals(project)
    scenes, output = prepare(project, plan), project.data["output"]
    known = frozenset(s["id"] for s in scenes if blur.searched(project, widened(plan, s)[0]))
    cost = estimate(scenes, searched=known, images=blur.images(scenes))
    info(f"書き出す前の映像を作ります: {len(scenes)} 場面。かかる時間の見込みは、長くて {hms(cost['seconds'])}。結果は本番で使い回します")
    need_space(project.cache, cost["bytes"])
    made: list[Shot] = shots(project, plan, scenes, signals, output)
    places = pictures(project, made, output)
    wide, hides, gone = [m.whole for m in made], [m.effects.hide for m in made], [m.effects.gone for m in made]
    # 手を加えない場面は元の動画をそのまま使うので、ファイルの名前だけでは、時刻を変えたことが分からない
    names = {str(m.scene["id"]): digest([Path(p[0]).name, fingerprint(m.scene["file"]), *(m.scene[k] for k in ("first", "end_frame", "speed"))])
             for m, p in zip(made, places)}
    path = project.cache / RECORD
    last = read_json(path) if path.is_file() else {"scenes": {}, "review": None}
    before = {} if whole else last["scenes"]
    changed = {m.scene["id"] for m in made if before.get(str(m.scene["id"])) != names[str(m.scene["id"])]}
    folder, checks = private_dir(project.folder / "review"), None
    moved = blur.compare(project, scenes, wide, hides)
    if changed and needed(scenes):
        info(f"確かめるための一覧を作ります: {len(changed)} 場面")
        find = _finder(project, made, places)
        checks = blur.review(project, find, folder, scenes, wide, hides, erase.points(scenes, wide, gone) + [(r["seconds"], " *") for r in moved], changed)
        suspects = [r for r in erase.suspects(scenes, wide, gone) if r["scene"] in changed]
        checks["erase_sheets"] = _pairs(folder, made, find, changed, output, suspects, signals)
        checks |= {"erase_suspects": suspects, "blur_changes": moved}
    # 途中で止まったときに、比べる相手を失わない
    blur.remember(project, wide, hides)
    # 一覧を作らなかった場面を、確かめたことにしない
    project.mark(RECORD, {"plan": digest(plan), "scenes": names if needed(scenes) else {}, "review": checks or last["review"]})
    return {"changed": sorted(changed), "review": checks, **report([(m.scene, m.whole, m.effects) for m in made])}
