"""構成案の場面から、コマ番号、揺れの補正、ぼかす範囲、地図を求める。"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction

from . import blur, overlay, track
from .media import frame_step, last_frame, scene_frames
from .project import Project
from .sound import check_music
from .util import SkillError, info
from .video import Effects, handles, measure_fix, motion_file, threads, with_handles

RESOLVE_NOTE = "注意: 下見と見本では、Resolve の補正の代わりに、この skill の補正で見せます。Resolve の仕上がりは本番で確かめてください"


def compile_scenes(project: Project, plan: dict) -> list:
    """構成案の場面に、素材のコマ番号と、完成品の中の位置を加える。"""
    sources = {s["id"]: s for s in project.sources()}
    fps, at, out = project.data["output"]["fps"], 0, []
    for scene in plan["scenes"]:
        source = sources[scene["source"]]
        f = scene_frames(scene, source["fps"], fps)
        last, step = last_frame(source), frame_step(scene["speed"], source["fps"], fps)
        if f["end_frame"] > last:
            keep = int((last - f["first"]) / step)
            if keep < 1:
                raise SkillError(f"場面 {scene['id']} が短すぎます")
            f |= {"out": keep, "end_frame": f["first"] + round(keep * step)}
        # 秒は start と stop、素材のコマ番号は first と end_frame で表す。構成案の end は残さず、取り違えたらエラーになるようにする
        times = {k: v for k, v in scene.items() if k != "end"} | {"stop": scene["end"]}
        out.append({**times, **f, "file": source, "at": at, "seconds": float(f["out"] / Fraction(fps))})
        at += f["out"]
    return out


def prepare(project: Project, plan: dict) -> list:
    check_music([(s["kind"], s["params"]["audio"]) for s in plan["scenes"]])
    fps = project.data["output"]["fps"]
    scenes = [{**s, "fps": fps} for s in compile_scenes(project, plan)]
    route, shown = track.choose(scenes, plan["highlights"])
    return [{**s, "track": route, "map": shown.get(s["id"])} for s in scenes]


@dataclass(frozen=True)
class Shot:
    """構成案の 1 つの場面と、画素を変えるもの。whole は、つなぎの重ね合わせの分だけ前後に広げた範囲。"""

    scene: dict
    whole: dict
    before: int
    after: int
    effects: Effects


def shots(project: Project, plan: dict, scenes: list, signals: dict, size: dict, hide: bool = True) -> list:
    """下見と本番で使う、場面ごとの補正、ぼかし、地図を決める。見本 (samples.py) も同じ範囲を測るので、拡大率は同じになる。"""
    wide = [widened(plan, s) for s in scenes]
    wholes = [w for w, _, _ in wide]
    if any(s["params"]["stabilize"]["method"] == "resolve" for s in scenes):
        info(RESOLVE_NOTE)
    # 測るのは CPU の仕事なので、並べて進める
    with ThreadPoolExecutor(threads()) as pool:
        fixes = list(pool.map(lambda w: measure_fix(project, w, signals[w["source"]]["proxy"]), wholes))
    hides = _hidden(project, wholes, signals) if hide else [None] * len(scenes)
    return [Shot(s, *w, Effects(fix, found, scene_card(project, s, size, signals))) for s, w, fix, found in zip(scenes, wide, fixes, hides)]


def report(rows: list) -> dict:
    """かけた処理のまとめ。結果の表示と設定の記録に使う。rows は (場面, Effects) の並び。"""
    scenes, effects = [s for s, _ in rows], [e for _, e in rows]
    return {"stabilized": stable_table(scenes, [e.fix for e in effects]), "blurred": blur.table(scenes, [e.hide for e in effects]),
            "map": map_table(scenes, [e.card for e in effects])}


def scene_card(project: Project, scene: dict, size: dict, signals: dict) -> dict | None:
    """場面に出す地図。出さない場面では None。"""
    return overlay.card(project, scene, scene["track"], scene["map"], size, signals[scene["source"]]["proxy"]) if scene.get("map") else None


def map_table(scenes: list, cards: list) -> dict | None:
    """地図を出した場面と、動画の説明に書く出典。"""
    rows = [{"scene": s["id"], "place": c["place"], "seconds": round(c["seconds"], 1)} for s, c in zip(scenes, cards) if c]
    return {"scenes": rows, "credit": track.MAPS[track.SOURCE]["credit"]} if rows else None


def widened(plan: dict, scene: dict) -> tuple:
    """つなぎの重ね合わせの分だけ前後に広げた場面と、前後のコマ数。"""
    # 頭と終わりのつなぎが重ならないように、場面の長さの半分までにする
    lap = min(round(plan["params"]["condense"]["dissolve_seconds"] * float(Fraction(scene["fps"])) / 2), scene["out"] // 2)
    before, after = handles(scene, lap)
    return with_handles(scene, before, after), before, after


def _hidden(project: Project, wide: list, signals: dict) -> list:
    """つなぎの分を含む場面ごとの、ぼかす範囲。"""
    todo = [w for w in wide if blur.wanted(w)]
    if not todo:
        return [None] * len(wide)
    with ThreadPoolExecutor(threads()) as pool:
        motions = list(pool.map(lambda w: motion_file(project, w, signals[w["source"]]["proxy"]), todo))
    found = iter(blur.hide_all(project, todo, motions))
    return [next(found) if blur.wanted(w) else None for w in wide]


def stable_table(scenes: list, fixes: list) -> list:
    """補正した場面の、1 コマごとの回転 (度) の補正前と補正後。"""
    return [{"scene": s["id"], "method": f["method"], "zoom": f["zoom"], "roll_before": f["before"],
             "roll_after": f["after"] if f["method"] == "auto" else None} for s, f in zip(scenes, fixes) if f]
