from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction

from . import blur, erase, overlay, track
from .analyze import load_signals
from .media import frame_step, last_frame, scene_frames
from .project import Project
from .sound import check_music
from .util import SkillError, info
from .video import Effects, handles, measure_fix, motion_file, threads, with_handles

RESOLVE_NOTE = "注意: 下見と見本では、Resolve の補正の代わりに、この skill の補正で見せます。Resolve の仕上がりは本番で確かめてください"


def compile_scenes(project: Project, plan: dict) -> list:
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
        # 構成案の end は秒なので、コマ番号と取り違えたらエラーになるようにする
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
    scene: dict
    whole: dict
    before: int
    after: int
    effects: Effects


def shots(project: Project, plan: dict, scenes: list, signals: dict, size: dict, hide: bool = True) -> list:
    wide = [widened(plan, s) for s in scenes]
    wholes = [w for w, _, _ in wide]
    if any(s["params"]["stabilize"]["method"] == "resolve" for s in scenes):
        info(RESOLVE_NOTE)
    # 測るのは CPU の仕事なので、並べて進める
    with ThreadPoolExecutor(threads()) as pool:
        fixes = list(pool.map(lambda w: measure_fix(project, w, signals[w["source"]]["proxy"]), wholes))
    hides = _hidden(project, wholes, signals) if hide else [None] * len(scenes)
    gone = erase.erase_all(project, wholes, size, [signals[w["source"]]["proxy"] for w in wholes]) if hide else [None] * len(scenes)
    return [Shot(s, *w, Effects(fix, found, scene_card(project, s, size, signals), away, overlay.captions(project, s, size)))
            for s, w, fix, found, away in zip(scenes, wide, fixes, hides, gone)]


def people(project: Project, whole: bool = False, only: list | None = None) -> dict:
    project.require("brief")
    plan, signals = project.plan(), load_signals(project)
    scenes = prepare(project, plan)
    if missing := set(only or ()) - {s["id"] for s in scenes}:
        raise SkillError(f"構成案に無い場面です: {'、'.join(map(str, sorted(missing)))}")
    scenes = [s for s in scenes if not only or s["id"] in only]
    if not any(s["params"]["blur"]["target"] != "off" for s in scenes):
        raise SkillError("人を探す場面がありません (blur.target がすべて off)")
    wide = [widened(plan, s)[0] for s in scenes]
    return blur.gallery(project, scenes, wide, _hidden(project, wide, signals), whole)


def report(rows: list) -> dict:
    scenes, wholes, effects = [s for s, _, _ in rows], [w for _, w, _ in rows], [e for _, _, e in rows]
    gone = erase.table(scenes, wholes, [e.gone for e in effects])
    return {**({"erased": gone} if any(e.gone for e in effects) else {}),
            "stabilized": stable_table(scenes, [e.fix for e in effects]), "blurred": blur.table(scenes, [e.hide for e in effects]),
            "map": map_table(scenes, [e.card for e in effects])}


def scene_card(project: Project, scene: dict, size: dict, signals: dict) -> dict | None:
    return overlay.card(project, scene, scene["track"], scene["map"], size, signals[scene["source"]]["proxy"]) if scene.get("map") else None


def map_table(scenes: list, cards: list) -> dict | None:
    rows = [{"scene": s["id"], "place": c["place"], "seconds": round(c["seconds"], 1)} for s, c in zip(scenes, cards) if c]
    return {"scenes": rows, "credit": track.MAPS[track.SOURCE]["credit"]} if rows else None


def widened(plan: dict, scene: dict) -> tuple:
    # 頭と終わりのつなぎが、重ならないようにする
    lap = min(round(plan["params"]["condense"]["dissolve_seconds"] * float(Fraction(scene["fps"])) / 2), scene["out"] // 2)
    before, after = handles(scene, lap)
    return with_handles(scene, before, after), before, after


def _hidden(project: Project, wide: list, signals: dict) -> list:
    todo = [w for w in wide if blur.wanted(w)]
    if not todo:
        return [None] * len(wide)
    with ThreadPoolExecutor(threads()) as pool:
        motions = list(pool.map(lambda w: motion_file(project, w, signals[w["source"]]["proxy"]), todo))
    found = iter(blur.hide_all(project, todo, motions))
    return [next(found) if blur.wanted(w) else None for w in wide]


def stable_table(scenes: list, fixes: list) -> list:
    return [{"scene": s["id"], "method": f["method"], "zoom": f["zoom"], "roll_before": f["before"],
             "roll_after": f["after"] if f["method"] == "auto" else None} for s, f in zip(scenes, fixes) if f]
