import math
from pathlib import Path

from .ops import REGISTRY
from .ops.condense import fill_speeds
from .params import load_profile, refused, resolve_params
from .util import SkillError, hms, parse_time

BRIEF_FIELDS = {
    "purpose": "目的と、見る人",
    "target_seconds": "目標の長さ (秒)",
    "must_have": "必ず入れたい所",
    "avoid": "避けたい所",
    "mood": "雰囲気とテンポ",
    "sound": "音の残し方",
    "privacy": "隠すもの",
    "publish_to": "公開先",
}


def empty_brief() -> dict:
    return {k: None for k in BRIEF_FIELDS} | {"highlights": [], "notes": ""}


def find_source(sources: list, name) -> dict:
    want = str(name).strip().casefold()
    names = lambda s: {s["id"].casefold(), Path(s["path"]).name.casefold(), Path(s["path"]).stem.casefold()}
    found = [s for s in sources if want in names(s)]
    if len(found) == 1:
        return found[0]
    known = "、".join(f"{s['id']} ({Path(s['path']).name})" for s in found or sources)
    raise SkillError(f"{name} に当てはまる素材が 2 本以上あります。番号で指定してください: {known}" if found else f"{name} という素材はありません。使えるもの: {known}")


def highlights(brief: dict, sources: list) -> list:
    out = []
    for item in brief.get("highlights") or []:
        if not isinstance(item, dict) or set(item) - {"file", "from", "to", "name"} or not {"file", "from", "to"} <= set(item):
            raise SkillError(f"highlights の項目には file、from、to が要ります。書けるのは、ほかに name だけです: {item!r}")
        source, start, end = find_source(sources, item["file"]), parse_time(item["from"]), parse_time(item["to"])
        if start >= end or end > source["duration"] + 0.5:
            raise SkillError(f"highlights の {item['from']} から {item['to']} は、{Path(source['path']).name} の長さ {hms(source['duration'])} に合いません")
        out.append({"source": source["id"], "file": Path(source["path"]).name, "start": start, "end": min(end, source["duration"]),
                    "name": str(item.get("name") or "").strip()})
    return out


def check_highlights(wanted: list, scenes: list, sources: list) -> None:
    """構成案の手直しで外れても、気付けるようにする。"""
    lengths, lost = {s["id"]: s["duration"] for s in sources}, []
    for h in wanted:
        # 場面は 1 秒ごとに区切るので、素材の終わりの 1 秒に満たない分は入らないことがある
        at, end = h["start"], min(h["end"], math.floor(lengths[h["source"]]))
        for a, b in sorted((s["start"], s["end"]) for s in scenes if s["source"] == h["source"] and s["kind"] == "normal"):
            if a > at + 0.05 and at < end:
                lost.append((h, at, min(a, end)))
            at = max(at, b)
        if at < end - 0.05:
            lost.append((h, at, end))
    if lost:
        parts = "、".join(f"{h['file']}{' ' + h['name'] if h['name'] else ''} の {hms(a)} から {hms(b)}" for h, a, b in lost)
        raise SkillError(f"早送りにしないと決めた区間が、等速の場面に入っていません: {parts}。"
                         "その区間を含む場面を normal にするか、利用者に確かめてから brief.json の highlights を直してください")


def check_brief(brief: dict) -> dict:
    missing = [f"{k} ({label})" for k, label in BRIEF_FIELDS.items() if brief.get(k) in (None, "")]
    if missing:
        raise SkillError("要望書に決まっていない項目があります: " + "、".join(missing))
    if not isinstance(brief.get("highlights") or [], list):
        raise SkillError('highlights は [{"file": "A.mp4", "from": "1:30", "to": "3:45", "name": "山頂"}] の形にしてください')
    seconds = brief["target_seconds"]
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 < seconds < math.inf:
        raise SkillError("target_seconds は 0 より大きい秒数にしてください")
    return brief


def check_areas(where: str, params: dict, start: float, end: float) -> None:
    """外れた指定を黙って無視すると、隠したつもりの物が写る。"""
    if params["blur"]["drop"] and params["blur"]["target"] == "off":
        raise SkillError(f"{where}では人を探さないので (blur.target が off)、blur.drop で外す所がありません")
    for area in params["blur"]["add"]:
        if area["points"][0][0] < start or area["points"][-1][0] > end:
            raise SkillError(f"{where}の blur.add の時刻が、場面の外です。素材の中の時刻で指定してください: {area['points']}")


def check_captions(where: str, params: dict, start: float, end: float) -> None:
    for line in params["caption"]["lines"]:
        if line["from"] < start or line["to"] > end:
            raise SkillError(f"{where}の caption.lines の時刻が、場面の外です。素材の中の時刻で指定してください: {line['text']}")


def check_objects(where: str, params: dict, sources: list, source=None, start: float = 0, end: float = math.inf) -> None:
    """手本の素材を番号にそろえ、使えない指定を、時間のかかる処理の前に断る。"""
    for o in params["erase"]["objects"]:
        if o.get("from", start) >= end or o.get("to", end) <= start:
            raise SkillError(f"{where}の erase.objects の時刻が、場面の外です。素材の中の時刻で指定してください: {o['name']}")
        for s in o["samples"]:
            if s["source"] is None and source is None and len(sources) > 1:
                raise SkillError(f"{where}の erase.objects の samples に、手本を取る素材を source で書いてください: {o['name']}")
            found = find_source(sources, s["source"] or source or sources[0]["id"])
            if s["at"] >= found["duration"]:
                raise SkillError(f"{where}の erase.objects の手本の時刻が、素材の長さ {hms(found['duration'])} を超えています: {o['name']}")
            s["source"] = found["id"]


def check_plan(plan: dict, sources: list, wanted: list = ()) -> dict:
    if not isinstance(plan, dict) or not isinstance(plan.get("scenes"), list) or not plan["scenes"]:
        raise SkillError("構成案に scenes がありません")
    unknown = set(plan) - {"title", "profile", "params", "scenes"}
    if unknown:
        raise SkillError(f"構成案に知らない項目があります: {', '.join(sorted(unknown))}")
    by_id = {s["id"]: s for s in sources}
    profile = load_profile(plan.get("profile") or "default")
    layers = [profile["params"], plan.get("params") or {}]
    base = resolve_params(REGISTRY, *layers)
    if base["blur"]["add"]:
        raise SkillError("blur.add は、その場面の params に書いてください。全体に書くと、どの素材の時刻か決まりません")
    if base["blur"]["drop"]:
        raise SkillError("blur.drop は、その場面の params に書いてください。番号は場面ごとに決まります")
    if base["caption"]["lines"]:
        raise SkillError("caption.lines は、その場面の params に書いてください。全体に書くと、どの素材の時刻か決まりません")
    if base["erase"]["keep"]:
        raise SkillError("erase.keep は、その場面の params に書いてください。全体に書くと、どの素材の時刻か決まりません")
    if any("from" in o or "to" in o for o in base["erase"]["objects"]):
        raise SkillError("erase.objects の from と to は、その場面の params に書いてください。全体に書くと、どの素材の時刻か決まりません")
    check_objects("全体", base, sources)
    scenes, seen = [], set()
    for i, raw in enumerate(plan["scenes"], 1):
        where = f"{i} 番目の場面"
        extra = set(raw) - {"id", "source", "start", "end", "kind", "speed", "params", "reason"}
        if extra:
            raise SkillError(f"{where}に知らない項目があります: {', '.join(sorted(extra))}")
        sid = raw.get("id")
        if not isinstance(sid, int) or isinstance(sid, bool) or sid in seen:
            raise SkillError(f"{where}の id は、重ならない整数にしてください: {sid!r}")
        seen.add(sid)
        where = f"場面 {sid}"
        if raw.get("source") not in by_id:
            raise SkillError(f"{where}の素材がありません: {raw.get('source')!r}")
        if "start" not in raw or "end" not in raw:
            raise SkillError(f"{where}に start と end が要ります")
        start, end, limit = parse_time(raw["start"]), parse_time(raw["end"]), by_id[raw["source"]]["duration"]
        if start >= end:
            raise SkillError(f"{where}の開始が終了より後です: {raw['start']} から {raw['end']}")
        if end > limit + 0.5:
            raise SkillError(f"{where}の終了 {end:.1f} 秒は、素材の長さ {limit:.1f} 秒を超えています")
        kind = raw.get("kind", "normal")
        if kind not in ("normal", "fast"):
            raise SkillError(f"{where}の kind は normal か fast です: {kind!r}")
        speed = raw.get("speed", 1 if kind == "normal" else "auto")
        if kind == "normal" and speed != 1:
            raise SkillError(f"{where}は normal なので speed は 1 です。早送りは kind を fast にしてください")
        if speed != "auto" and (isinstance(speed, bool) or not isinstance(speed, (int, float)) or not 1 <= speed <= 100):
            raise SkillError(f"{where}の speed は 1 から 100 か auto です: {speed!r}")
        params = resolve_params(REGISTRY, *layers, raw.get("params") or {})
        chosen = raw.get("params") or {}
        if whole := refused(REGISTRY, chosen):
            raise SkillError(f"{where}の {'、'.join(whole)} は、全体に対する設定です。構成案の一番上の params に書いてください")
        for op, name in (("audio", "mute"), ("audio", "restore"), ("erase", "keep")):
            for a, b in (chosen.get(op) or {}).get(name, []):
                # 外れた指定を黙って無視すると、消したつもりの声が残る
                if parse_time(b) <= start or parse_time(a) >= end:
                    raise SkillError(f"{where}の {op}.{name} の {a} から {b} は、場面の外です。素材の中の時刻で指定してください")
        check_areas(where, params, start, end)
        check_captions(where, params, start, end)
        check_objects(where, params, sources, raw["source"], start, end)
        scenes.append({"id": sid, "source": raw["source"], "start": start, "end": min(end, limit), "kind": kind,
                       "speed": speed, "params": params, "reason": raw.get("reason", "")})
    check_highlights(wanted, scenes, sources)
    fill_speeds(scenes, base["condense"]["target_seconds"], base["condense"]["max_speed"])
    total = sum((s["end"] - s["start"]) / s["speed"] for s in scenes)
    return {"title": plan.get("title") or "untitled", "profile": plan.get("profile") or "default",
            "params": base, "scenes": scenes, "seconds": total}
