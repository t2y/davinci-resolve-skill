"""要望書と構成案の形式を検査する。"""

import math

from .ops import REGISTRY
from .ops.condense import fill_speeds
from .params import load_profile, resolve_params
from .util import SkillError, parse_time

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
    return {k: None for k in BRIEF_FIELDS} | {"notes": ""}


def check_brief(brief: dict) -> dict:
    missing = [f"{k} ({label})" for k, label in BRIEF_FIELDS.items() if brief.get(k) in (None, "")]
    if missing:
        raise SkillError("要望書に決まっていない項目があります: " + "、".join(missing))
    seconds = brief["target_seconds"]
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 < seconds < math.inf:
        raise SkillError("target_seconds は 0 より大きい秒数にしてください")
    return brief


def check_areas(where: str, params: dict, start: float, end: float) -> None:
    """外れた指定を黙って無視すると、隠したつもりの物が写る。"""
    for area in params["blur"]["add"]:
        if area["points"][0][0] < start or area["points"][-1][0] > end:
            raise SkillError(f"{where}の blur.add の時刻が、場面の外です。素材の中の時刻で指定してください: {area['points']}")


def check_plan(plan: dict, sources: list) -> dict:
    """構成案を検査し、時刻を秒に、速さを数値に、パラメーターを確定値に直して返す。"""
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
        if "condense" in chosen or {"target_lufs", "music", "music_fade"} & set(chosen.get("audio") or {}):
            raise SkillError(f"{where}の condense と audio の target_lufs、music、music_fade は、全体に対する設定です。構成案の一番上の params に書いてください")
        for name in ("mute", "restore"):
            for a, b in ((raw.get("params") or {}).get("audio") or {}).get(name, []):
                # 外れた指定を黙って無視すると、消したつもりの声が残る
                if parse_time(b) <= start or parse_time(a) >= end:
                    raise SkillError(f"{where}の audio.{name} の {a} から {b} は、場面の外です。素材の中の時刻で指定してください")
        check_areas(where, params, start, end)
        scenes.append({"id": sid, "source": raw["source"], "start": start, "end": min(end, limit), "kind": kind,
                       "speed": speed, "params": params, "reason": raw.get("reason", "")})
    fill_speeds(scenes, base["condense"]["target_seconds"], base["condense"]["max_speed"])
    total = sum((s["end"] - s["start"]) / s["speed"] for s in scenes)
    return {"title": plan.get("title") or "untitled", "profile": plan.get("profile") or "default",
            "params": base, "scenes": scenes, "seconds": total}
