"""動画の種別による違いは、分岐ではなく、ここへ渡す値だけで表す。"""

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from .util import SkillError, parse_time, read_json

STAGES = ("before", "resolve", "after")


@dataclass(frozen=True)
class Param:
    type: str
    default: object
    help: str
    min: float | None = None
    max: float | None = None
    choices: tuple = ()
    whole: bool = False  # 完成品の全体で 1 つに決まる
    sampled: bool | None = None  # 全体で決まるものでも、見本でなら見比べられることがある

    def compares(self) -> bool:
        return not self.whole if self.sampled is None else self.sampled

    def check(self, name: str, value):
        if self.type == "boolean":
            if not isinstance(value, bool):
                raise SkillError(f"{name} は true か false で指定してください: {value!r}")
            return value
        if self.type in ("number", "integer"):
            kinds = (int,) if self.type == "integer" else (int, float)
            if isinstance(value, bool) or not isinstance(value, kinds):
                raise SkillError(f"{name} は{'整数' if self.type == 'integer' else '数値'}で指定してください: {value!r}")
            if not math.isfinite(value) or (self.min is not None and value < self.min) or (self.max is not None and value > self.max):
                raise SkillError(f"{name} は {self.min} から {self.max} の範囲で指定してください: {value!r}")
            return value
        if self.type == "choice":
            if value not in self.choices:
                raise SkillError(f"{name} は {', '.join(self.choices)} のどれかです: {value!r}")
            return value
        if self.type == "path":
            if value is not None and not isinstance(value, str):
                raise SkillError(f"{name} はパスで指定してください: {value!r}")
            return value
        if self.type == "ranges":
            if not isinstance(value, list):
                raise SkillError(f"{name} は [[開始, 終了], …] で指定してください: {value!r}")
            out = []
            for item in value:
                if not isinstance(item, (list, tuple)) or len(item) != 2:
                    raise SkillError(f"{name} は [[開始, 終了], …] で指定してください: {item!r}")
                a, b = parse_time(item[0]), parse_time(item[1])
                if a >= b:
                    raise SkillError(f"{name} の開始は終了より前にしてください: {item!r}")
                out.append([a, b])
            return out
        if self.type == "areas":
            if not isinstance(value, list):
                raise SkillError(f'{name} は [{{"points": [[時刻, 左, 上, 幅, 高さ], …]}}, …] で指定してください: {value!r}')
            return [_area(name, item) for item in value]
        if self.type == "drops":
            if not isinstance(value, list):
                raise SkillError(f'{name} は [{{"id": 番号, "why": 理由}}, …] で指定してください: {value!r}')
            return [_drop(name, item) for item in value]
        if self.type == "objects":
            if not isinstance(value, list):
                raise SkillError(f'{name} は [{{"area": [左, 上, 幅, 高さ], "samples": [{{"at": 時刻, "point": [横, 縦]}}]}}, …] で指定してください: {value!r}')
            return [_object(name, item) for item in value]
        if self.type == "captions":
            if not isinstance(value, list):
                raise SkillError(f'{name} は [{{"text": 文字, "from": 時刻, "to": 時刻}}, …] で指定してください: {value!r}')
            return [_caption(name, item) for item in value]
        raise AssertionError(self.type)


def _shares(name: str, values, count: int) -> list:
    if not isinstance(values, (list, tuple)) or len(values) != count or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1 for v in values):
        raise SkillError(f"{name} は、画面に対する 0 から 1 の割合を {count} つ並べてください: {values!r}")
    return list(values)


def _object(name: str, item) -> dict:
    """読み取れない指定を通すと、残したい物まで消すことがある。"""
    if not isinstance(item, dict) or set(item) - {"name", "area", "from", "to", "samples"} or "area" not in item or not item.get("samples"):
        raise SkillError(f"{name} の項目に書けるのは area (必須)、samples (必須)、name、from、to です: {item!r}")
    x, y, w, h = _shares(f"{name} の area", item["area"], 4)
    if not (w > 0 and h > 0 and x + w <= 1.001 and y + h <= 1.001):
        raise SkillError(f"{name} の area は、画面に収まる範囲にしてください: {item['area']!r}")
    samples = []
    if not isinstance(item["samples"], list):
        raise SkillError(f"{name} の samples は、並びで指定してください: {item['samples']!r}")
    for s in item["samples"]:
        if not isinstance(s, dict) or set(s) - {"source", "at", "point"} or not {"at", "point"} <= set(s):
            raise SkillError(f"{name} の samples に書けるのは at (必須)、point (必須)、source です: {s!r}")
        px, py = _shares(f"{name} の point", s["point"], 2)
        if not (x <= px <= x + w and y <= py <= y + h):
            raise SkillError(f"{name} の point は、area の中に置いてください: {s!r}")
        samples.append({"source": s.get("source"), "at": parse_time(s["at"]), "point": [px, py]})
    out = {"name": str(item.get("name") or "物"), "area": [x, y, w, h], "samples": samples}
    out |= {k: parse_time(item[k]) for k in ("from", "to") if item.get(k) is not None}
    if "from" in out and "to" in out and out["from"] >= out["to"]:
        raise SkillError(f"{name} の from は to より前にしてください: {item!r}")
    return out


def _drop(name: str, item) -> dict:
    """人を誤って外すと、顔が見えたまま公開される。後から見直せるように、理由を必ず残す。"""
    if not isinstance(item, dict) or set(item) - {"id", "why", "from", "to"} or not str(item.get("why") or "").strip():
        raise SkillError(f"{name} の項目に書けるのは id (必須)、why (必須)、from、to です: {item!r}")
    if not isinstance(item.get("id"), str) or not re.fullmatch(r"p\d+-\d{6}-\d+", item["id"]):
        raise SkillError(f"{name} の id は、`people` で示された p1234-453312-84 の形の番号にしてください: {item!r}")
    out = {"id": item["id"], "why": str(item["why"]).strip()} | {k: parse_time(item[k]) for k in ("from", "to") if item.get(k) is not None}
    if out.get("from", 0) >= out.get("to", math.inf):
        raise SkillError(f"{name} の from は to より前にしてください: {item!r}")
    return out


def _caption(name: str, item) -> dict:
    if not isinstance(item, dict) or set(item) != {"text", "from", "to"}:
        raise SkillError(f"{name} の項目には text、from、to の 3 つを書いてください: {item!r}")
    if not isinstance(item["text"], str) or not item["text"].strip():
        raise SkillError(f"{name} の text に、出す文字を書いてください: {item!r}")
    start, end = parse_time(item["from"]), parse_time(item["to"])
    if start >= end:
        raise SkillError(f"{name} の from は to より前にしてください: {item!r}")
    return {"text": item["text"].strip(), "from": start, "to": end}


def _area(name: str, item) -> dict:
    """隠したつもりの所が残らないように、読み取れない指定は断る。"""
    if not isinstance(item, dict) or set(item) - {"points", "from", "to"} or not isinstance(item.get("points"), list) or not item["points"]:
        raise SkillError(f"{name} の項目に書けるのは points (必須)、from、to です: {item!r}")
    points = []
    for p in item["points"]:
        if not isinstance(p, (list, tuple)) or len(p) != 5:
            raise SkillError(f"{name} の points は [時刻, 左, 上, 幅, 高さ] の並びにしてください: {p!r}")
        at, box = parse_time(p[0]), p[1:]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in box):
            raise SkillError(f"{name} の位置と大きさは数値にしてください: {p!r}")
        x, y, w, h = box
        if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 and 0 < h <= 1 and x + w <= 1.001 and y + h <= 1.001):
            raise SkillError(f"{name} の位置と大きさは、画面に収まる 0 から 1 の割合にしてください: {p!r}")
        points.append([at, x, y, w, h])
    times = [p[0] for p in points]
    if times != sorted(set(times)):
        raise SkillError(f"{name} の points は、重ならない時刻の順に並べてください: {item!r}")
    start, end = (parse_time(item[k]) if k in item else t for k, t in (("from", times[0]), ("to", times[-1])))
    if start > times[0] or end < times[-1] or start >= end:
        raise SkillError(f"{name} の from から to は、points の時刻をすべて含む、長さのある範囲にしてください。points が 1 つなら from と to が要ります: {item!r}")
    return {"points": points, "from": start, "to": end}


@dataclass(frozen=True)
class Operation:
    """preview と sample を省けないようにし、本番の前に確かめられない機能を作らせない。"""

    name: str
    summary: str
    stage: str
    params: dict = field(default_factory=dict)
    removed: dict = field(default_factory=dict)  # 前の版の構成案を使う人に、代わりを伝える
    preview: str = ""
    sample: str = ""

    def __post_init__(self):
        if self.stage not in STAGES or not self.preview or not self.sample:
            raise AssertionError(f"機能の宣言が足りません: {self.name}")


def profiles_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "profiles"


def load_profile(name: str) -> dict:
    bundled = profiles_dir() / f"{name}.json"
    path = Path(name).expanduser() if name.endswith(".json") or "/" in name else bundled
    if not path.is_file():
        known = ", ".join(sorted(p.stem for p in profiles_dir().glob("*.json")))
        raise SkillError(f"プロファイル {name} がありません。同梱のもの: {known}")
    data = read_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("params"), dict):
        raise SkillError(f"{path} には params が必要です")
    return data


def parse_set(items) -> dict:
    out: dict = {}
    for item in items or []:
        key, eq, raw = item.partition("=")
        op, dot, name = key.partition(".")
        if not (eq and dot and op and name):
            raise SkillError(f"--set は 機能.パラメーター=値 の形で指定してください: {item}")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        out.setdefault(op, {})[name] = value
    return out


def refused(registry: dict, change: dict, sample: bool = False) -> list:
    """黙って無視すると、効いたと誤解される。"""
    allowed = lambda p: p.compares() if sample else not p.whole
    return [f"{op}.{name}" for op, values in change.items() if op in registry and isinstance(values, dict)
            for name in values if name in registry[op].params and not allowed(registry[op].params[name])]


def resolve_params(registry: dict, *layers: dict) -> dict:
    result = {op.name: {k: p.default for k, p in op.params.items()} for op in registry.values()}
    for layer in layers:
        for op_name, values in (layer or {}).items():
            if op_name not in registry:
                raise SkillError(f"知らない機能です: {op_name}。使えるもの: {', '.join(registry)}")
            if not isinstance(values, dict):
                raise SkillError(f"{op_name} の指定は、名前と値の組にしてください")
            spec = registry[op_name].params
            for name, value in values.items():
                if name in registry[op_name].removed:
                    raise SkillError(f"{op_name}.{name} は無くなりました。{registry[op_name].removed[name]}")
                if name not in spec:
                    raise SkillError(f"{op_name} に {name} はありません。使えるもの: {', '.join(spec)}")
                result[op_name][name] = spec[name].check(f"{op_name}.{name}", value)
    return result
