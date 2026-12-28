"""機能の宣言と、パラメーターの優先順。動画の種別による違いは、ここへ渡す値だけで表す。"""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from .util import SkillError, parse_time, read_json

STAGES = ("before", "resolve", "after")


@dataclass(frozen=True)
class Param:
    type: str  # number / integer / boolean / choice / ranges / path
    default: object
    help: str
    min: float | None = None
    max: float | None = None
    choices: tuple = ()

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
        raise AssertionError(self.type)


@dataclass(frozen=True)
class Operation:
    """1 つの編集作業。preview と sample は、本番の前に何で確かめるかの説明で、省けない。"""

    name: str
    summary: str
    stage: str
    params: dict = field(default_factory=dict)
    preview: str = ""
    sample: str = ""

    def __post_init__(self):
        if self.stage not in STAGES or not self.preview or not self.sample:
            raise AssertionError(f"機能の宣言が足りません: {self.name}")


def profiles_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "profiles"


def load_profile(name: str) -> dict:
    """同梱のプロファイルの名前か、利用者の JSON ファイルのパスを読む。"""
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
    """`--set audio.gate_db=20` を {"audio": {"gate_db": 20}} にする。"""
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


def resolve_params(registry: dict, *layers: dict) -> dict:
    """既定値に、前から順に層を重ねる。後の層が優先される。"""
    result = {op.name: {k: p.default for k, p in op.params.items()} for op in registry.values()}
    for layer in layers:
        for op_name, values in (layer or {}).items():
            if op_name not in registry:
                raise SkillError(f"知らない機能です: {op_name}。使えるもの: {', '.join(registry)}")
            if not isinstance(values, dict):
                raise SkillError(f"{op_name} の指定は、名前と値の組にしてください")
            spec = registry[op_name].params
            for name, value in values.items():
                if name not in spec:
                    raise SkillError(f"{op_name} に {name} はありません。使えるもの: {', '.join(spec)}")
                result[op_name][name] = spec[name].check(f"{op_name}.{name}", value)
    return result
