import json
import re
import unittest

from drs.ops import REGISTRY
from drs.params import load_profile, parse_set, profiles_dir, refused, resolve_params
from drs.util import SkillError

from .helpers import SCRIPTS, SKILL, TempCase


class ParamsTest(TempCase):
    def test_後の層が優先される(self):
        layers = [{"audio": {"gate_db": 1, "pan": 0.1}}, {"audio": {"gate_db": 2}}, {"audio": {"gate_db": 3}}]
        got = resolve_params(REGISTRY, *layers)["audio"]
        self.assertEqual((got["gate_db"], got["pan"], got["ambience_db"]), (3, 0.1, -45))

    def test_知らない名前と範囲外の値で止まる(self):
        cases = {
            "知らない機能": {"nothing": {}},
            "知らないパラメーター": {"audio": {"nothing": 1}},
            "範囲外": {"audio": {"gate_db": 99}},
            "数でない値": {"audio": {"gate_db": float("nan")}},
            "型違い": {"audio": {"gate_db": "20"}},
            "真偽値を数値に使う": {"audio": {"gate_db": True}},
            "選択肢に無い": {"audio": {"normal": "loud"}},
            "逆順の時間": {"audio": {"mute": [[5, 3]]}},
        }
        for name, layer in cases.items():
            with self.subTest(name), self.assertRaises(SkillError):
                resolve_params(REGISTRY, layer)

    def test_無くなった設定は_代わりを示して止まる(self):
        with self.assertRaisesRegex(SkillError, "denoise は無くなりました.*voice_isolation"):
            resolve_params(REGISTRY, {"audio": {"denoise": 12}})

    def test_setの指定を読む(self):
        self.assertEqual(parse_set(["audio.gate_db=20", "audio.normal=voice", "audio.level_voices=false"]),
                         {"audio": {"gate_db": 20, "normal": "voice", "level_voices": False}})
        with self.assertRaises(SkillError):
            parse_set(["gate_db=20"])

    def test_同梱のプロファイルはすべて正しい(self):
        for path in profiles_dir().glob("*.json"):
            with self.subTest(path.stem):
                resolve_params(REGISTRY, load_profile(path.stem)["params"])

    def test_利用者のプロファイルを使える(self):
        mine = self.tmp / "mine.json"
        mine.write_text(json.dumps({"params": {"audio": {"pan": 0.5}}}))
        self.assertEqual(load_profile(str(mine))["params"]["audio"]["pan"], 0.5)

    def test_コードにプロファイルの名前が無い(self):
        names = {p.stem for p in profiles_dir().glob("*.json")} - {"default"}
        for path in [*SCRIPTS.rglob("*.py"), SCRIPTS / "resolve-skill"]:
            for name in names:
                self.assertNotIn(name, path.read_text(encoding="utf-8"), f"{path.name} が {name} で分岐しています")

    def test_文書と宣言のパラメーターが一致する(self):
        text = (SKILL / "references" / "edit-plan.md").read_text(encoding="utf-8")
        for op in REGISTRY.values():
            section = re.search(rf"^## `{op.name}`.*?(?=^## |\Z)", text, re.M | re.S)
            self.assertIsNotNone(section, op.name)
            documented = dict(re.findall(r"^\| `(\w+)` \| ([^|]*) \|", section.group(0), re.M))
            declared = {k: json.dumps(p.default, ensure_ascii=False) for k, p in op.params.items()}
            self.assertEqual({k: v.strip().strip("`") for k, v in documented.items()}, declared, op.name)
            whole = {k for k, p in op.params.items() if p.whole}
            marked = declared.keys() if "どれも全体に対する設定" in section.group(0) else set(re.findall(r"^\| `(\w+)` \|.*（全体） \|$", section.group(0), re.M))
            self.assertEqual(marked, whole, op.name)

    def test_全体で決まるものは_場面でも見本でも断る(self):
        change = {"condense": {"max_speed": 4}, "audio": {"music": "a", "gate_db": 20}, "map": {"track": "a.gpx", "width": 0.4, "place": "top-left"}, "blur": {}}
        self.assertEqual(refused(REGISTRY, change), ["condense.max_speed", "audio.music", "map.track", "map.width"])
        # 地図の幅は、場面ごとには変えられないが、見本では見比べられる
        self.assertEqual(refused(REGISTRY, change, sample=True), ["condense.max_speed", "audio.music", "map.track"])


if __name__ == "__main__":
    unittest.main()
