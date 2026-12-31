import os
import re
import unittest
from unittest import mock

from . import parallel
from .helpers import ROOT
from .local import data
from .parallel import cases, part_of, width


class PartTest(unittest.TestCase):
    def test_組を合わせると_重なりも漏れも無く全件になる(self):
        found = [c.id() for c in cases(unittest.defaultTestLoader.discover(str(ROOT / "test"), top_level_dir=str(ROOT)))]
        for total in (1, 2, 7, 8):
            parts = [part_of(found, f"{i}/{total}") for i in range(1, total + 1)]
            self.assertEqual(sorted(n for p in parts for n in p), sorted(found))
        for wrong in ("0/4", "5/4"):
            with self.assertRaises(ValueError):
                part_of(found, wrong)

    def test_長いテストがあっても_組の時間がそろう(self):
        names = [f"t{i:02d}" for i in range(20)]
        times = {"t03": 40, "t04": 38, "t05": 20, "t06": 20}
        with mock.patch.object(parallel, "known", return_value=times):
            sums = [sum(times.get(n, parallel.USUAL) for n in part_of(names, f"{i}/4")) for i in range(1, 5)]
        self.assertLessEqual(max(sums), 40)

    def test_CIは_すべての組を流す(self):
        text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        parts = [int(n) for n in re.search(r"part: \[([\d, ]+)\]", text).group(1).split(",")]
        [total] = re.findall(r"--part \$\{\{ matrix\.part \}\}/(\d+)", text)
        self.assertEqual(parts, list(range(1, int(total) + 1)))

    def test_Resolveと手元の動画を使うテストは_CIに混ざらない(self):
        found = [c.id() for c in cases(unittest.defaultTestLoader.discover(str(ROOT / "test"), top_level_dir=str(ROOT)))]
        self.assertFalse([n for n in found if ".e2e." in n or ".local." in n])
        text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertNotRegex(text, r"mise run (e2e|local)|test/(e2e|local)|DRS_LOCAL_DATA")

    def test_手元のデータは_無いときとリポジトリの中にあるときに断る(self):
        for where in ("", str(ROOT), str(ROOT / "test"), "/nonexistent"):
            with mock.patch.dict(os.environ, {"DRS_LOCAL_DATA": where}), self.assertRaises(data.NoData):
                data.clips()

    def test_CPUが少なければ_CPUの数だけ並べる(self):
        self.assertEqual([width(n) for n in (1, 2, 4, 6, 12, 20)], [1, 2, 4, 4, 8, 12])
