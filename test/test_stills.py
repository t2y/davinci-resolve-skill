"""コマが 1 つずれると、ぼかしの無い所を見て、隠れていると判断することになる。"""

import subprocess
from unittest import mock

import numpy as np
from drs import stills
from drs.util import private_dir

from .helpers import TempCase, ffmpeg


class GrabTest(TempCase):
    def setUp(self):
        super().setUp()
        self.video = self.tmp / "count.mp4"
        # コマの番号が、明るさから分かる動画
        ffmpeg("-f", "lavfi", "-i", "color=black:s=320x180:r=30000/1001:d=8,format=gray,geq=lum='16+mod(N\\,50)*4',format=yuv420p", "-c:v", "libx264", "-g", "250",
               "-crf", "4", self.video)

    def light(self, file):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(file), "-vf", "scale=1:1:flags=area", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                             capture_output=True, check=True).stdout
        return int(np.frombuffer(raw, np.uint8)[0])

    def test_まとめて取り出しても_1枚ずつと同じコマになる(self):
        fps = 30000 / 1001
        numbers = [200, 0, 7, 8, 31, 130, 131, 7]
        items = [(self.video, max(0, (n - 0.5) / fps)) for n in numbers]
        files = stills.grab(items, private_dir(self.tmp / "shots"), 160)
        self.assertEqual(len(files), len(numbers))
        got = [self.light(f) for f in files]
        order = sorted(set(n % 50 for n in numbers))
        by_light = {n: got[numbers.index(k)] for n in order for k in numbers if k % 50 == n}
        self.assertEqual(sorted(by_light.values()), [by_light[n] for n in order])
        self.assertEqual(got[2], got[7])
        self.assertEqual(len(list((self.tmp / "shots").iterdir())), len(numbers))

    def test_近い時刻は_1回の読み込みにまとめる(self):
        groups = stills._groups([(self.video, t / 10) for t in range(50)] + [(self.video, 100.0), ("b.mp4", 1.0)])
        self.assertEqual(sorted(len(g["ids"]) for g in groups), [1, 1, 50])

    def test_同じ時刻を2度求められても_1枚ずつの取り出しに戻らない(self):
        items = [(self.video, t) for t in (1.0, 1.0, 1.5, 1.5, 2.0)]
        with mock.patch.object(stills, "run", wraps=stills.run) as used:
            files = stills.grab(items, private_dir(self.tmp / "shots"), 160)
        self.assertEqual(sum("-ss" in c.args[0] for c in used.call_args_list), 1)
        light = [self.light(f) for f in files]
        self.assertEqual((light[0], light[2]), (light[1], light[3]))
        self.assertLess(light[0], light[2])
