"""手元にある実際の動画で確かめる。`mise run test` と CI では動かない。"""

import random
import subprocess
import time
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np
from drs import stills
from drs.media import probe

from ..helpers import TempCase
from . import data


def setUpModule():
    # 飛ばすと、何も確かめていないのに合格に見える
    data.clips()


class LocalTest(TempCase):
    def test_確認用の画像を_ずれずにまとめて取り出す(self):
        for clip in data.clips():
            with self.subTest(clip["name"]):
                info = probe(clip["file"])
                pick, fps = random.Random(1), float(Fraction(info["fps"]))
                times = [pick.uniform(0, info["duration"] - 1) for _ in range(98)]
                # 同じコマに当たる組を、必ず入れる
                times += [20.4 / fps, 20.6 / fps]
                folder = self.tmp / clip["name"]
                folder.mkdir()
                begin = time.monotonic()
                with mock.patch.object(stills, "info") as told:
                    files = stills.grab([(clip["file"], t) for t in times], folder)
                seconds = time.monotonic() - begin
                self.assertFalse([c for c in told.call_args_list if "1 枚ずつ" in c.args[0]])
                for i in pick.sample(range(100), 6):
                    here, *beside = (_like(files[i], clip["file"], max(0, times[i] + d / fps)) for d in (0, -1, 1))
                    self.assertGreaterEqual(here, max(beside) - 1e-3, times[i])
                data.record("stills", clip["name"], 枚数=100, 秒=round(seconds, 1))


def _gray(*source):
    raw = subprocess.run(["ffmpeg", "-v", "error", *source, "-frames:v", "1", "-vf", "scale=320:180,format=gray", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).astype(float)


def _like(image: Path, video: Path, at: float) -> float:
    return np.corrcoef(_gray("-i", str(image)), _gray("-ss", f"{at:.6f}", "-i", str(video)))[0, 1]
