"""並べたときに、結果が混ざったり、メモリーの上限を超えたりしないことを確かめる。"""

import signal
import subprocess
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from drs import check, erase, load, stills, video
from drs.util import OutOfMemory, SkillError, run

from .helpers import TempCase, ffmpeg


class RoomTest(unittest.TestCase):
    def most(self, sizes, limit):
        room, lock, now, peak, count = load.Room(limit), threading.Lock(), 0, 0, 0

        def one(size):
            nonlocal now, peak, count
            with room.take(size):
                with lock:
                    now, count = now + size, count + 1
                    peak = max(peak, now)
                time.sleep(0.01)
                with lock:
                    now -= size

        with ThreadPoolExecutor(6) as pool:
            list(pool.map(one, sizes))
        self.assertEqual(count, len(sizes))
        return peak

    def test_合計が上限を超えないように待つ(self):
        self.assertLessEqual(self.most([4, 3, 5, 2, 6, 1, 4, 3], 8), 8)

    def test_1つで上限を超える仕事も_終わる(self):
        self.assertEqual(self.most([20, 1, 1], 8), 20)

    def test_並んだ順に通す(self):
        room, order = load.Room(1), []

        def one(n):
            with room.take(1):
                order.append(n)

        with ThreadPoolExecutor(5) as pool:
            with room.take(1):
                for n in range(5):
                    pool.submit(one, n)
                    while len(room.queue) <= n:
                        time.sleep(0.001)
        self.assertEqual(order, list(range(5)))

    def test_長い区間でも_見込みのメモリーは増えない(self):
        box = {"width": 3840, "height": 2160}
        self.assertEqual(erase.memory_for(300, box), erase.memory_for(3000, box))
        self.assertLess(erase.memory_for(60, box), erase.memory_for(195, box))
        self.assertAlmostEqual(erase.memory_for(200, box) / 1e9, 6, delta=0.3)

    def test_GPUのメモリーが少なければ_1つずつ書き出す(self):
        with mock.patch.object(load, "gpu", return_value=True):
            for free, want in ((8e9, 2), (3e9, 1), (0, 1)):
                with mock.patch.object(load, "free_gpu", return_value=free):
                    self.assertEqual(load.renders(), want)
        with mock.patch.object(load, "gpu", return_value=False):
            self.assertEqual(load.renders(), 1)


class PicturesTest(unittest.TestCase):
    def made(self, count):
        return [SimpleNamespace(scene={"id": i, "file": {"path": "a.mp4"}, "first": 0, "end_frame": 30, "kind": "fast", "fps": "30", "out": 30}, whole=i, effects=None, before=2)
                for i in range(count)]

    def run_with(self, render, beside=2, count=6):
        with mock.patch.object(check, "render_scene", render), mock.patch.object(load, "renders", return_value=beside), mock.patch.object(check, "info"):
            return check.pictures(None, self.made(count), {})

    def test_並べて書き出しても_場面の順番は変わらない(self):
        def render(project, whole, *a, **k):
            time.sleep(0.02 * (3 - whole % 3))
            return Path(f"{whole}.mov")

        self.assertEqual(self.run_with(render), [(f"{i}.mov", 2, 32) for i in range(6)])

    def test_並べて失敗した場面は_1つずつやり直す(self):
        tried = []

        def render(project, whole, *a, beside, **k):
            tried.append((whole, beside))
            if whole in (1, 4) and beside == 2:
                raise OutOfMemory("out of memory")
            return Path(f"{whole}.mov")

        self.assertEqual([p[0] for p in self.run_with(render)], [f"{i}.mov" for i in range(6)])
        self.assertEqual(tried[-2:], [(1, 1), (4, 1)])

    def test_メモリー不足のほかで失敗すれば_始めていない場面を取り消して止まる(self):
        started = []

        def render(project, whole, *a, **k):
            started.append(whole)
            if whole == 1:
                raise SkillError("No space left on device")
            time.sleep(0.1)
            return Path(f"{whole}.mov")

        for beside in (1, 2):
            started.clear()
            with self.assertRaisesRegex(SkillError, "No space left"):
                self.run_with(render, beside, 12)
            self.assertLess(len(started), 6)

    def test_1つずつでもメモリーが足りなければ_止まる(self):
        def render(project, whole, *a, **k):
            raise OutOfMemory("out of memory")

        for beside in (1, 2):
            with self.assertRaises(OutOfMemory):
                self.run_with(render, beside, 2)

    def test_メモリー不足は_あとに長いエラーが続いても見分ける(self):
        for text, kind in (("CreateInputBuffer failed: out of memory (10)", OutOfMemory), ("Cannot allocate memory", OutOfMemory), ("No space left on device", SkillError)):
            with self.assertRaises(SkillError) as got:
                run(["sh", "-c", f"echo '{text}' >&2; head -c 5000 /dev/zero | tr '\\0' x >&2; exit 1"])
            self.assertIs(type(got.exception), kind)

    def test_nvidia_smiが無ければ_1つずつ進める(self):
        with mock.patch.object(load, "gpu", return_value=True), mock.patch.dict("os.environ", {"PATH": "/nonexistent"}):
            self.assertEqual(load.renders(), 1)


class CrewTest(unittest.TestCase):
    """場面を並べ、その中の区間も並べたときに、止めたあとで次の区間が始まらないことを確かめる。"""

    def erase(self, inside, scenes=3, spans=8, limit=1e12):
        started, lock = [], threading.Lock()

        def erased(project, scene, output, video, crew):
            def fill(n):
                with crew.look():
                    pass
                with crew.take(1):
                    with lock:
                        started.append((scene, n))
                    inside(scene, n)

            return crew.run(fill, range(spans))

        with (mock.patch.object(erase, "erased", erased), mock.patch.object(erase, "seconds_for_all", return_value=0),
              mock.patch.object(load, "free_memory", return_value=limit * 2)):
            try:
                return erase.erase_all(None, list(range(scenes)), {}, [None] * scenes), started
            except BaseException as e:
                return e, started

    def test_どの場面のどの区間も_1回ずつ進める(self):
        out, started = self.erase(lambda scene, n: None)
        self.assertEqual((len(out), sorted(started)), (3, [(s, n) for s in range(3) for n in range(8)]))

    def test_1つの区間が失敗したら_ほかの場面の区間も始めず_もとの失敗を伝える(self):
        for limit in (1e12, 1):
            begun, before = [], []

            def inside(scene, n):
                begun.append((scene, n))
                time.sleep(0.05)
                if (scene, n) == (0, 1):
                    before.append(len(begun))
                    raise SkillError("No space left on device")

            with self.subTest(limit=limit):
                error, started = self.erase(inside, limit=limit)
                self.assertIsInstance(error, SkillError)
                self.assertIn("No space left", str(error))
                # 失敗と同時に、すでに始まりかけていた分だけは進む
                self.assertLessEqual(len(started) - before[0], 2)

    def test_中断したら_動いている区間のほかは始めない(self):
        first = threading.Event()

        def inside(scene, n):
            if not first.is_set():
                first.set()
                threading.Timer(0.1, signal.pthread_kill, [threading.main_thread().ident, signal.SIGINT]).start()
            time.sleep(0.3)

        old = signal.signal(signal.SIGINT, signal.default_int_handler)
        self.addCleanup(signal.signal, signal.SIGINT, old)
        error, started = self.erase(inside)
        self.assertIsInstance(error, KeyboardInterrupt)
        self.assertLessEqual(len(started), 3)


class SmallTest(TempCase):
    def light(self, file):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(file), "-vf", "scale=1:1:flags=area", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                             capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.uint8).astype(int)

    def test_小さい映像の_どのコマも元と同じ時刻にある(self):
        whole = self.tmp / "scene.mov"
        ffmpeg("-f", "lavfi", "-i", "color=black:s=1920x1080:r=30000/1001:d=3,format=gray,geq=lum='20+mod(N\\,20)*10',format=yuv420p", "-c:v", "libx264", "-preset", "ultrafast",
               "-crf", "4", whole)
        with mock.patch.object(video, "gpu", return_value=False), mock.patch.object(video, "gpu_reads", return_value=False):
            made = video.small(whole)
        self.assertEqual(made.name, "scene.small.mp4")
        # 隣のコマとは 10 以上違う。同じコマでも、圧縮と JPEG の丸めで 3 ほど違うことがある
        self.assertLessEqual(np.abs(self.light(made) - self.light(whole)).max(), 5)
        times = [(n - 0.5) * 1001 / 30000 for n in (1, 2, 30, 31, 77)]
        folder = self.tmp / "shots"
        folder.mkdir()
        a, b = ([self.light(f)[0] for f in stills.grab([(v, t) for t in times], folder)] for v in (made, whole))
        self.assertLessEqual(max(abs(x - y) for x, y in zip(a, b)), 5)
        self.assertEqual(len(set(a)), 5)

    def test_細かい模様が_つぶれずに残る(self):
        """つぶれると、隠れていない顔まで、ぼかしたように見える。"""
        whole = self.tmp / "scene.mov"
        ffmpeg("-f", "lavfi", "-i", "nullsrc=s=1920x1080:r=30:d=1,format=gray,geq=lum='128+60*sin(X/3+N/2)*sin(Y/3)',format=yuv420p", "-c:v", "libx264", "-preset", "ultrafast",
               "-crf", "4", whole)
        with mock.patch.object(video, "gpu", return_value=False), mock.patch.object(video, "gpu_reads", return_value=False):
            made = video.small(whole)
        folder = self.tmp / "shots"
        folder.mkdir()
        rough = []
        for v in (made, whole):
            [file] = stills.grab([(v, 0.5)], folder)
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(file), "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
            rough.append(np.frombuffer(raw, np.uint8).astype(float).std())
        self.assertGreater(rough[0], 0.9 * rough[1])

    def test_作りかけの小さい映像を_失敗しても残さない(self):
        bad = self.tmp / "scene.mov"
        bad.write_bytes(b"broken")

        def half(cmd, **k):
            Path(cmd[-1]).write_bytes(b"half")
            raise SkillError("止めた")

        with mock.patch.object(video, "gpu", return_value=False), mock.patch.object(video, "gpu_reads", return_value=False), mock.patch.object(video, "run", half):
            with self.assertRaisesRegex(SkillError, "止めた"):
                video.small(bad)
        self.assertEqual([f.name for f in self.tmp.glob("*scene*")], ["scene.mov"])
