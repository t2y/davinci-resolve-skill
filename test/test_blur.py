"""ぼかし。モデルの代わりに、動く四角の位置を検出の結果として渡し、画素が隠れることを確かめる。"""

import io
import json
import os
import subprocess
import unittest
import zipfile
from contextlib import redirect_stdout
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np
from drs import analyze, blur, build, cli, editplan, environment, motion, people, video
from drs.media import probe
from drs.ops import REGISTRY
from drs.params import resolve_params
from drs.project import Project
from drs.util import SkillError, write_json

from .helpers import SCRIPTS, TOOL_PYTHON, TempCase, ffmpeg, source

RATIO = 9 / 16
STILL = np.zeros((400, 3))


def person(x, y=0.2, h=0.3, score=0.9, head=True):
    """中心が x の、立っている人の検出。"""
    w = h / 3
    return [x - w / 2, y, w, h, score, [x, y + h * 0.08, h * 0.08] if head else None]


class RegionTest(TempCase):
    def regions(self, frames, count, steps=STILL, **extra):
        path = self.tmp / "motion.npz"
        np.savez(path, steps=np.asarray(steps, float))
        job = {"frames": frames, "count": count, "indexes": list(range(count)), "motion": str(path), "offset": 0, "ratio": RATIO, "every": 3, "hold": 8,
               "patience": 30, "target": "head", "margin": 0, "add": [], **extra}
        found = people.regions(job)
        return dict(found["areas"]), found["people"]

    def covers(self, areas, x, y):
        return any(((x - a[0]) / a[2]) ** 2 + ((y - a[1]) / a[3]) ** 2 <= 1 for a in areas)

    def test_検出の間のコマも_動く頭を隠す(self):
        at = lambda i: 0.2 + 0.006 * i
        areas, _ = self.regions([[i, [person(at(i))]] for i in range(0, 60, 3)], 58)
        for i in range(58):
            self.assertTrue(self.covers(areas[i], at(i), 0.2 + 0.3 * 0.08), i)

    def test_見失っている間も隠す(self):
        frames = [[i, [] if 20 < i < 36 else [person(0.5)]] for i in range(0, 60, 3)]
        areas, notes = self.regions(frames, 58)
        self.assertTrue(all(self.covers(areas[i], 0.5, 0.224) for i in range(58)))
        self.assertEqual((len(notes), notes[0]["reasons"]), (1, ["途中で見失った"]))

    def test_カメラが動いても_見失った人の位置を追う(self):
        steps = np.tile([0.004, 0.0, 0.0], (60, 1))
        at = lambda i: 0.3 + 0.004 * i
        frames = [[i, [] if 9 < i < 33 else [person(at(i))]] for i in range(0, 60, 3)]
        areas, _ = self.regions(frames, 58, steps)
        self.assertTrue(all(self.covers(areas[i], at(i), 0.224) for i in range(58)))

    def test_去った人と_あとで現れた別の人をつながない(self):
        frames = [[i, [person(0.8, h=0.5)] if i < 12 else [person(0.3, h=0.1)] if i >= 30 else []] for i in range(0, 60, 3)]
        areas, notes = self.regions(frames, 58)
        self.assertEqual(len(notes), 2)
        self.assertEqual(areas[21], [])

    def test_頭の場所が分からない人は_上の部分を幅いっぱいに隠す(self):
        areas, _ = self.regions([[0, [person(0.5, head=False)]]], 1)
        self.assertTrue(all(self.covers(areas[0], x, 0.25) for x in (0.46, 0.5, 0.54)))

    def test_範囲の指定で_大きさが変わる(self):
        size = {}
        for target in ("face", "head", "body"):
            areas, _ = self.regions([[0, [person(0.5)]]], 1, target=target)
            size[target] = areas[0][0][2] * areas[0][0][3]
        self.assertLess(size["face"], size["head"])
        self.assertLess(size["head"], size["body"])

    def test_切れた枠は_同じ人にまとめ_重なる別の人は残す(self):
        whole, cut = person(0.5, h=0.4), person(0.5, y=0.35, h=0.2, score=0.95, head=False)
        cut[2], cut[0] = whole[2], whole[0]
        self.assertEqual(people.merge([cut, whole]), [whole])
        group = [0.3, 0.15, 0.5, 0.3, 0.6, None]
        self.assertEqual(people.merge([group, whole]), [whole])
        behind = person(0.54, y=0.22, h=0.2)
        self.assertEqual(len(people.merge([whole, behind])), 2)
        apart = person(0.75, head=False)
        self.assertEqual(len(people.merge([whole, apart])), 2)

    def test_タイルで切れた枠は_切れていない枠があるときだけ除く(self):
        boxes = np.array([[100, 100, 100, 300, 0.9], [150, 200, 50, 200, 0.8], [400, 100, 50, 200, 0.8]], float)
        self.assertEqual(people.whole_only(boxes, np.array([False, True, True])).tolist(), boxes[[0, 2]].tolist())
        self.assertEqual(len(people.whole_only(boxes, np.array([True, True, True]))), 3)

    def test_場所の指定は_カメラの動きに合わせ_時間の外には出ない(self):
        steps = np.tile([0.002, 0.0, 0.0], (60, 1))
        areas, _ = self.regions([], 50, steps, add=[{"points": [[10, 0.3, 0.2, 0.05, 0.03]], "from": 10, "to": 30}])
        self.assertEqual((areas[9], areas[31]), ([], []))
        self.assertAlmostEqual(areas[30][0][0], 0.34, places=4)
        self.assertEqual(areas[30][0][2:], [0.05, 0.03, 1])


class PixelTest(TempCase):
    def frame(self):
        rng = np.random.default_rng(0)
        return rng.integers(64, 940, (180, 320), np.uint16) << 6, rng.integers(64, 940, (90, 160, 2), np.uint16) << 6

    @unittest.skipUnless(TOOL_PYTHON, "OpenCV がありません")
    def test_中は形が残らず_外は変わらない(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV がありません")
        y, c = self.frame()
        raw = y.tobytes() + c.tobytes()
        for area, inside in (([0.5, 0.28, 0.1, 0.12], (90, 160)), ([0.5, 0.28, 0.1, 0.12, 1], (60, 137))):
            out = np.frombuffer(motion.warp_frame(raw, None, 1.0, 320, 180, [area]), np.uint16)
            luma = out[:320 * 180].reshape(180, 320)
            r, k = inside
            self.assertLess(luma[r - 3:r + 3, k - 3:k + 3].std(), y[r - 3:r + 3, k - 3:k + 3].std() * 0.1)
            outside = np.ones_like(y, bool)
            outside[50:131, 126:195] = False
            self.assertTrue((luma[outside] == y[outside]).all())


@unittest.skipUnless(TOOL_PYTHON, "OpenCV がありません")
class RenderTest(TempCase):
    """速く動く、細かい市松模様の四角を人とみなす。検出、動き、書き出しのコマが 1 つでもずれると、四角がはみ出して残る。"""

    SIZE = 60

    def setUp(self):
        super().setUp()
        for target, name, value in ((environment, "venv_python", lambda: TOOL_PYTHON), (analyze, "gpu", lambda: False), (video, "gpu", lambda: False),
                                    (blur, "gpu", lambda: False), (blur, "_tools", dict), (blur, "worker", self.worker)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        os.environ["DRS_THREADS"] = "3"

    def worker(self, script, command, job, timeout, python=None):
        if command != "detect":
            return analyze.worker(script, command, job, timeout)
        raw = subprocess.run(job["read"], capture_output=True).stdout
        frames = np.frombuffer(raw, np.uint8).reshape(-1, job["height"], job["width"], 3)
        self.assertEqual(len(frames), len(job["indexes"]))
        found = []
        for i, f in zip(job["indexes"], frames):
            ys, xs = np.nonzero(f[:, :, 0] > 150)
            w = job["width"]
            box = [xs.min() / w, ys.min() / w, (np.ptp(xs) + 1) / w, (np.ptp(ys) + 1) / w] if len(xs) else None
            found.append([i, [[float(v) for v in box] + [0.9, None]] if box else []])
        return {"on_gpu": False, "frames": found}

    def moving(self, fps="30000/1001", seconds=5):
        path = self.tmp / "moving.mp4"
        ffmpeg("-f", "lavfi", "-i", f"color=0x303030:s=640x360:r={fps}:d={seconds}", "-f", "lavfi", "-i",
               f"color=white:s={self.SIZE}x{self.SIZE}:r={fps}:d={seconds}",
               "-filter_complex",
               "[1]format=gray,geq=lum='if(mod(floor(X/2)+floor(Y/2),2),235,48)',format=yuv420p[m];[0][m]overlay=x='290+280*sin(1.5*t)':y=160",
               "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", path)
        return path

    def scene(self, path, start=1, end=4, speed=1, out_fps=None, **p):
        project = Project(self.tmp / f"work{len(list(self.tmp.iterdir()))}")
        project.create([path], "default")
        [src] = project.sources()
        plan = {"scenes": [{"id": 1, "source": "s01", "start": start, "end": end, "kind": "fast" if speed > 1 else "normal", "speed": speed}]}
        [scene] = build.compile_scenes(project, plan)
        params = resolve_params(REGISTRY, {"blur": {"target": "body", "interval": 0.1, "margin": 0.35, **p}, "stabilize": {"method": "off"}})
        return project, {**scene, "fps": out_fps or src["fps"], "params": params}

    def detail(self, path):
        """コマごとの、隣の画素との差の最大。模様が見えていれば大きい。"""
        info = probe(path)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
        frames = np.frombuffer(raw, np.uint8).reshape(-1, info["height"], info["width"]).astype(np.int16)
        return np.abs(np.diff(frames, axis=2)).max((1, 2))

    def test_速く動く物を_どのコマでも隠す(self):
        path = self.moving()
        for speed in (1, 3, 2.5):
            with self.subTest(speed=speed):
                project, scene = self.scene(path, speed=speed)
                found = blur.hidden(project, scene, video.motion_file(project, scene, path))
                self.assertTrue(found["any"])
                size = {"width": 640, "height": 360}
                bare = self.detail(video.render_scene(project, scene, size, None))
                done = self.detail(video.render_scene(project, scene, size, None, hide=found))
                self.assertEqual(len(done), scene["out"])
                self.assertGreater(bare.min(), 140)
                self.assertLess(done.max(), 90)

    def test_確かめるコマの番号が_指定した時刻に合う(self):
        path = self.moving()
        project, scene = self.scene(path)
        out = self.tmp / "look.jpg"
        shown = blur.look(project, scene, scene, 2.0, 3, 0.5, out)
        self.assertEqual([round(t, 1) for t in shown["times"]], [1.5, 2.0, 2.5])
        self.assertTrue(out.is_file())
        self.assertFalse(shown["shows_blur"])

    def test_動画を直接渡して_目盛り付きのコマを見られる(self):
        path, out = self.moving(), self.tmp / "direct.jpg"
        with redirect_stdout(io.StringIO()) as text:
            self.assertEqual(cli.main(["look", str(path), "--time", "2", "--count", "2", "-o", str(out)]), 0)
        for got, want in zip(json.loads(text.getvalue())["times"], (1.75, 2.25), strict=True):
            self.assertAlmostEqual(got, want, delta=0.02)
        self.assertTrue(out.is_file())
        for wrong in (["look", "--time", "2"], ["look", str(path), "--at", "1@2"], ["look", str(path), "--time", "99"]):
            self.assertEqual(cli.main([*wrong, "-o", str(self.tmp / "no.jpg")]), 1)

    def test_場所の指定だけでも隠せ_別の時刻には出ない(self):
        path = self.moving()
        project, scene = self.scene(path, target="off", add=[{"points": [[2, 0.0, 0.0, 1.0, 1.0]], "from": 2, "to": 3}])
        found = blur.hidden(project, scene, video.motion_file(project, scene, path))
        light = self.detail(video.render_scene(project, scene, {"width": 640, "height": 360}, None, hide=found))
        fps = float(Fraction(scene["fps"]))
        self.assertLess(light[round(fps) + 1:round(2 * fps) - 1].max(), 30)
        self.assertGreater(light[:round(fps) - 2].min(), 140)

    def test_調べ漏れのコマがあれば_書き出さずに止まる(self):
        path = self.moving()
        project, scene = self.scene(path)
        found = blur.hidden(project, scene, video.motion_file(project, scene, path))
        data = json.loads(Path(found["file"]).read_text())
        data["areas"].pop(10)
        broken = self.tmp / "broken.json"
        write_json(broken, data)
        with self.assertRaises(SkillError):
            video.render_scene(project, scene, {"width": 640, "height": 360}, None, hide={**found, "file": str(broken)})

    def test_確認用の一覧に_怪しい所を載せる(self):
        path = self.moving(seconds=12)
        project, scene = self.scene(path, start=0, end=12)
        note = {"from": 90, "to": 91, "score": 0.4, "seen": 1, "reasons": ["短い間だけ"], "at": 90, "box": [0.1, 0.1, 0.1, 0.2]}
        made = blur.review(project, path, self.tmp / "review", [scene], [scene], [{"people": [note, {**note, "reasons": []}, {**note, "at": scene["out"] - 1}]}])
        self.assertEqual((made["sheets"], made["doubtful_shown"], made["doubtful_found"]), (1, 2, 2))
        rows = json.loads((self.tmp / "review" / "review.json").read_text())["doubtful"]
        self.assertEqual(rows[0]["scene"], 1)
        self.assertEqual([f.name for f in (self.tmp / "review").glob("*.jpg")], ["sheet-001.jpg"])
        # 場所を指定した所も、始まり、中ほど、終わりを載せる
        scene["params"]["blur"]["add"] = [{"points": [[3, 0, 0, 1, 1]], "from": 2, "to": 5}] * 5
        self.assertEqual(blur.review(project, path, self.tmp / "review", [scene], [scene], [None])["sheets"], 2)


class ParamTest(TempCase):
    def test_読み取れない場所の指定は断る(self):
        good = {"points": [["0:00:10", 0.1, 0.2, 0.1, 0.1]], "from": 9, "to": 12}
        check = lambda a: resolve_params(REGISTRY, {"blur": {"add": [a]}})["blur"]["add"]
        self.assertEqual(check(good), [{"points": [[10, 0.1, 0.2, 0.1, 0.1]], "from": 9, "to": 12}])
        for bad in ({}, {**good, "to": 9.5}, {"points": good["points"]}, {**good, "points": [[10, 0.95, 0.2, 0.1, 0.1]]}, {**good, "points": [[10, 0.1, 0.2, 0, 0.1]]},
                    {**good, "x": 1}, {"points": [[11, 0, 0, 1, 1], [10, 0, 0, 1, 1]]}, {**good, "points": [[10, 0.1, "a", 0.1, 0.1]]}, "x"):
            with self.subTest(bad=bad), self.assertRaises(SkillError):
                check(bad)

    def plan(self, params=None, scene=None):
        return editplan.check_plan({"params": {"condense": {"target_seconds": 10}, **(params or {})}, "scenes": [
            {"id": 1, "source": "s01", "start": 100, "end": 110, "kind": "normal", "params": scene or {}}]}, [source()])

    def test_場面の外の指定と_全体への指定は断る(self):
        area = lambda t: {"blur": {"add": [{"points": [[t, 0, 0, 1, 1]], "from": t - 1, "to": t + 1}]}}
        self.assertEqual(len(self.plan(scene=area(105))["scenes"][0]["params"]["blur"]["add"]), 1)
        with self.assertRaisesRegex(SkillError, "場面の外"):
            self.plan(scene=area(50))
        with self.assertRaisesRegex(SkillError, "その場面の params"):
            self.plan(params=area(105))


class ModelTest(TempCase):
    def test_圧縮されたモデルを_取り出して確かめる(self):
        packed = io.BytesIO()
        with zipfile.ZipFile(packed, "w") as z:
            z.writestr("a/end2end.onnx", b"model")
        archive = self.tmp / "m.zip"
        archive.write_bytes(packed.getvalue())
        spec = {"url": archive.as_uri(), "archive_sha256": environment.file_sha256(archive), "member": "a/end2end.onnx",
                "sha256": "9372c470eeadd5ecd9c3c74c2b3cb633f8e2f2fad799250a0f70d652b6b825e4"}
        environment.fetch_model("pose", spec)
        self.assertEqual(environment.model_path("pose").read_bytes(), b"model")
        environment.model_path("pose").unlink()
        for key in ("archive_sha256", "sha256"):
            with self.assertRaisesRegex(SkillError, "合わない"):
                environment.fetch_model("pose", {**spec, key: "0" * 64})
        self.assertEqual(list(environment.model_path("pose").parent.iterdir()), [])

    def test_GPU用と通常の道具は_同じ版を使う(self):
        read = lambda n: {line.split("==")[0]: line.split()[0] for line in (SCRIPTS / n).read_text().splitlines() if "==" in line}
        plain, fast = read("requirements.txt"), read("requirements-gpu.txt")
        self.assertEqual({k: v for k, v in fast.items() if k in plain}, {k: v for k, v in plain.items() if k != "onnxruntime"})
        self.assertEqual(fast["onnxruntime-gpu"].split("==")[1], plain["onnxruntime"].split("==")[1])
