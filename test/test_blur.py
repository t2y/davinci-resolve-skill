"""モデルが無くても確かめられるように、検出の結果を直接渡す。"""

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
from drs import analyze, blur, cli, editplan, environment, estimate, people, scenes, video
from drs.media import probe
from drs.ops import REGISTRY
from drs.params import resolve_params
from drs.project import Project
from drs.util import SkillError, write_json

from .helpers import SCRIPTS, TOOL_PYTHON, TempCase, ffmpeg, source

RATIO = 9 / 16
STILL = np.zeros((400, 3))


def person(x, y=0.2, h=0.3, score=0.9, head=True):
    w = h / 3
    return [x - w / 2, y, w, h, score, [x, y + h * 0.08, h * 0.08] if head else None]


class RegionTest(TempCase):
    def regions(self, frames, count, steps=STILL, **extra):
        path = self.tmp / "motion.npz"
        np.savez(path, steps=np.asarray(steps, float))
        job = {"frames": frames, "count": count, "indexes": list(range(count)), "motion": str(path), "offset": 0, "ratio": RATIO, "every": 3, "hold": 8,
               "patience": 30, "target": "head", "margin": 0, "add": [], "ignored": [], **extra}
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

    def test_人か分からず除いた所は_ぼかさずに怪しい所へ載せる(self):
        areas, notes = self.regions([[0, []]], 1, ignored=[[0, [0.1, 0.1, 0.4, 0.4, 0.5]]])
        self.assertEqual((areas[0], notes[0]["reasons"], notes[0]["at"]), ([], ["人か分からないのでぼかしていない"], 0))
        # 続けて除いた所は 1 件にまとめる
        _, notes = self.regions([[0, []]], 200, ignored=[[i, [0, 0, 0.4, 0.4, 0.5]] for i in [*range(0, 60, 3), *range(150, 180, 3)] for _ in range(4)])
        self.assertEqual([(n["from"], n["to"]) for n in notes], [(0, 57), (150, 177)])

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
        self.assertEqual(people.merge([cut, whole], [True, False]), [whole])
        group = [0.3, 0.15, 0.5, 0.3, 0.6, None]
        self.assertEqual(people.merge([group, whole], [True, False]), [whole])
        # 境目で切れたのでなければ、頭が見つからなくても、前に立つ別の人かもしれない
        self.assertEqual(len(people.merge([cut, whole], [False, False])), 2)
        # 上半身だけの枠の点数が高くても、全身と合わせてから、脚だけの枠と比べる
        upper, legs = person(0.5, h=0.4, score=0.95), person(0.5, y=0.32, h=0.28, score=0.85, head=False)
        upper[3], legs[0], legs[2] = 0.2, whole[0], whole[2]
        [joined] = people.merge([upper, whole, legs], [True, False, True])
        np.testing.assert_allclose(joined[:4], whole[:4])
        behind = person(0.54, y=0.22, h=0.2)
        self.assertEqual(len(people.merge([whole, behind], [False, False])), 2)
        apart = person(0.75, head=False)
        self.assertEqual(len(people.merge([whole, apart], [False, True])), 2)

    def test_頭の切れた枠の点数が高くても_頭まで入った範囲を残す(self):
        # 1080p では、下の段のタイルが 440 から始まる。胸から下だけの枠は、そこから数画素ずれて見つかる
        boxes = np.array([[700, 296, 260, 700, 0.91], [702, 447, 255, 549, 0.92]])
        [[box, piece]] = people.tidy(boxes, [False, True], 1920, 1080)
        self.assertEqual((box[1], box[3], piece), (296, 700, False))

    def test_境目から数画素ずれた枠も_切れた枠とみなす(self):
        boxes = np.array([[100, 7, 200, 550, 0.9], [100, 60, 200, 550, 0.9], [100, 2, 20, 40, 0.9]], float)
        self.assertEqual(people.at_seam(boxes, None, 0, None, None).tolist(), [True, False, True])
        self.assertEqual(people.at_seam(boxes, None, None, None, None).tolist(), [False] * 3)

    def test_タイルを覆う枠は_点数が低く裏付けが無いときだけ除く(self):
        boxes = np.array([[0, 0, 640, 640, 0.5], [0, 0, 640, 640, 0.8], [0, 0, 300, 640, 0.5]], float)
        near = np.array([[200, 100, 500, 900, 0.4]], float)
        self.assertEqual(people.unfounded(boxes, np.zeros((0, 5))).tolist(), [True, False, False])
        self.assertEqual(people.unfounded(boxes, near).tolist(), [False] * 3)

    def test_大人の前に立つ子どもを残す(self):
        for size in (0.4, 0.5, 0.6):
            with self.subTest(size=size):
                adult, child = person(0.5, y=0.1, h=0.4), person(0.5, y=0.5 - 0.4 * size, h=0.4 * size)
                boxes = people.tidy([[v * 1920 for v in p[:4]] + [p[4]] for p in (adult, child)], [False, False], 1920, 1080)
                self.assertEqual(len(boxes), 2)
                self.assertEqual(len(people.merge([adult, child], [False, False])), 2)

    def test_頭の見つからない大きな人は_怪しい所に載る(self):
        frames = [[i, [person(0.5, head=False)]] for i in range(0, 30, 3)]
        self.assertEqual(self.regions(frames, 28)[1][0]["reasons"], ["頭の場所が分からない"])
        self.assertEqual(self.regions(frames, 28, target="body")[1][0]["reasons"], [])

    def drop(self, first, cell, start=None, end=None):
        return {"id": f"p{first}-{cell}", "first": first, "cell": cell, "from": start, "to": end}

    def test_番号で外した人だけが消え_ほかの人は変わらない(self):
        frames = [[i, [person(0.8), person(0.2)]] for i in range(0, 30, 3)]
        before, notes = self.regions(frames, 28)
        self.assertEqual({(p["from"], p["cell"]) for p in notes}, {(0, "200622-27"), (0, "800622-27")})
        after, notes = self.regions(frames, 28, drop=[self.drop(0, "200622-27")])
        for i in range(28):
            self.assertFalse(self.covers(after[i], 0.2, 0.224), i)
            self.assertTrue(self.covers(after[i], 0.8, 0.224), i)
        self.assertEqual([(p["dropped"], p["heads"]) for p in notes if "dropped" in p], [(10, 10)])
        self.assertTrue(all(self.covers(before[i], 0.2, 0.224) for i in range(28)))

    def test_見つかる人が増えても_番号は隣の人を指さない(self):
        tree, man, more = person(0.8, score=0.35), person(0.5), person(0.2, score=0.22)
        for found in ([man, tree], [tree, man], [more, man, tree]):
            areas, _ = self.regions([[i, list(found)] for i in range(0, 30, 3)], 28, drop=[self.drop(0, "800622-27")])
            self.assertTrue(self.covers(areas[12], 0.5, 0.224))
            self.assertFalse(self.covers(areas[12], 0.8, 0.224))

    def test_外した物の続きに別の検出がつながったら_止まる(self):
        frames = [[i, [person(0.5, score=0.35 if i < 30 else 0.9)]] for i in range(0, 60, 3)]
        self.regions(frames[:10], 28, drop=[self.drop(0, "500622-27")])
        with self.assertRaisesRegex(RuntimeError, "番号が見つかりません"):
            self.regions(frames, 58, drop=[self.drop(0, "500622-27")])

    def test_時間を限って外すと_その前後は隠したままになる(self):
        frames = [[i, [person(0.5)]] for i in range(0, 90, 3)]
        areas, _ = self.regions(frames, 88, drop=[self.drop(0, "500622-87", 30, 60)])
        self.assertEqual([self.covers(areas[i], 0.5, 0.224) for i in (27, 45, 63)], [True, False, True])

    def test_一部だけ外したら_残した所のコマで確かめる(self):
        frames = [[i, [person(0.3 + i / 200)]] for i in range(0, 90, 3)]
        _, [note] = self.regions(frames, 88, drop=[self.drop(0, "300622-87", 30, 60)])
        self.assertFalse(30 <= note["at"] <= 60)
        self.assertAlmostEqual(note["box"][0], 0.3 + note["at"] / 200 - 0.05, places=3)

    def test_時刻が合わず何も外れない指定では止まる(self):
        with self.assertRaisesRegex(RuntimeError, "何も外れません"):
            self.regions([[i, [person(0.5)]] for i in range(0, 30, 3)], 28, drop=[self.drop(0, "500622-27", 40, 60)])

    def test_無い番号を外そうとしたら止まる(self):
        with self.assertRaisesRegex(RuntimeError, "p7-500622-0"):
            self.regions([[0, [person(0.5)]]], 1, drop=[self.drop(7, "500622-0")])

    def test_外した相手を取り違えたら_映像を作る前に止まる(self):
        frames = [[i, [person(0.2), person(0.8)]] for i in range(0, 30, 3)]
        real = people._split
        # 残すはずの人の範囲を、外したことを記録せずに落とす
        with mock.patch.object(people, "_split", lambda track, cuts: ([], []) if track[0][1][0] > 0.5 else real(track, cuts)):
            with self.assertRaisesRegex(RuntimeError, "10 か所.*隠れていません"):
                self.regions(frames, 28)

    def test_場所の指定は_カメラの動きに合わせ_時間の外には出ない(self):
        steps = np.tile([0.002, 0.0, 0.0], (60, 1))
        areas, _ = self.regions([], 50, steps, add=[{"points": [[10, 0.3, 0.2, 0.05, 0.03]], "from": 10, "to": 30}])
        self.assertEqual((areas[9], areas[31]), ([], []))
        self.assertAlmostEqual(areas[30][0][0], 0.34, places=4)
        self.assertEqual(areas[30][0][2:], [0.05, 0.03, 1])


class PixelTest(TempCase):
    @unittest.skipUnless(TOOL_PYTHON, "OpenCV がありません")
    def test_中は形が残らず_外は変わらない(self):
        rng = np.random.default_rng(0)
        y, c = rng.integers(64, 940, (180, 320), np.uint16) << 6, rng.integers(64, 940, (90, 160, 2), np.uint16) << 6
        # テストを動かす Python に OpenCV が無くても確かめられるように、別のプロセスで処理する
        code = "import json, sys; from drs import motion; sys.stdout.buffer.write(motion.warp_frame(sys.stdin.buffer.read(), None, 1.0, 320, 180, json.loads(sys.argv[1])))"
        for area, inside in (([0.5, 0.28, 0.1, 0.12], (90, 160)), ([0.5, 0.28, 0.1, 0.12, 1], (60, 137))):
            done = subprocess.run([str(TOOL_PYTHON), "-c", code, json.dumps([area])], input=y.tobytes() + c.tobytes(), capture_output=True, check=True,
                                  env={**os.environ, "PYTHONPATH": str(SCRIPTS)})
            out = np.frombuffer(done.stdout, np.uint16)
            luma = out[:320 * 180].reshape(180, 320)
            r, k = inside
            self.assertLess(luma[r - 3:r + 3, k - 3:k + 3].std(), y[r - 3:r + 3, k - 3:k + 3].std() * 0.1)
            outside = np.ones_like(y, bool)
            outside[50:131, 126:195] = False
            self.assertTrue((luma[outside] == y[outside]).all())


@unittest.skipUnless(TOOL_PYTHON, "OpenCV がありません")
class RenderTest(TempCase):
    """検出、動き、書き出しのコマが 1 つでもずれると、四角がはみ出して残る。"""

    SIZE = 60

    def setUp(self):
        super().setUp()
        for target, name, value in ((environment, "venv_python", lambda: TOOL_PYTHON), (analyze, "gpu", lambda: False), (video, "gpu", lambda: False),
                                    (blur, "gpu", lambda: False), (blur, "detector", dict), (blur, "worker", self.worker)):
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
        return {"on_gpu": False, "frames": found, "ignored": []}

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
        [scene] = scenes.compile_scenes(project, plan)
        params = resolve_params(REGISTRY, {"blur": {"target": "body", "interval": 0.1, "margin": 0.35, **p}, "stabilize": {"method": "off"}})
        return project, {**scene, "fps": out_fps or src["fps"], "params": params}

    def detail(self, path):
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
                bare = self.detail(video.render_scene(project, scene, size))
                done = self.detail(video.render_scene(project, scene, size, video.Effects(hide=found)))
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
        light = self.detail(video.render_scene(project, scene, {"width": 640, "height": 360}, video.Effects(hide=found)))
        fps = float(Fraction(scene["fps"]))
        self.assertLess(light[round(fps) + 1:round(2 * fps) - 1].max(), 30)
        self.assertGreater(light[:round(fps) - 2].min(), 140)

    def test_見本でも_場所の指定は本番と同じ位置になる(self):
        path = self.moving(seconds=9)
        add = [{"points": [[2, 0.1, 0.2, 0.1, 0.1], [8, 0.7, 0.5, 0.1, 0.1]], "from": 2, "to": 8}, {"points": [[7, 0, 0, 0.1, 0.1]], "from": 6.9, "to": 7.1}]
        project, scene = self.scene(path, start=1, end=9, target="off", add=add)
        moves = video.motion_file(project, scene, path)
        clip = {**scene, "first": scene["first"] + 45, "out": 60, "end_frame": scene["first"] + 105}
        read = lambda found: dict(json.loads(Path(found["file"]).read_text())["areas"])
        whole, part = read(blur.hidden(project, scene, moves)), read(blur.hidden(project, clip, moves, scene))
        self.assertEqual({i: a for i, a in part.items()}, {i: whole[i + 45] for i in part})
        self.assertTrue(any(part.values()))

    def test_除いた所が多くても_本来の怪しい所を先に載せる(self):
        path = self.moving(seconds=12)
        _, scene = self.scene(path, start=0, end=12)
        doubt = {"from": 90, "to": 91, "score": 0.4, "seen": 1, "reasons": ["途中で見失った"], "at": 90, "box": [0.1, 0.1, 0.1, 0.12]}
        big = [{**doubt, "at": i, "box": [0, 0, 0.4, 0.4], "reasons": ["除いた"], "ignored": True} for i in range(0, 300, 5)]
        with mock.patch.object(blur, "REVIEW_DOUBTS", 3):
            blur.review(None, path, self.tmp / "review", [scene], [scene], [{"people": [*big, doubt]}])
        rows = json.loads((self.tmp / "review" / "review.json").read_text())["doubtful"]
        self.assertEqual((len(rows), sum(r["reasons"] == ["途中で見失った"] for r in rows)), (3, 1))

    def test_調べ漏れのコマがあれば_書き出さずに止まる(self):
        path = self.moving()
        project, scene = self.scene(path)
        found = blur.hidden(project, scene, video.motion_file(project, scene, path))
        data = json.loads(Path(found["file"]).read_text())
        data["areas"].pop(10)
        broken = self.tmp / "broken.json"
        write_json(broken, data)
        with self.assertRaises(SkillError):
            video.render_scene(project, scene, {"width": 640, "height": 360}, video.Effects(hide={**found, "file": str(broken)}))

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
        made = blur.review(project, path, self.tmp / "review", [scene], [scene], [None])
        self.assertEqual((made["sheets"], made["images"]), (1, 5))

    def test_細かく分けた指定は_一続きの所としてまとめて見せる(self):
        path = self.moving(seconds=12)
        project, scene = self.scene(path, start=0, end=12)
        scene["params"]["blur"]["add"] = [{"points": [[1 + i / 10, 0, 0, 1, 1]], "from": 1 + i / 10, "to": 1.1 + i / 10} for i in range(100)]
        made = blur.review(project, path, self.tmp / "review", [scene], [scene], [None])
        self.assertLessEqual(made["images"], 5)

    def test_外した所に頭があれば_すべて一覧に載せる(self):
        path = self.moving(seconds=12)
        project, scene = self.scene(path, start=0, end=12)
        note = {"from": 90, "to": 99, "score": 0.9, "seen": 4, "reasons": ["短い間だけ"], "at": 90, "box": [0.1, 0.1, 0.1, 0.2],
                "id": "p90-100150-3", "dropped": 4}
        rows = [{**note, "heads": 2, "head_at": 93}, {**note, "id": "p90-100151-3", "heads": 0}]
        with mock.patch.object(blur, "sheets", wraps=blur.sheets) as drawn:
            made = blur.review(project, path, self.tmp / "review", [scene], [scene], [{"people": rows}])
        self.assertEqual((made["dropped_heads"], made["doubtful_found"]), (1, 0))
        self.assertEqual([t for t in drawn.call_args.args[1] if "-" in t], ["0:00:03.1 - p90-100150-3"])
        # 一部だけを外した人は、残りをまだぼかしているので、怪しい所のままである
        part = {**note, "seen": 90, "dropped": 3, "heads": 0}
        self.assertEqual(blur.review(project, path, self.tmp / "review", [scene], [scene], [{"people": [part]}])["doubtful_found"], 1)

    def test_一覧の枠は_縦長でも横の狭い動画でも同じ物を囲む(self):
        for size in ((360, 640), (640, 480), (640, 360)):
            with self.subTest(size=size):
                w, h = size
                path = self.tmp / f"box{w}{h}.mp4"
                ffmpeg("-f", "lavfi", "-i", f"color=black:s={w}x{h}:r=30:d=2", "-vf", f"drawbox=x={w * 0.6}:y={h * 0.5}:w={w * 0.2}:h={h * 0.2}:color=white:t=fill",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", path)
                project, scene = self.scene(path, start=0, end=2)
                note = {"from": 0, "to": 30, "score": 0.9, "seen": 9, "reasons": [], "at": 15, "id": "p0-100150-3", "box": [0.6, 0.5 * h / w, 0.2, 0.2 * h / w]}
                made = blur.gallery(project, [scene], [scene], [{"people": [note]}], True)
                raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f"{made['folder']}/people-001.jpg", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                     capture_output=True, check=True).stdout
                across, tall = 480, round(480 * h / w / 2) * 2
                cell = np.frombuffer(raw, np.uint8).reshape(-1, 480 * 4 + 12, 3)[:tall, :across].astype(int)
                yellow = np.argwhere((cell[..., 0] > 150) & (cell[..., 1] > 150) & (cell[..., 2] < 90))
                white = np.argwhere(cell[int(tall * 0.3):].min(-1) > 200) + [int(tall * 0.3), 0]
                for got, want in zip((*yellow.min(0), *yellow.max(0)), (tall * 0.5, across * 0.6, tall * 0.7, across * 0.8)):
                    self.assertAlmostEqual(got, want, delta=5)
                self.assertTrue((white.min(0) >= yellow.min(0) - 3).all() and (white.max(0) <= yellow.max(0) + 3).all())

    def test_省いた怪しい所を数え_頼めばすべて並べる(self):
        path = self.moving(seconds=4)
        project, scene = self.scene(path, start=0, end=4)
        small = {"from": 30, "to": 33, "score": 0.4, "seen": 1, "reasons": ["短い間だけ"], "at": 30, "box": [0.1, 0.1, 0.02, 0.04], "id": "p30-100150-3"}
        unsure = {**small, "id": None, "ignored": True, "box": [0, 0, 0.5, 0.5]}
        found = [{"people": [small, {k: v for k, v in unsure.items() if k != "id"}]}]
        made = blur.gallery(project, [scene], [scene], found)
        self.assertEqual((made["shown"], made["doubtful_not_shown"], made["sheets"]), (0, 2, 0))
        made = blur.gallery(project, [scene], [scene], found, True)
        self.assertEqual((made["shown"], made["doubtful_not_shown"]), (2, 0))
        self.assertEqual([r["id"] for r in json.loads((Path(made["folder"]) / "people.json").read_text())], ["p30-100150-3", None])

    def test_縦長の動画の一覧は_幅を保つ(self):
        path = self.tmp / "tall.mp4"
        ffmpeg("-f", "lavfi", "-i", "color=gray:s=360x640:r=30:d=4", "-c:v", "libx264", "-pix_fmt", "yuv420p", path)
        project, scene = self.scene(path, start=0, end=4)
        blur.review(project, path, self.tmp / "review", [scene], [scene], [None])
        info = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(self.tmp / "review" / "sheet-001.jpg")], capture_output=True, text=True).stdout
        self.assertEqual(info.strip(), f"{640 * 3 + 8},{1138 * 4 + 12}")

    def test_番号で外すと_見本でも本番でも同じ所が消える(self):
        path = self.moving()
        project, scene = self.scene(path)
        moves = video.motion_file(project, scene, path)
        [row] = blur.hidden(project, scene, moves)["people"]
        self.assertEqual(row["id"], f"p{scene['first'] + row['from']}-{row['cell']}")
        scene["params"]["blur"]["drop"] = [{"id": row["id"], "why": "試し", "from": 2, "to": 3}]
        read = lambda found: dict(json.loads(Path(found["file"]).read_text())["areas"])
        whole = read(blur.hidden(project, scene, moves))
        self.assertEqual([bool(whole[i]) for i in (15, 45, 75)], [True, False, True])
        clip = {**scene, "first": scene["first"] + 20, "out": 40, "end_frame": scene["first"] + 60}
        part = read(blur.hidden(project, clip, moves, scene))
        self.assertEqual(part, {i: whole[i + 20] for i in part})
        self.assertEqual(len(part), 40)

    def test_探し終えた場面は_見込みの時間に入れない(self):
        path = self.moving()
        project, scene = self.scene(path)
        moves, said = video.motion_file(project, scene, path), []
        with mock.patch.object(blur, "info", said.append), mock.patch.object(blur, "look_seconds", lambda s: 100):
            first = blur.hide_all(project, [scene], [moves])
            self.assertEqual(len(said), 1)
            self.assertEqual(blur.hide_all(project, [scene], [moves]), first)
            self.assertEqual(len(said), 1)
        self.assertTrue(blur.searched(project, scene))
        cost = lambda **k: estimate.estimate([scene], **k)["seconds"]
        self.assertAlmostEqual(cost() - cost(searched=frozenset([1])), blur.look_seconds(scene), delta=0.01)
        self.assertGreater(cost(images=100), cost())

    def test_映像を作る前に_見つけた人を番号付きで並べる(self):
        path = self.moving()
        project, scene = self.scene(path)
        found = blur.hidden(project, scene, video.motion_file(project, scene, path))
        made = blur.gallery(project, [scene], [scene], [found], True)
        self.assertEqual((made["sheets"], made["shown"]), (1, 1))
        [row] = json.loads((Path(made["folder"]) / "people.json").read_text())
        self.assertEqual((row["scene"], row["id"]), (1, found["people"][0]["id"]))
        self.assertTrue((Path(made["folder"]) / "people-001.jpg").is_file())
        self.assertFalse((project.cache / "scene").exists())
        # 中ほどのコマでは、頭が写っていないことがある
        lost = {**found["people"][0], "dropped": 3, "heads": 1, "head_at": 60, "head_box": [0.4, 0.1, 0.1, 0.2]}
        blur.gallery(project, [scene], [scene], [{"people": [lost]}])
        [row] = json.loads((Path(made["folder"]) / "people.json").read_text())
        self.assertAlmostEqual(row["at"], (scene["first"] + 60) / float(Fraction(scene["file"]["fps"])), places=3)
        self.assertEqual(row["box"][0], 0.4)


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


    def test_外す指定は_番号と理由が無ければ断る(self):
        check = lambda d: resolve_params(REGISTRY, {"blur": {"drop": [d]}})["blur"]["drop"]
        good = {"id": "p120-100150-3", "why": "撮影者の手"}
        self.assertEqual(check({**good, "from": "0:01:00"}), [{**good, "from": 60}])
        for bad in ({"id": "p120-100150-3"}, {"why": "手"}, {**good, "id": 120}, {**good, "id": "120"}, {**good, "id": "p120-0"},
                    {**good, "why": " "}, {**good, "from": 3, "to": 2}, {**good, "x": 1}):
            with self.subTest(bad=bad), self.assertRaises(SkillError):
                check(bad)
        with self.assertRaisesRegex(SkillError, "その場面の params"):
            self.plan(params={"blur": {"drop": [good]}})
        with self.assertRaisesRegex(SkillError, "人を探さない"):
            self.plan(scene={"blur": {"target": "off", "drop": [good]}})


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
