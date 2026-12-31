"""隠す前の映像が分かっている合成の映像で、取り除いた結果を確かめる。"""

import io
import json
import os
import subprocess
import threading
import unittest
from contextlib import redirect_stdout
from fractions import Fraction
from unittest import mock

import numpy as np
from drs import analyze, blur, cli, environment, erase, video
from drs.editplan import check_plan
from drs.media import probe
from drs.ops import REGISTRY
from drs.params import resolve_params
from drs.project import Project
from drs.util import SkillError

from .helpers import SCRIPTS, TOOL_PYTHON, TempCase, source

W, H, FPS = 640, 360, 30
HAT = {"name": "へり", "area": [0, 0, 0.5, 0.6], "samples": [{"at": 1.5, "point": [0.03, 0.04]}]}


def scenery(count, still=False):
    """横へ流れる、細かい模様の景色。"""
    rng = np.random.default_rng(3)
    wide = np.zeros((H, W + count * 3 + 8, 3), np.float32)
    for size, strength in ((40, 60), (12, 50), (4, 40)):
        rough = rng.random((H // size + 2, wide.shape[1] // size + 2, 3), np.float32)
        wide += np.kron(rough, np.ones((size, size, 1), np.float32))[:H, :wide.shape[1]] * strength
    wide = wide + 60
    return [wide[:, (x := 0 if still else i * 3):x + W].clip(0, 255).astype(np.uint8) for i in range(count)]


def block(frames, shown, x, y, w, h):
    """端がまっすぐな物。どの画素まで消えたかを、はっきり測れる。"""
    out = [f.copy() for f in frames]
    for i, f in enumerate(out):
        if shown(i):
            f[y:y + h, x:x + w] = (14, 12, 12)
    return out


def cover(frames, shown, at=lambda i: 1.0, colour=(14, 12, 12)):
    yy, xx = np.mgrid[:H, :W]
    out = []
    for i, f in enumerate(frames):
        f = f.copy()
        if shown(i):
            k = at(i) * (1 + 0.15 * np.sin(i / 4))
            f[(xx / (190 * k)) ** 2 + (yy / (120 * k)) ** 2 < 1] = colour
        out.append(f)
    return out


@unittest.skipUnless(TOOL_PYTHON, "OpenCV がありません")
class EraseTest(TempCase):
    def setUp(self):
        super().setUp()
        for target, name, value in ((environment, "venv_python", lambda: TOOL_PYTHON), (analyze, "require_python", lambda: TOOL_PYTHON),
                                    (analyze, "gpu", lambda: False), (video, "gpu", lambda: False), (erase, "gpu_reads", lambda s: False),
                                    (video, "gpu_reads", lambda s: False)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def save(self, name, frames):
        path, (height, width) = self.tmp / name, frames[0].shape[:2]
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                        "-preset", "ultrafast", "-crf", "6", "-pix_fmt", "yuv420p", str(path)], input=b"".join(f.tobytes() for f in frames), check=True)
        return path

    def scene(self, path, start=0.0, end=None, speed=1, fps=f"{FPS}", blur=None, **erasing):
        work = self.tmp / f"work-{len(list(self.tmp.glob('work-*')))}"
        project = Project(work)
        project.create([path], "default")
        info = project.sources()[0]
        end = end or info["duration"]
        params = resolve_params(REGISTRY, {"erase": {"objects": [HAT], **erasing}, "blur": blur or {}})
        for o in params["erase"]["objects"]:
            for s in o["samples"]:
                s["source"] = info["id"]
        first = round(start * FPS)
        out = int((end - start) / speed * float(Fraction(fps)))
        last = min(first + round(out * speed * FPS / float(Fraction(fps))), round(info["duration"] * FPS))
        return project, {"id": 1, "kind": "normal", "speed": speed, "start": start, "stop": end, "at": 0, "first": first, "end_frame": last, "out": out,
                         "fps": fps, "file": info, "params": params}

    def picture(self, path):
        info = probe(path)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
        return np.frombuffer(raw, np.uint8).reshape(-1, info["height"], info["width"], 3).astype(np.int16)

    def render(self, project, scene):
        size = {k: scene["file"][k] for k in ("width", "height")}
        found = erase.erased(project, scene, size, scene["file"]["path"])
        return found, self.picture(video.render_scene(project, scene, size, video.Effects(gone=found)))

    def bare(self, project, scene):
        return self.picture(video.render_scene(project, scene, {k: scene["file"][k] for k in ("width", "height")}))

    def test_隠れた所が_隠す前の映像に近くなり_ほかは変わらない(self):
        clean = scenery(75)
        shown = lambda i: 20 <= i < 60
        path = self.save("hat.mkv", cover(clean, shown))
        project, scene = self.scene(path)
        found, done = self.render(project, scene)
        before, truth = self.bare(project, scene), np.array(clean).astype(np.int16)
        self.assertEqual(len(done), 75)
        hidden = np.abs(before - truth).max(3) > 40
        self.assertGreater(hidden[25:55].sum((1, 2)).min(), 8000)
        self.assertLess(np.abs(done - truth)[hidden].mean(), 0.2 * np.abs(before - truth)[hidden].mean())
        still = np.abs(done - before).max(3)
        self.assertLess(still[:, 240:].max(), 24)
        self.assertLess(still[:, :, 360:].max(), 24)
        self.assertLess(still[:14].max(), 24)
        self.assertLess(still[66:].max(), 24)
        [row] = erase.table([scene], [scene], [found])
        self.assertEqual(row["result"], "取り除いた")
        self.assertAlmostEqual(row["source_times"][0], 20 / FPS, delta=0.15)
        self.assertAlmostEqual(row["source_times"][1], 60 / FPS, delta=0.15)

    def only_inside(self, wide, tall):
        clean = scenery(70)
        path, truth = self.save("across.mkv", block(clean, lambda i: 15 <= i < 55, 0, 0, 220, 120)), np.array(clean).astype(np.int16)
        project, scene = self.scene(path, objects=[{**HAT, "area": [0, 0, wide, tall]}], least=0)
        _, done = self.render(project, scene)
        change = np.abs(done - self.bare(project, scene)).max((0, 3))
        right, below = round(W * wide), round(H * tall)
        self.assertGreater(change[5:below - 5, 5:right - 5].mean(), 60)
        self.assertLess(change[:, right:].max(), 24)
        self.assertLess(change[below:].max(), 24)
        # 範囲の外に残る物との明るさの差を、露出の差と取り違えると、境目に暗い帯ができる
        off = (done[20:50] - truth[20:50])[:, :below, :right].mean((0, 3))
        self.assertLess(np.abs(off[:, -24:].mean()), 8)
        self.assertLess(np.abs(off[-24:].mean()), 8)

    def test_範囲をまたぐ物でも_範囲のすぐ外から変わらない(self):
        self.only_inside(0.2, 0.2)

    def test_範囲をまたぐ物でも_広い範囲のすぐ外から変わらない(self):
        self.only_inside(0.25, 0.25)

    def strap(self, tall):
        """ひもで画面が 2 つに分かれても、狭い方を物の続きとみなさない。"""
        clean = scenery(60)
        path, truth = self.save("strap.mkv", block(clean, lambda i: 10 <= i < 50, 150, 0, 40, H)), np.array(clean).astype(np.int16)
        project, scene = self.scene(path, objects=[{"area": [0, 0, 0.5, tall], "samples": [{"at": 1, "point": [0.265, 0.1]}]}], least=0)
        _, done = self.render(project, scene)
        before, below = self.bare(project, scene), round(H * tall)
        self.assertLess(np.abs(done[15:45] - truth[15:45])[:, :below, 150:190].mean(), 0.2 * np.abs(before[15:45] - truth[15:45])[:, :below, 150:190].mean())
        self.assertLess(np.abs(done - before)[:, :, :130].mean(), 2)
        self.assertLess(np.abs(done - before)[:, :, 210:].mean(), 2)

    def test_画面を横切る物だけを取り除き_隣の景色は変えない(self):
        self.strap(1)

    def test_画面を横切る物の_途中までを取り除き_隣の景色は変えない(self):
        self.strap(0.6)

    def test_半端な大きさの映像でも_画面の端に線が残らない(self):
        """幅も高さも 8 の倍数でない。"""
        frames = [np.vstack([f, f[-4:]])[:, :W - 6] for f in scenery(60)]
        path = self.save("odd.mkv", block(frames, lambda i: 15 <= i < 45, W - 6 - 160, H + 4 - 90, 160, 90))
        project, scene = self.scene(path, objects=[{"area": [0.6, 0.6, 0.4, 0.4], "samples": [{"at": 1, "point": [0.95, 0.95]}]}])
        found, done = self.render(project, scene)
        self.assertEqual({r["left"] for r in found["rows"]}, {False})
        self.assertEqual(done.shape[1:3], (364, 634))
        self.assertLess(self.bare(project, scene)[18:42, -80:, -150:].mean((0, 2, 3)).max(), 40)
        self.assertGreater(done[18:42, -80:, -150:].mean((0, 2, 3)).min(), 70)
        self.assertGreater(done[18:42, -80:, -150:].mean((0, 1, 3)).min(), 70)

    def test_範囲の中に入った_手本と違う物は残す(self):
        frames = cover(scenery(60), lambda i: 10 <= i)
        for f in frames:
            f[150:200, 60:260] = (40, 60, 230)  # 指さす手の代わり
        project, scene = self.scene(self.save("hand.mkv", frames))
        _, done = self.render(project, scene)
        self.assertGreater(done[:, 165:190, 80:240, 2].min(), 190)
        self.assertLess(done[:, 165:190, 80:240, 0].max(), 80)
        self.assertGreater(done[20:, 5:60, 5:120].mean(), 80)

    def test_借りる景色が無ければ_物を残して知らせる(self):
        project, scene = self.scene(self.save("stuck.mkv", cover(scenery(45, still=True), lambda i: True)), fill="real")
        found, done = self.render(project, scene)
        self.assertTrue(all(r["left"] for r in found["rows"]))
        self.assertLess(np.abs(done - self.bare(project, scene)).max(), 24)
        self.assertEqual({r["result"] for r in erase.table([scene], [scene], [found])}, {"残した"})

    def test_時間を指定すると_外の時刻では消さず_景色としても借りない(self):
        path = self.save("timed.mkv", cover(scenery(75), lambda i: 10 <= i < 65))
        project, scene = self.scene(path, objects=[{**HAT, "from": 1, "to": 1.5}])
        found, done = self.render(project, scene)
        dark = done[:, 5:50, 5:90].mean((1, 2, 3))
        self.assertLess(dark[14:28].max(), 30)
        self.assertGreater(dark[32:44].min(), 80)
        self.assertLess(dark[48:60].max(), 30)

    def painted(self, project, scene, **change):
        """設定を変えて作り直し、埋め直した区間の数を数える。"""
        scene = {**scene, "params": {**scene["params"], "erase": {**scene["params"]["erase"], **change}}}
        with mock.patch.object(erase, "worker", side_effect=erase.worker) as spy:
            found, done = self.render(project, scene)
        return found, done, sum(c.args[1] == "paint" for c in spy.call_args_list)

    def test_元に戻す時間を足しても_埋め直さない(self):
        project, scene = self.scene(self.save("keep.mkv", cover(scenery(75), lambda i: 10 <= i < 65)))
        _, _, count = self.painted(project, scene)
        self.assertEqual(count, 1)
        found, done, count = self.painted(project, scene, keep=[[1, 1.5]])
        self.assertEqual(count, 0)
        bare = self.bare(project, scene)
        self.assertLess(np.abs(done - bare)[31:45].max(), 12)
        self.assertGreater(done[14:18, 5:50, 5:90].mean((1, 2, 3)).min(), 80)
        self.assertEqual([(r["left"], r.get("asked", False)) for r in found["rows"]], [(False, False), (True, True), (False, False)])
        self.assertEqual(self.painted(project, scene, least=0.9)[2], 0)

    def doubts(self, frames):
        project, scene = self.scene(self.save("doubt.mkv", frames), least=0)
        return erase.suspects([scene], [scene], [erase.erased(project, scene, {"width": W, "height": H}, scene["file"]["path"])])

    def test_自然に埋まれば_怪しい所として挙げない(self):
        self.assertEqual(self.doubts(cover(scenery(80), lambda i: 10 <= i < 40)), [])

    def test_物の一部を景色と間違えて借りると_怪しい所として挙げる(self):
        """日の当たった帽子のように、手本と色が違う所は、物と気付かずに借りてしまう。"""
        [row] = self.doubts(cover(cover(scenery(80), lambda i: 10 <= i < 40), lambda i: 40 <= i < 46, colour=(235, 240, 240)))
        self.assertTrue(10 / FPS <= row["seconds"] < 40 / FPS)

    def apart(self):
        path = self.save("apart.mkv", cover(scenery(260), lambda i: 10 <= i < 30 or 220 <= i < 240))
        project, scene = self.scene(path, objects=[{**HAT, "samples": [{"at": 0.5, "point": [0.03, 0.04]}]}])
        whole, before, count = self.painted(project, scene)
        self.assertEqual((count, len(whole["parts"])), (2, 2))
        self.assertGreater(before[222:238, 5:50, 5:90].mean((1, 2, 3)).min(), 80)
        return project, scene, scene["params"]["erase"]["objects"][0], before

    def test_離れた所を直しても_ほかの区間は埋め直さない(self):
        project, scene, near, before = self.apart()
        _, after, count = self.painted(project, scene, objects=[{**near, "to": 4}, {**near, "from": 7.6}])
        self.assertEqual(count, 1)
        self.assertLess(np.abs(after - before)[:100].max(), 12)
        self.assertLess(after[222:226, 5:50, 5:90].mean(), 40)

    def test_時間を分けて指示した物の範囲を変えても_ほかの区間は埋め直さない(self):
        project, scene, near, before = self.apart()
        split = lambda height: [{**near, "to": 4}, {**near, "from": 7, "area": [0, 0, 0.5, height]}]
        self.assertEqual(self.painted(project, scene, objects=split(0.6))[2], 0)
        found, wider, count = self.painted(project, scene, objects=split(0.7))
        self.assertEqual(count, 1)
        self.assertNotEqual(found["parts"][0]["box"], found["parts"][1]["box"])
        self.assertLess(np.abs(wider - before)[:100].max(), 12)
        self.assertGreater(wider[222:238, 5:50, 5:90].mean((1, 2, 3)).min(), 80)

    def test_1つの場面の中の区間も_並べて埋め_結果は変わらない(self):
        path = self.save("two.mkv", cover(scenery(260), lambda i: 10 <= i < 25 or 220 <= i < 235))
        project, scene = self.scene(path, objects=[{**HAT, "samples": [{"at": 0.5, "point": [0.03, 0.04]}]}])
        size, real, both = {"width": W, "height": H}, erase.worker, threading.Barrier(2, timeout=60)

        def work(script, command, *a, **k):
            # 2 つの区間がそろうまで待つので、1 つずつ進めると止まる
            if command == "paint":
                both.wait()
            return real(script, command, *a, **k)

        with mock.patch.object(erase, "worker", work), mock.patch.object(erase, "info"):
            [found] = erase.erase_all(project, [scene], size, [path])
        self.assertEqual([p["indexes"][0] < 100 for p in found["parts"]], [True, False])
        alone, same = self.scene(path, objects=[{**HAT, "samples": [{"at": 0.5, "point": [0.03, 0.04]}]}])
        apart = erase.erased(alone, same, size, path)
        self.assertEqual((found["rows"], found["weights"]), (apart["rows"], apart["weights"]))

    def gone_at(self, speed, fps):
        project, scene = self.scene(self.save("fast.mkv", cover(scenery(75), lambda i: 15 <= i < 60)), speed=speed, fps=fps)
        _, done = self.render(project, scene)
        self.assertEqual(len(done), scene["out"])
        self.assertGreater(done[:, 5:50, 5:90].mean((1, 2, 3)).min(), 80)

    def test_早送りでも_どのコマからも消える(self):
        self.gone_at(3, "30")

    def test_fpsの低い完成品でも_どのコマからも消える(self):
        self.gone_at(1, "25")

    def test_fpsの高い完成品でも_どのコマからも消える(self):
        self.gone_at(1, "60")

    def faces_behind(self, hidden):
        """帽子で隠れていた所に現れた顔の画素の数。縁の外に見えている分は、あとでぼかすので数えない。"""
        frames, spots = scenery(70), []
        for i, f in enumerate(frames):
            x = 260 - i * 3
            f[40:90, x:x + 50] = (255, 0, 255)
            spots.append([i / FPS, x / W - 0.02, 0.08, 50 / W + 0.04, 0.2])
        path = self.save("face.mkv", cover(frames, lambda i: i >= 5))
        project, scene = self.scene(path, blur={"add": [{"points": spots}]} if hidden else None)
        found = erase.erased(project, scene, {"width": W, "height": H}, path)
        v, (yy, xx) = self.picture(found["parts"][0]["file"]), np.mgrid[:H, :W]
        pink = (v[..., 0] > 200) & (v[..., 2] > 200) & (v[..., 1] < 60)
        inside = (xx / 145) ** 2 + (yy / 90) ** 2 < 1
        return (pink & inside[:pink.shape[1], :pink.shape[2]]).sum((1, 2)).max()

    def test_ぼかす人を_埋める所へ写さない(self):
        """人が帽子の裏へ入っていくとき、前のコマの、まだぼかしていない顔が、いちばん良い借りる元に見える。"""
        self.assertEqual(self.faces_behind(True), 0)

    def test_ぼかしの指定が無ければ_埋める所に人が写る(self):
        """写らない映像で確かめていたら、上のテストは、何も守らなくても通る。"""
        self.assertGreater(self.faces_behind(False), 300)

    def test_見つからなければ_今までと同じ中間ファイルを使う(self):
        project, scene = self.scene(self.save("none.mkv", cover(scenery(50), lambda i: i == 45)), objects=[{**HAT, "to": 1}])
        size = {"width": W, "height": H}
        found = erase.erased(project, scene, size, scene["file"]["path"])
        self.assertFalse(found["any"])
        self.assertFalse(video.Effects(gone=found))
        self.assertEqual(video.render_scene(project, scene, size, video.Effects(gone=found)), video.render_scene(project, scene, size))

    def test_確認用の画像では_どのコマでも線が物の縁に重なる(self):
        project, scene = self.scene(self.save("look.mkv", cover(scenery(60), lambda i: True)))
        out = self.tmp / "look.jpg"
        blur.look(project, scene, scene, 1, 4, 0.3, out, erase.outline(project, scene))
        # 960 幅のコマを、2 枚ずつ 2 段に並べた画像である
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
        sheet = np.frombuffer(raw, np.uint8).reshape(-1, 1920, 3)
        height, width = (n // 2 for n in sheet.shape[:2])
        for n in range(4):
            with self.subTest(n=n):
                tile = sheet[n // 2 * height:, n % 2 * width:][:height, :width].astype(int)
                red = (tile[..., 2] > 200) & (tile[..., :2].max(2) < 70)
                columns = np.flatnonzero(red.any(0)) / width
                # 帽子の右の縁は、揺れても画面の幅の 0.25 から 0.35 にある
                self.assertGreater(columns.max(), 0.22)
                self.assertLess(columns.max(), 0.4)

    def test_単独のコマンドで取り除き_一覧と報告を作る(self):
        path = self.save("single.mp4", cover(scenery(60), lambda i: 10 <= i < 50))
        out = self.tmp / "out.mp4"
        with redirect_stdout(io.StringIO()) as text:
            self.assertEqual(cli.main(["erase", str(path), "-o", str(out), "--set", "objects=" + json.dumps([{**HAT, "samples": [{"at": 1, "point": [0.03, 0.04]}]}])]), 0)
        shown = json.loads(text.getvalue())
        self.assertEqual([r["result"] for r in shown["erased"]], ["取り除いた"])
        self.assertTrue((self.tmp / "out-review" / "sheet-001.jpg").is_file())
        self.assertGreater(self.picture(out)[:, 5:50, 5:90].mean((1, 2, 3)).min(), 80)
        missing = [{**HAT, "from": 0, "to": 0.2}]
        self.assertEqual(cli.main(["erase", str(path), "-o", str(self.tmp / "no.mp4"), "--set", "objects=" + json.dumps(missing)]), 1)
        self.assertFalse((self.tmp / "no.mp4").exists())

    def face(self, face, uneven):
        """手本は、へりの上の 1 点だけである。"""
        yy, xx = np.mgrid[:H, :W]
        frames = scenery(60)
        truth = np.array(frames).astype(np.int16)
        rng = np.random.default_rng(1)
        for i in range(10, 50):
            brim, skin = 1 + 0.12 * np.sin(i / 3), face * (1 + 0.1 * np.sin(i / 2))
            far = (xx / (240 * brim)) ** 2 + (yy / (150 * brim)) ** 2
            frames[i][far < 1] = (14, 12, 12)
            frames[i][far < skin] = (np.array((110, 140, 200)) + rng.normal(0, uneven, (int((far < skin).sum()), 1))).clip(0, 255)
        project, scene = self.scene(self.save("face.mkv", frames), objects=[{"area": [0, 0, 0.6, 0.7], "samples": [{"at": 1, "point": [0.3, 0.05]}]}])
        found, done = self.render(project, scene)
        self.assertEqual({r["left"] for r in found["rows"]}, {False})
        self.assertLess(np.abs(done[12:48] - truth[12:48])[:, :110, :150].mean((1, 2, 3)).max(), 15)
        self.assertLess(np.abs(done[12:48] - truth[12:48])[:, :25, :40].mean((1, 2, 3)).max(), 20)

    def test_奥に見える小さい顔も_続けて消す(self):
        self.face(0.05, 0)

    def test_奥に見える小さくむらのある顔も_続けて消す(self):
        self.face(0.1, 6)

    def test_奥に見える大きい顔も_続けて消す(self):
        self.face(0.36, 0)

    def test_奥に見える大きくむらのある顔も_続けて消す(self):
        self.face(0.5, 6)

    def test_隅を斜めに横切る物では_隅の景色を消さない(self):
        yy, xx = np.mgrid[:H, :W]
        frames = scenery(60)
        for f in frames[10:50]:
            f[(xx + yy >= 150) & (xx + yy < 200)] = (14, 12, 12)
        project, scene = self.scene(self.save("slant.mkv", frames), objects=[{"area": [0, 0, 0.5, 0.6], "samples": [{"at": 1, "point": [0.13, 0.24]}]}], least=0)
        _, done = self.render(project, scene)
        change = np.abs(done - self.bare(project, scene))
        self.assertLess(change[:, :50, :60].mean(), 2)
        self.assertGreater(change[20:40, 80:90, 80:90].mean(), 60)

    def test_画面の全体が物の色になるコマがあっても_ほかのコマを仕上げる(self):
        """レンズを手で覆ったときや、暗転である。"""
        frames = cover(scenery(65), lambda i: 10 <= i < 40)
        for f in frames[48:56]:
            f[:] = (14, 12, 12)
        project, scene = self.scene(self.save("dark.mkv", frames), objects=[{**HAT, "samples": [{"at": 1, "point": [0.03, 0.04]}]}])
        found, done = self.render(project, scene)
        self.assertEqual(len(done), scene["out"])
        self.assertGreater(done[12:38, 5:50, 5:90].mean((1, 2, 3)).min(), 80)
        # 黒い画面の隅だけに、景色を浮かせない
        self.assertLess(done[49:55].max(), 40)
        self.assertEqual([(r["left"], r["from"] in range(46, 50)) for r in found["rows"]], [(False, False), (True, True)])

    def test_細いひもも_見つけて取り除く(self):
        """縁の外の模様まで面の粗さに数えると、細い物は見つからない。"""
        clean = scenery(60)
        truth = np.array(clean).astype(np.int16)
        project, scene = self.scene(self.save("thin.mkv", block(clean, lambda i: 10 <= i < 50, 100, 0, 12, H)), least=0,
                                    objects=[{"area": [0, 0, 0.5, 1], "samples": [{"at": 1, "point": [106 / W, 0.1]}]}])
        _, done = self.render(project, scene)
        self.assertLess(np.abs(done[12:48] - truth[12:48])[:, :, 100:112].mean((1, 2, 3)).max(), 15)

    def edges_at(self, x):
        """物の縁が、縮めた画像の画素の境目からずれる位置を選んである。"""
        clean = scenery(60)
        truth = np.array(clean).astype(np.int16)
        project, scene = self.scene(self.save("at.mkv", block(clean, lambda i: 10 <= i < 50, x, 0, 40, H)), least=0,
                                    objects=[{"area": [0, 0, 0.5, 1], "samples": [{"at": 1, "point": [(x + 20) / W, 0.1]}]}])
        _, done = self.render(project, scene)
        off = (done[15:45] - truth[15:45])[:, :, x:x + 40].mean((0, 1, 3))
        self.assertLess(np.abs(off).max(), 9)

    def test_物の位置によらず_縁が残らない(self):
        self.edges_at(24)

    def test_物の位置がずれても_縁が残らない(self):
        self.edges_at(40)

    def test_残す範囲は_物が小さい所で切り替える(self):
        code = ("import sys, json; sys.path.insert(0, sys.argv[1]); from fill import leave\n"
                "sizes = [100] * 40 + [10] * 5 + [100] * 40 + [10] * 5 + [100] * 40; real = [1] * 60 + [0] * 10 + [1] * 60\n"
                "print(json.dumps(leave(sizes, real, 0.5, 10).tolist()))")
        kept = json.loads(subprocess.run([str(TOOL_PYTHON), "-c", code, str(SCRIPTS / "drs")], capture_output=True, check=True, env=dict(os.environ)).stdout)
        self.assertEqual([i for i in range(130) if kept[i] != kept[i - 1]], [45, 85])


class ObjectTest(unittest.TestCase):
    def test_広く長く隠す所だけを_難しいとみなす(self):
        for seconds, share, want in ((60, 0.02, "易しい"), (1, 0.2, "試す"), (10, 0.05, "試す"), (4, 0.15, "難しい"), (0.1, 1.0, "難しい")):
            self.assertEqual(erase.difficulty(seconds, share), want, (seconds, share))

    def test_見本に取り除く所が無ければ_最も長く写る所を足す(self):
        shown = [{"scene": 2, "shown": [[30, 31], [50, 58]]}, {"scene": 5, "shown": [[7, 9]]}]
        self.assertEqual(erase.example(shown, [(1, 0), (2, 10)], 15), (2, 50))
        self.assertIsNone(erase.example(shown, [(1, 0), (2, 20)], 15))
        self.assertIsNone(erase.example([{"scene": 2, "shown": []}], [(1, 0)], 15))

    def test_読み取れない指定は断る(self):
        check = REGISTRY["erase"].params["objects"].check
        self.assertEqual(check("x", [{**HAT, "from": "0:10", "to": "0:20"}])[0]["to"], 20)
        for wrong in ("hat", [{}], [{**HAT, "area": [0, 0, 0, 1]}], [{**HAT, "area": [0.6, 0, 0.5, 1]}], [{**HAT, "samples": []}],
                      [{**HAT, "samples": [{"at": 1, "point": [0.9, 0.9]}]}], [{**HAT, "from": 3, "to": 2}], [{**HAT, "colour": "black"}],
                      [{**HAT, "area": [0, 0, True, 1]}], [{**HAT, "samples": [{"point": [0, 0]}]}]):
            with self.subTest(wrong=wrong), self.assertRaises(SkillError):
                check("x", wrong)

    def plan(self, objects=(), whole=(), sources=None):
        sources = sources or [source()]
        return check_plan({"params": {"erase": {"objects": list(whole)}}, "scenes": [
            {"id": 1, "source": "s01", "start": 100, "end": 160, "params": {"erase": {"objects": list(objects)}} if objects else {}}]}, sources)

    def test_元に戻す時間は_場面の中だけに書ける(self):
        info = source("s01", 60)
        plan = lambda whole, own: {"params": {"erase": whole}, "scenes": [{"id": 1, "source": "s01", "start": 10, "end": 20, "params": {"erase": own}}]}
        check_plan(plan({}, {"keep": [[12, 13]]}), [info])
        for whole, own in (({"keep": [[12, 13]]}, {}), ({}, {"keep": [[21, 22]]})):
            with self.subTest(whole=whole), self.assertRaisesRegex(SkillError, "erase.keep"):
                check_plan(plan(whole, own), [info])

    def test_手本の素材を番号にそろえ_場面の外の時刻は断る(self):
        two = [source(), source("s02", name="b.mp4")]
        sample = {"at": 5, "point": [0.1, 0.1]}
        got = self.plan([{**HAT, "samples": [{**sample, "source": "b.mp4"}, sample]}], sources=two)["scenes"][0]["params"]["erase"]["objects"][0]
        self.assertEqual([s["source"] for s in got["samples"]], ["s02", "s01"])
        self.assertEqual(self.plan(whole=[HAT])["scenes"][0]["params"]["erase"]["objects"][0]["samples"][0]["source"], "s01")
        for bad in ({"objects": [{**HAT, "from": 10, "to": 20}]}, {"objects": [{**HAT, "samples": [{"at": 999, "point": [0.1, 0.1]}]}]},
                    {"whole": [{**HAT, "from": 110}]}, {"whole": [HAT], "sources": two}):
            with self.subTest(bad=bad), self.assertRaises(SkillError):
                self.plan(**bad)
