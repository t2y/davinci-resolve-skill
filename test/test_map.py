"""GPX の照合と地図。地図の画像は取らず、その場で作ったものを使う。"""

import io
import json
import os
import subprocess
import unittest
from contextlib import redirect_stdout
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np
from drs import analyze, blur, build, cli, editplan, environment, overlay, track, video
from drs.media import probe
from drs.ops import REGISTRY
from drs.params import resolve_params
from drs.project import Project
from drs.util import SkillError

from .helpers import TOOL_PYTHON, TempCase, ffmpeg, source

BEGIN = datetime(2026, 5, 3, 1, 0, 0, tzinfo=UTC)


def write_gpx(path, minutes=60, step=20, ele=True, time=True, north=0.00018):
    """北へ、20 秒で約 20 m 進む軌跡。"""
    rows = []
    for i in range(minutes * 60 // step + 1):
        tall = f"<ele>{100 + i}</ele>" if ele else ""
        when = f"<time>{(BEGIN + timedelta(seconds=i * step)).isoformat().replace('+00:00', 'Z')}</time>" if time else ""
        rows.append(f'<trkpt lat="{35 + i * north:.6f}" lon="135.0">{tall}{when}</trkpt>')
    path.write_text(f'<?xml version="1.0"?><gpx xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>{"".join(rows)}</trkseg></trk></gpx>')
    return path


class Scenes:
    def scenes(self, gpx, starts, begin=0, **p):
        file = source(name="A_20260503100000.mp4", duration=3600.0, fps="30/1", created=(BEGIN + timedelta(seconds=begin)).isoformat())
        params = resolve_params(REGISTRY, {"map": {"track": str(gpx), **p}})
        return [{"id": i, "source": "s01", "kind": "normal", "speed": 1, "start": s, "stop": s + d, "first": s * 30, "end": (s + d) * 30, "seconds": d, "fps": "30/1",
                 "file": file, "params": params} for i, (s, d) in enumerate(starts, 1)]


class TrackTest(Scenes, TempCase):
    def test_点の間は_時刻の割合で補う(self):
        t = track.Track(str(write_gpx(self.tmp / "a.gpx")))
        here = t.at(BEGIN.timestamp() + 30)
        self.assertAlmostEqual(here["lat"], 35 + 1.5 * 0.00018, places=7)
        self.assertAlmostEqual(here["ele"], 101.5)
        self.assertAlmostEqual(here["metres"], 30, delta=0.5)
        self.assertIsNone(t.at(BEGIN.timestamp() - 1))
        self.assertIsNone(t.at(BEGIN.timestamp() + 3601))

    def test_使えないファイルは_理由を知らせる(self):
        (self.tmp / "bad.gpx").write_text("<gpx>")
        for path, message in ((self.tmp / "no.gpx", "ありません"), (self.tmp / "bad.gpx", "読めません"), (write_gpx(self.tmp / "t.gpx", time=False), "時刻の付いた")):
            with self.subTest(path.name), self.assertRaisesRegex(SkillError, message):
                track.read(str(path))

    def test_撮影の時刻は_名前と埋め込みの差から時差を求める(self):
        want = datetime(2026, 5, 3, 1, 0, 0, tzinfo=UTC).timestamp()
        clock = lambda name, created: track.shot_clock({"path": f"/v/{name}", "created": created})
        self.assertEqual(clock("DJI_20260503100000_0001_D.MP4", "2026-05-03T01:00:02.000000Z"), want)
        self.assertEqual(clock("GX_20260502_200000.mp4", "2026-05-03T01:00:01Z"), want)
        self.assertEqual(clock("GX010001.MP4", "2026-05-03T01:00:00Z"), want)
        self.assertIsNone(clock("a.mp4", None))
        # 差が無いか、埋め込みの時刻が無ければ、このパソコンの時間帯の時刻とみなす
        local = datetime(2026, 5, 3, 10, 0, 0).astimezone().timestamp()
        self.assertEqual([clock("A_20260503_100000.mp4", c) for c in (None, "2026-05-03T10:00:00Z")], [local, local])

    def test_始めと終わりと_進んだ所と_見せたい区間に出す(self):
        gpx = write_gpx(self.tmp / "a.gpx")
        # 1 秒に約 1 m 進む。300 秒では足りず、700 秒なら 500 m を超える
        scenes = self.scenes(gpx, [(0, 10), (300, 10), (700, 10), (800, 2), (900, 4), (1000, 10), (1050, 10)])
        self.assertEqual(track.choose(scenes)[1], {1: 6, 7: 6}, "3 は終わりに近いので、終わりだけにする")
        self.assertEqual(track.choose(scenes[:4] + self.scenes(gpx, [(0, 1)] * 4 + [(1900, 10)])[4:])[1], {1: 6, 3: 6, 5: 6})
        marks = [{"source": "s01", "start": 901, "end": 903}]
        self.assertEqual(track.choose(scenes, marks)[1], {1: 6, 5: 4, 7: 6})
        scenes[1]["params"] = resolve_params(REGISTRY, scenes[1]["params"], {"map": {"show": "on", "seconds": 3}})
        scenes[6]["params"] = resolve_params(REGISTRY, scenes[6]["params"], {"map": {"show": "off"}})
        self.assertEqual(track.choose(scenes)[1], {1: 6, 2: 3, 6: 6})
        self.assertEqual(track.choose(self.scenes(gpx, [(0, 10)], track=None)), (None, {}))

    def test_時刻が合わなければ_両方の範囲を知らせる(self):
        gpx = write_gpx(self.tmp / "a.gpx")
        unnamed = lambda scenes: [{**s, "file": {**s["file"], "path": "/v/x.mp4"}} for s in scenes]
        with self.assertRaisesRegex(SkillError, "重なりません.*offset_seconds"):
            track.choose(unnamed(self.scenes(gpx, [(0, 10)], begin=-7200)))
        self.assertEqual(track.choose(unnamed(self.scenes(gpx, [(0, 10)], begin=-7200, offset_seconds=7200)))[1], {1: 6})

    def test_隠した始めと終わりは_地図の範囲にも入らない(self):
        t = track.Track(str(write_gpx(self.tmp / "a.gpx")))
        full, part = track.frame(t, 0), track.frame(t, 500)
        self.assertEqual((full["first"], full["last"]), (0, 180))
        self.assertTrue(all(500 <= t.metres[i] <= t.metres[-1] - 500 for i in (part["first"], part["last"])))
        y = track.pixel(*t.points[0][1:3], part["zoom"])[1]
        self.assertGreater(y, part["y"] + part["height"])
        self.assertLessEqual(max(full["width"], full["height"]), track.PIXELS)
        with self.assertRaisesRegex(SkillError, "長すぎ"):
            track.frame(t, 5000)

    def test_場面に書けるのは_出し方だけ(self):
        plan = lambda p: editplan.check_plan({"params": {"condense": {"target_seconds": 10}}, "scenes": [
            {"id": 1, "source": "s01", "start": 0, "end": 10, "kind": "normal", "params": {"map": p}}]}, [source()])
        self.assertEqual(plan({"show": "off"})["scenes"][0]["params"]["map"]["show"], "off")
        with self.assertRaisesRegex(SkillError, "show、seconds、place だけ"):
            plan({"track": "a.gpx"})

    def test_出典を消す設定は無い(self):
        self.assertFalse([name for name in REGISTRY["map"].params if "credit" in name or "source" in name])
        for spec in track.MAPS.values():
            self.assertTrue("地理院タイル" in spec["shown"] and "追記" in spec["shown"] and "国土地理院" in spec["credit"])


@unittest.skipUnless(TOOL_PYTHON, "OpenCV がありません")
class CardTest(Scenes, TempCase):
    def setUp(self):
        super().setUp()
        for target, name, value in ((environment, "venv_python", lambda: TOOL_PYTHON), (analyze, "gpu", lambda: False), (video, "gpu", lambda: False),
                                    (blur, "gpu", lambda: False), (track, "_fetch", self.fetch)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        os.environ["DRS_THREADS"] = "3"
        self.fetched = []

    def fetch(self, url, file):
        self.fetched.append(url)
        ffmpeg("-f", "lavfi", "-i", "color=0xf0f0e0:s=256x256", "-frames:v", "1", file)

    def scene(self, **p):
        path = self.tmp / "A_20260503100000.mp4"
        ffmpeg("-f", "lavfi", "-i", "color=0x204020:s=1280x720:r=30:d=12",
               "-metadata", "creation_time=2026-05-03T01:00:00Z", "-c:v", "libx264", "-pix_fmt", "yuv420p", path)
        gpx = write_gpx(self.tmp / "a.gpx")
        project = Project(self.tmp / "work")
        project.create([path], "default")
        [scene] = build.compile_scenes(project, {"scenes": [{"id": 1, "source": "s01", "start": 1, "end": 11, "kind": "normal", "speed": 1}]})
        params = resolve_params(REGISTRY, {"map": {"track": str(gpx), "place": "bottom-left", "seconds": 4, **p}, "stabilize": {"method": "off"}})
        return project, {**scene, "fps": "30/1", "params": params}, str(path)

    def light(self, path, x, y, w, h):
        """1 秒ごとの、指定した所の明るさ。"""
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"crop={w}:{h}:{x}:{y},fps=2,scale=1:1:flags=area", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                             capture_output=True, check=True).stdout
        return list(raw)

    def test_決めた時間だけ_決めた隅に出る(self):
        project, scene, path = self.scene()
        size = {"width": 1280, "height": 720}
        route, shown = track.choose([scene])
        made = overlay.card(project, scene, route, shown[1], size, path)
        got = probe(Path(made["file"]))
        self.assertLessEqual(got["width"], 1280 * 0.23)
        self.assertLessEqual(made["y"] + got["height"], 720)
        for lead in (0.0, 1.0):
            out = video.render_scene(project, scene, size, None, card=made, lead=lead)
            self.assertEqual(probe(out)["duration"], 10)
            card, rest = self.light(out, made["x"] + 20, made["y"] + 20, 100, 60), self.light(out, 1280 - 200, 20, 100, 60)
            self.assertLess(max(rest) - min(rest), 3)
            begin = int((made["at"] + lead + 1) * 2)
            self.assertGreater(min(card[begin:begin + 4]), 180)
            self.assertLess(max(card[int((made["at"] + lead + 4.6) * 2):]), 60)
        count = len(self.fetched)
        self.assertGreater(count, 0)
        overlay.card(project, scene, route, shown[1], {"width": 640, "height": 360}, path)
        self.assertEqual(len(self.fetched), count, "一度取った地図の画像は、取り直さない")

    def test_1本の動画だけに出せる(self):
        _, scene, path = self.scene()
        out, gpx = self.tmp / "out.mp4", scene["params"]["map"]["track"]
        with redirect_stdout(io.StringIO()) as text:
            self.assertEqual(cli.main(["map", path, "-o", str(out), "--set", f"track={gpx}", "--set", "place=top-left", "--set", "seconds=3"]), 0)
        got = json.loads(text.getvalue())["map"]
        self.assertEqual(got["scenes"], [{"scene": 1, "place": "top-left", "seconds": 3}])
        self.assertIn("国土地理院", got["credit"])
        card = self.light(out, 60, 40, 100, 60)
        self.assertGreater(card[4], 180)
        self.assertLess(card[10], 60)
        self.assertEqual(cli.main(["map", path, "-o", str(self.tmp / "no.mp4")]), 1)

    def test_ルートの端を隠すと_線にも現在地にも出ない(self):
        t = track.Track(str(write_gpx(self.tmp / "h.gpx")))
        project, scene, path = self.scene(hide_ends_m=1000)
        for start, seen in ((1, False), (1800, True), (3500, False)):
            with self.subTest(start), mock.patch.object(project, "cached", side_effect=lambda kind, key, *_: jobs.append(key[-1]) or Path("card.mkv")):
                jobs = []
                overlay.card(project, {**scene, "first": start * 30, "end": (start + 10) * 30}, t, 4, {"width": 1280, "height": 720}, path)
                [job] = jobs
                self.assertGreaterEqual(job["metres"][0], 1000)
                self.assertLessEqual(job["metres"][-1], t.metres[-1] - 1000)
                self.assertEqual((len(job["route"]), len(job["heights"])), (len(job["metres"]), len(job["metres"])))
                self.assertEqual({p is not None for p in job["places"]}, {seen})
        # 隠した所で始まる場面には、地図そのものを出さない
        spots = [(0, 10), (900, 10), (1800, 10), (3500, 10)]
        self.assertEqual(track.choose(self.scenes(self.tmp / "h.gpx", spots, hide_ends_m=1000))[1], {3: 6})
        self.assertEqual(track.choose(self.scenes(self.tmp / "h.gpx", spots))[1], {1: 6, 2: 6, 3: 6, 4: 6})
        with self.assertRaisesRegex(SkillError, "隠した所"):
            track.choose(self.scenes(self.tmp / "h.gpx", spots, hide_ends_m=1000, show="on"))
        # 残りが無いときに、隠さずにルート全体を出してはいけない
        for hide in (t.metres[-1] / 2 - 1, t.metres[-1] / 2, 50000):
            with self.subTest(hide), self.assertRaisesRegex(SkillError, "長すぎて"):
                track.frame(t, hide)
        self.assertEqual(track.shown_part(t, 0), (0, len(t.points) - 1))

    def test_出典の帯がある(self):
        project, scene, path = self.scene()
        made = overlay.card(project, scene, track.Track(scene["params"]["map"]["track"]), 4, {"width": 1920, "height": 1080}, path)
        got = probe(Path(made["file"]))
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", "2", "-i", made["file"], "-frames:v", "1", "-vf", f"crop={got['width']}:20:0:{got['height'] - 21}",
                              "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
        band = np.frombuffer(raw, np.uint8)
        self.assertGreater((band > 180).sum(), 100)
        self.assertGreater((band < 90).sum(), band.size * 0.5)

    def test_標高が無くても_縦に長いルートでも_画面に収まる(self):
        t = track.Track(str(write_gpx(self.tmp / "b.gpx", ele=False)))
        area = track.frame(t, 0)
        for wide in (0.1, 0.23, 0.5):
            for size in ({"width": 1920, "height": 1080}, {"width": 1080, "height": 1920}):
                card = overlay.shape(area, wide, size, False)
                self.assertEqual(card["graph"], 0)
                for x, y in overlay.positions(card, size).values():
                    self.assertTrue(x >= 0 and y >= 0 and x + card["width"] <= size["width"] and y + card["height"] <= size["height"])

    def test_細かい物の少ない隅を選ぶ(self):
        still = self.tmp / "s.jpg"
        ffmpeg("-f", "lavfi", "-i", "nullsrc=s=960x540,geq=lum='if(lt(X,480)*lt(Y,270),120,random(1)*255)':cb=128:cr=128", "-frames:v", "1", still)
        code = ("import json,sys,types; m=types.ModuleType('people'); m.People=lambda *a:(lambda i,heads=False: json.loads(sys.argv[2])); sys.modules['people']=m; import card;"
                "print(json.dumps(card.corners(json.loads(sys.argv[1]))))")
        places = {"top-left": [0.02, 0.02, 0.23, 0.4], "top-right": [0.75, 0.02, 0.23, 0.4], "bottom-left": [0.02, 0.58, 0.23, 0.4]}
        job = {"person": "", "pose": "", "gpu": False, "threads": 1, "files": [str(still)], "places": places}
        folder = Path(overlay.__file__).parent
        ask = lambda boxes: json.loads(subprocess.run([str(TOOL_PYTHON), "-c", code, json.dumps(job), json.dumps(boxes)],
                                                      capture_output=True, check=True, cwd=folder).stdout)["place"]
        self.assertEqual(ask([]), "top-left")
        # 人がいる隅は、模様が少なくても避ける
        self.assertNotEqual(ask([[40, 40, 150, 200, 0.9]]), "top-left")
