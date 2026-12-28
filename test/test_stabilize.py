"""揺れの補正。揺れる動画を合成し、測った動きと、補正したあとの動画を確かめる。"""

import json
import os
import subprocess
import time
import unittest
from contextlib import redirect_stdout
from fractions import Fraction
from io import StringIO
from pathlib import Path
from unittest import mock

import numpy as np
from drs import analyze, cli, environment, estimate, motion, video
from drs.media import probe

from .helpers import SCRIPTS, TOOL_PYTHON, TempCase, ffmpeg, make_video

ASPECT = 16 / 9


def swing(seconds=8, fps=30, degrees=4.0, period=1.0, pan=0.0):
    """period 秒の周期で回転し、pan (画面の幅/秒) でゆっくり右へ振る動き。"""
    t = np.arange(int(seconds * fps)) / fps
    path = np.stack([pan * t, 0 * t, np.radians(degrees) * np.sin(2 * np.pi * t / period)], 1)
    return np.diff(path, axis=0)


class PlanFixTest(TempCase):
    def left(self, steps, fix, column=2):
        path = np.vstack([np.zeros(3), np.cumsum(steps, 0)])
        turn = lambda p: np.sqrt(np.mean(np.diff(p) ** 2))
        return turn((path + fix)[:, column]) / turn(path[:, column])

    def test_歩く周期の回転を_半分より小さくする(self):
        steps = swing()
        fix, zoom, shake = motion.plan_fix(steps, 30, 0.5, 1.3, ASPECT)
        self.assertLess(self.left(steps, fix), 0.2)
        self.assertLessEqual(zoom, 1.3)
        self.assertGreater(shake, 1)

    def test_上限を超えず_画面の端も空かない(self):
        for cap in (1.0, 1.02, 1.1, 1.2, 1.3):
            for degrees in (1, 4, 12):
                with self.subTest(cap=cap, degrees=degrees):
                    fix, zoom, _ = motion.plan_fix(swing(degrees=degrees), 30, 0.5, cap, ASPECT)
                    self.assertLessEqual(zoom, cap)
                    self.assertLessEqual(motion.needed_zoom(fix, ASPECT).max(), zoom + 1e-5)

    def test_ゆっくり振る動きは残す(self):
        steps = swing(degrees=0.0, pan=0.05)
        fix, zoom, shake = motion.plan_fix(steps, 30, 0.5, 1.3, ASPECT)
        self.assertAlmostEqual(self.left(steps, fix, 0), 1, places=2)
        self.assertLess(shake, 0.1)
        self.assertLess(zoom, 1.01)

    def test_短い場面でも落ちない(self):
        for count in range(1, 12):
            fix, _, _ = motion.plan_fix(swing()[:count], 30, 0.5, 1.2, ASPECT)
            self.assertEqual(len(fix), count + 1)

    def test_必要な拡大率は_四隅が画面の中に入る大きさである(self):
        rng = np.random.default_rng(0)
        for dx, dy, angle in zip(rng.uniform(-0.05, 0.05, 200), rng.uniform(-0.05, 0.05, 200), rng.uniform(-0.1, 0.1, 200), strict=True):
            fix = np.array([[dx, dy, angle]])
            zoom = motion.needed_zoom(fix, ASPECT)[0]
            m = np.vstack([motion.matrix(fix[0], zoom, 1601, 901, 1601), [0, 0, 1]])
            corners = np.linalg.inv(m) @ np.array([[0, 1600, 0, 1600], [0, 0, 900, 900], [1, 1, 1, 1]])
            self.assertGreaterEqual(corners[:2].min(), -1.5)
            self.assertLessEqual(corners[0].max(), 1601.5)
            self.assertLessEqual(corners[1].max(), 901.5)


class StraightenTest(TempCase):
    """隣のコマどうしの動きは、積み重ねると少しずつずれる。離れたコマの照合で、そのずれを消す。"""

    def drifting(self, count=901, wrong=0):
        rng = np.random.default_rng(0)
        true = np.stack([0.02 * np.sin(np.arange(count) / k) for k in (40, 55, 70)], 1)
        steps = np.diff(true, axis=0) + rng.normal(0.0004, 0.001, (count - 1, 3))
        links = [(i, i + n * motion.ANCHOR, true[i + n * motion.ANCHOR] - true[i] + rng.normal(0, 0.0005, 3))
                 for i in range(0, count, motion.ANCHOR) for n in motion.REACH if i + n * motion.ANCHOR < count]
        for k in rng.choice(len(links), int(len(links) * wrong), replace=False):
            links[k] = (*links[k][:2], links[k][2] + rng.uniform(-0.3, 0.3, 3))
        return true, steps, links

    def error(self, true, steps, gap=45):
        path = np.vstack([np.zeros(3), np.cumsum(steps, 0)])
        return np.sqrt(np.mean(((path[gap:] - path[:-gap]) - (true[gap:] - true[:-gap])) ** 2))

    def test_積み重なるずれを_半分より小さくする(self):
        for wrong in (0, 0.1):
            with self.subTest(wrong=wrong):
                true, steps, links = self.drifting(wrong=wrong)
                fixed = motion.straighten(steps, links)
                self.assertEqual(fixed.shape, steps.shape)
                self.assertLess(self.error(true, fixed), self.error(true, steps) * 0.3)

    def test_照合が無い所は_元の動きのままにする(self):
        _, steps, links = self.drifting()
        self.assertIs(motion.straighten(steps, []), steps)
        fixed = motion.straighten(steps, [link for link in links if link[1] < 300])
        np.testing.assert_allclose(fixed[330:], steps[330:], atol=1e-6)
        for count in (2, 3, 4, 7, 25, 26):
            self.assertEqual(len(motion.straighten(steps[:count], [link for link in links if link[1] <= count])), count)

    def test_長い場面でも_時間がかからない(self):
        true, steps, links = self.drifting(count=54001)
        begin = time.monotonic()
        motion.straighten(steps, links)
        self.assertLess(time.monotonic() - begin, 20)


class StrengthTest(TempCase):
    def test_早送りでは_早送り用の強さを使う(self):
        p = {"method": "auto", "from_shake": 0.5, "smooth_seconds": 0.5, "max_zoom": 1.2, "fast_smooth_seconds": 1.5, "fast_max_zoom": 1.4}
        got = [video.strength({"kind": k, "params": {"stabilize": p}}) for k in ("normal", "fast")]
        self.assertEqual(got, [{"smooth_seconds": 0.5, "max_zoom": 1.2}, {"smooth_seconds": 1.5, "max_zoom": 1.4}])


class FrameTest(TempCase):
    """読むコマと補正の番号が 1 コマでもずれると、補正がかえって揺れになる。"""

    def numbered(self, fps, count=240):
        path = self.tmp / f"n{Fraction(fps).numerator}.mkv"
        ffmpeg("-f", "lavfi", "-i", f"color=black:s=64x36:r={fps}:d={count / float(Fraction(fps)) + 0.01}", "-vf", "format=gray,geq=lum='N'",
               "-frames:v", count, "-c:v", "ffv1", path)
        return path

    def test_読むコマが_計算した番号と一致する(self):
        cases = [(1, "30000/1001", "30000/1001"), (3, "30000/1001", "30000/1001"), (2.6667, "30000/1001", "30000/1001"), (2.5, "25", "25"),
                 (1, "60000/1001", "30000/1001"), (3, "60000/1001", "30000/1001"), (1, "30000/1001", "60000/1001"), (1.4567, "25", "30")]
        for speed, source_fps, out_fps in cases:
            for first in (0, 7, 100):
                with self.subTest(speed=speed, source=source_fps, out=out_fps, first=first), mock.patch.object(video, "gpu", lambda: False):
                    scene = {"speed": speed, "file": {"fps": source_fps}, "fps": out_fps}
                    indexes = video.frame_indexes(24, speed, source_fps, out_fps)
                    read = video.frame_reader(self.numbered(source_fps), first, source_fps, len(set(indexes)), video.step_of(scene), 64, 36, "", False)
                    read[read.index("-vf") + 1] = read[read.index("-vf") + 1].replace("format=p010le", "format=gray")
                    raw = subprocess.run([*read, "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
                    got = [raw[i * 64 * 36 + 64 * 18 + 32] for i in range(len(raw) // (64 * 36))]
                    want = sorted({first + i for i in indexes})
                    self.assertEqual(got, want)

    def test_つなぎの余りは_素材の端を超えない(self):
        source = {"fps": "30/1", "duration": 10.0}
        base = {"file": source, "fps": "30/1", "speed": 1}
        self.assertEqual(video.handles({**base, "first": 0, "end_frame": 60, "out": 60}, 4), (0, 4))
        self.assertEqual(video.handles({**base, "first": 200, "end_frame": 299, "out": 99}, 4), (4, 1))
        got = video.with_handles({**base, "speed": 3, "first": 90, "end_frame": 180, "out": 30}, 4, 4)
        self.assertEqual((got["first"], got["end_frame"], got["out"]), (78, 192, 38))


@unittest.skipUnless(TOOL_PYTHON, "OpenCV のある Python がありません。`resolve-skill setup --yes` を実行してください")
class StabilizeTest(TempCase):
    def setUp(self):
        super().setUp()
        for target, name, value in ((environment, "venv_python", lambda: TOOL_PYTHON), (analyze, "require_python", lambda: TOOL_PYTHON),
                                    (video, "gpu", lambda: False), (estimate, "gpu", lambda: False)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def shaky(self, degrees=3, seconds=4, name="shaky.mp4"):
        """模様のある静止画を、1 秒周期で回して揺れた動画を作る。"""
        still, out = self.tmp / "still.png", self.tmp / name
        ffmpeg("-f", "lavfi", "-i", "nullsrc=s=1200x800,geq=lum='random(1)*255':cb=128:cr=128,avgblur=5,normalize", "-frames:v", "1", still)
        ffmpeg("-loop", "1", "-framerate", "30", "-t", seconds, "-i", still, "-f", "lavfi", "-i", f"sine=d={seconds}", "-vf",
               f"rotate={degrees}*PI/180*sin(2*PI*t):bilinear=1,crop=960:540,format=yuv420p", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16",
               "-c:a", "aac", out)
        return out

    def still(self, **extra):
        """測定を省き、動かさない補正を返す。音声や形式だけを確かめるテストで使う。測定そのものは、ほかのテストで確かめている。"""
        def fix(project, scene, _video):
            file = self.tmp / f"still-{scene['end_frame']}.npz"
            np.savez(file, fix=np.zeros((scene["end_frame"] - scene["first"], 3)), zoom=1.0, steps=np.zeros((scene["end_frame"] - scene["first"] - 1, 3)))
            return {"file": str(file), "method": "auto", "zoom": 1.0, "shake": 9.0, "before": 0.0, "after": 0.0}

        for module in (cli, video):
            patch = mock.patch.object(module, "measure_fix", fix)
            patch.start()
            self.addCleanup(patch.stop)

    def plain(self, seconds=4):
        """中身を問わないテストで使う、小さい動画。"""
        return make_video(self.tmp / f"plain{seconds}.mp4", seconds)

    def turning(self, path):
        info = probe(path)
        job = {"video": str(path), "first": 0, "end": 60, "from": 0, "to": 60, "fps": 30.0, "aspect": 16 / 9, "speed": 1, "step": 1.0,
               "smooth_seconds": 0.5, "max_zoom": 1.3, "out": str(self.tmp / "m.npz")}
        self.assertEqual(info["fps"], "30/1")
        return analyze.worker("motion.py", "fix", job, 120)["before"]

    def test_できた動画の回転が_半分より小さい(self):
        # 測定に時間がかかるので、揺れ 2 周期分だけの動画にする
        source = self.shaky(seconds=2)
        want = float(np.degrees(np.sqrt(np.mean(np.diff(np.radians(3) * np.sin(2 * np.pi * np.arange(60) / 30)) ** 2))))
        self.assertAlmostEqual(self.turning(source), want, delta=want * 0.1)
        with redirect_stdout(StringIO()) as shown:
            self.assertEqual(cli.main(["stabilize", str(source), "-o", str(self.tmp / "out.mp4"), "--set", "max_zoom=1.3"]), 0)
        report = json.loads(shown.getvalue())["stabilized"]
        after = self.turning(self.tmp / "out.mp4")
        self.assertLess(after, want * 0.5)
        self.assertAlmostEqual(after, report["roll_after"], delta=want * 0.1)
        self.assertLessEqual(report["zoom"], 1.3)
        made = probe(self.tmp / "out.mp4")
        self.assertEqual((made["width"], made["height"], made["duration"], made["audio"]["codec"]), (960, 540, 2.0, "aac"))

    def test_揺れない動画は_作り直さずに知らせる(self):
        self.assertEqual(cli.main(["stabilize", str(self.shaky(degrees=0, seconds=1)), "-o", str(self.tmp / "out.mp4")]), 1)
        self.assertFalse((self.tmp / "out.mp4").exists())

    def test_早送りでも_間引く前の動きで補正する(self):
        from drs.project import Project

        path = self.shaky(seconds=5)
        project = Project(self.tmp / "work")
        project.create([path], "default")
        [source] = project.sources()
        params = {"stabilize": {"method": "auto", "from_shake": 0.5, "max_zoom": 1.3, "smooth_seconds": 0.5, "fast_max_zoom": 1.3, "fast_smooth_seconds": 0.5}}
        scene = {"id": 1, "kind": "fast", "speed": 3, "first": 15, "end_frame": 135, "out": 40, "fps": "30/1", "file": source, "params": params}
        fix = video.measure_fix(project, scene, path)
        out = video.render_scene(project, scene, {"width": 960, "height": 540}, video.Effects(fix))
        self.assertAlmostEqual(probe(out)["duration"], 40 / 30, delta=0.01)
        self.assertLess(fix["after"], fix["before"] * 0.5)
        # 拡大の上限だけを変えたときは、動きを測り直さない
        with mock.patch.object(video, "worker", side_effect=analyze.worker) as called:
            video.measure_fix(project, {**scene, "params": {"stabilize": {**params["stabilize"], "fast_max_zoom": 1.5}}}, path)
        self.assertEqual([c.args[1] for c in called.call_args_list], ["fix"])

    def test_音声の長さが映像と違うmp4も_そのまま補正できる(self):
        self.lengths("mp4")

    def test_音声の長さが映像と違うmkvも_そのまま補正できる(self):
        self.lengths("mkv")

    def lengths(self, kind):
        self.still()
        shaky = self.plain()
        for seconds in (3.4, 4.13, 5.0):
            with self.subTest(seconds=seconds, kind=kind):
                source, out = self.tmp / f"a{seconds}.{kind}", self.tmp / f"b{seconds}{kind}.mp4"
                ffmpeg("-i", shaky, "-f", "lavfi", "-i", f"sine=d={seconds}", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", source)
                with redirect_stdout(StringIO()):
                    self.assertEqual(cli.main(["stabilize", str(source), "-o", str(out)]), 0)
                self.assertAlmostEqual(probe(out)["audio"]["duration"], seconds, delta=0.08)
                self.assertAlmostEqual(probe(out)["duration"], 4, delta=0.04)

    def test_音声が遅れて始まる動画でも_遅れを残す(self):
        self.still()
        shaky = self.plain()
        for kind in ("mp4", "mov", "mkv"):
            with self.subTest(kind):
                source, out = self.tmp / f"late.{kind}", self.tmp / f"late-{kind}.mp4"
                ffmpeg("-i", shaky, "-itsoffset", "1", "-f", "lavfi", "-i", "sine=d=3", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", source)
                with redirect_stdout(StringIO()):
                    self.assertEqual(cli.main(["stabilize", str(source), "-o", str(out)]), 0)
                begin = [float(subprocess.run(["ffprobe", "-v", "error", "-select_streams", kind_, "-show_entries", "stream=start_time", "-of", "csv=p=0", out],
                                              capture_output=True, text=True, check=True).stdout.strip().strip(",")) for kind_ in ("v:0", "a:0")]
                self.assertAlmostEqual(begin[1] - begin[0], 1, delta=0.05)

    def test_GPUで読めないproresも_同じように扱える(self):
        self.unusual("prores")

    def test_GPUで読めない422も_同じように扱える(self):
        self.unusual("hevc422")

    def test_RGBの動画も_同じように扱える(self):
        self.unusual("rgb")

    def test_とても小さい動画も_同じように扱える(self):
        self.unusual("tiny")

    def unusual(self, name):
        """GPU の無い PC では、CPU の処理だけを確かめる。"""
        from drs.project import Project

        kinds = {"prores": ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"],
                 "hevc422": ["-c:v", "libx265", "-x265-params", "log-level=none", "-pix_fmt", "yuv422p10le"],
                 "rgb": ["-c:v", "libx264rgb", "-pix_fmt", "rgb24"], "tiny": ["-vf", "scale=128:72", "-c:v", "libx264", "-pix_fmt", "yuv420p"]}
        self.still()
        base, real_gpu = self.plain(seconds=2), analyze.gpu()
        params = {"stabilize": {"method": "auto", "from_shake": 0, "max_zoom": 1.3, "smooth_seconds": 0.5, "fast_max_zoom": 1.3, "fast_smooth_seconds": 0.5}}
        for encode in [kinds[name]]:
            path = self.tmp / f"{name}.mov"
            ffmpeg("-i", base, "-an", *encode, path)
            for module in (analyze, video, estimate):
                patch = mock.patch.object(module, "gpu", lambda: real_gpu)
                patch.start()
                self.addCleanup(patch.stop)
            with self.subTest(name):
                project = Project(self.tmp / f"w-{name}")
                project.create([path], "default")
                [source] = project.sources()
                self.assertTrue(Path(analyze._decode(project, source)["proxy"]).is_file())
                scene = {"id": 1, "kind": "normal", "speed": 1, "first": 0, "end_frame": 60, "out": 60, "fps": "30/1", "file": source, "params": params}
                fix = video.measure_fix(project, scene, path)
                size = {"width": source["width"], "height": source["height"]}
                for made in (fix, None):
                    got = probe(video.render_scene(project, scene, size, video.Effects(made)))
                    self.assertEqual((got["duration"], got["width"]), (2.0, source["width"]))
                    self.assertNotEqual(got["matrix"], "gbr")

    def test_無音の音声がある動画も_補正できる(self):
        self.still()
        shaky, silent = self.plain(), self.tmp / "silent.mov"
        ffmpeg("-i", shaky, "-f", "lavfi", "-i", "anullsrc", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "pcm_s16le", "-shortest", silent)
        with redirect_stdout(StringIO()):
            self.assertEqual(cli.main(["stabilize", str(silent), "-o", str(self.tmp / "out.mp4")]), 0)
        # LPCM は mp4 では再生できないソフトが多いので、AAC にする
        self.assertEqual(probe(self.tmp / "out.mp4")["audio"]["codec"], "aac")

    def test_狭い範囲のBT709の_明るさと色の印が変わらない(self):
        self.colours("狭い範囲の BT.709")

    def test_全範囲の8bitの_明るさと色の印が変わらない(self):
        self.colours("全範囲の 8bit")

    def test_全範囲のHLGの_明るさと色の印が変わらない(self):
        self.colours("全範囲の HLG")

    def test_狭い範囲のHLGの_明るさと色の印が変わらない(self):
        self.colours("狭い範囲の HLG")

    def colours(self, only):
        from drs.project import Project

        cases = {"狭い範囲の BT.709": ("tv", "bt709", "bt709", "bt709", "yuv420p"), "全範囲の 8bit": ("pc", "bt709", "bt709", "bt709", "yuvj420p"),
                 "全範囲の HLG": ("pc", "bt2020nc", "bt2020", "arib-std-b67", "yuv420p10le"), "狭い範囲の HLG": ("tv", "bt2020nc", "bt2020", "arib-std-b67", "yuv420p10le")}
        params = {"stabilize": {"method": "auto", "from_shake": 0, "max_zoom": 1.3, "smooth_seconds": 0.5, "fast_max_zoom": 1.3, "fast_smooth_seconds": 0.5}}

        def light(path):
            """範囲の印に従って 0-255 に直した、中央の明るさ。"""
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", "crop=40:40,scale=out_range=pc,format=gray", "-frames:v", "20", "-f", "rawvideo", "-"],
                                 capture_output=True, check=True).stdout
            return np.frombuffer(raw, np.uint8).mean()

        self.still()
        real_gpu = analyze.gpu()
        for i, (name, (level, matrix, primaries, transfer, pixels)) in enumerate([(only, cases[only])]):
            path = self.tmp / f"c{i}.mp4"
            encode = ["-c:v", "libx265", "-x265-params", "log-level=none"] if pixels.endswith("10le") else ["-c:v", "libx264"]
            ffmpeg("-f", "lavfi", "-i", "color=c=0xB0B0B0:s=320x180:r=30:d=1", "-vf",
                   f"scale=out_range={level}:out_color_matrix=bt709,format={pixels},setparams=range={level}:colorspace={matrix}:color_primaries={primaries}:color_trc={transfer}",
                   *encode, "-preset", "ultrafast", path)
            project = Project(self.tmp / f"w{i}")
            project.create([path], "default")
            [source] = project.sources()
            self.assertEqual(source["full_range"], level == "pc")
            scene = {"id": 1, "kind": "normal", "speed": 1, "first": 0, "end_frame": 30, "out": 30, "fps": "30/1", "file": source, "params": params}
            fix, want = video.measure_fix(project, scene, path), light(path)
            for gpu in {False, real_gpu}:
                for made in (fix, None):
                    with self.subTest(name, gpu=gpu, 補正=bool(made)), mock.patch.object(video, "gpu", lambda gpu=gpu: gpu):
                        out = video.render_scene(project, scene, {"width": 320, "height": 180}, video.Effects(made))
                        self.assertAlmostEqual(light(out), want, delta=1.5)
                        got = probe(out)
                        self.assertEqual((got["matrix"], got["primaries"], got["transfer"], got["full_range"]), (matrix, primaries, transfer, False))

    def test_縦横比の違う素材は_余白を回さずに収める(self):
        from drs.project import Project

        project = Project(self.tmp / "work")
        self.still()
        project.create([make_video(self.tmp / "wide.mp4", 2, size="960x540")], "default")
        [source] = project.sources()
        params = {"stabilize": {"method": "auto", "from_shake": 0.5, "max_zoom": 1.3, "smooth_seconds": 0.5, "fast_max_zoom": 1.3, "fast_smooth_seconds": 0.5}}
        scene = {"id": 1, "kind": "normal", "speed": 1, "first": 0, "end_frame": 60, "out": 60, "fps": "30/1", "file": source, "params": params}
        fix = video.measure_fix(project, scene, source["path"])
        out = video.render_scene(project, scene, {"width": 640, "height": 480}, video.Effects(fix))
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", out, "-vf", "format=gray", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
        frames = np.frombuffer(raw, np.uint8).reshape(-1, 480, 640)
        self.assertEqual(len(frames), 60)
        # 960x540 は 640x360 に収まり、上下に 60 画素ずつの余白が付く
        self.assertLess(frames[:, :56].max(), 24)
        self.assertLess(frames[:, -56:].max(), 24)
        self.assertGreater(frames[:, 64:-64].mean(axis=(1, 2)).min(), 60)

    def test_10bitのまま処理する(self):
        ramp = (np.arange(64 * 36, dtype=np.uint16) % 1024) << 6
        raw = np.concatenate([ramp, np.full(64 * 18, 512 << 6, np.uint16)]).tobytes()
        code = ("import sys; sys.path.insert(0, sys.argv[1]); from drs import motion; "
                "sys.stdout.buffer.write(motion.warp_frame(sys.stdin.buffer.read(), (0, 0, 0), 1.0, 64, 36))")
        got = subprocess.run([str(TOOL_PYTHON), "-c", code, str(SCRIPTS)], input=raw, capture_output=True, check=True, env=dict(os.environ)).stdout
        self.assertEqual(got, raw)
