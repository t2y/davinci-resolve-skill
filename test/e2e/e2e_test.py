"""実際の Resolve を使うテスト。Resolve を終了してから `mise run e2e` で実行する。

利用者のプロジェクトと設定が変わらないことも確かめる。素材は、その都度 ffmpeg で作る。
"""

import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from drs import dsp, session, sound
from drs.analyze import worker
from drs.media import probe
from drs.project import Project

from ..helpers import SCRIPTS, ffmpeg

COMMAND = SCRIPTS / "resolve-skill"
USER_DATA = Path.home() / ".local/share/DaVinciResolve"


def snapshot():
    state = {}
    for folder in (USER_DATA / "Resolve Project Library", USER_DATA / "configs"):
        for f in sorted(folder.rglob("*")):
            if f.is_file():
                state[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
    found = subprocess.run(["xdg-user-dir", "VIDEOS"], capture_output=True, text=True).stdout.strip() if os.path.exists("/usr/bin/xdg-user-dir") else ""
    for folder in {Path.home() / "Videos", Path(found or Path.home() / "Videos"), Path.home() / "DaVinci Resolve Media"}:
        state[str(folder)] = sorted(os.listdir(folder)) if folder.is_dir() else None
    return state


class E2ETest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if session.resolve_processes() or session.port_in_use():
            raise unittest.SkipTest("Resolve が起動中です。終了してから実行してください")
        cls.holder = tempfile.TemporaryDirectory(prefix="drs-e2e-", dir=Path.home() / ".cache")
        cls.tmp = Path(cls.holder.name)
        cls.before = snapshot()
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=3840x2160:r=30000/1001:d=24", "-f", "lavfi", "-i", "sine=f=300:d=24", "-f", "lavfi", "-i",
               "sine=f=420:d=24", "-filter_complex", "[0]rotate=0.03*sin(6*t):bilinear=0[v];[1][2]join=inputs=2:channel_layout=stereo[a]",
               "-map", "[v]", "-map", "[a]", "-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "log-level=none", "-pix_fmt", "yuv420p10le",
               "-c:a", "aac", cls.tmp / "shaky.mp4")
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=3840x2160:r=60000/1001:d=12", "-f", "lavfi", "-i", "sine=f=500:d=12", "-c:v", "libx265", "-preset",
               "ultrafast", "-x265-params", "log-level=none", "-pix_fmt", "yuv420p10le", "-c:a", "aac", "-ac", "2", cls.tmp / "fast.mp4")
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=1920x1080:r=25:d=20", "-f", "lavfi", "-i", "sine=f=440:d=20", "-c:v", "libx264", "-preset",
               "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ac", "2", cls.tmp / "still.mp4")

    @classmethod
    def tearDownClass(cls):
        session.stop()
        cls.holder.cleanup()

    def tearDown(self):
        self.assertEqual(snapshot(), self.before, "利用者のプロジェクトか設定が変わりました")
        self.assertEqual(session.resolve_processes(), [])
        self.assertFalse(session.port_in_use())

    def command(self, *args, ok=True):
        env = dict(os.environ, DRS_CACHE=str(self.tmp / "cache"))
        done = subprocess.run([str(COMMAND), *map(str, args)], capture_output=True, text=True, timeout=300, env=env)
        self.assertEqual(done.returncode == 0, ok, done.stderr[-2000:])
        return json.loads(done.stdout) if ok and done.stdout.strip().startswith("{") else done.stderr

    def test_段階を踏んで_fpsの違う素材を1本にする(self):
        work = self.tmp / "work"
        self.command("new", "-w", work, self.tmp / "shaky.mp4", self.tmp / "fast.mp4", "--profile", "hiking")
        self.command("analyze", "-w", work)
        brief = json.loads((work / "brief.json").read_text()) | dict.fromkeys(
            ("purpose", "must_have", "avoid", "mood", "sound", "privacy", "publish_to"), "テスト") | {"target_seconds": 18}
        (work / "brief.json").write_text(json.dumps(brief))
        ids = {Path(s["path"]).name: s["id"] for s in json.loads((work / "project.json").read_text())["sources"]}
        edit = {"title": "e2e", "profile": "hiking", "scenes": [
            {"id": 1, "source": ids["shaky.mp4"], "start": 0, "end": 5, "kind": "normal", "params": {
                "audio": {"normal": "original"}, "blur": {"add": [{"points": [[2, 0, 0, 1, 1]], "from": 2, "to": 3}]}}},
            {"id": 2, "source": ids["shaky.mp4"], "start": 5, "end": 16, "kind": "fast"},
            {"id": 3, "source": ids["fast.mp4"], "start": 2, "end": 7, "kind": "normal", "params": {"audio": {"normal": "original"}}},
            {"id": 4, "source": ids["shaky.mp4"], "start": 17, "end": 21, "kind": "normal", "params": {"stabilize": {"method": "resolve"}}}]}
        (work / "edit.json").write_text(json.dumps(edit))
        for stage, make in (("brief", None), ("plan", None), ("preview", ["preview"]), ("sample", ["sample", "--at", "1@1", "--length", "5"])):
            if make:
                self.command(make[0], "-w", work, *make[1:])
            self.command("approve", "-w", work, stage, "--quote", "テスト")
        self.assertGreaterEqual(self.command("check", "-w", work)["review"]["sheets"], 1)
        made = self.command("build", "-w", work, "--drp")
        found = probe(Path(made["file"]))
        self.assertEqual((found["width"], found["fps"], found["codec"], found["pix_fmt"]), (3840, "30000/1001", "hevc", "yuv420p10le"))
        self.assertAlmostEqual(found["duration"], 18, delta=0.1)
        self.assertEqual(set(found["streams"]), {"video", "audio"})
        self.assertLess(made["true_peak"], -1)
        self.assertGreater(Path(made["drp"]).stat().st_size, 1000)
        self.assertEqual([s["scene"] for s in made["stabilized"]][:2], [1, 2])
        for s in made["stabilized"][:2]:
            self.assertLess(s["roll_after"], s["roll_before"] * 0.5)
        self.assertEqual(made["dissolves"], made["dissolves_planned"])
        self.assertGreaterEqual(made["dissolves"], 1)
        # Resolve の補正は、結果の値が無いので、できた動画の最後の場面を測る
        last = made["stabilized"][-1]
        self.assertEqual((last["scene"], last["method"], last["roll_after"]), (4, "resolve", None))
        job = {"video": made["file"], "first": 430, "end": 530, "from": 430, "to": 530, "fps": 30000 / 1001, "aspect": 16 / 9, "speed": 1, "step": 1.0,
               "smooth_seconds": 0.5, "max_zoom": 1.2, "out": str(self.tmp / "m.npz")}
        self.assertLess(worker("motion.py", "fix", job, 120)["before"], last["roll_before"] * 0.8)
        self.assertIn("すでにあります", self.command("build", "-w", work, ok=False))
        # 場所を指定したぼかしが、その時刻にだけ、Resolve で書き出したあとの動画に残る
        self.assertLess(self.detail(made["file"], 2.5), self.detail(made["file"], 1) * 0.1)
        self.assertLess(self.detail(made["file"], 2.5), self.detail(made["file"], 4) * 0.1)
        self.assertGreaterEqual(made["review"]["sheets"], 1)
        self.assertTrue((work / "review" / "sheet-001.jpg").is_file())
        shown = self.command("look", "-w", work, "--time", "2.5", "-o", self.tmp / "look.jpg")
        self.assertEqual((shown["scene"], shown["shows_blur"]), (1, True))
        self.command("approve", "-w", work, "draft", "--quote", "テスト")
        self.assertTrue(Path(self.command("finish", "-w", work)["file"]).is_file())

    def detail(self, path, at):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(at), "-i", str(path), "-frames:v", "1", "-vf", "crop=3000:1200", "-f", "rawvideo",
                              "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
        return sum(abs(a - b) > 40 for a, b in zip(raw, raw[1:]))

    def test_揺れを_単独で抑える(self):
        out = self.tmp / "steady.mp4"
        made = self.command("stabilize", self.tmp / "shaky.mp4", "-o", out)
        self.assertLess(made["stabilized"]["roll_after"], made["stabilized"]["roll_before"] * 0.5)
        found = probe(out)
        self.assertEqual((found["width"], found["fps"], found["pix_fmt"]), (3840, "30000/1001", "yuv420p10le"))
        self.assertAlmostEqual(found["duration"], 24, delta=0.1)

    def test_写り込んだ物を_4Kの動画から取り除く(self):
        """動く背景の隅を黒い板で隠し、同じ所の明るさで確かめる。"""
        hat, out = self.tmp / "hat.mp4", self.tmp / "clean.mp4"
        rough = np.random.default_rng(2).integers(110, 220, (68, 157, 3), np.uint8)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "157x68", "-i", "-", "-vf", "scale=5024:2176:flags=bicubic",
                        "-frames:v", "1", str(self.tmp / "wide.png")], input=rough.tobytes(), check=True)
        ffmpeg("-loop", "1", "-r", "30000/1001", "-t", "3", "-i", self.tmp / "wide.png", "-vf",
               "crop=3840:2160:n*8:0,drawbox=0:0:900:500:0x100c0c:fill:enable='between(n,30,60)'", "-c:v", "libx265", "-preset", "ultrafast", "-x265-params",
               "log-level=none", "-pix_fmt", "yuv420p10le", hat)
        objects = [{"name": "板", "area": [0, 0, 0.35, 0.35], "samples": [{"at": 1.5, "point": [0.05, 0.05]}]}]
        made = self.command("erase", hat, "-o", out, "--set", f"objects={json.dumps(objects)}")
        self.assertEqual([r["result"] for r in made["erased"]], ["取り除いた"])
        found = probe(out)
        self.assertEqual((found["width"], found["fps"], found["pix_fmt"]), (3840, "30000/1001", "yuv420p10le"))
        light = lambda file: np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(file), "-vf", "crop=700:380:50:50,scale=1:1:flags=area", "-f", "rawvideo",
                                                           "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout, np.uint8)
        self.assertLess(light(hat).min(), 40)
        self.assertGreater(light(out).min(), 120)

    def test_性質の違う動画を_単独の機能で短くする(self):
        out = self.tmp / "short.mp4"
        self.command("condense", self.tmp / "still.mp4", "-o", out, "--set", "target_seconds=10", "--set", "min_scene=3")
        found = probe(out)
        self.assertEqual((found["width"], found["fps"]), (1920, "25/1"))
        self.assertAlmostEqual(found["duration"], 10, delta=0.1)
        self.assertIn("すでにあります", self.command("condense", self.tmp / "still.mp4", "-o", out, ok=False))

    def test_声の分離で雑音が下がり_長さと位置は変わらない(self):
        """声は合成できないので、小さく残った雑音の波形で、位置を確かめる。"""
        noisy = self.tmp / "noisy.mp4"
        ffmpeg("-f", "lavfi", "-i", "color=s=320x180:r=30000/1001:d=20", "-f", "lavfi", "-i", "anoisesrc=d=20:a=0.1:c=pink:s=1", "-f", "lavfi", "-i",
               "anoisesrc=d=20:a=0.1:c=pink:s=2", "-filter_complex", "[1][2]join=inputs=2:channel_layout=stereo[a]", "-map", "0:v", "-map", "[a]",
               "-c:v", "libx264", "-c:a", "aac", "-b:a", "320k", noisy)
        voice = self.tmp / "noisy.npz"
        np.savez(voice, prob=np.zeros((2, 620)))
        with mock.patch.dict(os.environ, {"DRS_CACHE": str(self.tmp / "voice-cache")}):
            project = Project(self.tmp / "voice-work")
            project.create([noisy], "default")
            [file] = project.sources()
            scenes = [{"kind": "normal", "start": a, "end_frame": b * 30000 / 1001, "file": file,
                       "params": {"audio": {"voice_isolation": 50, "normal": "voice"}}} for a, b in ((1.3, 7.7), (9.1, 18))]
            sound.isolate(project, scenes, {file["id"]: {"voice_file": str(voice)}})
            for scene in scenes:
                done = dsp.read_wav(project.cache_path("isolated", sound._isolated_key(scene), ".wav"))
                raw = dsp.read_audio(noisy, dsp.RATE, 2, scene["start"], len(done) / dsp.RATE)
                self.assertAlmostEqual(len(done) / dsp.RATE, sound.take(scene)["seconds"], delta=1 / sound.ISOLATE_FPS)
                for c in (0, 1):
                    self.assertLess(dsp.db((done[:, c] ** 2).mean()), dsp.db((raw[:, c] ** 2).mean()) - 6)
                    size = 1 << 18
                    match = np.fft.irfft(np.fft.rfft(done[:size // 2, c], size) * np.conj(np.fft.rfft(raw[:size // 2, c], size)), size)
                    self.assertIn(int(np.argmax(match)), (0, 1, size - 1))

    def test_音声だけを_単独で整える(self):
        out = self.tmp / "audio.mp4"
        made = self.command("audio", self.tmp / "shaky.mp4", "-o", out, "--set", "gate_db=6")
        self.assertAlmostEqual(made["seconds"], 24, delta=0.1)
        self.assertEqual(json.loads(Path(made["settings"]).read_text(encoding="utf-8"))["params"]["audio"]["gate_db"], 6)
        self.assertEqual(set(probe(out)["streams"]), {"video", "audio"})
