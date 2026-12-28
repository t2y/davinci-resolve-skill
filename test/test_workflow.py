"""段階ごとの同意、使い回し、書き出し。Resolve の代わりに、並べ方の指示どおりの動画を作る。"""

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

import numpy as np
from drs import analyze, build, cli, environment, session
from drs.media import probe
from drs.project import Project
from drs.util import SkillError, file_sha256, write_json
from drs.verify import verify

from .helpers import TempCase, ffmpeg, make_video

QUOTE = "これで進めてください"


class WorkflowTest(TempCase):
    def setUp(self):
        super().setUp()
        (self.tmp / "src").mkdir()
        self.video = make_video(self.tmp / "src" / "A_20260101_100000.mp4", 12)
        self.before = (file_sha256(self.video), self.video.stat().st_mtime_ns)
        for target, name, value in ((environment, "venv_python", lambda: Path(sys.executable)), (analyze, "gpu", lambda: False),
                                    (build, "gpu", lambda: False), (session, "session", nullcontext), (session, "call", self.fake_resolve)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.breakage = None
        self.project = Project(self.tmp / "work")
        self.project.create([self.tmp / "src"], "default")
        self.fake_analysis()
        self.set_brief(8)
        self.set_plan(8)

    def fake_analysis(self):
        """声の判定のモデルを使わずに、全体に声があることにする。"""
        s = self.project.sources()[0]
        n = int(s["duration"] / 0.032)
        voice = self.tmp / "voice.npz"
        np.savez(voice, prob=np.ones((2, n), np.float32), level=np.full((2, n), -20, np.float32), mode="shared")
        sec = int(s["duration"])
        signal = {"source": "s01", "duration": sec, "voice": [0.5] * sec, "motion": [1.0] * sec, "change": [0.1] * sec, "light": [90] * sec,
                  "voice_file": str(voice), "proxy": str(self.video)}
        write_json(self.project.cache / "signals.json", {"sources": [[s["path"], s["size"], s["mtime_ns"]]], "signals": [signal]})

    def set_brief(self, seconds):
        write_json(self.project.folder / "brief.json", dict.fromkeys(
            ("purpose", "must_have", "avoid", "mood", "sound", "privacy", "publish_to"), "なし") | {"target_seconds": seconds})

    def set_plan(self, target, **params):
        write_json(self.project.folder / "edit.json", {"title": "試し", "params": {"condense": {"target_seconds": target}, **params}, "scenes": [
            {"id": 1, "source": "s01", "start": 0, "end": 5, "kind": "normal"}, {"id": 2, "source": "s01", "start": 5, "end": 11, "kind": "fast"}]})

    def fake_resolve(self, action, payload=None, timeout=0):
        """並べ方の指示に従って、場面ごとに切り出してつなぐ。"""
        self.assertEqual(action, "build")
        self.job, parts = payload, []
        for i, s in enumerate(payload["scenes"]):
            part = self.tmp / f"part{i}.mov"
            sound = ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"] if self.breakage == "silent" else ["-i", s["audio"]]
            ffmpeg("-i", s["video"], *sound, "-map", "0:v:0", "-map", "1:a:0", "-vf",
                   f"select='between(n,{s['first']},{s['end'] - 1})',setpts=N/30/TB,scale={payload['width']}:{payload['height']}", "-r", "30",
                   "-frames:v", s["out"], "-t", s["out"] / 30, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", part)
            parts.append(part)
        if self.breakage == "short":
            parts = parts[:1]
        listing = self.tmp / "list.txt"
        listing.write_text("".join(f"file '{p}'\n" for p in parts))
        ffmpeg("-f", "concat", "-safe", "0", "-i", listing, "-c", "copy", Path(payload["target_dir"]) / "master.mov")
        return {}

    def approve(self, *stages):
        for s in stages:
            self.project.approve(s, QUOTE)

    def ready(self):
        self.approve("brief", "plan")
        build.preview(self.project)
        self.approve("preview")
        build.sample(self.project, [(1, 0)], length=5)
        self.approve("sample")

    def test_同意が無ければ次の重い処理を始めない(self):
        with self.assertRaisesRegex(SkillError, "同意が無い"):
            build.preview(self.project)
        self.approve("brief", "plan")
        with self.assertRaisesRegex(SkillError, "同意が無い"):
            build.sample(self.project)
        with self.assertRaisesRegex(SkillError, "下見がまだ"):
            self.approve("preview")
        with self.assertRaisesRegex(SkillError, "同意が無い"):
            build.build(self.project)
        with self.assertRaisesRegex(SkillError, "引用"):
            self.project.approve("brief", " ")

    def test_最初から完成まで(self):
        self.ready()
        made = build.build(self.project)
        draft = Path(made["file"])
        self.assertTrue(draft.name.endswith("-draft.mp4"))
        self.assertAlmostEqual(made["seconds"], 8, delta=0.05)
        self.assertEqual(set(probe(draft)["streams"]), {"video", "audio"})
        with self.assertRaisesRegex(SkillError, "同意が無い"):
            build.finish(self.project)
        self.assertTrue(draft.exists())
        with self.assertRaisesRegex(SkillError, "すでにあります"):
            build.build(self.project)
        self.approve("draft")
        final = Path(build.finish(self.project)["file"])
        self.assertEqual((final.exists(), draft.exists(), "draft" in final.name), (True, False, False))
        self.assertEqual((file_sha256(self.video), self.video.stat().st_mtime_ns), self.before)

    def test_内容が変わると同意が無効になる(self):
        self.ready()
        self.set_plan(8, audio={"gate_db": 5})
        self.assertEqual([self.project.approved(s) for s in ("brief", "plan", "preview", "sample")], [True, False, False, False])
        self.set_brief(9)
        self.assertFalse(self.project.approved("brief"))

    def test_変えた場面だけを作り直す(self):
        self.approve("brief", "plan")
        build.preview(self.project)
        folder = self.project.cache / "preview"
        first = {p.name: p.stat().st_mtime_ns for p in folder.iterdir()}
        plan = json.loads((self.project.folder / "edit.json").read_text())
        plan["scenes"][0]["params"] = {"audio": {"gate_db": 3}}
        write_json(self.project.folder / "edit.json", plan)
        self.approve("plan")
        build.preview(self.project)
        second = {p.name: p.stat().st_mtime_ns for p in folder.iterdir()}
        self.assertEqual(len(first), 2)
        self.assertEqual(len(set(second) - set(first)), 1)
        self.assertTrue(all(second[k] == v for k, v in first.items()))

    def test_途中で止まっても_終わった分から再開する(self):
        self.approve("brief", "plan")
        real, calls = build.run, []

        def failing(cmd, **kw):
            if str(cmd[-1]).endswith(".mkv") and "/preview/" in str(cmd[-1]):
                calls.append(cmd)
                if len(calls) == 2:
                    raise SkillError("途中で止めた")
            return real(cmd, **kw)

        with mock.patch.object(build, "run", failing), self.assertRaisesRegex(SkillError, "途中で止めた"):
            build.preview(self.project)
        self.assertEqual(len(list((self.project.cache / "preview").iterdir())), 1)
        with mock.patch.object(build, "run", failing):
            build.preview(self.project)
        self.assertEqual(len(calls), 3)

    def test_成功と返っても_結果がおかしければ不合格にする(self):
        self.ready()
        for kind, message in (("short", "長さが違います"), ("silent", "無音")):
            with self.subTest(kind):
                self.breakage = kind
                with self.assertRaisesRegex(SkillError, message):
                    build.build(self.project)
                self.assertFalse((self.project.folder / "output").exists())

    def test_同意のあとに変わったdraftは完成にしない(self):
        self.ready()
        draft = Path(build.build(self.project)["file"])
        self.approve("draft")
        with open(draft, "ab") as f:
            f.write(b"x")
        with self.assertRaisesRegex(SkillError, "変わっています"):
            build.finish(self.project)

    def test_素材が変われば止まる(self):
        with open(self.video, "ab") as f:
            f.write(b"x")
        with self.assertRaisesRegex(SkillError, "素材が変わって"):
            self.project.sources()

    def test_山の鋭い音でも_目標の音量になる(self):
        raw, out = self.tmp / "raw.mkv", self.tmp / "out.mp4"
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=10", "-f", "lavfi", "-i", "sine=f=440:d=10,volume='if(lt(mod(t,1),0.1),6,0.3)':eval=frame",
               "-c:v", "libx264", "-c:a", "pcm_s16le", raw)
        build.master(raw, out, -14, ["-c:v", "copy"])
        self.assertAlmostEqual(build._loudness(out), -14, delta=1)

    def test_映像の無い出力を不合格にする(self):
        ffmpeg("-f", "lavfi", "-i", "sine=d=2", self.tmp / "a.mp4")
        with self.assertRaisesRegex(SkillError, "映像がありません"):
            verify(self.tmp / "a.mp4")

    def test_ディスクが足りなければ始めない(self):
        from drs import project

        with mock.patch.object(project.shutil, "disk_usage", lambda p: mock.Mock(free=1000)), self.assertRaisesRegex(SkillError, "足りません"):
            project.need_space(self.tmp, 5000)

    def test_残す時間と除く時間をパラメーターで指定できる(self):
        got = cli._suggest(self.project, {"condense": {"target_seconds": 8, "min_scene": 1, "keep": [[2, 4]], "skip": [[9, 12]]}}, {})
        self.assertTrue(any(s["kind"] == "normal" and s["start"] <= 2 and s["end"] >= 4 for s in got["scenes"]))
        self.assertFalse(any(s["end"] > 9 for s in got["scenes"]))

    def test_素材のフォルダーには書かない(self):
        with self.assertRaisesRegex(SkillError, "別の場所"):
            Project(self.tmp / "src").create([self.tmp / "src"], "default")


class SetupTest(TempCase):
    def test_ハッシュの違うモデルは使わない(self):
        bad = self.tmp / "bad.onnx"
        bad.write_bytes(b"bad")
        spec = {"url": bad.as_uri(), "sha256": "0" * 64}
        with self.assertRaisesRegex(SkillError, "SHA-256"):
            environment.fetch_model("vad", spec)
        self.assertFalse(environment.model_path("vad").exists())
        environment.model_path("vad").write_bytes(b"bad")
        with self.assertRaisesRegex(SkillError, "SHA-256"):
            environment.require_model("vad")

    def test_同意が無ければ何も入れない(self):
        with self.assertRaisesRegex(SkillError, "同意"):
            environment.setup(yes=False)
        self.assertFalse(environment.data_root().exists())
