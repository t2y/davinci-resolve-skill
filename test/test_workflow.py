"""Resolve が無い PC でも、段階の流れを確かめられるようにする。"""

import io
import json
import os
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, redirect_stdout
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np
from drs import analyze, blur, build, check, cli, dsp, editplan, environment, erase, estimate, music, preview, samples, scenes, session, sound, track, video
from drs.media import probe, scene_frames
from drs.ops import REGISTRY
from drs.params import load_profile, resolve_params
from drs.project import PIPELINE, Project
from drs.util import SkillError, file_sha256, private_dir, write_json
from drs.verify import verify

from .helpers import TOOL_PYTHON, TempCase, ffmpeg, make_video
from .test_erase import cover, scenery

QUOTE = "これで進めてください"


class WorkflowTest(TempCase):
    def setUp(self):
        super().setUp()
        (self.tmp / "src").mkdir()
        self.video = make_video(self.tmp / "src" / "A_20260101_100000.mp4", 12)
        self.before = (file_sha256(self.video), self.video.stat().st_mtime_ns)
        for target, name, value in ((environment, "venv_python", lambda: Path(sys.executable)), (analyze, "gpu", lambda: False),
                                    (preview, "gpu", lambda: False), (estimate, "gpu", lambda: False), (scenes, "measure_fix", lambda *a: None),
                                    (samples, "measure_fix", lambda *a: None), (video, "gpu", lambda: False),
                                    (session, "session", nullcontext), (session, "call", self.fake_resolve),
                                    (session, "other_resolve", lambda: [])):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.breakage, self.isolated = None, []
        self.project = Project(self.tmp / "work")
        self.project.create([self.tmp / "src"], "default")
        self.fake_analysis()
        self.set_brief(8)
        self.set_plan(8)

    def fake_analysis(self):
        """声の判定のモデルが無くても動くようにする。"""
        s = self.project.sources()[0]
        n = int(s["duration"] / 0.032)
        voice = self.tmp / "voice.npz"
        np.savez(voice, prob=np.ones((2, n), np.float32), level=np.full((2, n), -20, np.float32), mode="shared",
                 bank=np.random.default_rng(0).normal(0, 0.01, (2, 96000)).astype(np.float32))
        sec = int(s["duration"])
        signal = {"source": "s01", "duration": sec, "voice": [0.5] * sec, "motion": [1.0] * sec, "change": [0.1] * sec, "light": [90] * sec,
                  "voice_file": str(voice), "proxy": str(self.video)}
        write_json(self.project.cache / "signals.json", {"format": PIPELINE, "sources": [[s["path"], s["size"], s["mtime_ns"]]], "signals": [signal]})

    def still_motion(self):
        """時間のかかる測定は、ほかのテストで確かめている。"""
        def file(project, scene, _video):
            out = self.tmp / f"motion-{scene['first']}-{scene['end_frame']}.npz"
            np.savez(out, steps=np.zeros((max(0, scene["end_frame"] - scene["first"] - 1), 3)))
            return out

        patch = mock.patch.object(scenes, "motion_file", file)
        patch.start()
        self.addCleanup(patch.stop)

    def set_brief(self, seconds):
        write_json(self.project.folder / "brief.json", dict.fromkeys(
            ("purpose", "must_have", "avoid", "mood", "sound", "privacy", "publish_to"), "なし") | {"target_seconds": seconds})

    def set_plan(self, target, **params):
        write_json(self.project.folder / "edit.json", {"title": "試し", "params": {"condense": {"target_seconds": target}, **params}, "scenes": [
            {"id": 1, "source": "s01", "start": 0, "end": 5, "kind": "normal"}, {"id": 2, "source": "s01", "start": 5, "end": 11, "kind": "fast"}]})

    def fake_resolve(self, action, payload=None, timeout=0):
        if action == "isolate":
            return self.fake_isolate(payload)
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
        if payload["drp"]:
            Path(payload["drp"]).write_text("drp")
        return {}

    def fake_isolate(self, payload):
        """どの強さで処理したかを、音の大きさで見分けられるようにする。"""
        self.isolated.append([p["amount"] for p in payload["parts"]])
        self.given = dsp.read_wav(payload["sound"])
        out, at = self.given.copy(), 0
        for p in payload["parts"]:
            out[at:at + p["frames"] * 1600] *= 1 - p["amount"] / 200
            at += p["frames"] * 1600
        out = out[:-1600] if self.breakage == "short" else out * 0 if self.breakage == "silent" else out
        dsp.write_wav(self.tmp / "isolated.wav", out)
        ffmpeg("-i", payload["blank"], "-i", self.tmp / "isolated.wav", "-map", "0:v", "-map", "1:a", "-c", "copy", Path(payload["target_dir"]) / "isolated.mov")
        return {}

    def set_talk(self, *scenes, **audio):
        """場面は、始まり、終わり、種類、その場面だけの音の設定で表す。"""
        write_json(self.project.folder / "edit.json", {
            "title": "試し", "params": {"condense": {"target_seconds": 10}, "audio": {"voice_isolation": 50, "level_voices": False, "ambience_db": -90, **audio}},
            "scenes": [{"id": i, "source": "s01", "start": a, "end": b, "kind": kind, "params": {"audio": own}} for i, (a, b, kind, own) in enumerate(scenes, 1)]})
        self.approve("brief", "plan")

    def test_会話の場面だけを_1回の起動でまとめて分離し_結果を使い回す(self):
        rest = [(7, 8, "normal", {"normal": "original"}), (8, 9, "normal", {"voice_isolation": 0}), (9, 12, "fast", {})]
        self.set_talk((0, 3, "normal", {}), (3, 6, "normal", {}), *rest)
        preview.preview(self.project)
        self.assertEqual(self.isolated, [[50, 50]])
        preview.preview(self.project)
        self.assertEqual(len(self.isolated), 1)
        self.set_talk((0, 3, "normal", {}), (3, 5.5, "normal", {}), *rest)
        preview.preview(self.project)
        self.assertEqual(self.isolated[1:], [[50]])
        self.assertFalse((self.project.cache / "isolate").exists(), "会話の入った途中のファイルを残さない")

    def test_分離の強さを変えた見本を_1回の起動で比べられる(self):
        self.set_talk((0, 5, "normal", {}), (5, 11, "fast", {}))
        preview.preview(self.project)
        self.approve("preview")
        made = samples.sample(self.project, [(1, 1)], [{"audio": {"voice_isolation": 100}}, {"audio": {"voice_isolation": 0}}], length=3)["samples"]
        self.assertEqual(self.isolated, [[50], [100]])
        loud = {m["case"]: music.loudness(m["file"]) for m in made}
        self.assertAlmostEqual(loud["variant1"] - loud["after"], 20 * np.log10(0.5 / 0.75), delta=0.5)
        self.assertAlmostEqual(loud["variant2"] - loud["after"], 20 * np.log10(1 / 0.75), delta=0.5)
        self.assertAlmostEqual(loud["before"], loud["after"], delta=0.5, msg="分離で小さくなった音と、同じ大きさで聞き比べられる")
        with mock.patch.object(session, "other_resolve", lambda: [1]), self.assertRaisesRegex(SkillError, "起動中"):
            samples.sample(self.project, [(1, 1)], [{"audio": {"voice_isolation": 30}}], length=3)
        self.assertTrue(all(Path(m["file"]).is_file() for m in made), "作り直せないときに、前の見本を消さない")

    def test_曲は_声の分離に渡さない(self):
        folder = self.tmp / "bgm"
        folder.mkdir()
        ffmpeg("-f", "lavfi", "-i", "sine=f=3000:d=20", folder / "a.wav")
        self.set_talk((0, 5, "normal", {}), (5, 11, "fast", {}), fast="music", music=str(folder), music_under_db=-20)
        preview.preview(self.project)

        def song(raw):
            part = raw[48000:96000, 0]
            return 20 * np.log10(2 * abs(np.mean(part * np.exp(-2j * np.pi * 3000 * np.arange(48000) / 48000))) + 1e-9)

        self.assertLess(song(self.given), -80)
        self.assertGreater(song(dsp.read_audio(self.project.folder / "preview.mp4", 48000, 2)), -50)

    def test_声の分離の結果がおかしければ_使わずに止まる(self):
        for breakage, why in (("short", "長さが変わりました"), ("silent", "声まで消えました")):
            with self.subTest(breakage):
                self.breakage = breakage
                self.set_talk((0, 5, "normal", {}), (5, 11, "fast", {}))
                with self.assertRaisesRegex(SkillError, why):
                    preview.preview(self.project)
        self.breakage = None
        preview.preview(self.project)
        self.assertEqual(len(self.isolated), 3)

    def test_利用者のResolveが起動中なら_下見の時点で進め方を案内する(self):
        self.set_talk((0, 5, "normal", {}), (5, 11, "fast", {}))
        with mock.patch.object(session, "other_resolve", lambda: [1]), self.assertRaisesRegex(SkillError, "起動中.*voice_isolation を 0"):
            preview.preview(self.project)
        self.assertEqual(self.isolated, [])

    def test_単独のaudioでも_声を分離できる(self):
        with mock.patch.object(analyze, "_voice", self.fake_voice):
            self.assertEqual(self.single("audio", "--set", "voice_isolation=50"), 0)
        self.assertEqual(self.isolated, [[50]])

    def approve(self, *stages):
        for s in stages:
            self.project.approve(s, QUOTE)

    def ready(self):
        self.approve("brief", "plan")
        preview.preview(self.project)
        self.approve("preview")
        samples.sample(self.project, [(1, 0)], length=5)
        self.approve("sample")

    def test_同意が無ければ次の重い処理を始めない(self):
        with self.assertRaisesRegex(SkillError, "同意が無い"):
            preview.preview(self.project)
        self.approve("brief", "plan")
        with self.assertRaisesRegex(SkillError, "同意が無い"):
            samples.sample(self.project)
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
        self.assertEqual((made["lufs"], made["true_peak"]), music.levels(draft))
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
        preview.preview(self.project)
        folder = self.project.cache / "preview"
        first = {p.name: p.stat().st_mtime_ns for p in folder.iterdir()}
        plan = json.loads((self.project.folder / "edit.json").read_text())
        plan["scenes"][1]["params"] = {"audio": {"fast_ambience_db": -50}}
        write_json(self.project.folder / "edit.json", plan)
        self.approve("plan")
        preview.preview(self.project)
        second = {p.name: p.stat().st_mtime_ns for p in folder.iterdir()}
        self.assertEqual(len(first), 2)
        self.assertEqual(len(set(second) - set(first)), 1)
        self.assertTrue(all(second[k] == v for k, v in first.items()))

    def test_古い見本とdraftには同意できない(self):
        self.ready()
        build.build(self.project)
        self.approve("draft")
        self.set_plan(8, audio={"gate_db": 5})
        self.approve("plan")
        with self.assertRaisesRegex(SkillError, "今の構成案の下見がまだ"):
            self.approve("preview")
        preview.preview(self.project)
        self.approve("preview")
        for stage, message in (("sample", "今の構成案の見本がまだ"), ("draft", "今の構成案の本番の draftがまだ")):
            with self.subTest(stage), self.assertRaisesRegex(SkillError, message):
                self.approve(stage)
        with self.assertRaisesRegex(SkillError, "同意が無い"):
            build.finish(self.project)

    def test_共有しているフォルダーの権限を変えない(self):
        shared = self.tmp / "shared"
        shared.mkdir()
        shared.chmod(0o775)
        Project(shared).create([self.tmp / "src"], "default")
        self.assertEqual(shared.stat().st_mode & 0o777, 0o775)
        Project(self.tmp / "new").create([self.tmp / "src"], "default")
        self.assertEqual((self.tmp / "new").stat().st_mode & 0o777, 0o700)

    def test_同じフォルダーを同時に作っても失敗しない(self):
        for i in range(50):
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(lambda _, i=i: private_dir(self.tmp / f"many{i}" / "a"), range(4)))

    def single(self, name, *args):
        with redirect_stdout(io.StringIO()):
            return cli.main([name, str(self.video), "-o", str(self.tmp / f"{name}.mp4"), *args])

    def fake_voice(self, project, source):
        data = json.loads((self.project.cache / "signals.json").read_text())["signals"][0]
        return {"mode": "shared", "voice": data["voice"], "file": data["voice_file"]}

    def test_音のピークの上限を_どの段階でも守る(self):
        # 上限を下げなければ、山が -6 dB を超える音
        sharp = self.tmp / "sharp.mp4"
        ffmpeg("-i", self.video, "-f", "lavfi", "-i", "sine=f=300:d=12,volume='if(lt(mod(t,0.4),0.08),3,0.3)':eval=frame", "-map", "0:v", "-map", "1:a",
               "-c:v", "copy", "-c:a", "aac", "-ac", "2", sharp)
        self.video = sharp
        self.project = Project(self.tmp / "work5")
        self.project.create([sharp], "default")
        self.fake_analysis()
        self.set_brief(8)
        self.set_plan(8, audio={"normal": "original", "true_peak": -6})
        self.approve("brief", "plan")
        shown = preview.preview(self.project)
        self.approve("preview")
        made = samples.sample(self.project, [(1, 0)], length=5)["samples"]
        self.approve("sample")
        with mock.patch.object(analyze, "_voice", self.fake_voice):
            self.assertEqual(self.single("audio", "--set", "normal=original", "--set", "true_peak=-6"), 0)
        single = json.loads((self.tmp / "audio-settings.json").read_text())["result"]
        for case in (shown, *made, build.build(self.project), single):
            with self.subTest(case.get("file", "単独")):
                self.assertLess(case["true_peak"], -6)
                self.assertGreater(case["true_peak"], -9)
                self.assertGreater(case["lufs"], -30)

    def test_音声だけを単独で整える(self):
        with mock.patch.object(analyze, "_voice", self.fake_voice):
            self.assertEqual(self.single("audio", "--set", "gate_db=7"), 0)
        self.assertAlmostEqual(verify(self.tmp / "audio.mp4")["seconds"], 12, delta=0.1)
        self.assertEqual(json.loads((self.tmp / "audio-settings.json").read_text())["params"]["audio"]["gate_db"], 7)
        self.assertEqual(self.single("audio"), 1)
        self.assertEqual([p.name for p in environment.data_root().parent.joinpath("cache").glob("single-*")], [])

    def test_音声が長いMKVでも_単独で整えられる(self):
        long = self.tmp / "long.mkv"
        ffmpeg("-i", self.video, "-f", "lavfi", "-i", "sine=d=12.6", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", long)
        self.video = long
        with mock.patch.object(analyze, "_voice", self.fake_voice):
            self.assertEqual(self.single("audio"), 0)
        self.assertAlmostEqual(verify(self.tmp / "audio.mp4")["seconds"], 12, delta=0.05)

    def test_見本でも_曲と会話のつり合いが下見と同じになる(self):
        """山の鋭い会話は仕上げで小さくなるので、曲とのつり合いが崩れやすい。"""
        folder, talk = self.tmp / "bgm", self.tmp / "talk.mp4"
        folder.mkdir()
        ffmpeg("-f", "lavfi", "-i", "sine=f=3000:d=20", folder / "a.wav")
        ffmpeg("-i", self.video, "-f", "lavfi", "-i", "sine=f=300:d=12,volume='if(lt(mod(t,0.4),0.03),5,0.25)':eval=frame", "-map", "0:v", "-map", "1:a",
               "-c:v", "copy", "-c:a", "aac", "-ac", "2", talk)
        self.project = Project(self.tmp / "work3")
        self.project.create([talk], "default")
        self.fake_analysis()
        self.set_brief(8)
        self.set_plan(8, audio={"fast": "music", "music": str(folder), "music_under_db": -24, "normal": "original"})
        self.approve("brief", "plan")
        preview.preview(self.project)
        self.approve("preview")
        made = samples.sample(self.project, [(1, 0)], [{"audio": {"music_under_db": -18}}], length=5)["samples"]
        files = {m["case"]: m["file"] for m in made}

        def song(path):
            raw = dsp.read_audio(path, 48000, 1, 1, 2)[:, 0]
            t = np.arange(len(raw)) / 48000
            return 20 * np.log10(2 * abs(np.mean(raw * np.exp(-2j * np.pi * 3000 * t))) + 1e-9)

        shown = song(self.project.folder / "preview.mp4")
        self.assertAlmostEqual(song(files["after"]), shown, delta=0.5)
        self.assertAlmostEqual(song(files["variant1"]), shown + 6, delta=0.5)
        self.assertLess(song(files["before"]), shown - 10)
        with self.assertRaisesRegex(SkillError, "下見で確かめて"):
            samples.sample(self.project, [(1, 0)], [{"audio": {"target_lufs": -20}}], length=5)

    def test_見本の処理前と処理後は_同じ音量で聞き比べられる(self):
        """2 つの場面の音の大きさが違うと、処理後の見本は、全体の目標からずれた音量になる。"""
        talk = self.tmp / "talk.mp4"
        ffmpeg("-i", self.video, "-f", "lavfi", "-i", "sine=f=300:d=12,volume='if(lt(t,6),0.25,1)':eval=frame", "-map", "0:v", "-map", "1:a",
               "-c:v", "copy", "-c:a", "aac", "-ac", "2", talk)
        self.project = Project(self.tmp / "work4")
        self.project.create([talk], "default")
        self.fake_analysis()
        self.set_brief(10)
        write_json(self.project.folder / "edit.json", {"title": "試し", "params": {"condense": {"target_seconds": 10}, "audio": {"normal": "original"}}, "scenes": [
            {"id": 1, "source": "s01", "start": 0, "end": 5, "kind": "normal"}, {"id": 2, "source": "s01", "start": 7, "end": 12, "kind": "normal"}]})
        self.approve("brief", "plan")
        preview.preview(self.project)
        self.approve("preview")
        made = {(m["scene"], m["case"]): music.loudness(m["file"]) for m in samples.sample(self.project, [(1, 0), (2, 7)], length=5)["samples"]}
        self.assertLess(made[1, "after"], -20)  # 目標の -14 とは大きく違う
        for scene in (1, 2):
            self.assertAlmostEqual(made[scene, "before"], made[scene, "after"], delta=0.7)

    def test_単独のaudioでも_曲の指定の誤りを始める前に知らせる(self):
        with mock.patch.object(cli.Project, "create", side_effect=AssertionError("始めた")):
            self.assertEqual(self.single("audio", "--set", "normal=music"), 1)
            self.assertEqual(self.single("audio", "--set", "normal=original", "--set", f"music={self.tmp / 'none'}"), 1)

    def test_会話が_目標の音量に仕上がる(self):
        sharp = self.tmp / "sharp.mp4"
        ffmpeg("-i", self.video, "-f", "lavfi", "-i", "sine=f=300:d=12,volume='if(lt(mod(t,0.4),0.08),3,0.3)':eval=frame", "-map", "0:v", "-map", "1:a",
               "-c:v", "copy", "-c:a", "aac", "-ac", "2", sharp)
        self.video = sharp
        with mock.patch.object(analyze, "_voice", self.fake_voice):
            self.assertEqual(self.single("audio", "--set", "normal=original"), 0)
        self.assertAlmostEqual(music.loudness(self.tmp / "audio.mp4"), -14, delta=0.7)

    def test_曲を足すと_もう一度聞いてもらう(self):
        folder = self.tmp / "bgm"
        folder.mkdir()
        ffmpeg("-f", "lavfi", "-i", "sine=f=900:d=5", folder / "a.mp3")
        self.set_plan(8, audio={"fast": "music", "music": str(folder)})
        self.approve("brief", "plan")
        made = preview.preview(self.project)
        self.assertEqual((made["music"]["songs"], made["music"]["times_played"] > 0), (["a.mp3"], True))
        self.approve("preview")
        ffmpeg("-f", "lavfi", "-i", "sine=f=500:d=5", folder / "b.mp3")
        self.assertFalse(self.project.approved("plan"))
        self.approve("plan")
        with self.assertRaisesRegex(SkillError, "下見がまだ"):
            self.approve("preview")
        self.assertEqual(preview.preview(self.project)["music"]["songs"], ["a.mp3", "b.mp3"])
        seed = next(n for n in range(1, 99) if music.shuffled(["a.mp3", "b.mp3"], n, 0) == [1, 0])
        self.set_plan(8, audio={"fast": "music", "music": str(folder), "music_seed": seed})
        self.approve("plan")
        self.assertEqual(preview.preview(self.project)["music"]["songs"][:2], ["b.mp3", "a.mp3"])

    def test_mp4に入らない映像は_始める前に断る(self):
        path = self.tmp / "prores.mov"
        ffmpeg("-i", self.video, "-c:v", "prores_ks", "-c:a", "pcm_s16le", path)
        self.video = path
        with mock.patch.object(cli.Project, "create", side_effect=AssertionError("始めた")):
            self.assertEqual(self.single("audio"), 1)

    def test_前の版の解析は使わない(self):
        path = self.project.cache / "signals.json"
        write_json(path, json.loads(path.read_text()) | {"format": PIPELINE - 1})
        with self.assertRaisesRegex(SkillError, "analyze"):
            analyze.load_signals(self.project)

    def test_中間ファイルは_1本につないで渡す(self):
        folder = private_dir(self.project.cache / "scene")
        shades = {"a": 60, "b": 120, "c": 200}
        light = lambda path, first, end: subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"select='between(n,{first},{end - 1})',scale=1:1", "-fps_mode",
                                                         "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
        for name, shade in shades.items():
            ffmpeg("-f", "lavfi", "-i", f"color=c=black:s=320x180:r=30000/1001,format=gray,geq=lum={shade}", "-frames:v", 37 + shade // 10,
                   "-c:v", "prores_ks", folder / f"{name}.mov")
        job = lambda i, video, first, end: {"id": i, "video": str(video), "first": first, "end": end}
        # 同じ場面を 2 度使うこともある。元の動画をそのまま使う場面は、つながない
        jobs = [job(1, folder / "a.mov", 4, 40), job(2, self.video, 10, 50), job(3, folder / "b.mov", 4, 45), job(4, folder / "c.mov", 2, 50), job(5, folder / "a.mov", 5, 9)]
        got, whole = build.join_scenes(self.project, jobs)
        self.assertEqual([j["video"] for j in got], [str(whole), str(self.video), str(whole), str(whole), str(whole)])
        self.assertEqual((got[1], [j["end"] - j["first"] for j in got]), (jobs[1], [j["end"] - j["first"] for j in jobs]))
        for j, name in ((got[0], "a"), (got[2], "b"), (got[3], "c"), (got[4], "a")):
            got_light, want = light(whole, j["first"], j["end"]), light(folder / f"{name}.mov", 0, j["end"] - j["first"])
            self.assertEqual(got_light, want, name)
        self.assertEqual(build.join_scenes(self.project, jobs[:2]), (jobs[:2], None))

    @unittest.skipUnless(TOOL_PYTHON, "OpenCV がありません")
    def test_地図を入れて_見本から本番まで作る(self):
        gpx, begin = self.tmp / "a.gpx", datetime(2026, 1, 1, 10, 0, 0).astimezone()
        gpx.write_text("<gpx><trk><trkseg>" + "".join(
            f'<trkpt lat="{35 + i * 0.0001}" lon="135"><time>{(begin + timedelta(seconds=i * 5)).isoformat()}</time></trkpt>' for i in range(10)) + "</trkseg></trk></gpx>")
        for target, name, value in ((environment, "venv_python", lambda: TOOL_PYTHON),
                                    (track, "_fetch", lambda _, file: ffmpeg("-f", "lavfi", "-i", "color=0xf0f0e0:s=256x256", "-frames:v", "1", file))):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.set_plan(8, map={"track": str(gpx), "place": "top-left", "seconds": 2, "show": "on"}, stabilize={"method": "off"})
        self.approve("brief", "plan")
        preview.preview(self.project)
        self.approve("preview")
        # 違いの出ない案は、作る前に断る
        for change, why in (({"track": str(gpx)}, "map.track は全体"), ({"every_km": 5}, "map.every_km は全体"), ({"show": "auto"}, "auto は全体"),
                            ({"hide_ends_m": 20, "width": 0.4}, "隠した所")):
            with self.subTest(change), self.assertRaisesRegex(SkillError, why):
                samples.sample(self.project, [(1, 0)], [{"map": change}], length=1)
        with mock.patch.object(samples, "pick_samples", lambda *a, **k: []):
            made = samples.sample(self.project, None, [{"map": {"width": 0.4}}], length=2)["samples"]
        self.assertEqual([(m["scene"], m["case"]) for m in made], [(1, "before"), (1, "after"), (1, "variant1")])
        # 0.33 の位置は、幅 0.23 の地図の外、幅 0.4 の地図の中にある
        light = lambda file, x: subprocess.run(["ffmpeg", "-v", "error", "-ss", "1", "-i", file, "-vf", f"crop=8:8:{x}:20,scale=1:1:flags=area", "-frames:v", "1",
                                                "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout[0]
        inner, outer = ([light(m["file"], round(320 * x)) for m in made] for x in (0.1, 0.33))
        self.assertGreater(min(inner[1:]), inner[0] + 20)
        self.assertLess(abs(outer[1] - outer[0]), 8)
        self.assertGreater(abs(outer[2] - outer[0]), 20)
        self.approve("sample")
        used = lambda: {Path(s["video"]) for s in self.job["scenes"]}
        self.assertEqual([s["scene"] for s in build.build(self.project)["map"]["scenes"]], [1, 2])
        self.assertFalse(any(f.exists() for f in used()), "渡したプロジェクトが無ければ、つないだファイルは残さない")
        build.build(self.project, overwrite=True, drp=True)
        given = used()
        self.assertEqual({f.parent.name for f in given}, {"joined"})
        build.build(self.project, overwrite=True)
        self.assertEqual(used(), given)
        self.assertTrue(all(f.is_file() for f in given), "前に渡したプロジェクトが使うファイルは消さない")

    @unittest.skipUnless(TOOL_PYTHON, "OpenCV のある Python がありません")
    def test_文字を_下見と見本に出し_場面の外の時刻は断る(self):
        patch = mock.patch.object(environment, "venv_python", lambda: TOOL_PYTHON)
        patch.start()
        self.addCleanup(patch.stop)

        def plan(*lines):
            write_json(self.project.folder / "edit.json", {"title": "試し", "params": {"condense": {"target_seconds": 5}, "stabilize": {"method": "off"}}, "scenes": [
                {"id": 1, "source": "s01", "start": 3, "end": 8, "kind": "normal", "params": {"caption": {"size": 0.2, "lines": [
                    {"text": "OK", "from": a, "to": b} for a, b in lines]}}}]})

        # 文字の左にある、帯だけの所を測る
        light = lambda file: subprocess.run(["ffmpeg", "-v", "error", "-ss", "1", "-i", file, "-vf", "scale=320:180,crop=6:24:119:122,scale=1:1:flags=area",
                                                      "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout[0]
        shown = []
        for lines in ([], [(3.5, 5)]):
            plan(*lines)
            self.approve("brief", "plan")
            shown.append(light(preview.preview(self.project)["file"]))
        self.assertLess(shown[1], shown[0] * 0.6)
        self.approve("preview")
        late = {"caption": {"lines": [{"text": "OK", "from": 7, "to": 9}]}}
        with self.assertRaisesRegex(SkillError, "場面の外"):
            samples.sample(self.project, [(1, 3)], [late], length=2)
        before, after = (light(m["file"]) for m in samples.sample(self.project, [(1, 3)], length=2)["samples"])
        self.assertLess(after, before * 0.6)
        plan((7, 9))
        with self.assertRaisesRegex(SkillError, "場面の外"):
            self.project.plan()

    @unittest.skipUnless(TOOL_PYTHON, "OpenCV のある Python がありません")
    def test_写り込んだ物を_下見で知らせ_見本と本番で取り除く(self):
        self.still_motion()
        raw = b"".join(f.tobytes() for f in cover(scenery(180), lambda i: 45 <= i < 90))
        (self.tmp / "hat").mkdir()
        self.video = self.tmp / "hat" / "B_20260101_100000.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "640x360", "-r", "30", "-i", "-", "-f", "lavfi", "-i", "sine=f=440:d=6",
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "8", "-pix_fmt", "yuv420p", "-c:a", "aac", str(self.video)], input=raw, check=True)
        self.project = Project(self.tmp / "hat-work")
        self.project.create([self.tmp / "hat"], "default")
        self.fake_analysis()
        self.set_brief(5)
        write_json(self.project.folder / "edit.json", {"title": "試し", "params": {"condense": {"target_seconds": 5}, "stabilize": {"method": "off"}}, "scenes": [
            {"id": 1, "source": "s01", "start": 1, "end": 4, "kind": "normal", "params": {"erase": {"objects": [
                {"name": "へり", "area": [0, 0, 0.5, 0.6], "samples": [{"at": 2, "point": [0.03, 0.04]}]}]}}},
            {"id": 2, "source": "s01", "start": 4, "end": 5.8, "kind": "normal"}]})
        # 帽子の色の、左上の明るさ
        light = lambda file, at: subprocess.run(["ffmpeg", "-v", "error", "-ss", str(at), "-i", file, "-vf", "crop=80:40:5:5,scale=1:1:flags=area", "-frames:v", "1",
                                                 "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout[0]
        with mock.patch.object(environment, "venv_python", lambda: TOOL_PYTHON):
            self.approve("brief", "plan")
            [row] = preview.preview(self.project)["to_erase"]
            self.assertEqual(row["scene"], 1)
            [spot] = row["spots"]
            self.assertAlmostEqual(spot["to"] - spot["from"], 1.5, delta=0.3)
            self.assertEqual(spot["difficulty"], erase.difficulty(1.5, spot["share"]))
            for got, want in zip(row["shown"][0], (1.5, 3), strict=True):
                self.assertAlmostEqual(got, want, delta=0.15)
            seen = preview.look(self.project, self.tmp / "look.jpg", (1, 2.2), count=1)
            self.assertTrue(seen["shows_erase"])
            red = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(self.tmp / "look.jpg"), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                               capture_output=True, check=True).stdout, np.uint8).reshape(-1, 3).astype(int)
            self.assertGreater(((red[:, 0] > 200) & (red[:, 1:].max(1) < 70)).sum(), 300)
            self.approve("preview")
            # 場所を指定しなくても、取り除く場面を見比べられるようにする
            with mock.patch.object(samples, "pick_samples", lambda *a, **k: [(2, 4)]):
                chosen = samples.sample(self.project, length=5)["samples"]
            self.assertEqual([m["scene"] for m in chosen], [2, 2, 1, 1])
            self.assertEqual([r["result"] for r in chosen[3]["erased"]], ["取り除いた"])
            made = samples.sample(self.project, [(1, 1)], length=5)["samples"]
            self.assertEqual([m["case"] for m in made], ["before", "after"])
            before, after = (light(m["file"], 1) for m in made)
            self.assertLess(before, 40)
            self.assertGreater(after, 80)
            self.assertEqual([r["result"] for r in made[1]["erased"]], ["取り除いた"])
            self.assertNotIn("erased", made[0])
            self.approve("sample")
            self.assertEqual(check.check(self.project)["review"]["erase_sheets"], 1)
            sheet = subprocess.run(["ffmpeg", "-v", "error", "-i", str(self.project.folder / "review" / "erase-001.jpg"), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                                   capture_output=True, check=True).stdout
            pixels = np.frombuffer(sheet, np.uint8).reshape(-1, 480 * 4 + 6 * 3)
            # 左上の 1 組は、上が取り除く前、下が後である
            old, new = (float(pixels[y + 40:y + 65, 10:60].mean()) for y in (0, 270))
            self.assertLess(old, 40)
            self.assertGreater(new, 80)
            done = build.build(self.project)
        self.assertGreater(light(done["file"], 1), 80)
        self.assertEqual([(r["scene"], r["result"]) for r in done["erased"]], [(1, "取り除いた")])
        self.assertTrue(done["review"]["sheets"])

    def test_書き出しに失敗したら_続け方を知らせる(self):
        self.ready()
        with mock.patch.object(session, "call", side_effect=SkillError("{'JobStatus': 'Render Failed'}")):
            with self.assertRaisesRegex(SkillError, "Render Failed(.|\n)*もう一度 `build`"):
                build.build(self.project)
        with mock.patch.object(session, "call", side_effect=SkillError("別の失敗")):
            with self.assertRaisesRegex(SkillError, "^別の失敗$"):
                build.build(self.project)

    def test_単独の実行で書き出しに失敗したら_最初からのやり直しを知らせる(self):
        def fake_analyze(project):
            write_json(project.cache / "signals.json", json.loads((self.project.cache / "signals.json").read_text()))

        said = []
        with mock.patch.object(cli, "analyze", fake_analyze), mock.patch.object(cli, "info", said.append), \
                mock.patch.object(session, "call", side_effect=SkillError("{'JobStatus': 'Render Failed'}")):
            self.assertEqual(self.single("condense", "--set", "target_seconds=6", "--set", "min_scene=1"), 1)
        self.assertIn("最初からやり直して", said[-1])
        self.assertNotIn("`build`", said[-1])
        self.assertEqual(list((self.tmp / "cache").glob("single-*")), [])

    def test_単独で短くするとき_tmpに完成品を書かない(self):
        used = []

        def fake_analyze(project):
            used.append(project.folder)
            data = json.loads((self.project.cache / "signals.json").read_text())
            write_json(project.cache / "signals.json", data)

        with mock.patch.object(cli, "analyze", fake_analyze):
            self.assertEqual(self.single("condense", "--set", "target_seconds=6", "--set", "min_scene=1"), 0)
        self.assertAlmostEqual(verify(self.tmp / "condense.mp4")["seconds"], 6, delta=0.1)
        self.assertTrue(used[0].is_relative_to(self.tmp / "cache"))
        # 作業フォルダーの名前が毎回変わるので、番号を決めると、同じコマンドでも曲の順番が変わる
        self.assertEqual(json.loads((self.tmp / "condense-settings.json").read_text())["plan"]["params"]["audio"]["music_seed"], 0)

    @unittest.skipUnless(TOOL_PYTHON, "OpenCV のある Python がありません")
    def test_ぼかしを足した場面だけを作り直す(self):
        self.still_motion()
        area = {"blur": {"add": [{"points": [[1, 0, 0, 1, 1]], "from": 1, "to": 2}]}}
        with mock.patch.object(environment, "venv_python", lambda: TOOL_PYTHON):
            self.ready()
            build.build(self.project)
            scenes = lambda: {p.name: p.stat().st_mtime_ns for p in (self.project.cache / "scene").iterdir()}
            before = scenes()
            plan = json.loads((self.project.folder / "edit.json").read_text())
            plan["scenes"][0]["params"] = area
            write_json(self.project.folder / "edit.json", plan)
            self.approve("plan")
            preview.preview(self.project)
            self.approve("preview")
            samples.sample(self.project, [(2, 6)], length=5)
            self.approve("sample")
            between = scenes()
            with self.assertRaisesRegex(SkillError, "resolve-skill check"):
                build.build(self.project, overwrite=True)
            draft = self.project.folder / "output" / "試し-draft.mp4"
            old = draft.stat().st_mtime_ns
            seen = check.check(self.project)
            self.assertEqual((seen["changed"], draft.stat().st_mtime_ns), ([1, 2], old))
            sheets = self.project.folder / "review"
            self.assertTrue((sheets / "sheet-001.jpg").is_file())
            again = check.check(self.project)
            self.assertEqual((again["changed"], again["review"]), ([], None))
            self.assertTrue((sheets / "sheet-001.jpg").is_file(), "変わっていないときに、前の一覧を消さない")
            self.assertEqual(seen["review"]["blur_changes"], [], "比べる相手が無ければ、変化とみなさない")
            ready = scenes()
            with mock.patch.object(blur, "review", side_effect=AssertionError("確かめた一覧を、もう一度作らない")):
                made = build.build(self.project, overwrite=True)
            self.assertEqual((scenes(), made["review"]), (ready, seen["review"]))
        after = scenes()
        self.assertTrue(all(after[k] == v for k, v in before.items()))
        # 確認用の小さい映像は数えない
        self.assertEqual(len([n for n in set(after) - set(between) if n.endswith(".mov")]), 1)
        self.assertEqual([(b["scene"], b["added"]) for b in made["blurred"]], [(1, 1)])

    @unittest.skipUnless(TOOL_PYTHON, "OpenCV のある Python がありません")
    def test_人が見つからない場面でも_まだ見ていない時間は一覧に出す(self):
        """見落とした人は、ぼかしのかかっていない場面にこそ写っている。"""
        self.still_motion()
        nobody = lambda project, scene: project.cached("people", [scene["first"]], ".json", lambda out: write_json(out, {
            "frames": [[i, []] for i in range(scene["end_frame"] - scene["first"])], "ignored": []}))

        def plan(start, **params):
            write_json(self.project.folder / "edit.json", {"title": "試し", "params": {"condense": {"target_seconds": 8, "dissolve_seconds": 0}, **params}, "scenes": [
                {"id": 1, "source": "s01", "start": 0, "end": 4, "kind": "normal"}, {"id": 2, "source": "s01", "start": start, "end": start + 4, "kind": "normal"}]})
            return check.check(self.project)["changed"]

        head = {"blur": {"target": "head"}}
        with mock.patch.object(blur, "_detect", nobody), mock.patch.object(environment, "venv_python", lambda: TOOL_PYTHON), \
                mock.patch.object(Project, "require", lambda *a: None):
            self.assertEqual(plan(4), [1, 2])
            self.assertEqual(plan(4, **head), [1, 2], "一覧を作らなかった場面を、確かめたことにしない")
            self.assertEqual(plan(4, **head), [])
            self.assertEqual(plan(7.5, **head), [2])

    def test_前の版より広がったぼかしと_狭くなったぼかしを知らせる(self):
        [src] = self.project.sources()
        scene = {"id": 4, "file": src, "first": 30, "end_frame": 90, "speed": 1, "fps": "30", "out": 60, "at": 300}
        box, wide, small = [0.5, 0.25, 0.1, 0.1], [0.5, 0.25, 0.2, 0.2, 1], [0.5, 0.25, 0.02, 0.02]

        def save(name, at):
            path = self.tmp / f"{name}.json"
            write_json(path, {"areas": [[i, at(i)] for i in range(60)]})
            return {"file": str(path), "any": True, "people": []}

        old, new = save("old", lambda i: [box]), save("new", lambda i: [wide] if 10 <= i < 20 else [small] if 40 <= i < 45 else [box])
        self.assertEqual(blur.compare(self.project, [scene], [scene], [old]), [])
        blur.remember(self.project, [scene], [old])
        self.assertEqual(blur.compare(self.project, [scene], [scene], [old]), [])
        rows = blur.compare(self.project, [scene], [scene], [new])
        self.assertEqual([(r["scene"], r["change"], r["from"], r["to"]) for r in rows], [(4, "広がった", "0:00:10.3", "0:00:10.6"), (4, "狭くなった", "0:00:11.3", "0:00:11.4")])

    @unittest.skipUnless(TOOL_PYTHON, "OpenCV のある Python がありません")
    def test_単独で短くするときも_見落としの確認用の一覧を残す(self):
        self.still_motion()
        def fake_analyze(project):
            write_json(project.cache / "signals.json", json.loads((self.project.cache / "signals.json").read_text()))

        profile = self.tmp / "mine.json"
        write_json(profile, {"params": {"blur": {"target": "head"}}})
        nobody = lambda project, scene: project.cached("people", [scene["id"]], ".json", lambda out: write_json(out, {"frames": [[0, []]], "ignored": []}))
        with mock.patch.object(cli, "analyze", fake_analyze), mock.patch.object(blur, "_detect", nobody), mock.patch.object(blur, "on_gpu", lambda: True), \
                mock.patch.object(environment, "venv_python", lambda: TOOL_PYTHON):
            self.assertEqual(self.single("condense", "--set", "target_seconds=6", "--set", "min_scene=1", "--profile", str(profile)), 0)
            folder = self.tmp / "condense-review"
            self.assertTrue((folder / "sheet-001.jpg").is_file())
            self.assertEqual(json.loads((folder / "review.json").read_text())["file"], str(self.tmp / "condense.mp4"))
            (self.tmp / "condense.mp4").unlink()
            (self.tmp / "condense-settings.json").unlink()
            self.assertEqual(self.single("condense", "--set", "target_seconds=6", "--profile", str(profile)), 1)

    def test_短縮の見積もりは_実際の場面から求めた時間を下回らない(self):
        rng = np.random.default_rng(0)
        with mock.patch.object(estimate, "gpu", lambda: True), mock.patch.object(blur, "on_gpu", lambda: True):
            for case in range(300):
                n, target, rate = int(rng.integers(20, 600)), int(rng.integers(2, 200)), ("30000/1001", "60000/1001", "25")[case % 3]
                # 声が無く、等速の場面が選ばれないことのある動画と、声のある動画を混ぜる
                voice = [0.0] * n if case % 2 else rng.uniform(0, 1, n).round(2).tolist()
                signal = {"source": "s01", "duration": n, "voice": voice, "motion": rng.uniform(1, 9, n).tolist(), "change": rng.uniform(0, 9, n).tolist(), "light": [90] * n}
                p = resolve_params(REGISTRY, load_profile(("default", "hiking")[case // 3 % 2])["params"], {
                    "condense": {"target_seconds": target, "max_speed": round(float(rng.uniform(1.5, 20)), 2), "normal_ratio": round(float(rng.uniform(0.05, 1)), 2)},
                    "blur": {"target": "head", "interval": round(float(rng.uniform(0.02, 1)), 2)},
                    "stabilize": {"smooth_seconds": round(float(rng.uniform(0.1, 5)), 1), "fast_smooth_seconds": round(float(rng.uniform(0.1, 5)), 1)}})
                scenes = cli.suggest([signal], p["condense"])
                editplan.fill_speeds(scenes, target, p["condense"]["max_speed"])
                file, fps = {"duration": float(n), "fps": rate}, float(Fraction(rate))
                made = []
                for s in scenes:
                    f = scene_frames(s, rate, rate)
                    made.append({**s, **f, "file": file, "fps": rate, "params": p, "seconds": f["out"] / fps})
                looked = sum(blur.look_seconds(s) for s in made)
                around = lambda s: 2 * video.MARGIN * video.strength(s)["smooth_seconds"] * s["speed"]
                measured = max(min(n, s["end_frame"] / fps - s["first"] / fps + around(s)) for s in made) * fps * estimate.MOVES
                rest = sum(estimate.job_seconds((s["end_frame"] - s["first"]) / fps, s["seconds"], True, True, True) for s in made)
                with self.subTest(n=n, target=target, fps=rate, case=case):
                    self.assertGreaterEqual(estimate.single_seconds("condense", file, target, p) + 0.5, 60 + n / 7 + looked + measured + rest)

    def test_短縮の見積もりは_使わない処理の分を含まない(self):
        ask = lambda **p: estimate.single_seconds("condense", {"duration": 260.0, "fps": "60/1"}, 14, resolve_params(REGISTRY, p))
        off = {"stabilize": {"method": "off"}}
        self.assertLess(ask(**off), ask())
        self.assertLess(ask(), ask(blur={"target": "head"}))

    def test_長い動画の単独の実行は_解析を始めずに断る(self):
        long = {**probe(self.video), "duration": 7200.0}
        with mock.patch.object(cli, "probe", lambda p: long), mock.patch.object(cli.Project, "create", side_effect=AssertionError("始めた")):
            for name in ("audio", "condense"):
                with self.subTest(name):
                    self.assertEqual(self.single(name), 1)

    def test_同じ仕事を同時に頼まれても_1度だけ作る(self):
        made = []

        def make(out):
            made.append(out)
            time.sleep(0.1)
            out.write_bytes(b"x")

        with ThreadPoolExecutor(6) as pool:
            got = list(pool.map(lambda _: self.project.cached("same", ["key"], ".bin", make), range(6)))
        self.assertEqual((len(made), len(set(got)), got[0].read_bytes()), (1, 1, b"x"))

    @unittest.skipUnless(TOOL_PYTHON, "OpenCV のある Python がありません")
    def test_同じ場面を_2度使う構成案でも最後まで作れる(self):
        scene = {"source": "s01", "start": 0, "end": 4, "kind": "normal"}
        write_json(self.project.folder / "edit.json", {"title": "試し", "params": {"condense": {"target_seconds": 8}, "stabilize": {"from_shake": 0}},
                                                       "scenes": [{"id": 1, **scene}, {"id": 2, **scene}]})
        with mock.patch.object(scenes, "measure_fix", video.measure_fix), mock.patch.object(samples, "measure_fix", video.measure_fix), \
                mock.patch.object(environment, "venv_python", lambda: TOOL_PYTHON):
            self.ready()
            made = build.build(self.project)
        self.assertAlmostEqual(made["seconds"], 8, delta=0.05)
        self.assertEqual([s["scene"] for s in made["stabilized"]], [1, 2])

    def test_無音の素材でも_最後まで作れる(self):
        """映像だけを使うつもりの動画を、無音という理由で最後に断らない。"""
        silent = self.tmp / "silent.mp4"
        ffmpeg("-i", self.video, "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-shortest", silent)
        self.project = Project(self.tmp / "work2")
        self.project.create([silent], "default")
        self.fake_analysis()
        voice = json.loads((self.project.cache / "signals.json").read_text())["signals"][0]["voice_file"]
        data = dict(np.load(voice))
        np.savez(voice, **data | {"prob": data["prob"] * 0, "bank": np.zeros((0, 0), np.float32)})
        self.set_brief(8)
        self.set_plan(8)
        self.ready()
        self.assertAlmostEqual(build.build(self.project)["seconds"], 8, delta=0.05)

    def test_見本に表れない案は_前の見本を消さずに断る(self):
        self.ready()
        before = sorted((self.project.folder / "samples").iterdir())
        for change in ({"stabilize": {"method": "resolve"}}, {"condense": {"max_speed": 4}}):
            with self.subTest(change), self.assertRaises(SkillError):
                samples.sample(self.project, [(1, 0)], [change], length=5)
        self.assertEqual(sorted((self.project.folder / "samples").iterdir()), before)

    def test_つなぎは_場面の長さの半分までにする(self):
        plan = {"params": {"condense": {"dissolve_seconds": 2}}}
        scene = {"speed": 1, "first": 100, "end_frame": 120, "out": 20, "fps": "30/1", "file": {"fps": "30/1", "duration": 60}}
        self.assertEqual(scenes.widened(plan, scene)[1:], (10, 10))

    def test_下見と見本と本番で_同じ範囲の揺れを測る(self):
        seen = []

        def note(project, scene, proxy):
            seen.append((scene["id"], scene["first"], scene["end_frame"]))

        with mock.patch.object(scenes, "measure_fix", note), mock.patch.object(samples, "measure_fix", note):
            self.approve("brief", "plan")
            preview.preview(self.project)
            shown = set(seen)
            self.approve("preview")
            samples.sample(self.project, [(1, 0)], length=5)
            self.approve("sample")
            build.build(self.project)
        self.assertEqual(set(seen), shown)
        # 2 つの場面の間でだけ、前後のコマを使って重ねる
        self.assertEqual([s["dissolve"] for s in self.job["scenes"]], [8, 0])

    def test_早送りの場面は_速さを変えた見本を作れる(self):
        self.approve("brief", "plan")
        preview.preview(self.project)
        self.approve("preview")
        made = samples.sample(self.project, [(2, 5)], [{"audio": {"fast": "mute"}}], length=5, speeds=[1.5, 3])["samples"]
        self.assertEqual([m["case"] for m in made], ["x1.5-before", "x1.5-after", "x1.5-variant1", "x3-before", "x3-after", "x3-variant1"])
        self.assertAlmostEqual(made[0]["seconds"], 4.57, delta=0.1)
        self.assertAlmostEqual(made[3]["seconds"], 2.23, delta=0.1)

    def test_見本の指定の誤りでは_前の見本を消さない(self):
        self.ready()
        before = sorted((self.project.folder / "samples").iterdir())
        self.assertTrue(before)
        cases = {"速さが 0": ([(2, 6)], [0]), "速さが上限を超える": ([(2, 6)], [101]), "速さが数でない": ([(2, 6)], [float("nan")]),
                 "場面が無い": ([(9, 1)], None), "場面の外": ([(1, 9)], None), "等速の場面の速さ": ([(1, 1)], [4])}
        for name, (at, speeds) in cases.items():
            with self.subTest(name), self.assertRaises(SkillError):
                samples.sample(self.project, at, length=5, speeds=speeds)
        with self.assertRaisesRegex(SkillError, "短すぎて"):
            samples.sample(self.project, [(2, 10.9)], length=5, speeds=[100])
        for change in ({"nothing": 1}, {"normal": "music"}, {"normal": "music", "music": str(self.tmp / "none.mp3")}):
            with self.subTest(change), self.assertRaises(SkillError):
                samples.sample(self.project, [(1, 0)], [{"audio": change}], length=5)
        self.assertTrue(self.project.approved("sample"))
        self.assertEqual(sorted((self.project.folder / "samples").iterdir()), before)

    def test_見本を途中まで作って失敗したら_同意できない(self):
        self.ready()
        with mock.patch.object(samples, "master", side_effect=SkillError("途中で止めた")), self.assertRaisesRegex(SkillError, "途中で止めた"):
            samples.sample(self.project, [(1, 1)], length=5)
        self.assertFalse(self.project.approved("sample"))
        with self.assertRaisesRegex(SkillError, "見本がまだ"):
            self.approve("sample")
        self.assertEqual(list((self.project.folder / "samples").iterdir()), [])

    def test_見本のファイルが欠けていたら_同意できない(self):
        self.ready()
        next((self.project.folder / "samples").iterdir()).unlink()
        with self.assertRaisesRegex(SkillError, "ファイルがありません"):
            self.approve("sample")

    def test_下見の作り直しに失敗しても_前の下見は壊れない(self):
        self.ready()
        before = file_sha256(self.project.folder / "preview.mp4")

        def broken(source, out, *rest):
            out.write_bytes(b"x")
            raise SkillError("途中で止めた")

        with mock.patch.object(preview, "master", broken), self.assertRaisesRegex(SkillError, "途中で止めた"):
            preview.preview(self.project)
        self.assertEqual(file_sha256(self.project.folder / "preview.mp4"), before)

    def test_置き場所に指定された既存のフォルダーの権限を変えない(self):
        shared = self.tmp / "disk"
        (shared / "work").mkdir(parents=True)
        for path in (shared, shared / "work"):
            path.chmod(0o775)
        os.environ["DRS_CACHE"] = str(shared)
        project = Project(self.tmp / "other2")
        project.create([self.tmp / "src"], "default")
        project.mark("a.json", {})
        private_dir(project.cache / "x")
        modes = [p.stat().st_mode & 0o777 for p in (shared, shared / "work", project.cache, project.cache / "x")]
        self.assertEqual(modes, [0o775, 0o775, 0o700, 0o700])

    def test_利用者のファイルを消さず_置き換えない(self):
        mine = self.tmp / "mine"
        (mine / "samples").mkdir(parents=True)
        (mine / "samples" / "own.mp4").write_bytes(b"x")
        with self.assertRaisesRegex(SkillError, "空ではありません"):
            Project(mine).create([self.tmp / "src"], "default")
        self.ready()
        own = self.project.folder / "samples" / "own.mp4"
        own.write_bytes(b"x")
        samples.sample(self.project, [(1, 1)], length=5)
        self.assertTrue(own.exists())

    def test_素材に合わない残す時間は_無視せずに止まる(self):
        self.approve("brief")
        for span in ("0:10:00-0:12:00", "0:00:05-0:00:03"):
            self.assertEqual(cli.main(["suggest", "-w", str(self.project.folder), "--overwrite", "--keep", f"s01={span}"]), 1)

    def test_中間ファイルの置き場所は_途中も本人だけが読める(self):
        old = os.umask(0o002)
        self.addCleanup(os.umask, old)
        project = Project(self.tmp / "other")
        project.create([self.tmp / "src"], "default")
        project.mark("a.json", {})
        private_dir(project.cache / "x" / "y")
        for path in (project.cache, project.cache.parent, project.cache / "x", project.cache / "x" / "y"):
            self.assertEqual(path.stat().st_mode & 0o777, 0o700, path)

    def test_見本の場所の案内は_実際の書き方と一致する(self):
        self.approve("brief", "plan")
        preview.preview(self.project)
        self.approve("preview")
        with mock.patch.object(samples, "pick_samples", lambda *a, **k: []), self.assertRaises(SkillError) as caught:
            samples.sample(self.project)
        example = str(caught.exception).split("--at ")[-1].rstrip(")")
        self.assertEqual(cli._places([example]), [(3, 750.0)])

    def test_途中で止まっても_終わった分から再開する(self):
        self.approve("brief", "plan")
        real, calls = preview.run, []

        def failing(cmd, **kw):
            if str(cmd[-1]).endswith(".mkv") and "/preview/" in str(cmd[-1]):
                calls.append(cmd)
                if len(calls) == 2:
                    raise SkillError("途中で止めた")
            return real(cmd, **kw)

        with mock.patch.object(preview, "run", failing), self.assertRaisesRegex(SkillError, "途中で止めた"):
            preview.preview(self.project)
        self.assertEqual(len(list((self.project.cache / "preview").iterdir())), 1)
        with mock.patch.object(preview, "run", failing):
            preview.preview(self.project)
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

    def test_山が極端に鋭くても_目標の音量まで合わせ直す(self):
        # 0.4 秒ごとに 0.03 秒だけ、ほかより 20、26、32 dB 大きい音。多いものでは 10 回を超えて合わせ直す
        for peak in (10, 20, 40):
            with self.subTest(peak=peak):
                sharp = self.tmp / f"sharp{peak}.wav"
                ffmpeg("-f", "lavfi", "-i", f"sine=f=300:r=48000:d=5,volume='if(lt(mod(t,0.4),0.03),{peak},1)*0.08':eval=frame:precision=double",
                       "-ac", "2", "-c:a", "pcm_s16le", sharp)
                gain, measured = sound.finishing(sharp, -11.3, -2)
                self.assertAlmostEqual(measured, -11.3, delta=0.35)
                self.assertAlmostEqual(music.loudness(sharp, sound._limited(gain, -2)), measured, delta=0.01)
                lift = sound._lift(self.project, -11.3, [sharp])
                joined = self.tmp / "lifted.wav"
                analyze.dsp("lifted", {"wavs": [str(sharp)], "lift": lift, "out": str(joined)}, timeout=60)
                self.assertAlmostEqual(music.loudness(joined), -11.3, delta=0.35)

    def test_映像の無い出力を不合格にする(self):
        ffmpeg("-f", "lavfi", "-i", "sine=d=2", self.tmp / "a.mp4")
        with self.assertRaisesRegex(SkillError, "映像がありません"):
            verify(self.tmp / "a.mp4")

    def test_ディスクが足りなければ始めない(self):
        from drs import project

        with mock.patch.object(project.shutil, "disk_usage", lambda p: mock.Mock(free=1000)), self.assertRaisesRegex(SkillError, "足りません"):
            project.need_space(self.tmp, 5000)

    def set_highlights(self, *items):
        path = self.project.folder / "brief.json"
        write_json(path, json.loads(path.read_text()) | {"highlights": list(items)})

    def test_早送りにしない区間を_ファイル名と名前で指定できる(self):
        for name in ("A_20260101_100000.mp4", "a_20260101_100000", "s01"):
            with self.subTest(name):
                self.set_highlights({"file": name, "from": "0:07", "to": "0:09", "name": "山頂"})
                self.approve("brief")
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(cli.main(["suggest", "-w", str(self.project.folder), "--overwrite", "--set", "condense.min_scene=1"]), 0)
                    self.assertEqual(cli.main(["suggest", "-w", str(self.project.folder), "--overwrite", "--set", "condense.min_scene=1", "--skip", f"{name}=0-2"]), 0)
                scenes = self.project.plan()["scenes"]
                named = [s for s in scenes if "山頂" in s["reason"]]
                self.assertEqual({s["kind"] for s in named}, {"normal"})
                self.assertTrue(min(s["start"] for s in named) <= 7 and max(s["end"] for s in named) >= 9)

    def test_早送りにしない区間を_手直しで外すと知らせる(self):
        self.set_highlights({"file": "s01", "from": 1, "to": 4, "name": "展望台"})
        self.assertEqual(len(self.project.plan()["scenes"]), 2)
        self.set_highlights({"file": "s01", "from": 3, "to": 7, "name": "展望台"})
        with self.assertRaisesRegex(SkillError, "展望台 の 0:00:05 から 0:00:07"):
            self.project.plan()
        scene = lambda i, a, b, kind="normal": {"id": i, "source": "s01", "start": a, "end": b, "kind": kind}
        plan = lambda *scenes: write_json(self.project.folder / "edit.json", {"params": {"condense": {"target_seconds": 8}}, "scenes": list(scenes)})
        plan(scene(1, 0, 4), scene(2, 6, 9))
        with self.assertRaisesRegex(SkillError, "0:00:04 から 0:00:06"):
            self.project.plan()
        plan(scene(1, 5, 9), scene(2, 2, 5))
        self.assertEqual(len(self.project.plan()["scenes"]), 2)

    def test_早送りにしない区間を変えると_要望書から確かめ直す(self):
        self.approve("brief", "plan")
        self.set_highlights({"file": "s01", "from": 1, "to": 4})
        self.assertEqual([self.project.approved(s) for s in ("brief", "plan")], [False, False])

    def test_早送りにしない区間の書き誤りを知らせる(self):
        for item, message in (({"file": "B.mp4", "from": 1, "to": 2}, "B.mp4 という素材はありません.*A_2026"), ({"file": "s01", "from": 1}, "file、from、to"),
                              ({"file": "s01", "from": 5, "to": 2}, "合いません"), ({"file": "s01", "from": 1, "to": 99}, "合いません"),
                              ({"file": "s01", "from": 1, "to": 2, "speed": 3}, "name だけ"), ("山頂", "file、from、to")):
            with self.subTest(item=item), self.assertRaisesRegex(SkillError, message):
                self.set_highlights(item)
                self.project.plan()
        brief = json.loads((self.project.folder / "brief.json").read_text())
        write_json(self.project.folder / "brief.json", brief | {"highlights": "山頂"})
        with self.assertRaisesRegex(SkillError, "highlights は"):
            self.project.plan()
        # この項目が無かったころの要望書も使える
        del brief["highlights"]
        write_json(self.project.folder / "brief.json", brief)
        self.assertEqual(len(self.project.plan()["scenes"]), 2)

    def test_早送りにしない区間の誤りは_要望書への同意の前に見つかる(self):
        self.set_highlights({"file": "B.mp4", "from": 1, "to": 2})
        with self.assertRaisesRegex(SkillError, "B.mp4 という素材はありません"):
            self.approve("brief")
        self.assertFalse(self.project.approved("brief"))

    def test_同じ名前の素材が2本あれば_番号で指定してもらう(self):
        sources = [{"id": "s01", "path": "/a/x.mp4", "duration": 9}, {"id": "s02", "path": "/b/X.mp4", "duration": 9}, {"id": "s03", "path": "/b/y.mp4", "duration": 9}]
        with self.assertRaisesRegex(SkillError, "2 本以上.*s01.*s02"):
            editplan.find_source(sources, "x.mp4")
        self.assertEqual([editplan.find_source(sources, n)["id"] for n in ("s02", "y")], ["s02", "s03"])

    def test_残す時間と除く時間をパラメーターで指定できる(self):
        got = cli._suggest(self.project, {"condense": {"target_seconds": 8, "min_scene": 1, "keep": [[2, 4]], "skip": [[9, 12]]}}, {})
        self.assertTrue(any(s["kind"] == "normal" and s["start"] <= 2 and s["end"] >= 4 for s in got["scenes"]))
        self.assertFalse(any(s["end"] > 9 for s in got["scenes"]))

    def test_曲の順番は動画ごとに変わり_作り直しても変わらない(self):
        signals = analyze.load_signals(self.project)

        def seed(name, *args, **audio):
            profile = self.tmp / f"{name}.json"
            write_json(profile, {"params": {"audio": audio}})
            project = Project(self.tmp / name)
            if not (project.folder / "project.json").is_file():
                project.create([self.video], str(profile))
                write_json(project.folder / "brief.json", self.project.brief())
                project.approve("brief", "はい")
            with mock.patch.object(cli, "load_signals", lambda project: signals), redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["suggest", "-w", str(project.folder), "--overwrite", "--set", "condense.min_scene=1", *args]), 0)
            return project.plan()["params"]["audio"]["music_seed"]

        self.assertGreater(seed("one"), 0)
        self.assertEqual(seed("one"), seed("one"))
        self.assertNotEqual(seed("one"), seed("two"))
        self.assertEqual(seed("one", "--set", "audio.music_seed=0"), 0)
        self.assertEqual([seed("named", music_seed=0), seed("chosen", music_seed=42)], [0, 42])
        self.assertEqual(seed("chosen", "--set", "audio.music_seed=7", music_seed=42), 7)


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
