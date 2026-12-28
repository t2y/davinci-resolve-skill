import random
import subprocess
from unittest import mock

import numpy as np
from drs import dsp, media
from drs.editplan import check_plan
from drs.ops import REGISTRY
from drs.ops.condense import _with_pieces, fill_speeds, suggest
from drs.params import resolve_params
from drs.project import Project
from drs.util import SkillError

from .helpers import TempCase, ffmpeg, make_video, source


def signal(sid="s01", n=600, voice=0.0, motion=2.0, change=0.2, light=100):
    return {"source": sid, "duration": n, "voice": [voice] * n, "motion": [motion] * n, "change": [change] * n, "light": [light] * n}


def condense(**values):
    return resolve_params(REGISTRY, {"condense": values})["condense"]


class MediaTest(TempCase):
    def test_続きのファイルと結合済みの重複を見分ける(self):
        a = source(name="X_20260101100000_01.mp4", duration=600)
        b = source(name="X_20260101101001_02.mp4", duration=300)
        c = source(name="X_20260101120000_03.mp4", duration=100)
        joined = source(name="X_20260101100000_01-02.mp4", duration=900.2)
        got = media.relate([c, joined, b, a])
        self.assertEqual(got["order"], [a["path"], b["path"], c["path"]])
        self.assertEqual(got["continues"], [[a["path"], b["path"]]])
        self.assertEqual(got["duplicates"], [{"path": joined["path"], "parts": [a["path"], b["path"]]}])

    def test_出力は合計時間の長い形式に合わせる(self):
        got = media.choose_output([source(duration=100, fps="60000/1001"), source(duration=300)])
        self.assertEqual((got["fps"], got["mixed_fps"], got["width"]), ("30000/1001", True, 3840))

    def test_コマ番号を正しく計算する(self):
        cases = [
            ("同じ fps", 1, "30000/1001", "30000/1001", {"first": 300, "end_frame": 600, "out": 300}),
            ("59.94 を 29.97 に", 1, "60000/1001", "30000/1001", {"first": 599, "end_frame": 1199, "out": 300}),
            ("10 倍の早送り", 10, "30000/1001", "30000/1001", {"first": 300, "end_frame": 600, "out": 30}),
        ]
        for name, speed, src, out, want in cases:
            with self.subTest(name):
                self.assertEqual(media.scene_frames({"start": 10, "end": 20.01, "speed": speed}, src, out), want)

    def test_実際の動画の形式を読む(self):
        found = media.scan([make_video(self.tmp / "a.mp4", 2, "25")])["sources"][0]
        self.assertEqual((found["fps"], found["width"], found["audio"]["codec"]), ("25/1", 320, "aac"))


    def test_入れ物によらず_映像と音声の長さを測る(self):
        for kind in ("mp4", "mov", "mkv"):
            for sound in (1.0, 13.5, 16.0):
                with self.subTest(kind=kind, sound=sound):
                    path = self.tmp / f"{sound}.{kind}"
                    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=14", "-f", "lavfi", "-i", f"sine=d={sound}", "-c:v", "libx264", "-preset", "ultrafast",
                           "-c:a", "aac", path)
                    got = media.probe(path)
                    self.assertAlmostEqual(got["duration"], 14, delta=0.02)
                    self.assertAlmostEqual(got["audio"]["duration"], sound, delta=0.06)
                    self.assertEqual(media.last_frame(got), 420)

    def test_MTSは_案内したコマンドで入れ替えると_音がずれずに使える(self):
        for sound in ("aac", "ac3", "pcm_bluray"):
            with self.subTest(sound):
                source = self.tmp / f"my clip {sound}.m2ts"
                # 音声は 1 秒遅れて始まり、映像の 5 秒の所で大きな音が鳴る
                ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=8", "-itsoffset", "1", "-f", "lavfi", "-i",
                       "sine=f=800:d=7,volume='if(between(t,4,4.3),1,0.0005)':eval=frame", "-c:v", "libx264", "-bf", "2", "-c:a", sound, source)
                with self.assertRaisesRegex(SkillError, "入れ替えてください") as caught:
                    media.scan([self.tmp / source.name])
                command = str(caught.exception).split("入れ替えてください: ")[1]
                subprocess.run(command, shell=True, check=True, cwd=self.tmp, capture_output=True)
                made = source.with_suffix(".mkv")
                self.assertAlmostEqual(media.probe(made)["duration"], 8, delta=0.05)
                for start in (0, 0.5, 3):
                    loud = np.abs(dsp.read_audio(made, 16000, 1, start)[:, 0]) > 0.1
                    self.assertAlmostEqual(start + np.flatnonzero(loud)[0] / 16000, 5, delta=0.05)

    def test_MKVに入れ替えても_同じfpsとして数える(self):
        for fps in ("24000/1001", "24", "25", "30000/1001", "30", "50", "60000/1001", "60", "120000/1001"):
            with self.subTest(fps):
                path = self.tmp / f"f{fps.replace('/', '_')}.mkv"
                ffmpeg("-f", "lavfi", "-i", f"color=s=64x36:r={fps}:d=2", "-c:v", "libx264", path)
                self.assertEqual(media.Fraction(media.probe(path)["fps"]), media.Fraction(fps))
        self.assertEqual(media.standard_rate("19001/317"), "60000/1001")
        self.assertEqual(media.standard_rate("0/0"), "0/0")
        mixed = [source(duration=60, fps=media.standard_rate("19001/317")), source(duration=60, fps="60000/1001"), source(duration=90)]
        got = media.choose_output(mixed)
        self.assertEqual((got["fps"], got["mixed_fps"]), ("60000/1001", True))
        self.assertFalse(media.choose_output(mixed[:2])["mixed_fps"])

    def test_映像が遅れて始まる動画は_直し方を示して止まる(self):
        late, plain = self.tmp / "late.mkv", make_video(self.tmp / "p.mp4", 2, "30")
        ffmpeg("-itsoffset", "0.5", "-i", plain, "-i", plain, "-map", "0:v", "-map", "1:a", "-c", "copy", late)
        self.assertAlmostEqual(media.probe(late)["video_start"], 0.5, delta=0.05)
        with self.assertRaisesRegex(SkillError, "遅れて始まる"):
            Project(self.tmp / "late").create([late], "default")

    def test_そのまま扱えない動画は_直し方を示して止まる(self):
        plain = make_video(self.tmp / "a.mp4", 2, "30")
        turned, mixed = self.tmp / "turned.mp4", self.tmp / "mixed.mkv"
        ffmpeg("-display_rotation", "90", "-i", plain, "-c", "copy", turned)
        with self.assertRaisesRegex(SkillError, "回す印"):
            media.probe(turned)
        ffmpeg("-i", plain, "-vf", "select='lt(n,30)+not(mod(n,3))'", "-fps_mode", "vfr", "-c:v", "libx264", mixed)
        source = media.probe(mixed)
        self.assertTrue(media.uneven({**source, "fps": "30/1", "avg_fps": "20/1"}))
        self.assertFalse(media.uneven(media.probe(plain)))
        with self.assertRaisesRegex(SkillError, "間隔が一定でない"), mock.patch.object(media, "uneven", lambda s: True):
            Project(self.tmp / "work").create([plain], "default")


class CondenseTest(TempCase):
    def test_目標の長さになる速さを入れる(self):
        scenes = [{"start": 0, "end": 2100, "speed": 1}, {"start": 0, "end": 15900, "speed": "auto"}]
        self.assertAlmostEqual(fill_speeds(scenes, 3600, 16), 10.6)
        self.assertAlmostEqual(sum((s["end"] - s["start"]) / s["speed"] for s in scenes), 3600, places=1)

    def test_収まらないときは止まる(self):
        with self.assertRaisesRegex(SkillError, "100 秒ぶん"):
            fill_speeds([{"start": 0, "end": 300, "speed": "auto"}], 100, 2)
        with self.assertRaisesRegex(SkillError, "超えています"):
            fill_speeds([{"start": 0, "end": 300, "speed": 1}, {"start": 0, "end": 9, "speed": "auto"}], 100, 2)

    def test_声のある所を等速で残す(self):
        sig = signal()
        sig["voice"][200:260] = [0.8] * 60
        scenes = suggest([sig], condense(target_seconds=120, normal_ratio=0.5))
        normal = [s for s in scenes if s["kind"] == "normal"]
        self.assertTrue(any(s["start"] < 260 and s["end"] > 200 for s in normal))
        fill_speeds(scenes, 120, 8)
        self.assertAlmostEqual(sum((s["end"] - s["start"]) / s["speed"] for s in scenes), 120, places=0)

    def test_収まらないつなぎは_速くせずに短い区間に分けて全体から選ぶ(self):
        sig = signal(n=3000)
        sig["voice"][1000:1060] = [0.9] * 60
        p = condense(target_seconds=300, max_speed=4, fast_piece=6)
        scenes = suggest([sig], p)
        fast = [s for s in scenes if s["kind"] == "fast"]
        speed = fill_speeds(scenes, 300, 4)
        self.assertGreater(speed, 3)
        self.assertTrue(all(s["end"] - s["start"] <= 30 for s in fast))
        self.assertEqual(scenes, sorted(scenes, key=lambda s: s["start"]))
        for third in range(3):
            self.assertTrue(any(third * 1000 <= s["start"] < (third + 1) * 1000 for s in fast), third)

    def test_どの指定の組み合わせでも_目標の長さになる(self):
        rng = random.Random(1)
        for i in range(400):
            sources = [signal(f"s{k}", n=rng.choice((200, 600, 1500))) for k in range(rng.choice((1, 1, 3)))]
            for sig in sources:
                for key, top in (("voice", 1), ("motion", 40), ("change", 1)):
                    sig[key] = [rng.random() * top for _ in sig[key]]
            values = {"target_seconds": rng.choice((30, 60, 120, 190)), "normal_ratio": rng.choice((0.05, 0.3, 0.6, 0.85, 0.9, 0.95, 1)),
                      "max_speed": rng.choice((1.5, 2, 4, 8, 16)), "fast_piece": rng.choice((2, 5, 8, 30)), "min_scene": rng.choice((1, 5, 12, 40))}
            with self.subTest(i=i, sources=[s["duration"] for s in sources], **values):
                scenes = suggest(sources, condense(**values))
                fill_speeds(scenes, values["target_seconds"], values["max_speed"])
                total = sum((s["end"] - s["start"]) / s["speed"] for s in scenes)
                self.assertLessEqual(abs(total - values["target_seconds"]), 1)
                self.assertTrue(all(1 <= s["speed"] <= values["max_speed"] + 0.001 and s["start"] < s["end"] for s in scenes))
                for a, b in zip(scenes, scenes[1:]):
                    self.assertTrue(a["source"] != b["source"] or a["end"] <= b["start"], (a, b))

    def test_枠と区間の丸めが食い違っても落ちない(self):
        for length in range(1, 120):
            block = {"source": "s01", "start": 0, "end": length, "drop": False}
            for room in range(1, length + 1):
                for piece in (1, 7, 8, 24):
                    got = _with_pieces([block], set(), {"s01": signal(n=length)}, room, piece)
                    self.assertEqual(sum(s["end"] - s["start"] for s in got), room, (length, room, piece))
                    self.assertTrue(all(0 <= a["start"] < a["end"] <= length for a in got))
                    self.assertTrue(all(a["end"] <= b["start"] for a, b in zip(got, got[1:])))

    def test_必ず残す所が目標を超えるときだけ_超えたと知らせる(self):
        p = condense(target_seconds=60, normal_ratio=1)
        suggest([signal()], p, {"s01": {"keep": [[0, 60]]}})
        with self.assertRaisesRegex(SkillError, "目標の 60 秒を超えています"):
            suggest([signal()], p, {"s01": {"keep": [[0, 90]]}})

    def test_指定した時間を残し_除く(self):
        scenes = suggest([signal()], condense(target_seconds=120), {"s01": {"keep": [[100, 120]], "skip": [[300, 400]]}})
        self.assertTrue(any(s["kind"] == "normal" and s["start"] <= 100 and s["end"] >= 120 for s in scenes))
        self.assertFalse(any(s["start"] < 400 and s["end"] > 300 for s in scenes))

    def test_暗い所と長い静止を除く(self):
        dark, still = signal("s01"), signal("s02", motion=0.0)
        dark["light"][0:300] = [2] * 300
        dark["light"][400:410] = [2] * 10
        scenes = suggest([dark, still, signal("s03")], condense(target_seconds=300, drop_still_seconds=5))
        self.assertFalse(any(s["source"] == "s02" for s in scenes))
        self.assertFalse(any(s["source"] == "s01" and (s["start"] < 300 or s["start"] < 410 and s["end"] > 400) for s in scenes))

    def test_静止は_区切り方によらず続いた長さで除く(self):
        for target in (60, 120, 180, 600):
            for limit, kept in ((60, 0), (100, 0), (299, 0), (300, 300)):
                with self.subTest(target=target, limit=limit):
                    sig = signal(n=900)
                    sig["motion"][300:600] = [0.0] * 300
                    scenes = suggest([sig], condense(target_seconds=target, drop_still_seconds=limit, max_speed=100))
                    self.assertEqual(sum(max(0, min(s["end"], 600) - max(s["start"], 300)) for s in scenes), kept)

    def test_どの素材からも選ぶ(self):
        loud = signal("s01", voice=0.9)
        scenes = suggest([loud, signal("s02")], condense(target_seconds=300))
        self.assertEqual({s["source"] for s in scenes if s["kind"] == "normal"}, {"s01", "s02"})

    def test_目標より短い動画は全部を等速で残す(self):
        scenes = suggest([signal(n=50)], condense(target_seconds=300))
        self.assertEqual([(s["start"], s["end"]) for s in scenes if s["kind"] == "normal"][-1][1], 50)
        self.assertTrue(all(s["kind"] == "normal" for s in scenes))


class PlanTest(TempCase):
    def check(self, *scenes, **extra):
        return check_plan({"scenes": list(scenes), **extra}, [source()])

    def test_正しい構成案(self):
        got = self.check({"id": 1, "source": "s01", "start": "0:01:00", "end": 90, "params": {"audio": {"gate_db": 3}}},
                         params={"audio": {"gate_db": 9, "pan": 0.2}})
        self.assertEqual((got["scenes"][0]["start"], got["seconds"]), (60, 30))
        self.assertEqual((got["scenes"][0]["params"]["audio"]["gate_db"], got["scenes"][0]["params"]["audio"]["pan"]), (3, 0.2))

    def test_誤りで止まる(self):
        ok = {"id": 1, "source": "s01", "start": 0, "end": 10}
        cases = {
            "逆順": [{**ok, "start": 20}], "素材の外": [{**ok, "end": 9999}], "素材が無い": [{**ok, "source": "s99"}],
            "番号の重なり": [ok, ok], "知らない項目": [{**ok, "colour": 1}], "等速なのに速い": [{**ok, "speed": 4}],
            "場面ごとの condense": [{**ok, "params": {"condense": {"max_speed": 4}}}],
            "場面ごとの曲": [{**ok, "params": {"audio": {"music": "a.mp3"}}}],
            "場面ごとの target_lufs": [{**ok, "params": {"audio": {"target_lufs": -20}}}],
            "場面の外の mute": [{**ok, "params": {"audio": {"mute": [[50, 60]]}}}], "数でない時刻": [{**ok, "end": float("nan")}],
            "速さが 0": [{**ok, "kind": "fast", "speed": 0}], "場面が無い": [],
        }
        for name, scenes in cases.items():
            with self.subTest(name), self.assertRaises(SkillError):
                self.check(*scenes)
