import subprocess
import wave
from contextlib import nullcontext
from unittest import mock

import numpy as np
from drs import dsp, music
from drs.media import probe
from drs.project import Project
from drs.util import SkillError

from .helpers import TempCase, ffmpeg, make_video

RATE = dsp.RATE


class MusicTest(TempCase):
    def songs(self, counts, lap):
        """どの曲が鳴っているかを、値で見分けられるようにする。"""
        files, starts, at = [], [], 0
        for i, n in enumerate(counts):
            path = self.tmp / f"{i}.wav"
            with wave.open(str(path), "wb") as w:
                w.setnchannels(2), w.setsampwidth(2), w.setframerate(RATE)
                w.writeframes(np.full((n, 2), 1000 * (i + 1), "<i2").tobytes())
            files.append(str(path))
            starts.append(at)
            at += n - lap
        return {"files": files, "starts": starts, "counts": counts, "lap": lap, "loop": at, "names": files}

    def test_どこから切り出しても_通して作ったものと一致する(self):
        for counts in ([5000, 3000, 4000], [2500]):
            songs = self.songs(counts, 500)
            whole = dsp.song_slice(songs, 0, 30000)
            rng = np.random.default_rng(0)
            for begin in [0, 1, songs["loop"] - 1, songs["loop"], *rng.integers(0, 25000, 40)]:
                got = dsp.song_slice(songs, int(begin), 5000)
                np.testing.assert_allclose(got, whole[begin:begin + 5000], atol=1e-6)
            self.assertGreater(np.abs(whole).min(), 0.02)  # 曲の切れ目も繰り返しの所も、途切れない

    def test_場面の境目で_音量がゆっくり変わり_終わりで消える(self):
        levels = [[RATE * 10, -10.0], [RATE * 20, -24.0], [RATE * 30, -60.0], [RATE * 40, -10.0]]
        gain = np.concatenate([dsp.song_gain(levels, at, RATE * 10, 1.5, RATE * 40)[:, 0] for at in range(0, RATE * 40, RATE * 10)])
        at = lambda t: 20 * np.log10(gain[int(t * RATE)] + 1e-9)
        self.assertAlmostEqual(at(5), -10, delta=0.1)
        self.assertAlmostEqual(at(15), -24, delta=0.1)
        self.assertLess(at(25), -100)
        self.assertAlmostEqual(at(10), -17, delta=0.5)
        self.assertLess(gain[-1], 0.001)
        self.assertLess(np.abs(np.diff(gain)).max(), 0.0001)

    def test_題名がUTF8でない曲でも_音量を測れる(self):
        song = self.tmp / "old.m4a"
        subprocess.run([b"ffmpeg", b"-v", b"error", b"-f", b"lavfi", b"-i", b"sine=f=440:d=4", b"-metadata", b"title=" + "山の歌".encode("shift_jis"), bytes(song)], check=True)
        self.assertLess(music.loudness(song), 0)
        self.assertLess(music.levels(song)[0], 0)

    def test_フォルダーの曲を名前の順に使い_足した曲も加わる(self):
        folder = self.tmp / "bgm"
        folder.mkdir()
        with self.assertRaisesRegex(SkillError, "曲がありません"):
            music.find(str(folder))
        for name, freq, loud in (("02 b.mp3", 300, 0.5), ("01 a.wav", 500, 0.02)):
            ffmpeg("-f", "lavfi", "-i", f"sine=f={freq}:d=8,volume={loud}", folder / name)
        (folder / "memo.txt").write_text("x")
        make_video(self.tmp / "v.mp4", 2)
        project = Project(self.tmp / "work")
        project.create([self.tmp / "v.mp4"], "default")
        songs = music.playlist(project, str(folder))
        self.assertEqual(songs["names"], ["01 a.wav", "02 b.mp3"])
        for path in songs["files"]:  # 元の大きさが 28 dB 違っても、そろう
            self.assertAlmostEqual(music.loudness(path), music.LEVEL, delta=1)
        ffmpeg("-f", "lavfi", "-i", "sine=d=8", folder / "03 c.flac")
        more = music.playlist(project, str(folder))
        self.assertEqual(more["names"], ["01 a.wav", "02 b.mp3", "03 c.flac"])
        self.assertEqual(more["files"][:2], songs["files"])
        for path, count in zip(more["files"], more["counts"], strict=True):
            with wave.open(path, "rb") as w:
                self.assertEqual(w.getnframes(), count)
        # 曲の終わりと始まりのどこから読んでも止まらない
        for edge in (*more["starts"], *(a + b for a, b in zip(more["starts"], more["counts"], strict=True)), more["loop"]):
            for near in range(max(0, edge - 10), edge + 10):
                self.assertEqual(len(dsp.song_slice(more, near, 100)), 100)
        self.assertGreater(more["loop"], songs["loop"])

    def test_番号ごとに順番が変わり_周の変わり目で同じ曲が続かない(self):
        names = [f"{c}.mp3" for c in "abcdefgh"]
        orders = {seed: music._order(names, seed, 4) for seed in range(1, 200)}
        for seed, order in orders.items():
            turns = [order[i:i + 8] for i in range(0, 32, 8)]
            for turn in turns:
                self.assertEqual(sorted(turn), list(range(8)))
            self.assertTrue(all(a != b for a, b in zip(order, order[1:])), seed)
            self.assertGreater(len({tuple(t) for t in turns}), 1)
            self.assertEqual(music._order(names, seed, 2), order[:16])  # 動画を延ばしても、前の順番は変わらない
        self.assertGreater(len({tuple(o[:8]) for o in orders.values()}), 190)
        self.assertEqual({o[0] for o in orders.values()}, set(range(8)))
        self.assertEqual(music._order(names[:1], 5, 3), [0, 0, 0])
        self.assertTrue(all(a != b for seed in range(1, 50) for o in [music._order(names[:2], seed, 6)] for a, b in zip(o, o[1:])))

    def test_動画の終わりまで_並べた順に流れる(self):
        folder = self.tmp / "bgm"
        folder.mkdir()
        for i, name in enumerate("abc"):
            ffmpeg("-f", "lavfi", "-i", f"sine=f={300 * (i + 1)}:d=6", folder / f"{name}.wav")
        make_video(self.tmp / "v.mp4", 2)
        project = Project(self.tmp / "work")
        project.create([self.tmp / "v.mp4"], "default")
        plain = music.playlist(project, str(folder), 0, 50)
        self.assertEqual(plain["names"], ["a.wav", "b.wav", "c.wav"])
        songs = music.playlist(project, str(folder), 7, 50)
        self.assertEqual(songs["once"], plain["loop"])
        self.assertGreater(songs["loop"], 50 * RATE)
        shown = music.summary(songs, 50)
        self.assertEqual(shown["minutes"], music.summary(plain, 50)["minutes"])
        self.assertEqual(shown["times_played"], music.summary(plain, 50)["times_played"])
        self.assertEqual(shown["songs"], songs["names"][:len(shown["songs"])])
        heard = []
        for name, at in zip(songs["names"], songs["starts"]):
            if at >= 47 * RATE:
                break
            tone = np.abs(np.fft.rfft(dsp.song_slice(songs, at + int(2.5 * RATE), RATE // 2)[:, 0]))
            heard.append("abc"[round(np.argmax(tone) * 2 / 300) - 1] + ".wav")
        self.assertGreater(len(heard), 9)
        self.assertEqual(heard, shown["songs"][:len(heard)])

    def test_会話との音量の差が_指定どおりになる(self):
        """混ぜたあとで分けて測れるように、会話と曲を別の高さの音にする。"""
        from drs import sound

        folder = self.tmp / "bgm"
        folder.mkdir()
        ffmpeg("-f", "lavfi", "-i", "sine=f=2000:d=30", folder / "a.wav")
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=40", "-f", "lavfi", "-i", "sine=f=300:d=40", "-c:v", "libx264", "-c:a", "aac", "-ac", "2", self.tmp / "v.mp4")
        project = Project(self.tmp / "work")
        project.create([self.tmp / "v.mp4"], "default")
        [source] = project.sources()
        n = int(40 / dsp.BLOCK)
        np.savez(self.tmp / "voice.npz", prob=np.ones((2, n)), level=np.full((2, n), -21.0), mode="shared", bank=np.zeros((0, 0)))
        audio = {"normal": "original", "fast": "music", "music": str(folder), "music_seed": 0, "music_db": -10, "music_under_db": -24, "music_fade": 1.5, "mute": [], "restore": [],
                 "ambience_db": -90, "gate_db": 0, "voice_isolation": 0, "mics": "auto", "target_lufs": -14}
        scenes = [{"id": i, "kind": kind, "speed": 1, "start": i * 10, "first": i * 300, "end_frame": i * 300 + 300, "out": 300, "at": i * 300, "fps": "30/1", "file": source,
                   "params": {"audio": audio}} for i, kind in enumerate(("fast", "normal", "fast"))]
        with mock.patch.object(sound, "dsp", self.direct):
            made = sound.scene_tracks(project, scenes, {"s01": {"voice_file": str(self.tmp / "voice.npz")}})
        self.assertEqual(made["music"]["songs"], ["a.wav"])

        def tone(path, freq):
            a = dsp.read_wav(path)[RATE * 3:RATE * 7, 0]
            t = np.arange(len(a)) / RATE
            return 20 * np.log10(2 * abs(np.mean(a * np.exp(-2j * np.pi * freq * t))) + 1e-9)

        self.assertAlmostEqual(music.loudness(made["wavs"][0]) - made["balance"]["talk"], -10, delta=1)
        inside = tone(made["wavs"][1], 2000) - tone(made["wavs"][0], 2000)
        self.assertAlmostEqual(inside, -14, delta=0.5)
        self.assertGreater(tone(made["wavs"][1], 300), -40)

    def test_仕上げで会話の山が抑えられても_曲との差が保たれる(self):
        """会話のように山の鋭い音では、仕上げで音割れを防ぐ処理が、会話だけを小さくする。"""
        from drs import sound, video

        folder = self.tmp / "bgm"
        folder.mkdir()
        ffmpeg("-f", "lavfi", "-i", "sine=f=2000:d=40", folder / "a.wav")
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=40", "-f", "lavfi", "-i",
               "sine=f=300:d=40,volume='if(lt(mod(t,0.5),0.03),4,0.2)':eval=frame", "-c:v", "libx264", "-c:a", "aac", "-ac", "2", self.tmp / "v.mp4")
        project = Project(self.tmp / "work")
        project.create([self.tmp / "v.mp4"], "default")
        [source] = project.sources()
        audio = {"normal": "original", "fast": "music", "music": str(folder), "music_seed": 0, "music_db": -10, "music_under_db": -60, "music_fade": 1.5, "mute": [], "restore": [],
                 "ambience_db": -90, "gate_db": 0, "voice_isolation": 0, "mics": "auto", "target_lufs": -14}
        scenes = [{"id": i, "kind": kind, "speed": 1, "start": i * 10, "first": i * 300, "end_frame": i * 300 + 300, "out": 300, "at": i * 300, "fps": "30/1", "file": source,
                   "params": {"audio": audio}} for i, kind in enumerate(("normal", "fast", "normal"))]
        with mock.patch.object(sound, "dsp", self.direct):
            made = sound.scene_tracks(project, scenes, {"s01": {"voice_file": "none"}})
        parts = []
        for i, w in enumerate(made["wavs"]):
            parts.append(self.tmp / f"c{i}.wav")
            ffmpeg("-i", w, "-t", "10", parts[-1])
        whole, raw, out = self.tmp / "whole.wav", self.tmp / "raw.mkv", self.tmp / "out.mp4"
        video.concat(parts, whole)
        ffmpeg("-f", "lavfi", "-i", "color=s=64x36:r=30:d=30", "-i", whole, "-c:v", "libx264", "-c:a", "pcm_s16le", raw)
        sound.master(raw, out, None, ["-c:v", "copy"], -1)
        at = lambda begin: music.loudness(out, f"atrim={begin}:{begin + 7},asetpts=PTS-STARTPTS,")
        self.assertGreater(made["balance"]["lift"], 3)
        self.assertAlmostEqual(at(11.5) - at(1.5), -10, delta=1.5)

    def finished(self, audio, seconds=6, **levels):
        from drs import sound

        raw, out = self.tmp / "raw.mkv", self.tmp / "out.mp4"
        ffmpeg("-f", "lavfi", "-i", f"color=s=64x36:r=30:d={seconds}", "-f", "lavfi", "-i", f"aevalsrc='{audio}|{audio}':s=48000:d={seconds}",
               "-c:v", "libx264", "-c:a", "pcm_s16le", raw)
        with mock.patch.object(music, "levels", **levels) if levels else nullcontext():
            made = sound.master(raw, out, None, ["-c:v", "copy"], -1)
        self.assertEqual(sorted(f.name for f in self.tmp.glob("*out*")), ["out.mp4"], "途中の音声を残さない")
        return raw, out, made

    def test_サンプルの間の山も_AACにしたあとで上限に収まり_音量は変わらない(self):
        # 位相をずらした 12 kHz の音は、サンプルの値が 0.8 以下でも、間の山が 1 を超える
        raw, out, made = self.finished("0.2*sin(2*PI*300*t)+if(lt(mod(t,1),0.005),0.85*sin(2*PI*12000*t+PI/4),0)")
        self.assertLessEqual(np.abs(dsp.read_audio(raw, RATE, 2)).max(), 0.81)
        self.assertGreater(music.levels(raw)[1], 0)
        lufs, peak = music.levels(out)
        self.assertLess(peak, -1)
        self.assertEqual(made, {"lufs": lufs, "true_peak": peak})
        self.assertAlmostEqual(lufs, music.levels(raw)[0], delta=0.5)

    def test_仕上げで_音の位置と長さが変わらない(self):
        raw, out, _ = self.finished("if(between(t,3,3.01),0.5*sin(2*PI*1000*t),0)")
        # 0.01 秒の音の始まり
        begins = [np.flatnonzero(np.abs(dsp.read_audio(f, RATE, 1)[:, 0]) > 0.2)[0] / RATE for f in (raw, out)]
        self.assertAlmostEqual(*begins, delta=0.001)
        self.assertAlmostEqual(probe(out)["audio"]["duration"], probe(out)["duration"], delta=0.05)

    def test_無音でも仕上げられる(self):
        self.assertIsNone(self.finished("0", 1)[2]["true_peak"])

    def test_AACにしたあとで上限を超えたら_強く抑えてやり直す(self):
        from drs import sound

        cases = {"2 回目で収まる": ([0.5, -1.4], -1.4, [-2, -3.8]),
                 "丸めた値が上限と同じ": ([-1.0, -1.3], -1.3, [-2, -2.3]),
                 "最後まで収まらない": ([0.5, 0.2, 0.9, 0.4], 0.2, [-2, -3.8, -5.3, -7.5])}
        for name, (peaks, best, ceilings) in cases.items():
            with self.subTest(name), mock.patch.object(sound, "_limited", side_effect=sound._limited) as limited, mock.patch.object(sound, "info") as said:
                made = self.finished("0.1*sin(2*PI*300*t)", 1, side_effect=[(-14.0, p) for p in peaks])[2]
                self.assertEqual(made["true_peak"], best)
                np.testing.assert_allclose([c.args[1] for c in limited.call_args_list], ceilings)
                self.assertEqual(said.called, best >= -1)

    def direct(self, command, job, timeout):
        if command == "render":
            return self.plain(job)
        if command == "lifted":
            dsp.write_wav(job["out"], np.concatenate([dsp.hold_peaks(dsp.read_wav(p) * 10 ** (job["lift"] / 20)) for p in job["wavs"]]))
            return {}
        dsp.write_wav(job["out"], {"join": dsp.join, "score": dsp.score}[command](job))
        return {}

    def plain(self, job):
        audio, events = dsp.render(job)
        dsp.write_wav(job["out"], audio)
        return {"events": events, "loudest": float(20 * np.log10(np.abs(audio).max(initial=0) + 1e-9))}
