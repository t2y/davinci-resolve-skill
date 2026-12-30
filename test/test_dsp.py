"""モデルが無くても確かめられるように、声の位置を直接渡す。"""

import wave

import numpy as np
from drs import dsp
from drs.ops import REGISTRY
from drs.params import resolve_params

from .helpers import TempCase, ffmpeg


def level(x):
    return 10 * np.log10((x ** 2).mean() + 1e-12)


class DspTest(TempCase):
    seconds = 30

    def make(self, left_db=-30, right_db=-20, noise_db=-34, separate=True):
        t, rng = np.arange(self.seconds * dsp.RATE) / dsp.RATE, np.random.default_rng(1)
        tone = lambda f, d: np.sin(2 * np.pi * f * t) * 2 ** 0.5 * 10 ** (d / 20)
        inside = lambda a, b: (t >= a) & (t < b)
        bed = lambda: rng.normal(0, 10 ** (-60 / 20), len(t))
        left = bed() + tone(200, left_db) * inside(2, 8) + rng.normal(0, 10 ** (noise_db / 20), len(t)) * inside(18, 22)
        right = bed() + tone(300, right_db) * inside(10, 16)
        stereo = np.stack([left, right], 1) if separate else np.repeat((left + right)[:, None], 2, 1)
        path = self.tmp / "in.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2), w.setsampwidth(2), w.setframerate(dsp.RATE)
            w.writeframes((np.clip(stereo, -1, 1) * 32767).astype("<i2").tobytes())
        low = dsp.read_audio(path, dsp.VAD_RATE, 2)
        n = len(low) // dsp.HOP
        level_ = np.stack([dsp.db((low[:n * dsp.HOP, c].reshape(n, dsp.HOP) ** 2).mean(1)) for c in (0, 1)])
        at = (np.arange(n) + 0.5) * dsp.BLOCK
        spoken = [(at >= 2) & (at < 8), (at >= 10) & (at < 16)]
        prob = np.stack([m.astype(np.float32) for m in (spoken if separate else [spoken[0] | spoken[1]] * 2)])
        np.savez(self.tmp / "v.npz", prob=prob, level=level_, mode="separate" if separate else "shared",
                 bank=np.random.default_rng(2).normal(0, 0.01, (3, dsp.RATE * 2)).astype(np.float32))
        return path, stereo

    def render(self, path, kind="normal", extra=None, **params):
        p = resolve_params(REGISTRY, {"audio": {"ambience_db": -90, **params}})["audio"]
        out, events = dsp.render({"source": str(path), "voice": str(self.tmp / "v.npz"), "kind": kind, "start": 0.0,
                                  "seconds": float(self.seconds), "samples": self.seconds * dsp.RATE, "params": p, **(extra or {})})
        return (lambda a, b, c=0: level(out[int(a * dsp.RATE):int(b * dsp.RATE), c])), events, out

    def test_録音の形を見分ける(self):
        rng = np.random.default_rng(0)
        a, b = rng.normal(0, 0.1, 48000), rng.normal(0, 0.1, 48000)
        self.assertEqual(dsp.channel_mode(np.stack([a, b], 1))[0], "separate")
        self.assertEqual(dsp.channel_mode(np.stack([a, a], 1))[0], "shared")
        self.assertEqual(dsp.channel_mode(np.stack([a + b * 0.3, a - b * 0.3], 1))[0], "shared")

    def test_話者の声が同じ大きさになり_中央に置かれる(self):
        at, _, _ = self.render(self.make()[0])
        self.assertLess(abs(at(3, 7) - at(11, 15)), 2)
        self.assertLess(abs(at(3, 7, 0) - at(3, 7, 1)), 0.5)

    def test_同じ音の録音でも発話ごとにそろう(self):
        at, _, _ = self.render(self.make(separate=False)[0])
        self.assertLess(abs(at(3, 7) - at(11, 15)), 2)

    def test_声の無い所が指定した幅だけ下がる(self):
        path, _ = self.make()
        open_, _, _ = self.render(path, gate_db=0, level_voices=False)
        shut, _, _ = self.render(path, gate_db=20, level_voices=False)
        self.assertAlmostEqual(open_(19, 21) - shut(19, 21), 20, delta=1)

    def isolated(self, stereo, extra=None, **params):
        """左の声だけが 6 dB 下がり、雑音が消えた結果を使う。"""
        t = np.arange(len(stereo)) / dsp.RATE
        done = stereo * [0.5, 1] * ((t < 17) | (t > 23))[:, None]
        dsp.write_wav(self.tmp / "clean.wav", np.pad(done, ((dsp.RATE, 0), (0, 0))))
        return self.render(self.tmp / "in.wav", extra={"isolated": str(self.tmp / "clean.wav"), "offset": dsp.RATE, **(extra or {})}, **params)

    def test_声の分離で片方の声だけが小さくなっても_同じ大きさにそろう(self):
        at, _, _ = self.isolated(self.make()[1])
        self.assertLess(abs(at(3, 7) - at(11, 15)), 2)
        self.assertLess(at(19, 21), -70)

    def test_発話の短い場面でも_分離のあとの声が同じ大きさにそろう(self):
        begin, seconds = 7.2, 3.6  # 左が 0.8 秒、右が 0.8 秒だけ話す
        at, _, _ = self.isolated(self.make()[1], extra={"start": begin, "seconds": seconds, "samples": int(seconds * dsp.RATE), "offset": int((1 + begin) * dsp.RATE)})
        self.assertLess(abs(at(0.1, 0.7) - at(2.9, 3.5)), 2)

    def test_普通のステレオ録音では_声を分離しても左右の差が変わらない(self):
        path, stereo = self.make(separate=False)
        for quiet in (0, 6, 12):
            with self.subTest(quiet):
                tilted = stereo * [1, 10 ** (-quiet / 20)]
                for name, lead in (("in", 0), ("clean", dsp.RATE)):
                    dsp.write_wav(self.tmp / f"{name}.wav", np.pad(tilted, ((lead, 0), (0, 0))))
                data = dict(np.load(self.tmp / "v.npz"))
                data["level"] = np.repeat(dsp.loudness_of(np.repeat(tilted.mean(1, keepdims=True), 2, 1), data["prob"].shape[1])[:1], 2, 0)
                np.savez(self.tmp / "v.npz", **data)
                plain, _, _ = self.render(path)
                done, _, _ = self.render(path, extra={"isolated": str(self.tmp / "clean.wav"), "offset": dsp.RATE})
                for a, b in ((3, 7), (11, 15)):
                    self.assertAlmostEqual(done(a, b, 0) - done(a, b, 1), quiet, delta=0.3)
                    self.assertAlmostEqual(done(a, b), plain(a, b), delta=0.3)

    def test_残すと指定した時間には_分離する前の音が残る(self):
        _, stereo = self.make()
        at, _, _ = self.isolated(stereo, gate_db=0, level_voices=False, restore=[[18, 22]])
        kept, _, _ = self.render(self.tmp / "in.wav", gate_db=0, level_voices=False)
        self.assertAlmostEqual(at(19, 21), kept(19, 21), delta=0.5)
        self.assertAlmostEqual(at(3, 7), kept(3, 7) - 6, delta=0.5)

    def test_声の区間は切れない(self):
        path, stereo = self.make()
        at, _, _ = self.render(path, gate_db=40, level_voices=False)
        raw = lambda a, b: level(stereo[int(a * dsp.RATE):int(b * dsp.RATE), 0])
        for a, b in ((2.0, 2.2), (7.8, 8.0)):
            self.assertLess(abs(at(a, b) - raw(a, b)), 1.5)

    def test_時刻の指定で戻すことと消すことができる(self):
        path, _ = self.make()
        at, _, _ = self.render(path, gate_db=40, level_voices=False, restore=[[18, 22]], mute=[[2, 8]])
        self.assertGreater(at(19, 21), -40)
        self.assertLess(at(3, 7), -60)

    def test_二人の声ではない候補を挙げ_指定で取り除く(self):
        path, _ = self.make()
        data = dict(np.load(self.tmp / "v.npz"))
        at = (np.arange(data["prob"].shape[1]) + 0.5) * dsp.BLOCK
        other = ((at >= 24) & (at < 27)) | ((at >= 8.1) & (at < 8.6))  # 後者は、声の切れ目に出る短いもの
        data["prob"][:, other], data["level"][:, other] = 1.0, -40.0
        np.savez(self.tmp / "v.npz", **data)
        _, events, _ = self.render(path)
        self.assertEqual([(round(e["start"]), round(e["end"])) for e in events], [(24, 27)])
        kept, _, _ = self.render(path, gate_db=0, level_voices=False)
        removed, _, _ = self.render(path, gate_db=0, level_voices=False, others_voice="remove")
        self.assertGreater(kept(25, 26) - removed(25, 26), 20)

    def test_元の音のままの区間でも消せる(self):
        path, stereo = self.make()
        at, _, _ = self.render(path, normal="original", mute=[[2, 8]])
        self.assertLess(at(3, 7), -60)
        self.assertAlmostEqual(at(11, 15, 1), level(stereo[11 * dsp.RATE:15 * dsp.RATE, 1]), delta=0.5)

    def test_場面の境目で音が急に変わらない(self):
        used, extra = dsp.RATE * 2, int(dsp.RATE * 0.2)
        for name, value in (("a", 0.4), ("b", -0.4)):
            dsp.write_wav(self.tmp / f"{name}.wav", np.full((used + extra, 2), value, np.float32))
        job = {"used": used, "samples": used + 1600, "before_used": used, "lift": 0}
        first = dsp.join({**job, "wav": self.tmp / "a.wav", "before": None, "last": False})
        second = dsp.join({**job, "wav": self.tmp / "b.wav", "before": self.tmp / "a.wav", "last": True})
        whole = np.concatenate([first[:used], second[:used]])[:, 0]
        self.assertLess(np.abs(np.diff(whole)).max(), 0.002)
        self.assertLess(abs(whole[0]), 0.001)
        # 完成品で使う最後の所で消えている
        self.assertLess(np.abs(whole[-240:]).max(), 0.03)
        self.assertAlmostEqual(whole[used // 2], 0.4, places=2)

    def test_環境音は_息のように大きさの揺れる所を避けて選ぶ(self):
        n = int(60 / dsp.BLOCK)
        at = np.arange(n) * dsp.BLOCK
        level = np.where(at < 40, -46 + 8 * np.sin(2 * np.pi * at / 1.5), -50.0)
        level[at >= 55] = -99
        prob = np.zeros((2, n))
        prob[:, (at >= 45) & (at < 47)] = 1.0
        places = dsp.calm_places(prob, np.stack([level, level]))
        self.assertTrue(places)
        for t in places:
            self.assertTrue(39 <= t <= 53, t)
            self.assertFalse(43 < t < 47, t)

    def test_音声が遅れて始まる動画でも_時刻がずれない(self):
        for kind, start in [(k, s) for k in ("mp4", "mov", "mkv") for s in (None, 0.5)]:
            with self.subTest(kind=kind, start=start):
                path = self.tmp / f"late.{kind}"
                ffmpeg("-f", "lavfi", "-i", "color=s=64x36:r=30:d=4", "-itsoffset", "1", "-f", "lavfi", "-i", "sine=d=3", "-c:v", "libx264", "-c:a", "aac", path)
                got = np.abs(dsp.read_audio(path, 16000, 1, start)[:, 0]) > 0.01
                self.assertAlmostEqual(np.flatnonzero(got)[0] / 16000, 1 - (start or 0), delta=0.05)

    def test_大きくしても_山が上限を超えず_形が保たれる(self):
        t = np.arange(dsp.RATE) / dsp.RATE
        quiet = 0.2 * np.sin(2 * np.pi * 300 * t)
        burst = np.where((t > 0.5) & (t < 0.52), 1.0, 0) * np.sin(2 * np.pi * 300 * t)
        audio = np.repeat((quiet + burst)[:, None], 2, 1).astype(np.float32) * 2
        got = dsp.hold_peaks(audio)
        self.assertLessEqual(np.abs(got).max(), 0.8)
        np.testing.assert_allclose(got[:dsp.RATE // 3], audio[:dsp.RATE // 3], atol=1e-6)
        self.assertLess(np.abs(np.diff(got[:, 0])).max(), np.abs(np.diff(audio[:, 0])).max())

    def test_ふだんの声より大きい声が_割れずに残る(self):
        t = np.arange(self.seconds * dsp.RATE) / dsp.RATE
        path, stereo = self.make(left_db=-34, right_db=-34)
        stereo[:, 0] += (t >= 5) * (t < 6) * np.sin(2 * np.pi * 200 * t) * 2 ** 0.5 * (10 ** (-12 / 20) - 10 ** (-34 / 20))
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2), w.setsampwidth(2), w.setframerate(dsp.RATE)
            w.writeframes((np.clip(stereo, -1, 1) * 32767).astype("<i2").tobytes())
        _, _, out = self.render(path)
        dsp.write_wav(self.tmp / "out.wav", out)
        got = dsp.read_wav(self.tmp / "out.wav")[int(5.3 * dsp.RATE):int(5.7 * dsp.RATE), 0]
        power = np.abs(np.fft.rfft(got * np.hanning(len(got)))) ** 2
        tone = np.abs(np.fft.rfftfreq(len(got), 1 / dsp.RATE) - 200) < 15
        self.assertLess(10 * np.log10(power[~tone].sum() / power[tone].sum()), -35)
        # 大きい声だと分かる差は残す。元の差は 22 dB あり、山だけを抑えたのでは 12 dB より大きく残る
        usual = level(dsp.read_wav(self.tmp / "out.wav")[3 * dsp.RATE:4 * dsp.RATE, 0])
        self.assertGreater(level(got), usual + 2)
        self.assertLess(level(got), usual + 12)

    def test_早送りの区間は指定した大きさの環境音になる(self):
        at, _, out = self.render(self.make()[0], kind="fast", fast_ambience_db=-34)
        self.assertAlmostEqual(at(5, 25), -34, delta=2)
        # 息のようなリズムが無く、大きさが一定である
        each = [at(t / 4, t / 4 + 0.25) for t in range(4, 116)]
        self.assertLess(max(each) - min(each), 3)
        self.assertEqual(len(out), self.seconds * dsp.RATE)
