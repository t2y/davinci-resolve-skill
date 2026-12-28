"""声の判定と音声の処理。numpy が要るので、setup が用意した Python で別プロセスとして動かす。"""

import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

VAD_RATE, HOP = 16000, 512
BLOCK = HOP / VAD_RATE  # 声の判定の単位。32 ms
RATE = 48000
VOICE_DB = -22.0  # そろえた声の大きさ。最後に全体の音量を合わせるので、余裕を残した値にする
SPEECH, SPEECH_EDGE = 0.5, 0.35


def read_audio(path, rate, channels, start=None, seconds=None, filters=None):
    cmd = ["ffmpeg", "-v", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.6f}"]
    if seconds is not None:
        cmd += ["-t", f"{seconds:.6f}"]
    cmd += ["-i", str(path), "-map", "0:a:0"]
    if filters:
        cmd += ["-af", filters]
    cmd += ["-ac", str(channels), "-ar", str(rate), "-f", "f32le", "-"]
    done = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True)
    if done.returncode:
        raise RuntimeError(done.stderr.decode(errors="replace")[-800:])
    return np.frombuffer(done.stdout, np.float32).reshape(-1, channels)


def db(x):
    return 10 * np.log10(np.asarray(x) + 1e-12)


def channel_mode(stereo):
    """左右が別々の話者のマイクか、同じ音かを見分ける。"""
    a, b = stereo[:, 0], stereo[:, 1]
    if a.std() < 1e-5 or b.std() < 1e-5:
        return "shared", 1.0
    r = float(np.corrcoef(a, b)[0, 1])
    # 普通のステレオ録音は左右がよく似る。別々のマイクでは波形の相関がほぼ消える
    return ("separate" if abs(r) < 0.3 else "shared"), r


class Vad:
    def __init__(self, model):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads, opts.log_severity_level = 1, 3
        self.session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])

    def __call__(self, mono):
        state, context, out = np.zeros((2, 1, 128), np.float32), np.zeros(64, np.float32), []
        for i in range(0, len(mono) - HOP + 1, HOP):
            chunk = mono[i:i + HOP]
            p, state = self.session.run(None, {"input": np.concatenate([context, chunk])[None], "state": state,
                                               "sr": np.array(VAD_RATE, np.int64)})
            out.append(float(p[0, 0]))
            context = chunk[-64:]
        return np.array(out, np.float32)


def analyze_voice(source, model, out):
    stereo = read_audio(source, VAD_RATE, 2)
    mode, corr = channel_mode(stereo)
    n, vad = len(stereo) // HOP, Vad(model)
    chans = (0, 1) if mode == "separate" else (0,)
    # shared では左右を混ぜた 1 本で調べ、同じ値を両方に使う
    tracks = [stereo[:, c].copy() for c in chans] if mode == "separate" else [stereo.mean(1)]
    prob = np.stack([vad(t)[:n] for t in tracks])
    level = np.stack([db((t[:n * HOP].reshape(n, HOP) ** 2).mean(1)) for t in tracks]).astype(np.float32)
    if mode == "shared":
        prob, level = np.repeat(prob, 2, 0), np.repeat(level, 2, 0)
    np.savez(out, prob=prob, level=level, mode=mode)
    per = max(1, round(1 / BLOCK))
    speaking = prob.max(0) > SPEECH
    seconds = [float(speaking[int(t / BLOCK):int(t / BLOCK) + per].mean()) for t in range(int(n * BLOCK))]
    return {"mode": mode, "correlation": round(corr, 3), "voice": seconds}


def widen(mask, before, after):
    """声の頭と終わりが切れないように、前後へ広げる。"""
    out = mask.copy()
    for k in range(1, before + 1):
        out[:-k] |= mask[k:]
    for k in range(1, after + 1):
        out[k:] |= mask[:-k]
    return out


def segments(mask, gap=10, shortest=6):
    out = []
    for i in np.flatnonzero(mask):
        if out and i - out[-1][1] <= gap:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1])
    return [(int(a), int(b)) for a, b in out if b - a >= shortest]


def in_ranges(n, start, ranges):
    t = start + (np.arange(n) + 0.5) * BLOCK
    mask = np.zeros(n, bool)
    for a, b in ranges:
        mask |= (t >= a) & (t < b)
    return mask


def split_speakers(prob, level):
    """自分のマイクに大きく入る声を、その人の声とみなす。戻り値は (話者ごとの声, 第三者の候補)。"""
    talk = prob.max(0) > SPEECH
    diff = level[0] - level[1]
    own = np.stack([talk & (diff > 3), talk & (diff < -3)])
    ref = [np.median(level[c][own[c]]) if own[c].sum() > 15 else -25.0 for c in (0, 1)]
    # 2 人が同時に話すと左右の差が消える。両方のマイクで十分に大きければ、第三者とはみなさない
    together = (level[0] > ref[0] - 6) & (level[1] > ref[1] - 6)
    other = np.zeros(len(talk), bool)
    # 0.8 秒に満たないものは、2 人の声の変わり目や語尾がほとんどなので、消して会話を途切れさせない
    for a, b in segments(talk & (np.abs(diff) <= 3) & ~together, shortest=25):
        other[a:b] = True
    return own, other & talk


def voice_gain(speaking, level, wide):
    """声の大きさを VOICE_DB に近づける増幅。声が少なければ、素材全体の値を使う。"""
    here = level[speaking]
    base = here if len(here) > 30 else wide
    return float(np.clip(VOICE_DB - np.median(base), -12, 18)) if len(base) else 0.0


def segment_gain(speaking, level):
    """話者を分けられない録音で、発話ごとに大きさをそろえる。発話の間は前後の値でつなぐ。"""
    marks = segments(speaking, gap=6, shortest=8)
    if not marks:
        return np.zeros(len(level))
    x = [(a + b) / 2 for a, b in marks]
    y = [float(np.clip(VOICE_DB - np.median(level[a:b]), -12, 18)) for a, b in marks]
    return np.interp(np.arange(len(level)), x, y)


def to_samples(gain_db, count):
    """ブロックごとの増幅を滑らかにつなぎ、サンプルごとの倍率にする。"""
    k = np.hanning(7)[1:-1]
    padded = np.pad(gain_db, 2, mode="edge")
    smooth = np.convolve(padded, k / k.sum(), "valid")
    at = (np.arange(count) / RATE) / BLOCK - 0.5
    return (10 ** (np.interp(at, np.arange(len(smooth)), smooth) / 20)).astype(np.float32)


def ambience(mono, quiet, count, level_db):
    """声と大きな音の無い所をつないで、指定の長さと大きさの環境音を作る。"""
    size, fade = int(RATE * 1.0), int(RATE * 0.25)
    if level_db <= -89 or len(mono) < size:
        return np.zeros(count, np.float32)
    picks = []
    for i in range(0, len(mono) - size + 1, size // 2):
        a, b = int(i / RATE / BLOCK), int((i + size) / RATE / BLOCK)
        if quiet[a:b].size and quiet[a:b].all():
            picks.append((float((mono[i:i + size] ** 2).mean()), i))
    if not picks:
        return np.zeros(count, np.float32)
    picks.sort()
    # 最も静かな所はマイクの途切れのことがあるので避け、大きめの所も息や風が多いので使わない
    middle = picks[len(picks) // 10: max(len(picks) // 10 + 1, len(picks) // 2)]
    starts = sorted(i for _, i in middle)
    out, pos, k = np.zeros(count + size, np.float32), 0, 0
    ramp = np.sin(np.linspace(0, np.pi / 2, fade, dtype=np.float32))
    window = np.ones(size, np.float32)
    window[:fade], window[-fade:] = ramp, ramp[::-1]
    while pos < count:
        piece = mono[starts[k % len(starts)]:][:size]
        rms = np.sqrt((piece ** 2).mean()) + 1e-9
        out[pos:pos + size] += piece / rms * window
        pos, k = pos + size - fade, k + 1
    return out[:count] * 10 ** (level_db / 20)


def render(job):
    p, count, start, seconds = job["params"], job["samples"], job["start"], job["seconds"]
    treatment = p["normal"] if job["kind"] == "normal" else p["fast"]
    out = np.zeros((count, 2), np.float32)
    events = []
    if treatment == "music":
        if not p["music"]:
            raise RuntimeError("audio.music に音楽のファイルを指定してください")
        track = read_audio(Path(p["music"]).expanduser(), RATE, 2)
        at = int(job.get("offset", 0) * RATE)
        out = track[(np.arange(count) + at) % len(track)] * 10 ** (-6 / 20)
    elif treatment == "original" and job["source"]:
        raw = read_audio(job["source"], RATE, 2, start, seconds)[:count]
        out[:len(raw)] = raw
    elif treatment in ("voice", "ambience") and job["source"]:
        data = np.load(job["voice"])
        mode = str(data["mode"]) if p["mics"] == "auto" else p["mics"]
        a, n = int(start / BLOCK), max(1, int(np.ceil(seconds / BLOCK)))
        prob, level = data["prob"][:, a:a + n], data["level"][:, a:a + n]
        if prob.shape[1] == 0:
            return out, events
        n = prob.shape[1]
        clean = f"afftdn=nr={p['denoise']}" if p["denoise"] and treatment == "voice" else None
        raw = read_audio(job["source"], RATE, 2, start, seconds, clean)
        talk = prob.max(0) > SPEECH
        loud = level.max(0) > np.percentile(level.max(0), 60)
        quiet = ~widen(talk, 8, 12) & ~loud
        if treatment == "ambience":
            return np.repeat(ambience(raw.mean(1), quiet, count, p["fast_ambience_db"])[:, None], 2, 1), events
        raw = raw[:count]
        restore, mute = in_ranges(n, start, p["restore"]), in_ranges(n, start, p["mute"])
        other = np.zeros(n, bool)
        if mode == "separate":
            own, other = split_speakers(prob, level)
            wide_own, _ = split_speakers(data["prob"], data["level"])
        for x, y in segments(other, gap=15):
            near = talk[max(0, x - 90):y + 90].sum() > other[max(0, x - 90):y + 90].sum()
            events.append({"kind": "other_voice", "start": round(start + x * BLOCK, 2), "end": round(start + y * BLOCK, 2),
                           "conversation": bool(near)})
        silence = mute | (widen(other, 4, 6) if p["others_voice"] == "remove" else np.zeros(n, bool))
        for c in (0, 1):
            edge = prob[c] > SPEECH_EDGE
            if mode == "separate":
                diff = (level[0] - level[1]) * (1 if c == 0 else -1)
                open_ = widen(edge & (diff > -3), 6, 9)
                gain = voice_gain(own[c], level[c], data["level"][c][wide_own[c]]) * np.ones(n)
            else:
                open_, gain = widen(edge, 6, 9), segment_gain(prob[c] > SPEECH, level[c])
            if not p["level_voices"]:
                gain = np.zeros(n)
            shape = gain + np.where(open_ | restore, 0.0, -p["gate_db"])
            shape = np.where(silence & ~restore, -80.0, shape)
            voice = raw[:, c] * to_samples(shape, len(raw))
            if mode == "separate":
                # 片耳だけから聞こえないように、2 人とも中央に寄せる
                side = p["pan"] * (-1 if c == 0 else 1)
                angle = (side + 1) * np.pi / 4
                out[:len(raw), 0] += voice * np.cos(angle) * 2 ** 0.5
                out[:len(raw), 1] += voice * np.sin(angle) * 2 ** 0.5
            else:
                out[:len(raw), c] += voice
        out += ambience(raw.mean(1), quiet, count, p["ambience_db"])[:, None]
    fade = min(int(RATE * 0.02), count // 2)
    if fade:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)[:, None]
        out = out.copy()
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    return out, events


def write_wav(path, audio):
    # 大きな声で割れないように、0.8 を超える所だけを滑らかに抑える
    over = np.abs(audio) > 0.8
    limited = np.where(over, np.sign(audio) * (0.8 + 0.2 * np.tanh((np.abs(audio) - 0.8) / 0.2)), audio)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(limited, -1, 1) * 32767).astype("<i2").tobytes())


def main():
    command, payload = sys.argv[1], json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    if command == "voice":
        result = analyze_voice(payload["source"], payload["model"], payload["out"])
    elif command == "render":
        audio, events = render(payload)
        write_wav(payload["out"], audio)
        result = {"events": events}
    elif command == "frames":
        # 縮小した白黒の画像の列から、動き、画面の変化、明るさを 1 秒ごとに求める
        w, h, fps = payload["width"], payload["height"], payload["fps"]
        g = np.fromfile(payload["raw"], np.uint8)
        g = g[:len(g) // (w * h) * w * h].reshape(-1, h, w).astype(np.float32)
        step = np.r_[0, np.abs(np.diff(g, axis=0)).mean((1, 2))] if len(g) > 1 else np.zeros(len(g))
        hist = np.stack([np.histogram(f, 16, (0, 256))[0] / (w * h) for f in g]) if len(g) else np.zeros((0, 16))
        far = np.array([np.abs(hist[i] - hist[max(0, i - 5 * fps)]).sum() for i in range(len(g))])
        per = lambda v: [round(float(v[i:i + fps].mean()), 3) for i in range(0, len(v), fps)]
        result = {"motion": per(step), "change": per(far), "light": per(g.mean((1, 2)) if len(g) else np.zeros(0))}
    else:
        raise SystemExit(f"知らない処理です: {command}")
    Path(payload["result"]).write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
