"""声の判定と音声の処理。numpy と ONNX Runtime が要るので、setup が用意した Python で別プロセスとして動かす。"""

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
BANK_SECONDS = 2.0
OVERLAP = 0.15  # 秒。場面の境目で前後の音を重ねる長さ


def read_audio(path, rate, channels, start=None, seconds=None, filters=None):
    cmd = ["ffmpeg", "-v", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.6f}"]
    if seconds is not None:
        cmd += ["-t", f"{seconds:.6f}"]
    cmd += ["-i", str(path), "-map", "0:a:0"]
    # 音声が映像より遅れて始まる動画では、その分を無音で埋めないと、音が早まる
    cmd += ["-af", ",".join(["aresample=async=1:first_pts=0", *([filters] if filters else [])])]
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
    places = calm_places(prob, level)
    # 低い振動や扱う音は、繰り返すと目立つので除く
    bank = [read_audio(source, RATE, 1, at, BANK_SECONDS, "highpass=f=120")[:, 0] for at in places]
    bank = [b for b in bank if len(b) >= int(RATE * BANK_SECONDS) - 1]
    length = min(map(len, bank), default=0)
    np.savez(out, prob=prob, level=level, mode=mode, bank=np.array([b[:length] for b in bank], np.float32))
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


def calm_places(prob, level, count=16):
    """声が無く、大きさの揺れが少ない 2 秒間を選ぶ。戻り値は開始の時刻。

    静かな所を選ぶだけでは息切れが混ざる。息は 1、2 秒の周期で大きさが変わるので、
    その間ずっと一定の音は、風、沢、虫など、息ではないものと考えられる。
    """
    size = int(BANK_SECONDS / BLOCK)
    talk, loud = widen(prob.max(0) > SPEECH_EDGE, 15, 15), level.max(0)
    found = []
    for i in range(0, len(loud) - size, size // 2):
        if not talk[i:i + size].any():
            low, high = np.percentile(loud[i:i + size], (5, 95))
            found.append((float(high - low), float(np.median(loud[i:i + size])), i))
    if not found:
        return []
    # マイクの途切れのような無音は除く。風が直に当たるような大きな音も除く。
    # 揺れの少ない所が足りなくても、息の混ざる所で数を増やさない
    found = sorted(f for f in found if f[1] > -85)
    quiet = np.median([f[1] for f in found]) + 3 if found else 0
    found = [f for f in found if f[1] <= quiet]
    usable = [f for f in found if f[0] <= found[0][0] + 3]
    picked = []
    for _, _, i in usable:
        if all(abs(i - j) >= size for j in picked):
            picked.append(i)
        if len(picked) == count:
            break
    return [i * BLOCK for i in sorted(picked)]


def ambience(bank, count, level_db):
    """選んだ所と同じ音色の、一定の音を合成して、指定の長さと大きさの環境音にする。

    録音をそのままつなぐと、小さな息や足音が混ざり、繰り返しも目立つ。
    周波数ごとの大きさだけを使い、時間の変化は捨てるので、リズムのある音は残らない。
    """
    if level_db <= -89 or not len(bank):
        return np.zeros(count, np.float32)
    size, loop = 4096, RATE * 20
    frames = np.concatenate([b[:len(b) // size * size].reshape(-1, size) for b in bank]) * np.hanning(size)
    # 足音のような一瞬の音に引きずられないよう、周波数ごとに小さめの値を採る
    tone = np.percentile(np.abs(np.fft.rfft(frames, axis=1)), 30, axis=0)
    weight = np.interp(np.linspace(0, 1, loop // 2 + 1), np.linspace(0, 1, len(tone)), tone)
    phase = np.random.default_rng(0).uniform(0, 2 * np.pi, len(weight))
    # 逆変換の結果は終わりと始まりがつながるので、継ぎ目なく繰り返せる
    sound = np.fft.irfft(weight * np.exp(1j * phase), loop)
    sound *= 10 ** (level_db / 20) / (np.sqrt((sound ** 2).mean()) + 1e-12)
    return np.resize(sound, count).astype(np.float32)


def render(job):
    p, count, start, seconds = job["params"], job["samples"], job["start"], job["seconds"]
    treatment = p["normal"] if job["kind"] == "normal" else p["fast"]
    out = np.zeros((count, 2), np.float32)
    events = []
    if treatment == "music":
        pass  # 曲は、場面をまたいで続くので、つなぐときに加える
    elif treatment == "original" and job["source"]:
        raw = read_audio(job["source"], RATE, 2, start, seconds)[:count]
        n = max(1, int(np.ceil(len(raw) / RATE / BLOCK)))
        hush = in_ranges(n, start, p["mute"]) & ~in_ranges(n, start, p["restore"])
        out[:len(raw)] = raw
        if hush.any():
            bed = ambience(np.load(job["voice"])["bank"], len(raw), p["ambience_db"])[:, None]
            gain = to_samples(np.where(hush, -80.0, 0.0), len(raw))[:, None]
            out[:len(raw)] = raw * gain + bed * (1 - gain)
    elif treatment in ("voice", "ambience") and job["source"]:
        data = np.load(job["voice"])
        mode = str(data["mode"]) if p["mics"] == "auto" else p["mics"]
        a, n = int(start / BLOCK), max(1, int(np.ceil(seconds / BLOCK)))
        prob, level = data["prob"][:, a:a + n], data["level"][:, a:a + n]
        if prob.shape[1] == 0:
            return out, events
        n = prob.shape[1]
        if treatment == "ambience":
            return np.repeat(ambience(data["bank"], count, p["fast_ambience_db"])[:, None], 2, 1), events
        clean = f"afftdn=nr={p['denoise']}" if p["denoise"] else None
        raw = read_audio(job["source"], RATE, 2, start, seconds, clean)
        talk = prob.max(0) > SPEECH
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
        out += ambience(data["bank"], count, p["ambience_db"])[:, None]
    return out, events


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, 2).astype(np.float32) / 32768


def song_slice(songs, begin, count):
    """つないだ曲の、begin から count サンプル。begin は繰り返しも含めた通しの位置。"""
    out, lap, loop = np.zeros((count, 2), np.float32), songs["lap"], songs["loop"]
    rise = np.sin(np.linspace(0, np.pi / 2, lap, dtype=np.float32))[:, None] if lap else np.zeros((0, 1), np.float32)
    # 前の周の最後の曲が、この周の始めに重なることがある
    for turn in range(max(0, begin // loop - 1), (begin + count) // loop + 1):
        for k, (path, start, length) in enumerate(zip(songs["files"], songs["starts"], songs["counts"])):
            head = turn * loop + start
            low, high = max(begin, head), min(begin + count, head + length)
            if low >= high:
                continue
            with wave.open(path, "rb") as w:
                w.setpos(low - head)
                part = np.frombuffer(w.readframes(high - low), "<i2").reshape(-1, 2).astype(np.float32) / 32768
            at = np.arange(low - head, low - head + len(part))
            if lap:
                first = turn == 0 and k == 0  # 最初の 1 曲だけは、前に重なる曲が無い
                inside = at < lap
                if inside.any() and not first:
                    part[inside] *= rise[at[inside]]
                inside = at >= length - lap
                part[inside] *= rise[::-1][at[inside] - (length - lap)]
            out[low - begin:low - begin + len(part)] += part
    return out


def song_gain(levels, begin, count, fade, total):
    """場面ごとの音量を、fade 秒かけて滑らかに変える倍率。完成品の終わりでは消していく。"""
    step = RATE // 100  # 10 ms ごとに計算し、間は直線でつなぐ
    half = max(1, int(fade * 50))
    at = begin + np.arange(-half, count // step + half + 2) * step
    ends, values = np.array([e for e, _ in levels]), np.array([v for _, v in levels])
    want = values[np.minimum(np.searchsorted(ends, at, side="right"), len(values) - 1)]
    smooth = np.convolve(want, np.ones(2 * half + 1) / (2 * half + 1), "valid")
    gain = np.where(smooth <= -59.9, 0.0, 10 ** (smooth / 20))
    fine = np.interp(np.arange(count), np.arange(len(gain)) * step, gain)
    left = (total - (begin + np.arange(count))) / (fade * RATE)
    return (fine * np.clip(left, 0, 1)).astype(np.float32)[:, None]


def join(job):
    """場面の頭に前の場面の続きを重ねて、境目で音が急に変わらないようにする。

    used は完成品で使う長さ。そのあとの余りは使われないので、終わりの処理は used に合わせる。
    """
    here, used = read_wav(job["wav"]), job["used"]
    out = np.zeros((job["samples"], 2), np.float32)
    out[:used] = here[:used]
    lap = min(int(RATE * OVERLAP), used // 2)
    rise = np.sin(np.linspace(0, np.pi / 2, lap, dtype=np.float32))[:, None]
    out[:lap] *= rise
    if job["before"]:
        tail = read_wav(job["before"])[job["before_used"]:][:lap]
        out[:len(tail)] += tail * rise[::-1][:len(tail)]
    if job["last"]:
        out[used - lap:used] *= rise[::-1]
    return hold_peaks(out * 10 ** (job["lift"] / 20))


def hold_peaks(audio, limit=0.8):
    """limit を超える山を、前後も含めて滑らかに下げる。波形の形を保つので、音が割れない。"""
    size = RATE // 1000  # 1 ms ごとに考える
    count = -(-len(audio) // size)
    peak = np.zeros(count * size, np.float32)
    peak[:len(audio)] = np.abs(audio).max(1)
    peak = peak.reshape(count, size).max(1)
    if peak.max(initial=0) <= limit:
        return audio
    need = np.minimum(1, limit / np.maximum(peak, 1e-9))
    reach = 12
    padded = np.pad(need, 2 * reach, mode="edge")
    low = np.lib.stride_tricks.sliding_window_view(padded, 2 * reach + 1).min(1)
    kernel = np.hanning(2 * reach + 1)
    gain = np.convolve(low, kernel / kernel.sum(), "valid")
    fine = np.interp(np.arange(len(audio)), (np.arange(count) + 0.5) * size, gain)
    return np.clip(audio * fine[:, None], -limit, limit).astype(np.float32)


def score(job):
    """仕上げた会話に曲を加える。曲の大きさは、会話の大きさ (talk) を基準にする。"""
    out, used = read_wav(job["wav"]).copy(), job["used"]
    gain = song_gain(job["levels"], job["at"], used, job["fade"], job["total"]) * 10 ** ((job["talk"] - job["song_level"]) / 20)
    out[:used] += song_slice(job["songs"], job["at"], used) * gain
    return out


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
        result = {"events": events, "loudest": round(float(20 * np.log10(np.abs(audio).max(initial=0) + 1e-9)), 1)}
    elif command == "lifted":
        # 会話の場面をつなぎ、完成品と同じ方法で大きくする。長くなるので、1 つずつ書き足す
        with wave.open(payload["out"], "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(RATE)
            for path in payload["wavs"]:
                part = hold_peaks(read_wav(path) * 10 ** (payload["lift"] / 20))
                w.writeframes((np.clip(part, -1, 1) * 32767).astype("<i2").tobytes())
        result = {}
    elif command == "score":
        write_wav(payload["out"], score(payload))
        result = {}
    elif command == "join":
        write_wav(payload["out"], join(payload))
        result = {}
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
    try:
        main()
    except (RuntimeError, wave.Error) as e:
        raise SystemExit(str(e)) from None
