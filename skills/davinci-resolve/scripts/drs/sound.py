import math
import shutil
from fractions import Fraction
from pathlib import Path

from . import music, session
from .analyze import dsp
from .media import fingerprint, probe, source_time
from .ops import REGISTRY
from .project import Project, need_space
from .util import SkillError, digest, hms, info, private_dir, read_json, run, write_json
from .video import concat

RATE = 48000
AUDIBLE_DB = -55  # dB
ADJUST = 15  # 山の鋭い音では少しずつしか近づかず、10 回を超えることがある
TAIL = 0.2  # 秒。場面の境目で重ねる長さより、長くする
HEADROOM = 1.0  # dB。AAC にすると、山が高くなる
ENCODES = 4  # AAC で山がどれだけ高くなるかは、前もって分からない
LOWEST = -24  # dB。alimiter の下限
ISOLATE_FPS = 30  # 1 コマの音声のサンプル数が整数になり、場面の境目がずれない
ISOLATE_START = 20  # 秒。Resolve の起動と終了
ISOLATE_SPEED = 40  # 倍


def used_samples(scene: dict) -> int:
    return round(scene["out"] / Fraction(scene["fps"]) * RATE)


def isolates(scene: dict) -> bool:
    p = scene["params"]["audio"]
    return bool(p["voice_isolation"] and scene["kind"] == "normal" and p["normal"] == "voice" and scene["file"]["audio"])


def isolate_seconds(seconds: float) -> float:
    return ISOLATE_START + seconds / ISOLATE_SPEED if seconds else 0.0


def take(scene: dict) -> dict:
    """見本は場面の一部なので、場面の全体を処理した結果から切り出し、Resolve を起動し直さずに済ませる。"""
    return scene.get("take") or {"start": scene["start"], "seconds": source_time(scene, scene["end_frame"]) - scene["start"] + TAIL}


def _isolated_key(scene: dict) -> list:
    return [fingerprint(scene["file"]), take(scene), scene["params"]["audio"]["voice_isolation"]]


def isolate(project: Project, scenes: list, signals: dict) -> None:
    """Resolve の起動には時間がかかるので、要る場面をまとめて 1 回で処理する。"""
    todo = {}
    for s in scenes:
        if isolates(s) and not (path := project.cache_path("isolated", _isolated_key(s), ".wav")).is_file():
            todo[path] = s
    if not todo:
        return
    if session.other_resolve():
        raise SkillError("会話の雑音を減らす処理に Resolve を使いますが、利用者の Resolve が起動中です。終了してもらってからやり直してください。"
                         "終了できないときは、audio.voice_isolation を 0 にすると、この処理を省けます")
    folder = private_dir(project.cache / "isolate")
    takes = []
    for i, s in enumerate(todo.values()):
        span = take(s)
        frames = math.ceil(span["seconds"] * ISOLATE_FPS)
        takes.append({"source": s["file"]["path"], "start": span["start"], "samples": frames * RATE // ISOLATE_FPS, "frames": frames,
                      "voice": signals[s["file"]["id"]]["voice_file"], "out": str(folder / f"take-{i}.wav"), "amount": s["params"]["audio"]["voice_isolation"]})
    frames = sum(t["frames"] for t in takes)
    seconds = frames / ISOLATE_FPS
    info(f"会話の雑音を Resolve で減らします: {len(takes)} 場面、{hms(seconds)}。かかる時間の見込みは {hms(isolate_seconds(seconds))}")
    need_space(folder, seconds * RATE * 4 * 5)
    raw, blank, done = folder / "raw.wav", folder / "blank.mp4", folder / "done.wav"
    limit = 300 + seconds
    try:
        dsp("gather", {"takes": takes, "out": str(raw)}, timeout=limit)
        run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=black:s=320x180:r={ISOLATE_FPS}", "-frames:v", frames + 1, "-c:v", "libx264",
             "-preset", "ultrafast", "-g", 300, "-pix_fmt", "yuv420p", blank], timeout=limit)
        with session.session():
            session.call("isolate", {"project": f"drs-voice-{digest(str(project.folder))[:12]}", "width": 320, "height": 180, "frame_rate": str(ISOLATE_FPS),
                                     "preset": "H.264 Master", "target_dir": str(folder), "name": "isolated", "sound": str(raw), "blank": str(blank),
                                     "parts": [{k: t[k] for k in ("frames", "amount")} for t in takes]}, timeout=limit)
        made = [f for f in folder.glob("isolated.*") if f.suffix in (".mov", ".mp4")]
        if len(made) != 1:
            raise SkillError("Resolve は成功と返しましたが、声を分離した音声が見つかりません")
        run(["ffmpeg", "-v", "error", "-y", "-i", made[0], "-map", "0:a:0", "-c:a", "pcm_s16le", "-ar", RATE, "-ac", 2, done], timeout=limit)
        dsp("scatter", {"takes": takes, "raw": str(raw), "done": str(done)}, timeout=limit)
        for s, t in zip(todo.values(), takes):
            project.cached("isolated", _isolated_key(s), ".wav", lambda out, t=t: Path(t["out"]).replace(out))
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _lift(project: Project, target: float, wavs: list) -> float:
    def make(out):
        joined, lift = out.with_name(out.name + ".wav"), 0.0
        for _ in range(ADJUST):
            dsp("lifted", {"wavs": [str(w) for w in wavs], "lift": lift, "out": str(joined)}, timeout=1800)
            measured = music.loudness(joined)
            if not math.isfinite(measured) or abs(target - measured) <= 0.2 or lift >= 40:
                break
            lift = max(-40.0, min(40.0, lift + target - measured))
        joined.unlink()
        write_json(out, {"lift": round(lift, 2)})

    return read_json(project.cached("lift", [target, [w.name for w in wavs]], ".json", make))["lift"]


def _talk(project: Project, wavs: list) -> float:
    def make(out):
        joined = out.with_name(out.name + ".wav")
        concat(wavs, joined)
        measured = music.loudness(joined)
        joined.unlink()
        write_json(out, {"talk": measured if math.isfinite(measured) else None})

    return read_json(project.cached("talk", [w.name for w in wavs], ".json", make))["talk"]


def talk_scenes(scenes: list, wavs: list) -> list:
    return [w for s, w in zip(scenes, wavs) if s["kind"] == "normal"] or list(wavs)


def scene_tracks(project: Project, scenes: list, signals: dict, balance: dict | None = None) -> dict:
    """曲を先に混ぜると、あとで全体を大きくしたときに会話の山だけが抑えられ、曲との差が縮む。"""
    raw, events, audible = [], [], False
    isolate(project, scenes, signals)
    for s in scenes:
        wav, found, loudest = scene_audio(project, s, signals)
        audible = audible or loudest > AUDIBLE_DB
        raw.append(wav)
        events += [{"scene": s["id"], **e} for e in found]
    shared = scenes[0]["params"]["audio"]
    lift = balance["lift"] if balance else _lift(project, shared["target_lufs"], talk_scenes(scenes, raw))
    wavs = []
    for i, s in enumerate(scenes):
        # Resolve が、端のコマで止まらないようにする
        job = {"wav": str(raw[i]), "used": used_samples(s), "samples": math.ceil((s["out"] + 1) / Fraction(s["fps"]) * RATE), "lift": lift,
               "before": str(raw[i - 1]) if i else None, "before_used": used_samples(scenes[i - 1]) if i else 0, "last": i == len(scenes) - 1}
        key = [raw[i].name, raw[i - 1].name if i else None, {k: v for k, v in job.items() if k not in ("wav", "before")}]
        wavs.append(project.cached("track", key, ".wav", lambda o, job=job: dsp("join", {**job, "out": str(o)}, timeout=600)))
    levels = music.plan_levels(scenes)
    songs = music.playlist(project, shared["music"], shared["music_seed"], levels[-1][0] / RATE) if music.wanted(scenes) else None
    talk = shared["target_lufs"]
    if songs:
        if balance:
            talk = balance["talk"]
        elif any(s["kind"] == "normal" for s in scenes):
            found = _talk(project, talk_scenes(scenes, wavs))
            talk = found if found is not None and found > -50 else talk
        wavs = _with_music(project, scenes, wavs, songs, levels, shared["music_fade"], talk)
    return {"wavs": wavs, "events": events, "audible": audible or bool(songs), "balance": {"lift": lift, "talk": talk},
            "music": music.summary(songs, levels[-1][0] / RATE)}


def _with_music(project: Project, scenes: list, wavs: list, songs: dict, levels: list, fade: float, talk: float) -> list:
    out, at, begins = [], 0, [0, *(e for e, _ in levels)]
    for s, wav in zip(scenes, wavs):
        used, total, reach = used_samples(s), levels[-1][0], round(fade * RATE)
        job = {"wav": str(wav), "used": used, "songs": songs, "song_level": music.LEVEL, "levels": levels, "at": at, "total": total, "fade": fade, "talk": round(talk, 2)}
        # 遠くの場面の音量を変えても、作り直さずに済ませる
        near = [[e - at, v] for (e, v), b in zip(levels, begins) if e > at - reach and b < at + used + reach]
        key = [wav.name, [Path(f).name for f in songs["files"]], at, near, min(reach, total - at - used), fade, job["talk"]]
        out.append(project.cached("score", key, ".wav", lambda o, job=job: dsp("score", {**job, "out": str(o)}, timeout=600)))
        at += used
    return out


def scene_audio(project: Project, scene: dict, signals: dict) -> tuple:
    source = scene["file"]
    # 全体の音量や曲を変えても、作り直さずに済ませる
    spec = REGISTRY["audio"].params
    sound = {k: v for k, v in scene["params"]["audio"].items() if not spec[k].whole and not k.startswith("music")}
    job = {
        "source": source["path"] if source["audio"] else None, "voice": signals[source["id"]]["voice_file"], "kind": scene["kind"],
        "start": scene["start"], "seconds": source_time(scene, scene["end_frame"]) - scene["start"] + TAIL,
        "samples": used_samples(scene) + math.ceil(TAIL * RATE), "params": sound,
    }
    # 前の版の、割れた音を使い回さない
    key = ["ease", fingerprint(source), {k: v for k, v in job.items() if k not in ("source", "voice")}]
    if isolates(scene):
        clean = project.cache_path("isolated", _isolated_key(scene), ".wav")
        job |= {"isolated": str(clean), "offset": round((scene["start"] - take(scene)["start"]) * RATE)}
        key += [clean.name, job["offset"]]
    wav = project.cached("audio", key, ".wav", lambda out: _render_audio(job, out))
    result = read_json(wav.with_suffix(".json"))
    return wav, result["events"], result["loudest"]


def _render_audio(job: dict, out: Path) -> None:
    result = dsp("render", {**job, "out": str(out)}, timeout=max(300, job["seconds"] * 2))
    write_json(out.with_name(out.name.removeprefix("part-")).with_suffix(".json"), result)


def check_music(uses: list) -> None:
    """時間のかかる処理を始める前に知らせる。"""
    for kind, audio in uses:
        if audio["normal" if kind == "normal" else "fast"] == "music" and not audio["music"]:
            raise SkillError("audio.music に、曲のファイルかフォルダーを指定してください")
        music.find(audio["music"])
    if any(audio["music"] for _, audio in uses) and not music.wanted([{"kind": k, "params": {"audio": a}} for k, a in uses]):
        info("注意: 曲が指定されていますが、流す区間がありません。audio.fast を music にするか、audio.music_under_db を上げてください")


def _limited(gain: float, ceiling: float) -> str:
    # サンプルの間にできる山は、細かく刻まないと見えない
    return f"volume={gain:.2f}dB,aresample={RATE * 4},alimiter=limit={10 ** (ceiling / 20):.4f}:level=false:latency=true,aresample={RATE},"


def finishing(source: Path, lufs: float, ceiling: float) -> tuple:
    gain, measured = 0.0, music.loudness(source)
    # 音割れを防ぐ処理は、音量も下げる
    for _ in range(ADJUST):
        if not math.isfinite(measured) or abs(lufs - measured) <= 0.3 or gain >= 40:
            break
        gain = max(-40.0, min(40.0, gain + lufs - measured))
        measured = music.loudness(source, _limited(gain, ceiling))
    return gain, measured


def _encode(source: Path, out: Path, lufs: float | None, peak: float) -> tuple:
    seconds, trial, best = probe(source)["duration"], out.with_name(f"trial-{out.name}"), None
    ceiling = peak - HEADROOM
    gain = 0.0 if lufs is None else finishing(source, lufs, ceiling)[0]
    try:
        for _ in range(ENCODES):
            # 既定の twoloop では、長い音声の中の 1 か所だけ、山が 1 dB 以上高くなることがある。320k では、音も fast の方が元に近い
            run(["ffmpeg", "-v", "error", "-y", "-i", source, "-map", "0:a:0", "-map_metadata", "-1", "-af", f"{_limited(gain, ceiling)}apad", "-t", f"{seconds:.6f}",
                 "-c:a", "aac", "-aac_coder", "fast", "-b:a", "320k", "-ar", RATE, trial], timeout=7200)
            measured = music.levels(trial)
            if best is None or measured[1] < best[1]:
                best = measured
                trial.replace(out)
            # 測った値は 0.1 dB に丸められているので、同じ値では上限を超えていることがある
            if measured[1] < peak:
                break
            ceiling = max(LOWEST, ceiling - (measured[1] - peak) - 0.3)
    finally:
        trial.unlink(missing_ok=True)
    return best


def master(source: Path, out: Path, lufs: float | None, video: list, peak: float) -> dict:
    """仕上げ済みの音をもう一度大きくすると、抑えられない曲だけが大きくなる。"""
    sound = out.with_name(f"{out.name}.m4a")
    try:
        loud, highest = _encode(source, sound, lufs, peak)
        if probe(source)["codec"] == "hevc":
            video = [*video, "-tag:v", "hvc1"]  # 既定の hev1 では、再生できないソフトがある
        run(["ffmpeg", "-v", "error", "-y", "-i", source, "-i", sound, "-map", "0:v:0", "-map", "1:a:0", "-dn", "-sn", "-map_metadata", "-1", "-map_chapters", "-1",
             "-write_tmcd", "0", *video, "-c:a", "copy", "-movflags", "+faststart", out], timeout=7200)
    finally:
        sound.unlink(missing_ok=True)
    if highest >= peak:
        # 長い書き出しを、無駄にしない
        info(f"注意: 音のピークが {highest:.1f} dBTP で、上限の {peak:g} dBTP に収まりませんでした。{ENCODES} 回試した中で、最も低いものを使います")
    return {"lufs": loud, "true_peak": highest if math.isfinite(highest) else None}
