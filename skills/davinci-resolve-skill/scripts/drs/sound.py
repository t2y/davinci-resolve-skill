"""場面の音声を作り、つなぎ、曲を加え、完成品の音量に仕上げる。計算は numpy が要るので dsp.py にある。"""

import math
from fractions import Fraction
from pathlib import Path

from . import music
from .analyze import dsp
from .media import fingerprint, probe, source_time
from .ops import REGISTRY
from .project import Project
from .util import SkillError, info, read_json, run, write_json
from .video import concat

RATE = 48000
AUDIBLE_DB = -55  # 最も大きい音がこれより小さければ、無音とみなす
ADJUST = 15  # 音量を合わせ直す回数の上限。山の鋭い音では少しずつしか近づかず、10 回を超えることがある
TAIL = 0.2  # 秒。dsp.OVERLAP より長くする


def used_samples(scene: dict) -> int:
    return round(scene["out"] / Fraction(scene["fps"]) * RATE)


def _lift(project: Project, target: float, wavs: list) -> float:
    """会話を目標の音量にする増幅 (dB)。

    音割れを防ぐ処理は音量も下げる。どれだけ下がるかは方法で違うので、完成品と同じ処理をかけて測る。
    """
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
    """仕上げた会話の大きさ (LUFS)。曲の音量の基準にする。"""
    def make(out):
        joined = out.with_name(out.name + ".wav")
        concat(wavs, joined)
        measured = music.loudness(joined)
        joined.unlink()
        write_json(out, {"talk": measured if math.isfinite(measured) else None})

    return read_json(project.cached("talk", [w.name for w in wavs], ".json", make))["talk"]


def talk_scenes(scenes: list, wavs: list) -> list:
    """会話のある等速の場面。無ければ全部。"""
    return [w for s, w in zip(scenes, wavs) if s["kind"] == "normal"] or list(wavs)


def scene_tracks(project: Project, scenes: list, signals: dict, balance: dict | None = None) -> dict:
    """場面ごとの音声を、前の場面と重ね、完成品の大きさにし、曲を加えて仕上げる。

    曲は、大きさを仕上げた会話に加える。先に混ぜると、あとで全体を大きくしたときに会話の山だけが抑えられ、曲との差が縮む。
    balance は、会話を大きくする幅 (lift) と、その結果の大きさ (talk)。見本では、全体で決めた値を渡す。
    audible は音が鳴るかどうか。無音の素材や、音を消した場面だけのこともあるので、書き出しの検証では、ここで作った音と比べる。
    """
    raw, events, audible = [], [], False
    for s in scenes:
        wav, found, loudest = scene_audio(project, s, signals)
        audible = audible or loudest > AUDIBLE_DB
        raw.append(wav)
        events += [{"scene": s["id"], **e} for e in found]
    shared = scenes[0]["params"]["audio"]
    lift = balance["lift"] if balance else _lift(project, shared["target_lufs"], talk_scenes(scenes, raw))
    wavs = []
    for i, s in enumerate(scenes):
        # Resolve が端のコマで止まらないように、1 コマ分長く作る
        job = {"wav": str(raw[i]), "used": used_samples(s), "samples": math.ceil((s["out"] + 1) / Fraction(s["fps"]) * RATE), "lift": lift,
               "before": str(raw[i - 1]) if i else None, "before_used": used_samples(scenes[i - 1]) if i else 0, "last": i == len(scenes) - 1}
        key = [raw[i].name, raw[i - 1].name if i else None, {k: v for k, v in job.items() if k not in ("wav", "before")}]
        wavs.append(project.cached("track", key, ".wav", lambda o, job=job: dsp("join", {**job, "out": str(o)}, timeout=600)))
    levels = music.plan_levels(scenes)
    songs = music.playlist(project, shared["music"]) if music.wanted(scenes) else None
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
        # 近くの場面の音量だけが、この場面の音に関わる
        near = [[e - at, v] for (e, v), b in zip(levels, begins) if e > at - reach and b < at + used + reach]
        key = [wav.name, [Path(f).name for f in songs["files"]], at, near, min(reach, total - at - used), fade, job["talk"]]
        out.append(project.cached("score", key, ".wav", lambda o, job=job: dsp("score", {**job, "out": str(o)}, timeout=600)))
        at += used
    return out


def scene_audio(project: Project, scene: dict, signals: dict) -> tuple:
    """場面だけの音声を作る。次の場面に重ねるため、終わりを OVERLAP より少し長くする。

    戻り値は (WAV, 見つけた他人の声の候補, 最も大きい音)。完成品には、つないだあとの scene_tracks の音を使う。
    """
    source = scene["file"]
    # 全体に対する指定と曲の音量は、場面だけの音には関わらない
    spec = REGISTRY["audio"].params
    sound = {k: v for k, v in scene["params"]["audio"].items() if not spec[k].whole and not k.startswith("music")}
    job = {
        "source": source["path"] if source["audio"] else None, "voice": signals[source["id"]]["voice_file"], "kind": scene["kind"],
        "start": scene["start"], "seconds": source_time(scene, scene["end_frame"]) - scene["start"] + TAIL,
        "samples": used_samples(scene) + math.ceil(TAIL * RATE), "params": sound,
    }
    key = [fingerprint(source), {k: v for k, v in job.items() if k not in ("source", "voice")}]
    wav = project.cached("audio", key, ".wav", lambda out: _render_audio(job, out))
    result = read_json(wav.with_suffix(".json"))
    return wav, result["events"], result["loudest"]


def _render_audio(job: dict, out: Path) -> None:
    result = dsp("render", {**job, "out": str(out)}, timeout=max(300, job["seconds"] * 2))
    write_json(out.with_name(out.name.removeprefix("part-")).with_suffix(".json"), result)


def check_music(uses: list) -> None:
    """曲の指定の抜けと誤りを、処理を始める前に知らせる。uses は (場面の種類, audio の設定) の並び。"""
    for kind, audio in uses:
        if audio["normal" if kind == "normal" else "fast"] == "music" and not audio["music"]:
            raise SkillError("audio.music に、曲のファイルかフォルダーを指定してください")
        music.find(audio["music"])
    if any(audio["music"] for _, audio in uses) and not music.wanted([{"kind": k, "params": {"audio": a}} for k, a in uses]):
        info("注意: 曲が指定されていますが、流す区間がありません。audio.fast を music にするか、audio.music_under_db を上げてください")


def _limited(gain: float) -> str:
    return f"volume={gain:.2f}dB,alimiter=limit=0.8:level=false,"


def finishing(source: Path, lufs: float) -> tuple:
    """目標の音量にするための増幅と、そのときの音量。"""
    gain, measured = 0.0, music.loudness(source)
    # 音割れを防ぐ処理は音量も下げるので、かけたあとの音量を測って合わせ直す
    for _ in range(ADJUST):
        if not math.isfinite(measured) or abs(lufs - measured) <= 0.3 or gain >= 40:
            break
        gain = max(-40.0, min(40.0, gain + lufs - measured))
        measured = music.loudness(source, _limited(gain))
    return gain, measured


def master(source: Path, out: Path, lufs: float | None, video: list) -> None:
    """映像と音声だけの mp4 にする。長さは映像に合わせる。

    lufs を渡すと、全体をその音量に合わせる。scene_tracks で仕上げた音には渡さない。
    もう一度大きくすると、抑えられない曲だけが大きくなる。
    """
    gain = 0.0 if lufs is None else finishing(source, lufs)[0]
    chain = _limited(gain) if gain else ""
    if probe(source)["codec"] == "hevc":
        video = [*video, "-tag:v", "hvc1"]  # 既定の hev1 では、再生できないソフトがある
    run(["ffmpeg", "-v", "error", "-y", "-i", source, "-map", "0:v:0", "-map", "0:a:0", "-dn", "-sn", "-map_metadata", "-1", "-map_chapters", "-1",
         "-write_tmcd", "0", *video, "-af", f"{chain}apad", "-c:a", "aac", "-b:a", "320k", "-ar", RATE,
         "-shortest", "-movflags", "+faststart", out], timeout=7200)
