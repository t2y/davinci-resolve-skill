"""下見、見本、本番、完成。重い処理は、前の段階に同意があるときだけ始める。"""

import json
import math
import re
from fractions import Fraction
from pathlib import Path

from . import session
from .analyze import dsp, font, gpu, load_signals, proxy_height
from .media import check_unchanged, fingerprint, probe, scene_frames
from .project import RECORDS, Project, need_space
from .util import SkillError, digest, hms, info, place, private_dir, read_json, run, write_json
from .verify import verify

RATE = 48000
TAIL = 0.2  # 秒。dsp.OVERLAP より長くする
SHORT_JOB = 300  # 秒。これより短く終わる見込みなら、段階を分けずに実行できる
PRESET = "H.265 Master"
INTERMEDIATE_MBPS = 100


def frame_rate_name(fps: str) -> str:
    """29.97 のような、Resolve の設定で使う表記にする。"""
    value = Fraction(fps)
    return str(value.numerator) if value.denominator == 1 else f"{float(value):.3f}".rstrip("0") if value < 24 else f"{float(value):.2f}"


def compile_scenes(project: Project, plan: dict) -> list:
    """構成案の場面を、コマ番号と音声の仕事に直す。"""
    sources = {s["id"]: s for s in project.sources()}
    fps, at, out = project.data["output"]["fps"], 0, []
    for scene in plan["scenes"]:
        source = sources[scene["source"]]
        f = scene_frames(scene, source["fps"], fps)
        last = math.floor(Fraction(source["duration"]).limit_denominator(100000) * Fraction(source["fps"]))
        if f["end"] > last:
            keep = int((last - f["first"]) * Fraction(fps) / Fraction(source["fps"]) / Fraction(scene["speed"]).limit_denominator(100000))
            if keep < 1:
                raise SkillError(f"場面 {scene['id']} が短すぎます")
            f |= {"out": keep, "end": f["first"] + round(keep * Fraction(source["fps"]) / Fraction(fps) * Fraction(scene["speed"]).limit_denominator(100000))}
        out.append({**scene, **f, "file": source, "at": at, "seconds": float(f["out"] / Fraction(fps))})
        at += f["out"]
    return out


def used_samples(scene: dict) -> int:
    return round(scene["out"] / Fraction(scene["fps"]) * RATE)


def scene_tracks(project: Project, scenes: list, signals: dict, params: dict | None = None) -> tuple:
    """場面ごとの音声を、前の場面と重ねて仕上げる。戻り値は (WAV の一覧, 他人の声の候補)。"""
    wavs, events, out = [], [], []
    for s in scenes:
        wav, found = scene_audio(project, s, signals, params)
        wavs.append(wav)
        events += [{"scene": s["id"], **e} for e in found]
    for i, s in enumerate(scenes):
        # Resolve が端のコマで止まらないように、1 コマ分長く作る
        job = {"wav": str(wavs[i]), "used": used_samples(s), "samples": math.ceil((s["out"] + 1) / Fraction(s["fps"]) * RATE),
               "before": str(wavs[i - 1]) if i else None, "before_used": used_samples(scenes[i - 1]) if i else 0, "last": i == len(scenes) - 1}
        key = [wavs[i].name, wavs[i - 1].name if i else None, {k: v for k, v in job.items() if k not in ("wav", "before")}]
        out.append(project.cached("track", key, ".wav", lambda o, job=job: dsp("join", {**job, "out": str(o)}, timeout=600)))
    return out, events


def scene_audio(project: Project, scene: dict, signals: dict, params: dict | None = None) -> tuple:
    """場面だけの音声を作る。次の場面に重ねるため、終わりを OVERLAP より少し長くする。

    戻り値は (WAV, 見つけた他人の声の候補)。完成品には、つないだあとの scene_tracks の音を使う。
    """
    source, p = scene["file"], params or scene["params"]["audio"]
    sound = {k: v for k, v in p.items() if k != "target_lufs"}
    _check_music(scene["kind"], p)
    playing = p["normal" if scene["kind"] == "normal" else "fast"] == "music"
    music = Path(p["music"]).expanduser() if playing else None
    job = {
        "source": source["path"] if source["audio"] else None, "voice": signals[source["id"]]["voice_file"], "kind": scene["kind"],
        "start": scene["start"], "seconds": scene["end"] / float(Fraction(source["fps"])) - scene["start"] + TAIL,
        "samples": used_samples(scene) + math.ceil(TAIL * RATE), "params": sound,
        "offset": scene["at"] / float(Fraction(scene["fps"])) if music else 0,
    }
    key = [fingerprint(source), {k: v for k, v in job.items() if k not in ("source", "voice")}, [music.stat().st_size, music.stat().st_mtime_ns] if music else None]
    wav = project.cached("audio", key, ".wav", lambda out: _render_audio(job, out))
    return wav, read_json(wav.with_suffix(".json"))["events"]


def _render_audio(job: dict, out: Path) -> None:
    result = dsp("render", {**job, "out": str(out)}, timeout=max(300, job["seconds"] * 2))
    write_json(out.with_name(out.name.removeprefix("part-")).with_suffix(".json"), result)


def _prepare(project: Project, plan: dict) -> list:
    for s in plan["scenes"]:
        _check_music(s["kind"], s["params"]["audio"])
    fps = project.data["output"]["fps"]
    return [{**s, "fps": fps} for s in compile_scenes(project, plan)]


def _check_music(kind: str, audio: dict) -> None:
    if audio["normal" if kind == "normal" else "fast"] != "music":
        return
    if not audio["music"]:
        raise SkillError("audio.music に音楽のファイルを指定してください")
    if not Path(audio["music"]).expanduser().is_file():
        raise SkillError(f"音楽のファイルがありません: {audio['music']}")


def _loudness(source: Path, chain: str = "") -> float:
    err = run(["ffmpeg", "-hide_banner", "-nostats", "-i", source, "-map", "0:a:0", "-af", f"{chain}loudnorm=print_format=json", "-f", "null", "-"], timeout=3600).stderr
    return float(json.loads(err[err.rindex("{"):err.rindex("}") + 1])["input_i"])


def master(source: Path, out: Path, lufs: float, video: list) -> None:
    """全体の音量を目標に合わせて、映像と音声だけの mp4 にする。長さは映像に合わせる。"""
    gain, chain = 0.0, ""
    measured = _loudness(source)
    # 音割れを防ぐ処理は音量も下げるので、かけたあとの音量を測って合わせ直す
    for _ in range(4):
        if not math.isfinite(measured) or abs(lufs - measured) <= 0.3 or gain >= 40:
            break
        gain = max(-40.0, min(40.0, gain + lufs - measured))
        chain = f"volume={gain:.2f}dB,alimiter=limit=0.8:level=false,"
        measured = _loudness(source, chain)
    if probe(source)["codec"] == "hevc":
        video = [*video, "-tag:v", "hvc1"]  # 既定の hev1 では、再生できないソフトがある
    run(["ffmpeg", "-v", "error", "-y", "-i", source, "-map", "0:v:0", "-map", "0:a:0", "-dn", "-sn", "-map_metadata", "-1", "-map_chapters", "-1",
         "-write_tmcd", "0", *video, "-af", f"{chain}apad", "-c:a", "aac", "-b:a", "320k", "-ar", RATE,
         "-shortest", "-movflags", "+faststart", out], timeout=7200)


def _labels(project: Project, scene: dict, start: float) -> str:
    """場面の番号と元の時刻を入れる。文字はファイルで渡し、フィルターの記号と混ざらないようにする。"""
    folder = private_dir(project.cache / "labels")
    drawn = []
    # 早送りの前に入れるので、時刻は素材の中の時刻として進む
    for name, text, x in (("scene", f"{'場面' if font() else 'scene'} {scene['id']}  {scene['source']} %{{pts:hms:{start:.3f}}}  x{scene['speed']:g}", "12"),
                          ("notice", "下見 公開しないこと" if font() else "PREVIEW - DO NOT PUBLISH", "w-tw-12")):
        path = folder / f"{digest(text)[:16]}-{name}.txt"
        path.write_text(text, encoding="utf-8")
        face = f"fontfile='{font()}':" if font() else ""
        drawn.append(f"drawtext={face}textfile='{path}':x={x}:y=12:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6")
    return ",".join(drawn)


def preview(project: Project) -> dict:
    project.require("brief", "plan")
    plan, signals = project.plan(), load_signals(project)
    scenes, parts = _prepare(project, plan), []
    info(f"下見を作ります: {len(scenes)} 場面、{hms(plan['seconds'])}")
    # 場面ごとの写し、つないだもの、完成した下見の 3 つ分。音声は無圧縮
    need_space(project.cache, plan["seconds"] * (2 * 2.5e6 / 8 + RATE * 4 * 4))
    need_space(project.folder, plan["seconds"] * 2.5e6 / 8)
    wavs, others = scene_tracks(project, scenes, signals)
    for s, wav in zip(scenes, wavs):
        proxy, h = signals[s["source"]]["proxy"], proxy_height(s["file"])
        start = s["first"] / float(Fraction(s["file"]["fps"]))
        size = project.data["output"]
        width, height = 960, round(size["height"] * 960 / size["width"] / 2) * 2
        graph = (f"{_labels(project, s, start)},setpts=(PTS-STARTPTS)/{s['speed']},fps={s['fps']},tpad=stop_mode=clone:stop_duration=1,"
                 f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:-1:-1,setsar=1")
        span = (s["end"] - s["first"]) / float(Fraction(s["file"]["fps"]))
        encode = ["-c:v", "h264_nvenc", "-preset", "p2", "-b:v", "2M"] if gpu() else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "26"]
        key = [fingerprint(s["file"]), h, graph, s["out"], wav.name]
        parts.append(project.cached("preview", key, ".mkv", lambda out: run(
            ["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.6f}", "-t", f"{span:.6f}", "-i", proxy, "-i", wav, "-map", "0:v:0", "-map", "1:a:0",
             "-vf", graph, *encode, "-g", "30", "-frames:v", s["out"], "-c:a", "pcm_s16le", "-t", f"{s['seconds']:.6f}", out], timeout=1800, nice=True)))
    joined = project.cache / "preview-joined.mkv"
    _concat(parts, joined)
    out = project.folder / "preview.mp4"
    ready = project.cache / "preview-ready.mp4"
    master(joined, ready, plan["params"]["audio"]["target_lufs"], ["-c:v", "copy"])
    joined.unlink()
    total = sum(s["seconds"] for s in scenes)
    checked = verify(ready, seconds=total, sound=_audible(scenes))
    place(ready, out)
    ready.unlink()
    project.mark("preview.json", {"plan": digest(plan), "file": str(out)})
    write_json(project.folder / "other_voices.json", others)
    return {"file": str(out), **checked, "scenes": len(scenes), "other_voices": others}


def _concat(parts: list, out: Path) -> None:
    listing = out.with_suffix(".txt")
    listing.write_text("".join("file '" + str(p).replace("'", "'\\''") + "'\n" for p in parts), encoding="utf-8")
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", listing, "-c", "copy", out], timeout=3600)
    listing.unlink()


def _audible(scenes: list) -> bool:
    """音の出る場面があるか。すべてが無音の指定なら、無音を誤りとみなさない。"""
    return any(s["params"]["audio"]["normal" if s["kind"] == "normal" else "fast"] != "mute" and s["file"]["audio"] for s in scenes)


def pick_samples(scenes: list, signals: dict, count: int = 3, length: int = 15) -> list:
    """声と動きがともにある所を選ぶ。会話の合間に息や足音が入り、処理の良し悪しが出やすい。"""
    found = []
    for s in scenes:
        if s["kind"] != "normal":
            continue
        sig, a, b = signals[s["source"]], math.ceil(s["start"]), int(s["end"] / float(Fraction(s["file"]["fps"])))
        for t in range(a, max(a + 1, b - length), 5):
            voice = sum(sig["voice"][t:t + length]) / length
            motion = sum(sig["motion"][t:t + length]) / length
            found.append((min(voice, 1 - voice) * (1 + motion / 20), s["id"], t))
    chosen = []
    for score, sid, t in sorted(found, reverse=True):
        if score > 0 and all(sid != c[0] for c in chosen):
            chosen.append((sid, t))
        if len(chosen) == count:
            break
    return chosen


def sample_frames(scene: dict, t: float, speed: float, length: int) -> int:
    """見本のコマ数。早送りは速さを比べるものなので、場面の外でも、素材の終わりまで使う。"""
    src, fps = scene["file"], Fraction(scene["fps"])
    if scene["kind"] == "fast":
        return int(min(length, (src["duration"] - t) / speed - 0.1) * fps)
    return int(min(length, scene["end"] / float(Fraction(src["fps"])) - t) * fps)


def sample(project: Project, at=None, variants=None, length: int = 15, speeds=None) -> dict:
    """本番の画質で、処理の前と後、設定を変えた案を並べる。早送りの場面では、速さと音の案を並べる。"""
    from .ops import REGISTRY
    from .params import resolve_params

    project.require("brief", "plan", "preview")
    plan, signals = project.plan(), load_signals(project)
    scenes = {s["id"]: s for s in _prepare(project, plan)}
    folder, made = private_dir(project.folder / "samples"), []
    places = at or pick_samples(list(scenes.values()), signals, length=length)
    if not places:
        raise SkillError("見本に向く場面を選べません。`--at 場面の番号@素材の中の時刻` で指定してください (例: --at 3@0:12:30)")
    for speed in speeds or []:
        if not 1 <= speed <= 100:
            raise SkillError(f"見本の速さは 1 から 100 の倍率で指定してください: {speed:g}")
    for sid, t in places:
        if sid not in scenes:
            raise SkillError(f"場面 {sid} がありません")
        s = scenes[sid]
        if not s["start"] <= t < s["end"] / float(Fraction(s["file"]["fps"])):
            raise SkillError(f"{hms(t)} は場面 {sid} の外です。素材の中の時刻で指定してください")
        if speeds and s["kind"] != "fast":
            raise SkillError(f"場面 {sid} は早送りの場面ではないので、速さを変えた見本は作れません")
        for speed in (speeds or [s["speed"]]) if s["kind"] == "fast" else [1]:
            if sample_frames(s, t, speed, length) < 1:
                raise SkillError(f"{hms(t)} から後ろが短すぎて、{speed:g} 倍の見本を作れません")
        for change in variants or []:
            _check_music(s["kind"], resolve_params(REGISTRY, s["params"], change)["audio"])
    size = len(places) * (2 + len(variants or [])) * max(1, len(speeds or [])) * length * 45e6 / 8
    need_space(folder, size)
    need_space(project.cache, size)
    # 指定の誤りが無いと分かってから、前に自分が作った見本だけを消す
    previous = project.cache / RECORDS["sample"]
    if previous.is_file():
        old = read_json(previous)["samples"]
        # 先に記録を消し、途中で失敗しても、見本の無いまま同意できないようにする
        previous.unlink()
        for s in old:
            Path(s["file"]).unlink(missing_ok=True)
    for sid, t in places:
        s = scenes[sid]
        src, fps = s["file"], Fraction(s["fps"])
        if s["kind"] == "fast":
            made += _fast_samples(project, s, t, signals, variants, length, speeds, folder)
            continue
        frames = sample_frames(s, t, 1, length)
        clip = {**s, "start": t, "end": round((t + frames / float(fps)) * float(Fraction(src["fps"]))), "out": frames}
        cases = {"before": {**s["params"]["audio"], "normal": "original", "mute": []}, "after": s["params"]["audio"]}
        for i, change in enumerate(variants or [], 1):
            cases[f"variant{i}"] = resolve_params(REGISTRY, s["params"], change)["audio"]
        if gpu():
            head, encode = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"], ["-c:v", "hevc_nvenc", "-preset", "p4", "-b:v", "40M"]
        else:
            head, encode = [], ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"]
        # 4K の変換は重いので場所ごとに 1 度だけ行い、案ごとに音声を差し替える
        picture = project.cached("sample", [fingerprint(src), t, frames, gpu()], ".mkv", lambda o: run(
            ["ffmpeg", "-v", "error", "-y", *head, "-ss", f"{t:.6f}", "-i", src["path"], "-map", "0:v:0", "-an", "-vf", f"fps={s['fps']}",
             *encode, "-frames:v", frames, o], timeout=600, nice=True))
        for name, params in cases.items():
            [wav], _ = scene_tracks(project, [clip], signals, params)
            out = folder / f"scene{sid:03d}-{int(t):05d}s-{name}.mp4"
            raw = project.cache / "sample-joined.mkv"
            run(["ffmpeg", "-v", "error", "-y", "-i", picture, "-i", wav, "-map", "0:v:0", "-map", "1:a:0", "-c", "copy",
                 "-t", f"{frames / float(fps):.6f}", raw], timeout=300)
            master(raw, out, params["target_lufs"], ["-c:v", "copy"])
            made.append({"scene": sid, "at": hms(t), "case": name, "file": str(out), "settings": params, **verify(out, frames / float(fps), sound=False)})
            raw.unlink()
    project.mark("samples.json", {"plan": digest(plan), "file": str(folder), "samples": made})
    return {"samples": made}


def _fast_samples(project: Project, scene: dict, t: float, signals: dict, variants, length: int, speeds, folder: Path) -> list:
    from .ops import REGISTRY
    from .params import resolve_params

    src, fps, output, made = scene["file"], Fraction(scene["fps"]), project.data["output"], []
    for speed in speeds or [scene["speed"]]:
        frames = sample_frames(scene, t, speed, length)
        clip = {**scene, "speed": speed, "start": t, "out": frames, "first": round(t * Fraction(src["fps"]))}
        clip["end"] = clip["first"] + round(frames / fps * Fraction(speed).limit_denominator(1000) * Fraction(src["fps"]))
        key = [fingerprint(src), clip["first"], clip["end"], speed, frames, output, gpu()]
        picture = project.cached("fast", key, ".mov", lambda o, clip=clip: _fast_clip(clip, output, o))
        cases = {"now": scene["params"]["audio"]} | {
            f"variant{i}": resolve_params(REGISTRY, scene["params"], v)["audio"] for i, v in enumerate(variants or [], 1)}
        for name, params in cases.items():
            [wav], _ = scene_tracks(project, [clip], signals, params)
            out, raw = folder / f"scene{scene['id']:03d}-{int(t):05d}s-x{speed:g}-{name}.mp4", project.cache / "sample-joined.mkv"
            encode = ["-c:v", "hevc_nvenc", "-preset", "p4", "-b:v", "40M"] if gpu() else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"]
            run(["ffmpeg", "-v", "error", "-y", "-i", picture, "-i", wav, "-map", "0:v:0", "-map", "1:a:0", *encode, "-c:a", "pcm_s16le",
                 "-t", f"{frames / float(fps):.6f}", raw], timeout=600)
            # 全体の音量に合わせると環境音だけが大きくなるので、本番に近い大きさのまま渡す
            run(["ffmpeg", "-v", "error", "-y", "-i", raw, "-map", "0", "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-af", "volume=8dB", out], timeout=300)
            raw.unlink()
            made.append({"scene": scene["id"], "at": hms(t), "case": f"x{speed:g}-{name}", "file": str(out), "settings": params,
                         **verify(out, frames / float(fps), sound=False)})
    return made


def estimate(scenes: list) -> dict:
    """本番にかかる時間とディスクの見込み。GPU のある PC で測った速さを元にする。"""
    fast_source = sum((s["end"] - s["first"]) / float(Fraction(s["file"]["fps"])) for s in scenes if s["kind"] == "fast")
    fast_out = sum(s["seconds"] for s in scenes if s["kind"] == "fast")
    total = sum(s["seconds"] for s in scenes)
    seconds = 60 + (fast_source / 12 + total / 3 if gpu() else fast_source * 2 + total * 4)
    return {"seconds": seconds, "bytes": (fast_out * INTERMEDIATE_MBPS + total * 45 * 2) * 1e6 / 8 + total * RATE * 4 * 3,
            "output_bytes": total * 45e6 / 8}


def _fast_clip(scene: dict, output: dict, out: Path) -> None:
    """早送りの場面を、先に間引いて中間ファイルにする。全コマを残すと、量が速さの倍になるため。"""
    src, w, h = scene["file"], output["width"], output["height"]
    start, span = scene["first"] / float(Fraction(src["fps"])), (scene["end"] - scene["first"]) / float(Fraction(src["fps"]))
    pace = f"setpts=(PTS-STARTPTS)/{scene['speed']},fps={output['fps']}"
    tail = "tpad=stop_mode=clone:stop_duration=1"
    if gpu():
        head = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
        graph = f"{pace},scale_cuda={w}:{h}:format=p010le,hwdownload,format=p010le,{tail}"
        encode = ["-c:v", "hevc_nvenc", "-preset", "p4", "-profile:v", "main10", "-b:v", f"{INTERMEDIATE_MBPS}M"]
    else:
        head, graph = [], f"{pace},scale={w}:{h},format=yuv422p10le,{tail}"
        encode = ["-c:v", "prores_ks", "-profile:v", "3"]
    run(["ffmpeg", "-v", "error", "-y", *head, "-ss", f"{start:.6f}", "-t", f"{span:.6f}", "-i", src["path"], "-map", "0:v:0", "-an", "-dn",
         "-vf", graph, *encode, "-frames:v", scene["out"], "-map_metadata", "-1", out], timeout=max(900, span * 5), nice=True)


def safe_name(title: str) -> str:
    return re.sub(r"[^\w.-]+", "_", title).strip("._") or "untitled"


def build(project: Project, out_dir=None, overwrite: bool = False, drp: bool = False, skip_short: bool = False) -> dict:
    plan, signals = project.plan(), load_signals(project)
    scenes, output = _prepare(project, plan), project.data["output"]
    cost = estimate(scenes)
    if not (skip_short and cost["seconds"] <= SHORT_JOB):
        project.require("brief", "plan", "preview", "sample")
    folder = Path(out_dir).expanduser().resolve() if out_dir else project.folder / "output"
    final = folder / f"{safe_name(plan['title'])}-draft.mp4"
    if final.exists() and not overwrite:
        raise SkillError(f"{final} がすでにあります。置き換えてよいか利用者に確かめ、よければ --overwrite を付けてください")
    info(f"本番を作ります: {len(scenes)} 場面、{hms(plan['seconds'])}。かかる時間の見込みは {hms(cost['seconds'])}")
    need_space(project.cache, cost["bytes"])
    need_space(folder, cost["output_bytes"])
    jobs, (wavs, _) = [], scene_tracks(project, scenes, signals)
    for i, (s, wav) in enumerate(zip(scenes, wavs), 1):
        video, first, end = s["file"]["path"], s["first"], s["end"]
        if s["kind"] == "fast":
            key = [fingerprint(s["file"]), s["first"], s["end"], s["speed"], s["out"], output, gpu()]
            clip = project.cached("fast", key, ".mov", lambda o, s=s: _fast_clip(s, output, o))
            video, first, end = str(clip), 0, s["out"]
        jobs.append({"id": s["id"], "video": video, "first": first, "end": end, "audio": str(wav), "out": s["out"]})
        info(f"  場面 {s['id']} の準備: 済み ({i}/{len(scenes)})")
    work = private_dir(project.cache / "render")
    for old in work.glob("master.*"):
        old.unlink()
    name = f"drs-{digest(str(project.folder))[:12]}"
    seconds = float(sum(s["out"] for s in scenes) / Fraction(output["fps"]))
    package = folder / f"{safe_name(plan['title'])}.drp" if drp else None
    if package and package.exists() and not overwrite:
        raise SkillError(f"{package} がすでにあります。置き換えてよいか利用者に確かめ、よければ --overwrite を付けてください")
    private_dir(work)
    packed = work / "project.drp"
    packed.unlink(missing_ok=True)
    with session.session():
        session.call("build", {"project": name, "scenes": jobs, "width": output["width"], "height": output["height"],
                               "frame_rate": frame_rate_name(output["fps"]), "preset": PRESET, "target_dir": str(work), "name": "master",
                               "drp": str(packed) if package else None}, timeout=300 + seconds * 4)
    rendered = [f for f in work.glob("master.*") if f.suffix in (".mov", ".mp4")]
    if len(rendered) != 1:
        raise SkillError("Resolve は成功と返しましたが、書き出したファイルが見つかりません")
    size = (output["width"], output["height"])
    sound = _audible(scenes)
    verify(rendered[0], seconds, size, sound)
    ready = work / "draft.mp4"
    master(rendered[0], ready, plan["params"]["audio"]["target_lufs"], ["-c:v", "copy"])
    checked = verify(ready, seconds, size, sound, clean=True)
    check_unchanged([s["file"] for s in scenes])
    folder.mkdir(parents=True, exist_ok=True)
    if final.exists() and not overwrite:
        raise SkillError(f"作業の間に {final} ができました。置き換えずに止まります。できた動画は {ready} にあります")
    place(ready, final)
    ready.unlink()
    if package:
        place(packed, package)
    rendered[0].unlink()
    write_json(folder / f"{safe_name(plan['title'])}-settings.json", {"plan": plan, "output": output, "result": checked})
    project.mark("draft.json", {"plan": digest(plan), "file": str(final), "size": final.stat().st_size, "mtime_ns": final.stat().st_mtime_ns})
    return {"file": str(final), **checked, "drp": str(package) if package else None}


def finish(project: Project, overwrite: bool = False) -> dict:
    """利用者が draft を最後まで確かめたあとに、draft の付かない名前にする。"""
    project.require("draft")
    record = project.record("draft")
    draft = Path(record["file"])
    if not draft.is_file() or [draft.stat().st_size, draft.stat().st_mtime_ns] != [record["size"], record["mtime_ns"]]:
        raise SkillError("同意のあとに draft のファイルが変わっています。もう一度確かめてください")
    checked = verify(draft, clean=True, sound=False)
    final = draft.with_name(draft.name.replace("-draft.mp4", ".mp4"))
    if final.exists() and not overwrite:
        raise SkillError(f"{final} がすでにあります。置き換えてよいか利用者に確かめ、よければ --overwrite を付けてください")
    draft.replace(final)
    return {"file": str(final), **checked}
