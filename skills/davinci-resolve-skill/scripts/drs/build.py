"""下見、見本、本番、完成。重い処理は、前の段階に同意があるときだけ始める。"""

import json
import math
import re
import shutil
from fractions import Fraction
from pathlib import Path

from . import session
from .analyze import dsp, font, gpu, load_signals, proxy_height
from .media import check_unchanged, fingerprint, probe, scene_frames
from .project import Project, need_space
from .util import SkillError, digest, hms, info, private_dir, read_json, run, write_json
from .verify import verify

RATE = 48000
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


def scene_audio(project: Project, scene: dict, signals: dict, params: dict | None = None) -> tuple:
    """場面の音声を作る。戻り値は (WAV, 見つけた他人の声の候補)。"""
    source, p = scene["file"], params or scene["params"]["audio"]
    sound = {k: v for k, v in p.items() if k != "target_lufs"}
    music = Path(p["music"]).expanduser() if p["music"] else None
    if music and not music.is_file():
        raise SkillError(f"音楽のファイルがありません: {music}")
    job = {
        "source": source["path"] if source["audio"] else None, "voice": signals[source["id"]]["voice_file"], "kind": scene["kind"],
        "start": scene["start"], "seconds": scene["end"] / float(Fraction(source["fps"])) - scene["start"],
        # Resolve が端のコマで止まらないように、1 コマ分長く作る
        "samples": math.ceil((scene["out"] + 1) / Fraction(scene["fps"]) * RATE), "params": sound,
        "offset": scene["at"] / float(Fraction(scene["fps"])) if music else 0,
    }
    key = [fingerprint(source), {k: v for k, v in job.items() if k not in ("source", "voice")}, [music.stat().st_size, music.stat().st_mtime_ns] if music else None]
    wav = project.cached("audio", key, ".wav", lambda out: _render_audio(job, out))
    return wav, read_json(wav.with_suffix(".json"))["events"]


def _render_audio(job: dict, out: Path) -> None:
    result = dsp("render", {**job, "out": str(out)}, timeout=max(300, job["seconds"] * 2))
    write_json(out.with_name(out.name.removeprefix("part-")).with_suffix(".json"), result)


def _prepare(project: Project, plan: dict) -> list:
    fps = project.data["output"]["fps"]
    return [{**s, "fps": fps} for s in compile_scenes(project, plan)]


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
    scenes, others, parts = _prepare(project, plan), [], []
    info(f"下見を作ります: {len(scenes)} 場面、{hms(plan['seconds'])}")
    for s in scenes:
        wav, events = scene_audio(project, s, signals)
        others += [{"scene": s["id"], **e} for e in events]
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
    master(joined, out, plan["params"]["audio"]["target_lufs"], ["-c:v", "copy"])
    joined.unlink()
    total = sum(s["seconds"] for s in scenes)
    checked = verify(out, seconds=total)
    project.mark("preview.json", {"plan": digest(plan), "file": str(out)})
    write_json(project.folder / "other_voices.json", others)
    return {"file": str(out), **checked, "scenes": len(scenes), "other_voices": others}


def _concat(parts: list, out: Path) -> None:
    listing = out.with_suffix(".txt")
    listing.write_text("".join("file '" + str(p).replace("'", "'\\''") + "'\n" for p in parts), encoding="utf-8")
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", listing, "-c", "copy", out], timeout=3600)
    listing.unlink()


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


def sample(project: Project, at=None, variants=None, length: int = 15) -> dict:
    """本番の画質で、処理の前と後、設定を変えた案を並べる。"""
    from .ops import REGISTRY
    from .params import resolve_params

    project.require("brief", "plan", "preview")
    plan, signals = project.plan(), load_signals(project)
    scenes = {s["id"]: s for s in _prepare(project, plan)}
    folder, made = private_dir(project.folder / "samples"), []
    for old in folder.glob("*.mp4"):
        old.unlink()
    places = at or pick_samples(list(scenes.values()), signals, length=length)
    if not places:
        raise SkillError("見本に向く場面を選べません。--at 場面:時刻 で指定してください")
    for sid, t in places:
        if sid not in scenes or scenes[sid]["kind"] != "normal":
            raise SkillError(f"場面 {sid} は等速の場面ではありません")
        s = scenes[sid]
        src, fps = s["file"], Fraction(s["fps"])
        end = s["end"] / float(Fraction(src["fps"]))
        if not s["start"] <= t < end:
            raise SkillError(f"{hms(t)} は場面 {sid} の外です")
        frames = int(min(length, end - t) * fps)
        clip = {**s, "start": t, "end": round((t + frames / float(fps)) * float(Fraction(src["fps"]))), "out": frames}
        cases = {"before": {**s["params"]["audio"], "normal": "original"}, "after": s["params"]["audio"]}
        for i, change in enumerate(variants or [], 1):
            layer = {k: v for k, v in change.items()}
            cases[f"variant{i}"] = resolve_params(REGISTRY, s["params"], layer)["audio"]
        if gpu():
            head, encode = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"], ["-c:v", "hevc_nvenc", "-preset", "p4", "-b:v", "40M"]
        else:
            head, encode = [], ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"]
        # 4K の変換は重いので場所ごとに 1 度だけ行い、案ごとに音声を差し替える
        picture = project.cached("sample", [fingerprint(src), t, frames, gpu()], ".mkv", lambda o: run(
            ["ffmpeg", "-v", "error", "-y", *head, "-ss", f"{t:.6f}", "-i", src["path"], "-map", "0:v:0", "-an", "-vf", f"fps={s['fps']}",
             *encode, "-frames:v", frames, o], timeout=600, nice=True))
        for name, params in cases.items():
            wav, _ = scene_audio(project, clip, signals, params)
            out = folder / f"scene{sid:03d}-{int(t):05d}s-{name}.mp4"
            raw = project.cache / "sample-joined.mkv"
            run(["ffmpeg", "-v", "error", "-y", "-i", picture, "-i", wav, "-map", "0:v:0", "-map", "1:a:0", "-c", "copy",
                 "-t", f"{frames / float(fps):.6f}", raw], timeout=300)
            master(raw, out, params["target_lufs"], ["-c:v", "copy"])
            made.append({"scene": sid, "at": hms(t), "case": name, "file": str(out), "settings": params, **verify(out, frames / float(fps), sound=False)})
            raw.unlink()
    project.mark("samples.json", {"plan": digest(plan), "file": str(folder), "samples": made})
    return {"samples": made}


def estimate(scenes: list) -> dict:
    """本番にかかる時間とディスクの見込み。GPU のある PC で測った速さを元にする。"""
    fast_source = sum((s["end"] - s["first"]) / float(Fraction(s["file"]["fps"])) for s in scenes if s["kind"] == "fast")
    fast_out = sum(s["seconds"] for s in scenes if s["kind"] == "fast")
    total = sum(s["seconds"] for s in scenes)
    seconds = 60 + (fast_source / 12 + total / 3 if gpu() else fast_source * 2 + total * 4)
    return {"seconds": seconds, "bytes": (fast_out * INTERMEDIATE_MBPS + total * 45 * 2) * 1e6 / 8 + total * RATE * 4}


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
    jobs = []
    for i, s in enumerate(scenes, 1):
        wav, _ = scene_audio(project, s, signals)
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
    package = private_dir(folder) / f"{safe_name(plan['title'])}.drp" if drp else None
    with session.session():
        session.call("build", {"project": name, "scenes": jobs, "width": output["width"], "height": output["height"],
                               "frame_rate": frame_rate_name(output["fps"]), "preset": PRESET, "target_dir": str(work), "name": "master",
                               "drp": str(package) if package else None}, timeout=300 + seconds * 4)
    rendered = [f for f in work.glob("master.*") if f.suffix in (".mov", ".mp4")]
    if len(rendered) != 1:
        raise SkillError("Resolve は成功と返しましたが、書き出したファイルが見つかりません")
    size = (output["width"], output["height"])
    sound = any((s["params"]["audio"]["normal"] if s["kind"] == "normal" else s["params"]["audio"]["fast"]) != "mute" and s["file"]["audio"] for s in scenes)
    verify(rendered[0], seconds, size, sound)
    ready = work / "draft.mp4"
    master(rendered[0], ready, plan["params"]["audio"]["target_lufs"], ["-c:v", "copy"])
    checked = verify(ready, seconds, size, sound, clean=True)
    check_unchanged([s["file"] for s in scenes])
    folder.mkdir(parents=True, exist_ok=True)
    if final.exists() and not overwrite:
        raise SkillError(f"作業の間に {final} ができました。置き換えずに止まります。できた動画は {ready} にあります")
    shutil.move(ready, final)
    rendered[0].unlink()
    write_json(folder / f"{safe_name(plan['title'])}-settings.json", {"plan": plan, "output": output, "result": checked})
    project.mark("draft.json", {"plan": digest(plan), "file": str(final), "size": final.stat().st_size, "mtime_ns": final.stat().st_mtime_ns})
    return {"file": str(final), **checked, "drp": str(package) if package else None}


def finish(project: Project, overwrite: bool = False) -> dict:
    """利用者が draft を最後まで確かめたあとに、draft の付かない名前にする。"""
    project.require("draft")
    draft = Path(read_json(project.cache / "draft.json")["file"])
    record = read_json(project.cache / "draft.json")
    if not draft.is_file() or [draft.stat().st_size, draft.stat().st_mtime_ns] != [record["size"], record["mtime_ns"]]:
        raise SkillError("同意のあとに draft のファイルが変わっています。もう一度確かめてください")
    checked = verify(draft, clean=True, sound=False)
    final = draft.with_name(draft.name.replace("-draft.mp4", ".mp4"))
    if final.exists() and not overwrite:
        raise SkillError(f"{final} がすでにあります。置き換えてよいか利用者に確かめ、よければ --overwrite を付けてください")
    draft.replace(final)
    return {"file": str(final), **checked}
