"""下見、見本、本番、完成。重い処理は、前の段階に同意があるときだけ始める。"""

import math
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

from . import blur, music, overlay, session, track
from .analyze import dsp, font, gpu, load_signals
from .editplan import check_areas
from .media import check_unchanged, fingerprint, frame_count, frame_step, last_frame, probe, scene_frames
from .ops import REGISTRY
from .params import resolve_params
from .project import RECORDS, Project, need_space
from .util import SkillError, digest, hms, info, place, private_dir, read_json, run, write_json
from .verify import verify
from .video import INTERMEDIATE_MBPS, MARGIN, handles, layer, measure_fix, motion_file, render_scene, step_of, strength, threads, warp_proxy, with_handles

RATE = 48000
AUDIBLE_DB = -55  # 最も大きい音がこれより小さければ、無音とみなす
ADJUST = 15  # 音量を合わせ直す回数の上限。山の鋭い音では少しずつしか近づかず、10 回を超えることがある
TAIL = 0.2  # 秒。dsp.OVERLAP より長くする
SHORT_JOB = 300  # 秒。これより短く終わる見込みなら、段階を分けずに実行できる
RESOLVE_NOTE = "注意: 下見と見本では、Resolve の補正の代わりに、この skill の補正で見せます。Resolve の仕上がりは本番で確かめてください"
PRESET = "H.265 Master"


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
        last, step = last_frame(source), frame_step(scene["speed"], source["fps"], fps)
        if f["end"] > last:
            keep = int((last - f["first"]) / step)
            if keep < 1:
                raise SkillError(f"場面 {scene['id']} が短すぎます")
            f |= {"out": keep, "end": f["first"] + round(keep * step)}
        out.append({**scene, "stop": scene["end"], **f, "file": source, "at": at, "seconds": float(f["out"] / Fraction(fps))})
        at += f["out"]
    return out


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
        _concat(wavs, joined)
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
    # 全体に対する指定は、場面だけの音には関わらない
    sound = {k: v for k, v in scene["params"]["audio"].items() if k != "target_lufs" and not k.startswith("music")}
    job = {
        "source": source["path"] if source["audio"] else None, "voice": signals[source["id"]]["voice_file"], "kind": scene["kind"],
        "start": scene["start"], "seconds": scene["end"] / float(Fraction(source["fps"])) - scene["start"] + TAIL,
        "samples": used_samples(scene) + math.ceil(TAIL * RATE), "params": sound,
    }
    key = [fingerprint(source), {k: v for k, v in job.items() if k not in ("source", "voice")}]
    wav = project.cached("audio", key, ".wav", lambda out: _render_audio(job, out))
    result = read_json(wav.with_suffix(".json"))
    return wav, result["events"], result["loudest"]


def _render_audio(job: dict, out: Path) -> None:
    result = dsp("render", {**job, "out": str(out)}, timeout=max(300, job["seconds"] * 2))
    write_json(out.with_name(out.name.removeprefix("part-")).with_suffix(".json"), result)


def _prepare(project: Project, plan: dict) -> list:
    check_music([(s["kind"], s["params"]["audio"]) for s in plan["scenes"]])
    fps = project.data["output"]["fps"]
    scenes = [{**s, "fps": fps} for s in compile_scenes(project, plan)]
    route, shown = track.choose(scenes, plan["highlights"])
    return [{**s, "track": route, "map": shown.get(s["id"])} for s in scenes]


def _card(project: Project, scene: dict, size: dict, signals: dict) -> dict | None:
    """場面に出す地図。出さない場面では None。"""
    return overlay.card(project, scene, scene["track"], scene["map"], size, signals[scene["source"]]["proxy"]) if scene.get("map") else None


def map_table(scenes: list, cards: list) -> dict | None:
    """地図を出した場面と、動画の説明に書く出典。"""
    rows = [{"scene": s["id"], "place": c["place"], "seconds": round(c["seconds"], 1)} for s, c in zip(scenes, cards) if c]
    return {"scenes": rows, "credit": track.MAPS[track.SOURCE]["credit"]} if rows else None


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
    need_space(project.cache, plan["seconds"] * (3 * 2.5e6 / 8 + RATE * 4 * 4))
    need_space(project.folder, plan["seconds"] * 2.5e6 / 8)
    tracks = scene_tracks(project, scenes, signals)
    wavs, others = tracks["wavs"], tracks["events"]
    wide, fixes = _fixes(project, plan, scenes, signals)
    with ThreadPoolExecutor(max(1, threads() // 3)) as pool:
        stable = list(pool.map(lambda three: _stable_proxy(project, *three, signals), zip(scenes, wide, fixes)))
    cards = []
    for s, wav, fix, steady in zip(scenes, wavs, fixes, stable):
        proxy = signals[s["source"]]["proxy"]
        start = seek = s["first"] / float(Fraction(s["file"]["fps"]))
        if steady:
            proxy, seek = str(steady), 0.0
        size = project.data["output"]
        width, height = 960, round(size["height"] * 960 / size["width"] / 2) * 2
        graph = (f"{_labels(project, s, start)},setpts=(PTS-STARTPTS)/{s['speed']},fps={s['fps']},tpad=stop_mode=clone:stop_duration=1,"
                 f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:-1:-1,setsar=1")
        span = (s["end"] - s["first"]) / float(Fraction(s["file"]["fps"]))
        encode = ["-c:v", "h264_nvenc", "-preset", "p2", "-b:v", "2M"] if gpu() else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "26"]
        shown = _card(project, s, {"width": width, "height": height}, signals)
        cards.append(shown)
        extra, over = layer(shown) if shown else ([], "")
        draw = ["-filter_complex", f"[0:v]{graph}[v];[2:v]{over}", "-map", "[o]"] if shown else ["-map", "0:v:0", "-vf", graph]
        key = [fingerprint(s["file"]), graph, s["out"], wav.name, Path(fix["file"]).name if fix else None, [Path(shown["file"]).name, over] if shown else None]
        parts.append(project.cached("preview", key, ".mkv", lambda out: run(
            ["ffmpeg", "-v", "error", "-y", "-ss", f"{seek:.6f}", "-t", f"{span:.6f}", "-i", proxy, "-i", wav, *extra, *draw, "-map", "1:a:0",
             *encode, "-pix_fmt", "yuv420p", "-g", "30", "-frames:v", s["out"], "-c:a", "pcm_s16le", "-t", f"{s['seconds']:.6f}", out], timeout=1800, nice=True)))
    joined = project.cache / "preview-joined.mkv"
    _concat(parts, joined)
    out = project.folder / "preview.mp4"
    ready = project.cache / "preview-ready.mp4"
    master(joined, ready, None, ["-c:v", "copy"])
    joined.unlink()
    total = sum(s["seconds"] for s in scenes)
    checked = verify(ready, seconds=total, sound=tracks["audible"], track=True)
    place(ready, out)
    ready.unlink()
    project.mark("preview.json", {"plan": digest(plan), "file": str(out)})
    write_json(project.folder / "other_voices.json", others)
    return {"file": str(out), **checked, "scenes": len(scenes), "stabilized": stable_table(scenes, fixes), "music": tracks["music"], "other_voices": others,
            "blurred": False, "map": map_table(scenes, cards)}


def _stable_proxy(project: Project, scene: dict, wide: dict, fix: dict | None, signals: dict) -> Path | None:
    if not fix:
        return None
    proxy = signals[scene["source"]]["proxy"]
    shape = probe(Path(proxy))
    return warp_proxy(project, scene, proxy, shape["width"], shape["height"], fix, scene["first"] - wide["first"])


def widened(plan: dict, scene: dict) -> tuple:
    """つなぎの重ね合わせの分だけ前後に広げた場面と、前後のコマ数。"""
    # 頭と終わりのつなぎが重ならないように、場面の長さの半分までにする
    lap = min(round(plan["params"]["condense"]["dissolve_seconds"] * float(Fraction(scene["fps"])) / 2), scene["out"] // 2)
    before, after = handles(scene, lap)
    return with_handles(scene, before, after), before, after


def _fixes(project: Project, plan: dict, scenes: list, signals: dict) -> tuple:
    """つなぎの分を含む場面と、その揺れの補正。下見、見本、本番で同じ範囲を測り、同じ拡大率にする。"""
    wide = [widened(plan, s)[0] for s in scenes]
    if any(s["params"]["stabilize"]["method"] == "resolve" for s in scenes):
        info(RESOLVE_NOTE)
    # 測るのは CPU の仕事なので、並べて進める
    with ThreadPoolExecutor(threads()) as pool:
        return wide, list(pool.map(lambda s: measure_fix(project, s, signals[s["source"]]["proxy"]), wide))


def _hidden(project: Project, scenes: list, wide: list, signals: dict) -> list:
    """つなぎの分を含む場面ごとの、ぼかす範囲。"""
    todo = [w for w in wide if blur.wanted(w)]
    if not todo:
        return [None] * len(scenes)
    with ThreadPoolExecutor(threads()) as pool:
        motions = list(pool.map(lambda w: motion_file(project, w, signals[w["source"]]["proxy"]), todo))
    found = iter(blur.hide_all(project, todo, motions))
    return [next(found) if blur.wanted(w) else None for w in wide]


def stable_table(scenes: list, fixes: list) -> list:
    """補正した場面の、1 コマごとの回転 (度) の補正前と補正後。"""
    return [{"scene": s["id"], "method": f["method"], "zoom": f["zoom"], "roll_before": f["before"],
             "roll_after": f["after"] if f["method"] == "auto" else None} for s, f in zip(scenes, fixes) if f]


def _concat(parts: list, out: Path) -> None:
    listing = out.with_suffix(".txt")
    listing.write_text("".join("file '" + str(p).replace("'", "'\\''") + "'\n" for p in parts), encoding="utf-8")
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", listing, "-c", "copy", out], timeout=3600)
    listing.unlink()


def look(project: Project, out: Path, at=None, time=None, count: int = 4, every: float = 0.5) -> dict:
    """ぼかす場所を決めるための、目盛り付きの画像。at は (場面, 素材の時刻)、time は完成品の時刻。"""
    plan = project.plan()
    scenes = _prepare(project, plan)
    if time is not None:
        scene, t = blur.at_output(scenes, time)
    else:
        scene, t = next((s for s in scenes if s["id"] == at[0]), None), at[1]
        if not scene or not scene["start"] <= t <= scene["stop"]:
            raise SkillError(f"場面 {at[0]} に、素材の時刻 {hms(t)} はありません")
    return blur.look(project, scene, widened(plan, scene)[0], t, count, every, out)


def pick_samples(scenes: list, signals: dict, count: int = 2, length: int = 15, crowd=()) -> list:
    """処理の良し悪しが出やすい所を選ぶ。声と動きがともにある所、最も揺れる所、人が多く写る所。"""
    talk, shake = [], []
    for s in scenes:
        sig, a, b = signals[s["source"]], math.ceil(s["start"]), int(s["end"] / float(Fraction(s["file"]["fps"])))
        for t in range(a, max(a + 1, b - length), 5):
            voice = sum(sig["voice"][t:t + length]) / length
            motion = sum(sig["motion"][t:t + length]) / length
            if s["kind"] == "normal":
                # 会話の合間に息や足音が入る所
                talk.append((min(voice, 1 - voice) * (1 + motion / 20), s["id"], t))
            if s["params"]["stabilize"]["method"] != "off":
                shake.append((motion, s["id"], t))
    chosen = []
    for found, limit in ((talk, count), (shake, 1), (crowd, 2)):
        added = 0
        for score, sid, t in sorted(found, reverse=True):
            if added < limit and score > 0 and all(sid != c[0] for c in chosen):
                chosen.append((sid, t))
                added += 1
    return chosen


def sample_frames(scene: dict, t: float, speed: float, length: int) -> int:
    """見本のコマ数。早送りは速さを比べるものなので、場面の外でも、素材の終わりまで使う。"""
    src, fps = scene["file"], Fraction(scene["fps"])
    if scene["kind"] == "fast":
        return int(min(length, (src["duration"] - t) / speed - 0.1) * fps)
    return int(min(length, scene["end"] / float(Fraction(src["fps"])) - t) * fps)


def sample(project: Project, at=None, variants=None, length: int = 15, speeds=None) -> dict:
    """本番の画質で、処理の前と後、設定を変えた案を並べる。早送りの場面では、速さと音の案を並べる。"""
    project.require("brief", "plan", "preview")
    plan, signals = project.plan(), load_signals(project)
    scenes = {s["id"]: s for s in _prepare(project, plan)}
    folder, made = private_dir(project.folder / "samples"), []
    places = at or pick_samples(list(scenes.values()), signals, length=length, crowd=blur.crowded(project, list(scenes.values()), length))
    mapped = [s for s in scenes.values() if s["map"]]
    if not at and mapped and not {s["id"] for s in mapped} & {sid for sid, _ in places}:
        places.append((mapped[0]["id"], mapped[0]["start"]))  # 地図の大きさと位置も、見本で確かめてもらう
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
            _check_variant(change)
            changed = resolve_params(REGISTRY, s["params"], change)
            _check_map(s, change, changed)
            check_music([(s["kind"], changed["audio"])])
            check_areas(f"場面 {sid} の案", changed, s["start"], s["stop"])
    if any(scenes[sid]["params"]["stabilize"]["method"] == "resolve" for sid, _ in places):
        info(RESOLVE_NOTE)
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
    # 音量は全体で決めるので、見本でも同じ値を使う
    balance = scene_tracks(project, list(scenes.values()), signals)["balance"]
    try:
        for sid, t in places:
            for speed in speeds or [scenes[sid]["speed"]]:
                _sample_place(project, plan, scenes[sid], t, speed, signals, variants or [], length, folder, made, balance)
    except BaseException:
        # 記録に残らない見本があると、次の聞き比べに古いものが混ざる
        for m in made:
            Path(m["file"]).unlink(missing_ok=True)
        raise
    project.mark("samples.json", {"plan": digest(plan), "file": str(folder), "samples": made})
    return {"samples": made}


def _check_variant(change: dict) -> None:
    """見本の映像や音に表れない指定は、違いが無いと誤って判断されないように断る。"""
    if set(change) - {"audio", "stabilize", "blur", "map"}:
        raise SkillError("見本の案で比べられるのは audio、stabilize、blur、map だけです。早送りの速さは --speed で比べてください")
    if {"target_lufs", "music", "music_fade"} & set(change.get("audio", {})):
        raise SkillError("audio の target_lufs、music、music_fade は全体で決まるので、見本では比べられません。構成案を変えて、下見で確かめてください")
    if {"track", "every_km"} & set(change.get("map", {})):
        raise SkillError("map の track と every_km は全体で決まるので、見本では比べられません。構成案を変えて、下見で確かめてください")
    if change.get("stabilize", {}).get("method") == "resolve":
        raise SkillError("Resolve の補正は、見本では作れません。構成案で stabilize.method を resolve にし、本番の draft で確かめてください")


def _check_map(scene: dict, change: dict, changed: dict) -> None:
    """地図の案のうち、その場面では違いが出ないものを断る。"""
    if not change.get("map"):
        return
    wanted = change["map"].get("show")
    if wanted == "auto":
        raise SkillError("map.show の auto は全体で決まるので、見本では比べられません。構成案を変えて、下見で確かめてください")
    seen = bool(scene["map"] or wanted == "on")
    if seen and wanted != "off":
        # 位置が分からない所や、案で隠れる所では、ここで理由を知らせて止まる
        seen = bool(track.choose([{**scene, "params": {**changed, "map": {**changed["map"], "show": "on"}}}])[1])
    if not seen:
        raise SkillError(f"場面 {scene['id']} には地図が出ないので、地図の案を比べられません。`--at` で、地図の出る場面を指定してください")


def _sample_place(project: Project, plan: dict, scene: dict, t: float, speed: float, signals: dict, variants: list, length: int, folder: Path, made: list,
                  balance: dict) -> None:
    """1 か所の見本を、処理の前、後、設定を変えた案の順に作る。"""
    source, fps, fast = scene["file"], Fraction(scene["fps"]), scene["kind"] == "fast"
    frames = sample_frames(scene, t, speed, length)
    first = round(Fraction(t).limit_denominator(100000) * Fraction(source["fps"]))
    clip = {**scene, "speed": speed, "start": t, "out": frames, "first": first}
    clip["end"] = first + max(1, round(frames * step_of(clip)))
    now = scene["params"]
    before = {**now, "stabilize": {**now["stabilize"], "method": "off"}, "blur": {**now["blur"], "target": "off", "add": []},
              "map": {**now["map"], "show": "off"}}
    if not fast:
        before["audio"] = {**now["audio"], "normal": "original", "mute": [], "music": None, "music_under_db": music.OFF}
    if now["stabilize"]["method"] == "resolve":
        now = {**now, "stabilize": {**now["stabilize"], "method": "auto"}}
    cases = {"before": before, "after": now} | {f"variant{i}": resolve_params(REGISTRY, now, v) for i, v in enumerate(variants, 1)}
    inside = speed == scene["speed"] and clip["end"] <= scene["end"]
    seconds = frames / float(fps)
    for name, params in cases.items():
        # 本番と同じ拡大率になるように、場面の全体で測った補正から、見本の分を使う
        whole = {**(widened(plan, scene)[0] if inside else clip), "params": params}
        fix = measure_fix(project, whole, signals[scene["source"]]["proxy"])
        proxy, shift = signals[scene["source"]]["proxy"], first - whole["first"]
        shown = {**clip, "params": params}
        hide = None
        if blur.wanted(shown):
            # 早送りの見本は場面の外まで使うことがある。場所の指定は場面の全体で決めるので、両方が入る範囲の動きを測る
            span = {**whole, "end": max(whole["end"], clip["end"])}
            if not inside and params["blur"]["add"]:
                wide = widened(plan, scene)[0]
                span = {**wide, "speed": speed, "params": params, "end": max(wide["end"], clip["end"])}
            hide = blur.hidden(project, shown, motion_file(project, span, proxy), span)
        picture = render_scene(project, clip, project.data["output"], fix, offset=shift, mbps=40, share=True, hide=hide,
                               card=_sample_card(project, shown, seconds, signals))
        [wav] = scene_tracks(project, [{**clip, "params": params}], signals, balance)["wavs"]
        label = f"x{speed:g}-{name}" if fast else name
        out, raw = folder / f"scene{scene['id']:03d}-{int(t):05d}s-{label}.mp4", project.cache / "sample-joined.mkv"
        made.append({"scene": scene["id"], "at": hms(t), "case": label, "file": str(out), "settings": {k: params[k] for k in ("audio", "stabilize", "blur", "map")},
                     "stabilized": stable_table([scene], [fix]), "blurred": blur.table([shown], [hide])})
        run(["ffmpeg", "-v", "error", "-y", "-i", picture, "-i", wav, "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", "-t", f"{seconds:.6f}", raw], timeout=300)
        if fast or name != "before":
            # もう一度大きくすると、曲や環境音だけが大きくなり、本番とのつり合いが変わる
            run(["ffmpeg", "-v", "error", "-y", "-i", raw, "-map", "0", "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", out], timeout=300)
        else:
            # 音量が違うと、大きい方が良く聞こえて判断を誤るので、同じ所の処理の後の音量にそろえる
            [after] = scene_tracks(project, [{**clip, "params": now}], signals, balance)["wavs"]
            level = music.loudness(after)
            master(raw, out, level if math.isfinite(level) else params["audio"]["target_lufs"], ["-c:v", "copy"])
        raw.unlink()
        made[-1] |= verify(out, seconds, sound=False)


def _sample_card(project: Project, scene: dict, seconds: float, signals: dict) -> dict | None:
    """見本の地図。どの隅に、どう出るかを確かめるため、地図を出す場面では、見本の始めから出す。"""
    p = scene["params"]["map"]
    if not scene.get("track") or p["show"] == "off" or not (scene["map"] or p["show"] == "on"):
        return None
    return _card(project, {**scene, "seconds": seconds, "map": min(p["seconds"], seconds)}, project.data["output"], signals)


def estimate(scenes: list) -> dict:
    """本番にかかる時間とディスクの見込み。GPU のある PC で測った速さを元にする。

    揺れは測るまで分からないので、補正を行う設定なら、すべての場面を補正するものとして見積もる。
    """
    seconds, video = 60.0, 0.0
    for s in scenes:
        source = (s["end"] - s["first"]) / float(Fraction(s["file"]["fps"]))
        blurred, method = blur.wanted(s), s["params"]["stabilize"]["method"]
        # 揺れは、滑らかにする幅に合わせて、場面の前後も測る
        around = 2 * MARGIN * strength(s)["smooth_seconds"] * s["speed"] if method != "off" or blurred else 0
        warp = method == "auto" or blurred
        rendered = warp or s["kind"] == "fast" or bool(s.get("map"))
        seconds += blur.look_seconds(s) / (1.5 if blur.on_gpu() else 1) + around / 8 + job_seconds(source, s["seconds"], method != "off" or blurred, warp, rendered)
        video += s["seconds"] * INTERMEDIATE_MBPS if rendered else 0
    total = sum(s["seconds"] for s in scenes)
    return {"seconds": seconds, "bytes": (video * 2 + total * 45 * 2) * 1e6 / 8 + total * RATE * 4 * 3, "output_bytes": total * 45e6 / 8}


def job_seconds(source: float, out: float, measured: bool, warp: bool, rendered: bool) -> float:
    """source 秒の素材を out 秒にする時間。測定、中間ファイル、Resolve での書き出しの合計。"""
    if gpu():
        return (source / 8 if measured else 0) + (out * 1.2 if warp else source / 12 if rendered else 0) + out / 3
    return (source / 8 if measured else 0) + (source * 2 if rendered else 0) + (out * 3 if warp else 0) + out * 4


def join_scenes(project: Project, jobs: list) -> tuple:
    """中間ファイルを、画質を変えずに 1 本につなぐ。戻り値は (並べ方の指示, つないだファイル)。

    Resolve は、素材のファイルの数だけ GPU のメモリーを使う。場面ごとに分けて渡すと、8 GB の GPU では、4K の 13 場面で足りなくなった。
    """
    folder = project.cache / "scene"
    parts = [j for j in jobs if Path(j["video"]).parent == folder]
    files = list(dict.fromkeys(j["video"] for j in parts))
    if len(files) < 2:
        return jobs, None
    counts = [frame_count(Path(f)) for f in files]
    whole = project.cached("joined", [Path(f).name for f in files], ".mov", lambda out: _concat(files, out))
    if frame_count(whole) != sum(counts):
        raise SkillError(f"中間ファイルをつなぐと、コマの数が変わりました: {sum(counts)} が {frame_count(whole)} になりました")
    starts = {f: sum(counts[:i]) for i, f in enumerate(files)}
    moved = lambda j: {**j, "video": str(whole), "first": j["first"] + starts[j["video"]], "end": j["end"] + starts[j["video"]]}
    return [moved(j) if j["video"] in starts else j for j in jobs], whole


def safe_name(title: str) -> str:
    return re.sub(r"[^\w.-]+", "_", title).strip("._") or "untitled"


def build(project: Project, out_dir=None, overwrite: bool = False, drp: bool = False, single: bool = False,
          review: Path | None = None) -> dict:
    """single は、1 本の動画を短くする単独の実行。段階ごとの同意は求めない。長いものは、始める前に cli.py が断る。"""
    plan, signals = project.plan(), load_signals(project)
    scenes, output = _prepare(project, plan), project.data["output"]
    cost = estimate(scenes)
    if not single:
        project.require("brief", "plan", "preview", "sample")
    folder = Path(out_dir).expanduser().resolve() if out_dir else project.folder / "output"
    final = folder / f"{safe_name(plan['title'])}-draft.mp4"
    if final.exists() and not overwrite:
        raise SkillError(f"{final} がすでにあります。置き換えてよいか利用者に確かめ、よければ --overwrite を付けてください")
    info(f"本番を作ります: {len(scenes)} 場面、{hms(plan['seconds'])}。かかる時間の見込みは {hms(cost['seconds'])}")
    need_space(project.cache, cost["bytes"])
    need_space(folder, cost["output_bytes"])
    tracks = scene_tracks(project, scenes, signals)
    jobs, wavs, sound = [], tracks["wavs"], tracks["audible"]
    spare = [widened(plan, s)[1:] for s in scenes]
    wide, fixes = _fixes(project, plan, scenes, signals)
    hides = _hidden(project, scenes, wide, signals)
    cards = [_card(project, s, output, signals) for s in scenes]
    for i, (s, whole, wav, (before, after), fix, hide, shown) in enumerate(zip(scenes, wide, wavs, spare, fixes, hides, cards), 1):
        video, first, end = s["file"]["path"], s["first"], s["end"]
        if s["kind"] == "fast" or fix and fix["method"] == "auto" or hide and hide["any"] or shown:
            video, first = str(render_scene(project, whole, output, fix, hide=hide, card=shown, lead=before / float(Fraction(s["fps"])))), before
            end = first + s["out"]
        # 隣り合う 2 つの場面の両方に余りがあるときだけ重ねる
        room = min(after, spare[i][0]) if i < len(scenes) else 0
        jobs.append({"id": s["id"], "video": video, "first": first, "end": end, "audio": str(wav), "out": s["out"], "dissolve": room * 2,
                     "stabilize": bool(fix and fix["method"] == "resolve")})
        info(f"  場面 {s['id']} の準備: 済み ({i}/{len(scenes)})")
    jobs, joined = join_scenes(project, jobs)
    work = private_dir(project.cache / "render")
    for old in work.glob("master.*"):
        old.unlink()
    name = f"drs-{digest(str(project.folder))[:12]}"
    seconds = float(sum(s["out"] for s in scenes) / Fraction(output["fps"]))
    package = folder / f"{safe_name(plan['title'])}.drp" if drp else None
    if package and package.exists() and not overwrite:
        raise SkillError(f"{package} がすでにあります。置き換えてよいか利用者に確かめ、よければ --overwrite を付けてください")
    # 渡したプロジェクトは、つないだファイルを使い続ける。あとの実行が同じファイルを使い回しても消さないように、印を残す
    mark = joined and joined.with_suffix(".in-drp")
    if mark and package:
        mark.touch()
    private_dir(work)
    packed = work / "project.drp"
    packed.unlink(missing_ok=True)
    with session.session(), _explained(single):
        done = session.call("build", {"project": name, "scenes": jobs, "width": output["width"], "height": output["height"],
                               "frame_rate": frame_rate_name(output["fps"]), "preset": PRESET, "target_dir": str(work), "name": "master",
                               "drp": str(packed) if package else None}, timeout=300 + seconds * 4)
    rendered = [f for f in work.glob("master.*") if f.suffix in (".mov", ".mp4")]
    if len(rendered) != 1:
        raise SkillError("Resolve は成功と返しましたが、書き出したファイルが見つかりません")
    size = (output["width"], output["height"])
    verify(rendered[0], seconds, size, sound, track=True)
    ready = work / "draft.mp4"
    master(rendered[0], ready, None, ["-c:v", "copy"])
    checked = verify(ready, seconds, size, sound, clean=True, track=True)
    check_unchanged([s["file"] for s in scenes])
    folder.mkdir(parents=True, exist_ok=True)
    if final.exists() and not overwrite:
        raise SkillError(f"作業の間に {final} ができました。置き換えずに止まります。できた動画は {ready} にあります")
    place(ready, final)
    ready.unlink()
    if package:
        place(packed, package)
    rendered[0].unlink()
    if joined and not mark.exists():
        joined.unlink()  # 場面ごとの中間ファイルから、すぐに作り直せる
    stable = stable_table(scenes, fixes)
    write_json(folder / f"{safe_name(plan['title'])}-settings.json", {"plan": plan, "output": output, "result": checked, "stabilized": stable, "music": tracks["music"],
                                                                      "blurred": blur.table(scenes, hides), "map": map_table(scenes, cards)})
    checks = None
    if any(hides):
        info("見落としを確かめるための一覧を作ります")
        blur.remember(project, wide, hides)
        checks = blur.review(project, final, review or project.folder / "review", scenes, wide, hides)
    project.mark("draft.json", {"plan": digest(plan), "file": str(final), "size": final.stat().st_size, "mtime_ns": final.stat().st_mtime_ns})
    return {"file": str(final), **checked, "stabilized": stable, "blurred": blur.table(scenes, hides), "review": checks, "map": map_table(scenes, cards), "music": tracks["music"],
            "dissolves": done.get("dissolves"),
            "dissolves_planned": sum(j["dissolve"] > 0 for j in jobs), "drp": str(package) if package else None}


@contextmanager
def _explained(single: bool):
    """Resolve の書き出しの失敗に、試すことを添える。単独の実行では、中間ファイルを消すので続きからは作れない。"""
    try:
        yield
    except SkillError as e:
        if "Render Failed" not in str(e):
            raise
        again = "単独の実行の中間ファイルは消えるので、同じコマンドを最初からやり直してください。" if single else \
            "中間ファイルは残っているので、もう一度 `build` を実行すると、書き出しから続けられます。"
        raise SkillError(f"{e}\n{again}"
                         "4K の書き出しは GPU のメモリーを 4 GB 以上使います。足りないおそれがあれば、ほかに GPU を使うものを終了してから試してください") from e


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
