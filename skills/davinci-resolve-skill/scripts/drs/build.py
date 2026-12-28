"""本番と完成。同意のある構成案を Resolve で書き出し、確かめてから渡す。"""

import re
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

from . import blur, session
from .analyze import load_signals
from .estimate import estimate
from .media import check_unchanged, frame_count
from .project import Project, need_space
from .scenes import all_fixes, all_hidden, map_table, prepare, scene_card, stable_table, widened
from .sound import master, scene_tracks
from .util import SkillError, digest, hms, info, place, private_dir, write_json
from .verify import verify
from .video import concat, render_scene

PRESET = "H.265 Master"


def frame_rate_name(fps: str) -> str:
    """29.97 のような、Resolve の設定で使う表記にする。"""
    value = Fraction(fps)
    return str(value.numerator) if value.denominator == 1 else f"{float(value):.3f}".rstrip("0") if value < 24 else f"{float(value):.2f}"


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
    whole = project.cached("joined", [Path(f).name for f in files], ".mov", lambda out: concat(files, out))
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
    scenes, output = prepare(project, plan), project.data["output"]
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
    wide, fixes = all_fixes(project, plan, scenes, signals)
    hides = all_hidden(project, scenes, wide, signals)
    cards = [scene_card(project, s, output, signals) for s in scenes]
    for i, (s, whole, wav, (before, after), fix, hide, shown) in enumerate(zip(scenes, wide, wavs, spare, fixes, hides, cards), 1):
        video, first, end = s["file"]["path"], s["first"], s["end_frame"]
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
