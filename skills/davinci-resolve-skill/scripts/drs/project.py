"""作業フォルダー、段階ごとの同意、中間成果物の使い回し。"""

import shutil
import threading
from datetime import datetime
from pathlib import Path

from . import __version__, music
from .editplan import check_brief, check_plan, empty_brief, highlights
from .media import check_unchanged, fingerprint, scan
from .util import SkillError, cache_root, digest, info, private_dir, read_json, write_json

STAGES = {
    "brief": "要望書",
    "plan": "構成案",
    "preview": "下見",
    "sample": "見本",
    "draft": "本番の draft",
}

_guard, _locks = threading.Lock(), {}
# 中間ファイルの作り方の版。中身や処理を変えたら数を増やし、前の版のものを使わないようにする
PIPELINE = 13
RECORDS = {"preview": "preview.json", "sample": "samples.json", "draft": "draft.json"}


class Project:
    """利用者が選んだ作業フォルダー。小さい指示と記録はここに、大きい中間ファイルは cache に置く。"""

    def __init__(self, folder):
        self.folder = Path(folder).expanduser().resolve()
        self.cache = cache_root() / "work" / digest(str(self.folder))[:16]

    # 素材
    def create(self, paths, profile: str) -> dict:
        if (self.folder / "project.json").exists():
            raise SkillError(f"{self.folder} には、もう project.json があります。別のフォルダーを指定してください")
        if self.folder.exists() and (not self.folder.is_dir() or any(self.folder.iterdir())):
            raise SkillError(f"{self.folder} は空ではありません。中のファイルを置き換えないように、新しいフォルダーを指定してください")
        found = scan(paths)
        if found["uneven_fps"]:
            raise SkillError("コマの間隔が一定でない動画があり、映像と音声がずれるおそれがあります。先に、間隔をそろえた動画を別のファイルに作ってください: "
                             f"{'、'.join(found['uneven_fps'])} (例: ffmpeg -i 元の動画 -fps_mode cfr -r 30 -c:v libx264 -crf 16 -c:a copy 新しい動画)")
        late = [s["path"] for s in found["sources"] if s["video_start"] > 0.1]
        if late:
            raise SkillError("映像が音声より遅れて始まる動画があり、そのまま使うとずれます。先に、始まりをそろえた動画を別のファイルに作ってください: "
                             f"{'、'.join(late)} (例: ffmpeg -i 元の動画 -vf fps=30:start_time=0 -c:v libx264 -crf 16 -c:a copy 新しい動画)")
        data = {"tool": __version__, "profile": profile, **found}
        private_dir(self.folder)
        write_json(self.folder / "project.json", data)
        write_json(self.folder / "brief.json", empty_brief())
        return data

    @property
    def data(self) -> dict:
        return read_json(self.folder / "project.json")

    def sources(self) -> list:
        found = self.data["sources"]
        check_unchanged(found)
        return found

    def brief(self) -> dict:
        return check_brief(read_json(self.folder / "brief.json"))

    def plan(self) -> dict:
        plan = read_json(self.folder / "edit.json")
        plan.setdefault("profile", self.data["profile"])
        # 目標の長さは要望書が元になる。構成案に書いてあれば、そちらを優先する
        params = plan.setdefault("params", {})
        params["condense"] = {"target_seconds": self.brief()["target_seconds"], **params.get("condense", {})}
        sources = self.sources()
        wanted = highlights(self.brief(), sources)
        checked = check_plan(plan, sources, wanted)
        # 曲を足したり替えたりしたら、もう一度聞いてもらう
        track = checked["params"]["map"]["track"]
        return {**checked, "highlights": wanted, "music": music.stamp(music.find(checked["params"]["audio"]["music"])),
                "track": music.stamp([Path(track).expanduser()]) if track and Path(track).expanduser().is_file() else []}

    # 同意
    def stage_digest(self, stage: str) -> str:
        """段階の内容を表すハッシュ。前の段階の内容を含むので、上流が変われば同意も無効になる。"""
        base = [__version__, [fingerprint(s) for s in self.data["sources"]], self.brief()]
        if stage != "brief":
            base.append(self.plan())
        if stage in RECORDS:
            base.append(self.record(stage))
        return digest([stage, base])

    def approvals(self) -> dict:
        path = self.folder / "approvals.json"
        return read_json(path) if path.is_file() else {}

    def approve(self, stage: str, quote: str) -> None:
        if stage not in STAGES:
            raise SkillError(f"段階は {', '.join(STAGES)} のどれかです: {stage}")
        if not quote.strip():
            raise SkillError("利用者の発言をそのまま引用してください")
        if stage == "brief":
            # 素材の名前や時刻の誤りを、同意のあとに直すと、もう一度尋ねることになる
            highlights(self.brief(), self.sources())
        if stage in RECORDS:
            record = self.record(stage)
            if not all(Path(f).exists() for f in [record["file"], *(s["file"] for s in record.get("samples", []))]):
                raise SkillError(f"{STAGES[stage]}のファイルがありません。作り直してください")
        records = self.approvals()
        records[stage] = {"digest": self.stage_digest(stage), "quote": quote,
                          "at": datetime.now().astimezone().isoformat(timespec="seconds")}
        write_json(self.folder / "approvals.json", records)

    def approved(self, stage: str) -> bool:
        record = self.approvals().get(stage)
        try:
            return bool(record) and record["digest"] == self.stage_digest(stage)
        except SkillError:
            return False

    def require(self, *stages) -> None:
        missing = [s for s in stages if not self.approved(s)]
        if missing:
            names = "、".join(f"{STAGES[s]} ({s})" for s in missing)
            raise SkillError(f"利用者の同意が無いか、同意のあとに内容が変わっています: {names}。"
                             "内容を示して確かめ、`resolve-skill approve` で記録してください")

    # 使い回し
    def mark(self, name: str, value: dict) -> None:
        write_json(self.cache / name, value)

    def record(self, stage: str) -> dict:
        """段階の成果物の記録。今の構成案から作ったものでなければ、無いのと同じに扱う。"""
        path = self.cache / RECORDS[stage]
        found = read_json(path) if path.is_file() else None
        if not found or found.get("plan") != digest(self.plan()):
            command = {"draft": "build"}.get(stage, stage)
            raise SkillError(f"今の構成案の{STAGES[stage]}がまだありません。`resolve-skill {command}` を実行してください")
        return found

    def cached(self, group: str, key, suffix: str, make) -> Path:
        """同じ入力と設定なら前の結果を使う。途中で止まった結果が残らないよう、出来てから名前を付ける。"""
        folder = private_dir(self.cache / group)
        path = folder / f"{digest([__version__, PIPELINE, group, key])[:24]}{suffix}"
        # 同じ範囲を 2 度使う構成案では、並べて進める仕事のキーが重なる。先の 1 つを待って、その結果を使う
        with _guard:
            lock = _locks.setdefault(str(path), threading.Lock())
        with lock:
            return self._make(path, group, suffix, make)

    def _make(self, path: Path, group: str, suffix: str, make) -> Path:
        if path.is_file():
            return path
        part = path.with_name(f"part-{path.stem}{suffix}")
        part.unlink(missing_ok=True)
        try:
            make(part)
            if not part.is_file() or part.stat().st_size == 0:
                raise SkillError(f"{group} の結果ができませんでした")
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)
        return path

    def clean(self) -> int:
        size = sum(f.stat().st_size for f in self.cache.rglob("*") if f.is_file()) if self.cache.is_dir() else 0
        shutil.rmtree(self.cache, ignore_errors=True)
        return size


def need_space(folder: Path, needed: float) -> None:
    folder = Path(folder)
    while not folder.exists():
        folder = folder.parent
    free = shutil.disk_usage(folder).free
    info(f"使うディスクの見込み: {needed / 1e9:.1f} GB (空き {free / 1e9:.0f} GB)")
    if needed * 1.1 > free:
        raise SkillError(f"ディスクの空きが足りません。{needed * 1.1 / 1e9:.1f} GB 以上が要ります")
