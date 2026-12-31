"""実際の動画には人の顔と声が入っているので、リポジトリの外に置き、場所だけを受け取る。"""

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOW = "置き方は AGENTS.md の「手元の動画を使うテスト」にあります"


class NoData(Exception):
    pass


def folder() -> Path:
    where = os.environ.get("DRS_LOCAL_DATA")
    if not where:
        raise NoData(f"DRS_LOCAL_DATA に、手元のデータのフォルダーを指定してください。{HOW}")
    path = Path(where).expanduser().resolve()
    if path == ROOT or ROOT in path.parents:
        raise NoData(f"手元のデータは、リポジトリの外に置いてください: {path}")
    if not (path / "cases.json").is_file():
        raise NoData(f"{path / 'cases.json'} がありません。{HOW}")
    return path


def clips(role: str | None = None) -> list:
    where = folder()
    found = json.loads((where / "cases.json").read_text(encoding="utf-8"))["clips"]
    if len({c["name"] for c in found}) != len(found):
        raise NoData("cases.json の name が重複しています")
    if bad := [c["name"] for c in found if c["role"] not in ("tune", "check")]:
        raise NoData(f"cases.json の role は tune か check です: {'、'.join(bad)}")
    out = [{**c, "file": where / c["file"]} for c in found if role in (None, c["role"])]
    if missing := [c["name"] for c in out if not c["file"].is_file()]:
        raise NoData(f"cases.json にある動画が見つかりません: {'、'.join(missing)}")
    if not out:
        raise NoData(f"cases.json に、使う動画がありません (role: {role or 'すべて'})")
    return out


def record(test: str, clip: str, **values) -> None:
    """速さの合否を決まった値で分けると、PC によって結果が変わる。残しておき、前の版と比べる。"""
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    row = {"at": datetime.now().astimezone().isoformat(timespec="seconds"), "commit": git("rev-parse", "--short", "HEAD") + ("+" if git("status", "--porcelain") else ""),
           "test": test, "clip": clip, **values}
    with open(folder() / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  {clip}: " + "、".join(f"{k} {v}" for k, v in values.items()), flush=True)
