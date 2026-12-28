"""パス、エラー、外部コマンドの共通処理。"""

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path


class SkillError(Exception):
    """利用者に理由を示して止めるためのエラー。"""


def cache_root() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(os.environ.get("DRS_CACHE") or Path(base) / "davinci-resolve-skill")


def data_root() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(os.environ.get("DRS_DATA") or Path(base) / "davinci-resolve-skill")


def private_dir(path: Path) -> Path:
    """他人の顔や会話を含むファイルを置くので、作るときに本人だけが読めるようにする。

    既にあるフォルダーは利用者が共有していることがあるので、権限を変えない。
    """
    if path.is_relative_to(cache_root()):
        _own_cache(path.parent)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    # 並んで動く処理が同じフォルダーを作ることがある
    path.mkdir(mode=0o700, exist_ok=True)
    return path


def _own_cache(path: Path) -> None:
    """中間ファイルの置き場所は、この skill のものなので、途中のフォルダーも本人だけが読めるようにする。"""
    root = cache_root()
    root.parent.mkdir(parents=True, exist_ok=True)
    for folder in [*reversed([p for p in path.parents if p.is_relative_to(root)]), path]:
        if folder.is_relative_to(root):
            folder.mkdir(mode=0o700, exist_ok=True)
            folder.chmod(0o700)


def place(source: Path, out: Path) -> None:
    """途中で止まっても、書きかけのファイルが完成品の名前で残らないように置く。"""
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(f".{out.name}.part")
    try:
        shutil.copyfile(source, part)
        part.replace(out)
    finally:
        part.unlink(missing_ok=True)


def info(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def run(cmd, *, timeout=None, cwd=None, capture=False, nice=False, check=True, text=True):
    """外部コマンドを制限時間付きで実行する。失敗は標準エラーの末尾を添えて知らせる。"""
    cmd = [str(c) for c in cmd]
    if nice:
        cmd = ["nice", "-n", "10", *cmd]
    try:
        done = subprocess.run(
            cmd, cwd=cwd, timeout=timeout, text=text, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE if capture else subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
    except FileNotFoundError as e:
        raise SkillError(f"{cmd[0]} が見つかりません。`resolve-skill doctor` で確かめてください") from e
    except subprocess.TimeoutExpired as e:
        raise SkillError(f"{timeout} 秒たっても終わらないので止めました: {' '.join(cmd[:6])} …") from e
    if check and done.returncode != 0:
        err = done.stderr if isinstance(done.stderr, str) else done.stderr.decode(errors="replace")
        raise SkillError(f"コマンドが失敗しました ({done.returncode}): {' '.join(cmd[:6])} …\n{err[-1500:]}")
    return done


def digest(value) -> str:
    """JSON にできる値の、並び順によらないハッシュ。"""
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise SkillError(f"{path} がありません") from e
    except json.JSONDecodeError as e:
        raise SkillError(f"{path} は正しい JSON ではありません: {e}") from e


def write_json(path: Path, value) -> None:
    path = Path(path)
    if path.is_relative_to(cache_root()):
        _own_cache(path.parent)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def hms(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


def parse_time(value) -> float:
    """秒の数値か、`1:02:03.5` の形の時刻を秒にする。"""
    if isinstance(value, bool):
        raise SkillError(f"時刻を読めません: {value!r}")
    try:
        parts = [float(p) for p in str(value).split(":")]
    except ValueError as e:
        raise SkillError(f"時刻を読めません: {value!r}") from e
    if not 1 <= len(parts) <= 3 or any(p < 0 or not math.isfinite(p) for p in parts):
        raise SkillError(f"時刻を読めません: {value!r}")
    total = 0.0
    for p in parts:
        total = total * 60 + p
    return total
