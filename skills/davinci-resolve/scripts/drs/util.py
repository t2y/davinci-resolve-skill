import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


class SkillError(Exception):
    pass


class OutOfMemory(SkillError):
    """並べる数を減らせば、終わることが多い。"""


def cache_root() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(os.environ.get("DRS_CACHE") or Path(base) / "davinci-resolve-skill")


def data_root() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(os.environ.get("DRS_DATA") or Path(base) / "davinci-resolve-skill")


def private_dir(path: Path) -> Path:
    """他人の顔や会話を含むファイルを置く。
    既にあるフォルダーは、利用者が共有していることがあるので、権限を変えない。
    """
    make_parents(path)
    # 並んで動く処理が同じフォルダーを作ることがある
    path.mkdir(mode=0o700, exist_ok=True)
    return path


def make_parents(path: Path) -> None:
    root = cache_root()
    if path != root and path.is_relative_to(root):
        for folder in reversed([p for p in path.parents if p.is_relative_to(root)]):
            private_dir(folder)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)


def place(source: Path, out: Path) -> None:
    """書きかけのファイルが、完成品の名前で残らないようにする。"""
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
    cmd = [str(c) for c in cmd]
    if nice:
        cmd = ["nice", "-n", "10", *cmd]
    try:
        done = subprocess.run(
            # ffmpeg は、素材や曲の題名も表示する。UTF-8 とは限らない
            cmd, cwd=cwd, timeout=timeout, text=text, errors="replace" if text else None, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE if capture else subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
    except FileNotFoundError as e:
        raise SkillError(f"{cmd[0]} が見つかりません。`resolve-skill doctor` で確かめてください") from e
    except subprocess.TimeoutExpired as e:
        raise SkillError(f"{timeout} 秒たっても終わらないので止めました: {' '.join(cmd[:6])} …") from e
    if check and done.returncode != 0:
        err = done.stderr if isinstance(done.stderr, str) else done.stderr.decode(errors="replace")
        # ffmpeg の文は、あとに続くエラーで末尾から押し出されることがあるので、全体から探す
        kind = OutOfMemory if re.search(r"out of memory|cannot allocate memory|OUT_OF_MEMORY", err, re.IGNORECASE) else SkillError
        raise kind(f"コマンドが失敗しました ({done.returncode}): {' '.join(cmd[:6])} …\n{err[-1500:]}")
    return done


def digest(value) -> str:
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
    make_parents(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_private(path: Path, value) -> None:
    """認証情報を書く。書いてから権限を絞ると、その間に読まれるおそれがある。"""
    private_dir(path.parent.parent)
    private_dir(path.parent)
    tmp = path.with_name(path.name + ".tmp")
    tmp.unlink(missing_ok=True)
    with open(os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def hms(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


def parse_time(value) -> float:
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
