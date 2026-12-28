"""追加の道具の導入と、前提の確認。利用者のシステムには触れず、専用の場所だけに入れる。"""

import re
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

from . import VERIFIED_RESOLVE
from .util import SkillError, data_root, file_sha256, info, read_json, run

SCRIPTS = Path(__file__).resolve().parents[1]


def venv_python() -> Path:
    return data_root() / "venv" / "bin" / "python"


def model_path(name: str) -> Path:
    return data_root() / "models" / read_json(SCRIPTS / "models.json")[name]["file"]


def require_python() -> Path:
    if not venv_python().is_file():
        raise SkillError("追加の道具が入っていません。`resolve-skill setup` を実行してください")
    return venv_python()


def require_model(name: str) -> Path:
    path, want = model_path(name), read_json(SCRIPTS / "models.json")[name]["sha256"]
    if not path.is_file():
        raise SkillError(f"モデル {name} がありません。`resolve-skill setup` を実行してください")
    if file_sha256(path) != want:
        raise SkillError(f"モデル {name} の SHA-256 が合いません。{path} を消して `resolve-skill setup` をやり直してください")
    return path


def fetch_model(name: str, spec: dict) -> None:
    target = model_path(name)
    if target.is_file() and file_sha256(target) == spec["sha256"]:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        part = Path(tmp.name)
        try:
            with urllib.request.urlopen(spec["url"], timeout=60) as response:
                shutil.copyfileobj(response, tmp)
            tmp.flush()
            if file_sha256(part) != spec["sha256"]:
                raise SkillError(f"取得したモデル {name} の SHA-256 が合わないので使いません: {spec['url']}")
            part.replace(target)
        finally:
            part.unlink(missing_ok=True)


def setup(yes: bool) -> None:
    models = read_json(SCRIPTS / "models.json")
    info(f"次のものを {data_root()} だけに入れます。")
    info(f"  Python のパッケージ: {SCRIPTS / 'requirements.txt'} に書いた版")
    for name, m in models.items():
        info(f"  モデル {name}: {m['bytes'] / 1e6:.1f} MB、{m['license']}、{m['url']}")
    if not yes:
        raise SkillError("内容を利用者に示し、同意を得てから `resolve-skill setup --yes` を実行してください")
    if not venv_python().is_file():
        data_root().mkdir(parents=True, exist_ok=True)
        run([sys.executable, "-m", "venv", data_root() / "venv"], timeout=120)
    run([venv_python(), "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "--require-hashes",
         "--only-binary", ":all:", "-r", SCRIPTS / "requirements.txt"], timeout=900)
    for name, m in models.items():
        fetch_model(name, m)
    info("追加の道具を入れました。")


def resolve_version(binary: Path) -> str | None:
    """起動せずに版を調べる。同梱の CHANGELOG の先頭の見出しを使う。"""
    log = binary.parents[1] / "Developer" / "Scripting" / "CHANGELOG.md"
    if log.is_file():
        m = re.search(r"^## (\d+(?:\.\d+)+)", log.read_text(encoding="utf-8", errors="replace"), re.M)
        return m.group(1) if m else None
    return None


def doctor() -> list:
    """(状態, 項目, 説明) の一覧。状態は ok / warn / ng。"""
    from .session import other_resolve, port_in_use, resolve_binary, resolve_python

    rows = []
    add = lambda state, item, text: rows.append((state, item, text))
    if sys.platform != "linux":
        add("ng", "OS", f"{sys.platform} は未対応です。動作を確かめたのは Linux だけです")
    else:
        add("ok", "OS", "Linux")
    binary = resolve_binary()
    if not binary.is_file() or not resolve_python().is_file():
        add("ng", "Resolve", f"{binary} がありません。DaVinci Resolve Studio を入れてください")
    else:
        version = resolve_version(binary)
        same = version == VERIFIED_RESOLVE
        add("ok" if same else "warn", "Resolve", f"{version or '版が分かりません'}" + ("" if same else f"。確かめた版は {VERIFIED_RESOLVE} です"))
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        filters = run(["ffmpeg", "-hide_banner", "-filters"], capture=True, timeout=30).stdout
        lacking = [f for f in ("drawtext", "loudnorm", "alimiter", "vidstabdetect") if f" {f} " not in filters]
        add("ng" if lacking else "ok", "ffmpeg", "足りないフィルター: " + ", ".join(lacking) if lacking else "必要なフィルターがあります")
        encoders = run(["ffmpeg", "-hide_banner", "-encoders"], capture=True, timeout=30).stdout
        add("ok" if "hevc_nvenc" in encoders else "warn", "NVENC", "使えます" if "hevc_nvenc" in encoders else "無いので、変換は CPU で行い遅くなります")
    else:
        add("ng", "ffmpeg", "ffmpeg と ffprobe を入れてください")
    if venv_python().is_file():
        ok = run([venv_python(), "-c", "import numpy, onnxruntime, cv2"], check=False, timeout=60).returncode == 0
        add("ok" if ok else "ng", "追加の道具", str(data_root()) if ok else "壊れています。`resolve-skill setup` をやり直してください")
    else:
        add("ng", "追加の道具", "`resolve-skill setup` を実行してください")
    busy = other_resolve()
    add("warn" if busy else "ok", "起動中の Resolve", f"PID {busy}。使う工程では止まります" if busy else "ありません")
    add("warn" if port_in_use() and not busy else "ok", "ポート 1144", "使われています" if port_in_use() else "空いています")
    free = shutil.disk_usage(Path.home()).free / 1e9
    add("ok" if free > 80 else "warn", "ディスクの空き", f"{free:.0f} GB")
    return rows
