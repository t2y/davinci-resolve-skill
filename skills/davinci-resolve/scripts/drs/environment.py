"""利用者のシステムには触れず、専用の場所だけに入れる。"""

import platform
import re
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from . import VERIFIED_RESOLVE
from .util import SkillError, data_root, file_sha256, info, read_json, run

SCRIPTS = Path(__file__).resolve().parents[1]


def venv_python() -> Path:
    return data_root() / "venv" / "bin" / "python"


def gpu_python() -> Path:
    return data_root() / "venv-gpu" / "bin" / "python"


def youtube_python() -> Path:
    return data_root() / "venv-youtube" / "bin" / "python"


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
        part, inner = Path(tmp.name), Path(tmp.name + ".inner")
        try:
            with urllib.request.urlopen(spec["url"], timeout=60) as response:
                shutil.copyfileobj(response, tmp)
            tmp.flush()
            check = lambda path, want: file_sha256(path) == want or _refuse(name, spec)
            check(part, spec.get("archive_sha256", spec["sha256"]))
            if "member" in spec:
                with zipfile.ZipFile(part) as archive, archive.open(spec["member"]) as packed, open(inner, "wb") as out:
                    shutil.copyfileobj(packed, out)
                check(inner, spec["sha256"])
                inner.replace(target)
            else:
                part.replace(target)
        finally:
            part.unlink(missing_ok=True)
            inner.unlink(missing_ok=True)


def _refuse(name: str, spec: dict):
    raise SkillError(f"取得したモデル {name} の SHA-256 が合わないので使いません: {spec['url']}")


def _install(folder: Path, wanted: str, timeout: float) -> None:
    if not (folder / "bin" / "python").is_file():
        data_root().mkdir(parents=True, exist_ok=True)
        run([sys.executable, "-m", "venv", folder], timeout=120)
    run([folder / "bin" / "python", "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "--require-hashes",
         "--only-binary", ":all:", "-r", SCRIPTS / wanted], timeout=timeout)


def setup(yes: bool, gpu: bool = False) -> None:
    models = read_json(SCRIPTS / "models.json")
    info(f"次のものを {data_root()} だけに入れます。")
    info(f"  Python のパッケージ: {SCRIPTS / 'requirements.txt'} に書いた版")
    info(f"  YouTube に上げるためのパッケージ: {SCRIPTS / 'requirements-youtube.txt'} に書いた版 (展開後 160 MB)")
    for name, m in models.items():
        info(f"  モデル {name}: {m['bytes'] / 1e6:.1f} MB、{m['license']}、{m['url']}")
    if gpu:
        if platform.machine() != "x86_64":
            raise SkillError("GPU 用のパッケージは x86_64 だけにあります。--gpu を付けずに実行してください")
        info(f"  GPU で人を探すためのパッケージ: {SCRIPTS / 'requirements-gpu.txt'} に書いた版 (取得 1.5 GB、展開後 2.6 GB)")
    if not yes:
        raise SkillError("内容を利用者に示し、同意を得てから `resolve-skill setup --yes` を実行してください" + ("。--gpu も付けてください" if gpu else ""))
    _install(data_root() / "venv", "requirements.txt", 900)
    _install(data_root() / "venv-youtube", "requirements-youtube.txt", 900)
    if gpu:
        _install(data_root() / "venv-gpu", "requirements-gpu.txt", 3600)
    for name, m in models.items():
        fetch_model(name, m)
    info("追加の道具を入れました。")


def resolve_version(binary: Path) -> str | None:
    """版を知るためだけに起動しない。"""
    log = binary.parents[1] / "Developer" / "Scripting" / "CHANGELOG.md"
    if log.is_file():
        m = re.search(r"^## (\d+(?:\.\d+)+)", log.read_text(encoding="utf-8", errors="replace"), re.M)
        return m.group(1) if m else None
    return None


def doctor() -> list:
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
        lacking = [f for f in ("drawtext", "loudnorm", "alimiter", "ebur128") if f" {f} " not in filters]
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
    lacking = [n for n in read_json(SCRIPTS / "models.json") if not model_path(n).is_file()]
    add("ng" if lacking else "ok", "モデル", f"{', '.join(lacking)} がありません。`resolve-skill setup` を実行してください" if lacking else "あります")
    if gpu_python().is_file():
        code = "import onnxruntime as o; o.preload_dlls(); import sys; sys.exit('CUDAExecutionProvider' not in o.get_available_providers())"
        ok = run([gpu_python(), "-c", code], check=False, timeout=120).returncode == 0
        add("ok" if ok else "warn", "ぼかしの GPU", "使えます" if ok else "動きません。`resolve-skill setup --gpu` をやり直してください")
    else:
        add("warn", "ぼかしの GPU", "無いので、人を探す処理が CPU になり、10 倍以上かかります。NVIDIA の GPU があれば `resolve-skill setup --gpu` で入れられます")
    ok = youtube_python().is_file() and run([youtube_python(), "-c", "import googleapiclient, google_auth_oauthlib"], check=False, timeout=60).returncode == 0
    add("ok" if ok else "warn", "YouTube", "使えます" if ok else "アップロードするなら、`resolve-skill setup` をやり直してください")
    busy = other_resolve()
    add("warn" if busy else "ok", "起動中の Resolve", f"PID {busy}。使う工程では止まります" if busy else "ありません")
    add("warn" if port_in_use() and not busy else "ok", "ポート 1144", "使われています" if port_in_use() else "空いています")
    free = shutil.disk_usage(Path.home()).free / 1e9
    add("ok" if free > 80 else "warn", "ディスクの空き", f"{free:.0f} GB")
    return rows
