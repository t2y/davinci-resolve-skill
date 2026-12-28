"""解析。元の 4K を 1 度だけ読み、軽い写し、代表の画像、場面選びの手がかりを作る。"""

import json
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

from .environment import require_model, require_python
from .media import fingerprint
from .project import PIPELINE, Project, need_space
from .util import SkillError, hms, info, private_dir, read_json, run, write_json

PROXY_WIDTH = 960
STILL_EVERY = 10  # 秒
SIGNAL = {"width": 160, "height": 90, "fps": 2}


@cache
def gpu() -> bool:
    """NVENC は一覧にあっても、GPU やドライバーが無いと動かないので、実際に 1 コマ変換して確かめる。"""
    # 小さすぎる画像は NVENC が受け付けない
    probe = run(["ffmpeg", "-v", "error", "-init_hw_device", "cuda=gpu", "-filter_hw_device", "gpu", "-f", "lavfi", "-i", "color=s=640x360:d=0.1",
                 "-vf", "format=yuv420p,hwupload_cuda,scale_cuda=320:180", "-c:v", "h264_nvenc", "-f", "null", "-"], check=False, timeout=30)
    return probe.returncode == 0


def gpu_reads(source: dict) -> bool:
    """この素材を GPU で読めるか。ProRes や 4:2:2 のように、GPU では復号できない形式がある。"""
    return gpu() and _decodes(*fingerprint(source))


@cache
def _decodes(path: str, _size: int, _mtime: int) -> bool:
    # 復号できない形式では、ffmpeg は黙って CPU に切り替え、GPU 用のフィルターで初めて失敗する
    return run(["ffmpeg", "-v", "error", "-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-i", path, "-map", "0:v:0", "-frames:v", "1",
                "-vf", "scale_cuda=320:180:format=p010le", "-f", "null", "-"], check=False, timeout=60).returncode == 0


@cache
def font() -> str:
    """日本語を表示できるフォントの指定。無ければ空にし、文字は英語にする。"""
    if not shutil.which("fc-list"):
        return ""
    names = sorted(line.strip().rstrip(":").strip() for line in run(["fc-list", ":lang=ja", "file"], capture=True, check=False, timeout=30).stdout.splitlines())
    usable = [n for n in names if Path(n).is_file() and not set(n) & set("':\\,;[]")]
    return next((n for n in usable if "Gothic" in n or "Sans" in n), usable[0] if usable else "")


def dsp(command: str, payload: dict, timeout: float) -> dict:
    return worker("dsp.py", command, payload, timeout)


def worker(script: str, command: str, payload: dict, timeout: float, python: Path | None = None) -> dict:
    """numpy などの要る処理を、専用の Python の別プロセスで動かす。"""
    with tempfile.TemporaryDirectory(prefix="drs-") as tmp:
        job, result = Path(tmp) / "job.json", Path(tmp) / "result.json"
        write_json(job, {**payload, "result": str(result)})
        # 場面ごとに並べて動かすので、行列計算がそれぞれ全部の CPU を使って取り合わないようにする
        run(["env", "OPENBLAS_NUM_THREADS=1", python or require_python(), Path(__file__).with_name(script), command, job], timeout=timeout, nice=True)
        return json.loads(result.read_text(encoding="utf-8"))


def proxy_height(source: dict) -> int:
    return round(source["height"] * PROXY_WIDTH / source["width"] / 2) * 2


def _decode(project: Project, source: dict) -> dict:
    """軽い写し、代表の画像、白黒の小さい画像を、1 回の読み込みで同時に作る。"""
    folder = private_dir(project.cache / "analysis" / source["id"])
    stamp, h = folder / "decode.json", proxy_height(source)
    if stamp.is_file() and (old := read_json(stamp))["source"] == fingerprint(source) and old.get("format") == PIPELINE:
        return old
    stills = private_dir(folder / "stills")
    for old in stills.glob("*.jpg"):
        old.unlink()
    g = SIGNAL
    if gpu_reads(source):
        head = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
        first, down = f"scale_cuda={PROXY_WIDTH}:{h}:format=yuv420p", "hwdownload,format=yuv420p,"
    else:
        head, first, down = [], f"scale={PROXY_WIDTH}:{h},format=yuv420p", ""
    encode = ["-c:v", "h264_nvenc", "-preset", "p2", "-b:v", "2M"] if gpu() else ["-c:v", "libx264", "-preset", "veryfast", "-b:v", "2M"]
    graph = (f"[0:v:0]{first},split=3[p][a][b];[a]fps={g['fps']},{down}scale={g['width']}:{g['height']},format=gray[g];"
             f"[b]fps=1/{STILL_EVERY}:start_time=0:round=up,{down}scale=480:-2[s]")
    audio = ["-map", "0:a:0", "-c:a", "aac", "-b:a", "128k"] if source["audio"] else []
    run(["ffmpeg", "-v", "error", "-y", *head, "-i", source["path"], "-filter_complex", graph,
         "-map", "[p]", *audio, *encode, "-g", "30", "-movflags", "+faststart", folder / "proxy.mp4",
         "-map", "[g]", "-f", "rawvideo", folder / "gray.raw",
         "-map", "[s]", "-q:v", "4", "-start_number", "0", stills / "%05d.jpg"],
        timeout=max(600, source["duration"] * 3), nice=True)
    signal = dsp("frames", {"raw": str(folder / "gray.raw"), **g}, timeout=600)
    (folder / "gray.raw").unlink()
    record = {"source": fingerprint(source), "format": PIPELINE, "proxy": str(folder / "proxy.mp4"), "stills": str(stills), "signal": signal}
    write_json(stamp, record)
    return record


def _voice(project: Project, source: dict) -> dict:
    folder = private_dir(project.cache / "analysis" / source["id"])
    stamp, out = folder / "voice.json", folder / "voice.npz"
    if stamp.is_file() and (old := read_json(stamp))["source"] == fingerprint(source) and old.get("format") == PIPELINE:
        return old
    if not source["audio"]:
        record = {"mode": "none", "correlation": None, "voice": []}
    else:
        record = dsp("voice", {"source": source["path"], "model": str(require_model("vad")), "out": str(out)},
                     timeout=max(300, source["duration"]))
    record |= {"source": fingerprint(source), "format": PIPELINE, "file": str(out)}
    write_json(stamp, record)
    return record


def _sheet(record: dict, source: dict, out: Path) -> None:
    """時刻を入れた画像の一覧。1 枚に 30 コマ、5 分間を並べる。"""
    text = f"drawtext=text='{source['id']} %{{pts\\:hms}}':x=8:y=8:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.6"
    run(["ffmpeg", "-v", "error", "-y", "-framerate", f"1/{STILL_EVERY}", "-start_number", "0", "-i", Path(record["stills"]) / "%05d.jpg",
         "-vf", f"{text},scale=320:-2,tile=5x6:padding=4", "-q:v", "4", out], timeout=300)


def analyze(project: Project) -> dict:
    sources = project.sources()
    total = sum(s["duration"] for s in sources)
    need_space(project.cache, total * 2.2e6 / 8 + total * 3000)
    info(f"{len(sources)} 本、{hms(total)} を解析します。見込みは {'GPU で ' + hms(total / 7) if gpu() else 'CPU だけなので、動画の長さと同じくらい'}です")
    begin, decoded = time.monotonic(), {}
    with ThreadPoolExecutor(4) as pool:
        # 声の判定は CPU、写しの作成は主に GPU を使うので、並べて進める
        voices = {s["id"]: pool.submit(_voice, project, s) for s in sources}
        for s in sources:
            decoded[s["id"]] = _decode(project, s)
            info(f"  {s['id']} {Path(s['path']).name}: 済み ({time.monotonic() - begin:.0f} 秒)")
        voices = {k: v.result() for k, v in voices.items()}
    sheets = private_dir(project.folder / "sheets")
    signals = []
    for s in sources:
        d, v = decoded[s["id"]], voices[s["id"]]
        _sheet(d, s, sheets / f"{s['id']}-%02d.jpg")
        n = len(d["signal"]["light"])
        pad = (v["voice"] + [0.0] * n)[:n]
        signals.append({"source": s["id"], "duration": min(s["duration"], n), "voice": pad, **d["signal"],
                        "mics": v["mode"], "voice_file": v["file"], "proxy": d["proxy"]})
    write_json(project.cache / "signals.json", {"format": PIPELINE, "sources": [fingerprint(s) for s in sources], "signals": signals})
    report = {"duration": total, "output": project.data["output"], "continues": project.data["continues"],
              "duplicates": project.data["duplicates"], "sheets": str(sheets), "sources": []}
    for s, sig in zip(sources, signals):
        n = max(1, len(sig["voice"]))
        report["sources"].append({
            "id": s["id"], "file": Path(s["path"]).name, "length": hms(s["duration"]), "fps": s["fps"], "mics": sig["mics"],
            "voice_seconds": round(sum(sig["voice"])), "dark_seconds": sum(x < 12 for x in sig["light"]),
            # 5 分ごとの声と動き。どこに見せ場がありそうかを、話し合いの前につかむ
            "every_5min": [{"at": hms(t), "voice": round(sum(sig["voice"][t:t + 300]) / min(300, n - t), 2),
                            "motion": round(sum(sig["motion"][t:t + 300]) / max(1, len(sig["motion"][t:t + 300])), 1)}
                           for t in range(0, n, 300)],
        })
    write_json(project.folder / "analysis.json", report)
    return report


def voice_only(project: Project) -> None:
    """音声だけを使う処理のための、映像を読まない軽い解析。"""
    [source] = project.sources()
    v = _voice(project, source)
    signal = {"source": source["id"], "duration": source["duration"], "voice": v["voice"], "mics": v["mode"], "voice_file": v["file"]}
    write_json(project.cache / "signals.json", {"format": PIPELINE, "sources": [fingerprint(source)], "signals": [signal]})


def load_signals(project: Project) -> dict:
    data = read_json(project.cache / "signals.json") if (project.cache / "signals.json").is_file() else None
    if not data or data.get("format") != PIPELINE or data["sources"] != [fingerprint(s) for s in project.sources()]:
        raise SkillError("今の素材の解析がありません。`resolve-skill analyze` を実行してください")
    return {s["source"]: s for s in data["signals"]}
