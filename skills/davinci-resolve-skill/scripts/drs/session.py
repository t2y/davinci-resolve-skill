"""隔離した Resolve の起動と終了。自分が起動したものだけを終了し、利用者のものには触れない。"""

import contextlib
import json
import os
import signal
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from .util import SkillError, cache_root, info, private_dir, read_json, write_json

INSIDE = Path(__file__).with_name("inside_resolve.py")
FIRST_START, NEXT_START = 120, 60
_child: subprocess.Popen | None = None  # このコマンドが起動した本体。終了を回収するために持つ


def resolve_binary() -> Path:
    return Path(os.environ.get("DRS_RESOLVE", "/opt/resolve/bin/resolve"))


def resolve_python() -> Path:
    return Path(os.environ.get("DRS_RESOLVE_PYTHON", "/opt/resolve/bin/ResolvePython"))


def port() -> int:
    return int(os.environ.get("DRS_PORT", "1144"))


def state_file() -> Path:
    return cache_root() / "session.json"


def port_in_use() -> bool:
    want = f"{port():04X}"
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            rows = Path(table).read_text().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            cols = row.split()
            if cols[3] == "0A" and cols[1].rsplit(":", 1)[1] == want:
                return True
    return False


def _stat(pid: int):
    """(状態, セッション, 開始時刻)。プロセス名に空白や括弧が入るので、最後の括弧の後ろを読む。"""
    try:
        rest = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except OSError:
        return None
    return rest[0], int(rest[3]), int(rest[19])


def _argv(pid: int) -> list:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")
    except OSError:
        return []


def _pids() -> list:
    return [int(p) for p in os.listdir("/proc") if p.isdigit()]


def resolve_processes() -> list:
    """Resolve 本体の PID。名前は GUI Thread に変わるので、実行ファイルのパスで探す。"""
    names = {str(resolve_binary()), str(resolve_binary().resolve())}
    found = []
    for pid in _pids():
        stat = _stat(pid)
        if stat and stat[0] != "Z" and names & set(_argv(pid)[:2]):
            found.append(pid)
    return found


def _boot() -> str:
    """開始時刻は OS の起動からの時間なので、再起動をまたぐと別のプロセスと一致しうる。"""
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def _ours() -> dict | None:
    """記録と、PID と開始時刻の両方が一致する、自分が起動したプロセス。"""
    if not state_file().is_file():
        return None
    state = read_json(state_file())
    stat = _stat(state["pid"])
    same = stat and stat[2] == state["started"] and stat[0] != "Z" and state.get("boot") == _boot()
    return state if same else None


def _session_pids(state: dict) -> list:
    """本体と同じセッションのプロセス。本体が自分のものと確かめたあとにだけ使う。"""
    out = []
    for pid in _pids():
        stat = _stat(pid)
        if stat and stat[1] == state["pid"] and stat[0] != "Z":
            out.append(pid)
    return out


def _orphans(state: dict) -> tuple:
    """本体が消えたあとに残った子を、(自分のもの, 確かめられないもの) に分ける。

    PID は再利用されるので、番号だけでは自分のものと言えない。起動ごとの目印を環境変数で確かめる。
    """
    leader = _stat(state["pid"])
    ended = not leader or (leader[0] == "Z" and leader[2] == state["started"])
    if state.get("boot") != _boot() or not ended:
        return [], []  # 番号が別のプロセスに再利用されている
    mine, unknown = [], []
    for pid in _session_pids(state):
        try:
            env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        except OSError:
            unknown.append(pid)
            continue
        if f"DRS_LAUNCH={state.get('token')}".encode() in env:
            mine.append(pid)
    return mine, unknown


def other_resolve() -> list:
    ours = _ours()
    mine = set(_session_pids(ours)) if ours else set()
    return [p for p in resolve_processes() if p not in mine]


def isolated_env() -> dict:
    root = private_dir(cache_root() / "resolve")
    dirs = {k: private_dir(root / k) for k in ("home", "config", "logs", "support")}
    env = dict(os.environ, HOME=str(dirs["home"]), BMD_RESOLVE_CONFIG_DIR=str(dirs["config"]),
               BMD_RESOLVE_LOGS_DIR=str(dirs["logs"]), BMD_RESOLVE_SUPPORT_DIR=str(dirs["support"]))
    # 利用者の動画フォルダーを指す設定が残っていると、HOME を分けても書き込まれる
    for key in [k for k in env if k.startswith("XDG_") and k.endswith(("_HOME", "_DIR")) and k != "XDG_RUNTIME_DIR"]:
        del env[key]
    return env


def call(action: str, payload: dict | None = None, timeout: float = 60):
    """Resolve への呼び出しを別プロセスで行う。API が応答しなくなっても、制限時間で戻る。"""
    with tempfile.TemporaryDirectory(prefix="drs-") as tmp:
        job, result = Path(tmp) / "job.json", Path(tmp) / "result.json"
        job.write_text(json.dumps({"action": action, "result": str(result), **(payload or {})}), encoding="utf-8")
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        try:
            done = subprocess.run([str(resolve_python()), str(INSIDE), str(job)], timeout=timeout, env=env,
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True)
        except subprocess.TimeoutExpired as e:
            raise SkillError(f"Resolve が {timeout:.0f} 秒以内に応答しませんでした ({action})") from e
        if not result.is_file():
            raise SkillError(f"Resolve の中の処理が失敗しました ({action}):\n{(done.stdout + done.stderr)[-1500:]}")
        data = json.loads(result.read_text(encoding="utf-8"))
    if "error" in data:
        raise SkillError(f"Resolve の中の処理が失敗しました ({action}): {data['error']}")
    return data["value"]


def _close_welcome(state: dict) -> None:
    """新しい隔離先の初回だけ出る案内画面を閉じる。画面なしでも操作を待ち、本体の起動を止めるため。"""
    for pid in _session_pids(state):
        if Path(_argv(pid)[:1][0] if _argv(pid) else "").name == "DaVinci_Resolve_Welcome":
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGTERM)


def start() -> dict:
    global _child
    ours = _ours()
    if ours:
        raise SkillError("前に起動した Resolve が残っています。`resolve-skill stop` で終了してください")
    busy = resolve_processes()
    if busy:
        raise SkillError(f"Resolve が起動中です (PID {busy})。利用者が使っているものとみなし、何もしません。終了してもらってからやり直してください")
    if state_file().is_file():
        stop()  # 前回の記録が残っていれば、残った子を片付けてから始める
    if port_in_use():
        raise SkillError(f"ポート {port()} が使われています。ほかの Resolve か Fusion が動いていないか確かめてください")
    first = not (cache_root() / "resolve" / "config" / "config.user.xml").is_file()
    env = isolated_env()
    token = uuid.uuid4().hex
    env["DRS_LAUNCH"] = token
    log = open(cache_root() / "resolve.log", "wb")
    with log:
        proc = subprocess.Popen([str(resolve_binary()), "-nogui"], env=env, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
    _child = proc
    state = {"pid": proc.pid, "started": _stat(proc.pid)[2], "boot": _boot(), "token": token}
    write_json(state_file(), state)
    limit = float(os.environ.get("DRS_START_TIMEOUT") or (FIRST_START if first else NEXT_START))
    deadline = time.monotonic() + limit
    info(f"Resolve を画面なしで起動しています (最長 {limit:.0f} 秒)")
    try:
        while True:
            if proc.poll() is not None:
                raise SkillError(f"Resolve が起動の途中で終了しました。{cache_root() / 'resolve.log'} を確かめてください")
            left = deadline - time.monotonic()
            if left <= 0:
                raise SkillError(f"{limit:.0f} 秒たっても Resolve に接続できませんでした")
            _close_welcome(state)
            if port_in_use():
                with contextlib.suppress(SkillError):
                    if call("ping", timeout=min(15, max(2, left))):
                        break
            time.sleep(0.3)
        foreign = [n for n in call("projects", timeout=20) if not n.startswith("drs-")]
        if foreign:
            raise SkillError("隔離したはずの Resolve に、この skill が作っていないプロジェクトが見えます。何も変えずに終了します")
    except BaseException:
        stop()
        raise
    return state


def _identity(pids) -> set:
    return {(pid, stat[2]) for pid in pids if (stat := _stat(pid)) and stat[0] != "Z"}


def _wait_gone(state: dict, known: set, seconds: float) -> bool:
    """known は自分のものと確かめた (PID, 開始時刻)。どれかが残る間に増えた子も加える。"""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        alive = known & _identity(p for p, _ in known)
        if not alive:
            if _child and _child.pid == state["pid"]:
                _child.wait(timeout=5)
            return True
        # 1 つでも残っていれば、セッションの番号は再利用されないので、増えた子も自分のものと言える
        known |= _identity(_session_pids(state))
        time.sleep(0.1)
    return False


def _kill(known: set, sig) -> None:
    for pid, _ in known & _identity(p for p, _ in known):
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, sig)


def stop() -> str:
    """Quit、SIGTERM、SIGKILL の順に試し、子プロセスも含めて消えたことを確かめる。"""
    ours = _ours()
    if not ours:
        if not state_file().is_file():
            return "none"
        state = read_json(state_file())
        mine, unknown = _orphans(state)
        if unknown:
            raise SkillError(f"前に起動した Resolve の残りかもしれないプロセスがあります (PID {unknown})。"
                             "自分のものと確かめられないので終了しません。利用者に確かめてください")
        known = _identity(mine)
        _kill(known, signal.SIGKILL)
        if not _wait_gone(state, known, 5):
            raise SkillError(f"残ったプロセスを終了できませんでした (PID {mine})")
        state_file().unlink()
        return "kill" if mine else "none"
    how, wait = "quit", float(os.environ.get("DRS_QUIT_TIMEOUT", "8"))
    known = _identity(_session_pids(ours))
    with contextlib.suppress(SkillError):
        call("quit", timeout=wait)
    if not _wait_gone(ours, known, wait):
        for how, sig, limit in (("term", signal.SIGTERM, 4), ("kill", signal.SIGKILL, 10)):
            _kill(known, sig)
            if _wait_gone(ours, known, limit):
                break
        else:
            raise SkillError(f"Resolve を終了できませんでした (PID {sorted(p for p, _ in known)})")
    state_file().unlink(missing_ok=True)
    deadline = time.monotonic() + 5
    while port_in_use() and time.monotonic() < deadline:
        time.sleep(0.1)
    if port_in_use():
        raise SkillError(f"Resolve は終了しましたが、ポート {port()} が使われたままです")
    return how


@contextlib.contextmanager
def session():
    start()
    try:
        yield
    finally:
        stop()
