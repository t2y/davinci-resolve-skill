import os
import socket
import subprocess
import sys
import time

from drs import session
from drs.util import SkillError, write_json

from .helpers import ROOT, TempCase


class SessionTest(TempCase):
    def setUp(self):
        super().setUp()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        for name, script in (("resolve", "fake_resolve.py"), ("ResolvePython", "fake_python.py")):
            path = self.tmp / name
            path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{ROOT / "test" / script}" "$@"\n')
            path.chmod(0o755)
        os.environ |= {"DRS_RESOLVE": str(self.tmp / "resolve"), "DRS_RESOLVE_PYTHON": str(self.tmp / "ResolvePython"),
                       "DRS_PORT": str(port), "DRS_START_TIMEOUT": "4", "DRS_QUIT_TIMEOUT": "1"}
        self.addCleanup(self._sweep)

    def _sweep(self):
        if session.state_file().is_file():
            session.stop()

    def test_起動して終了すると何も残らない(self):
        state = session.start()
        self.assertTrue(session.port_in_use())
        self.assertEqual(session.stop(), "quit")
        self.assertFalse(session.port_in_use())
        self.assertIsNone(session._stat(state["pid"]))

    def test_設定と保管先とホームを分けて起動する(self):
        env = session.isolated_env()
        for key in ("HOME", "BMD_RESOLVE_CONFIG_DIR", "BMD_RESOLVE_LOGS_DIR", "BMD_RESOLVE_SUPPORT_DIR"):
            self.assertTrue(env[key].startswith(str(self.tmp / "cache")), key)

    def test_利用者のResolveが起動中なら何もしない(self):
        theirs = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        self.addCleanup(theirs.wait)
        self.addCleanup(theirs.kill)
        os.environ["DRS_RESOLVE"] = sys.executable
        time.sleep(0.2)
        with self.assertRaisesRegex(SkillError, "起動中"):
            session.start()
        self.assertIsNone(theirs.poll())

    def test_ポートが使用中なら起動しない(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", session.port()))
            s.listen()
            with self.assertRaisesRegex(SkillError, "ポート"):
                session.start()
        self.assertFalse(session.state_file().exists())

    def test_開始時刻の違うプロセスは終了しない(self):
        other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
        self.addCleanup(other.wait)
        self.addCleanup(other.kill)
        started = session._stat(other.pid)[2]
        for name, change in (("記録より前", {"started": started + 1}), ("記録より後", {"started": started - 1}), ("OS の再起動", {"boot": "別"})):
            with self.subTest(name):
                write_json(session.state_file(), {"pid": other.pid, "started": started, "boot": session._boot(), "token": "x", **change})
                self.assertEqual(session.stop(), "none")
                time.sleep(0.2)
                self.assertIsNone(other.poll())

    def leftover(self, token):
        """本体が先に終わり、同じセッションの子だけが残った状態を作る。"""
        code = ("import os,subprocess,sys; p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); print(p.pid)")
        leader = subprocess.Popen([sys.executable, "-c", code], start_new_session=True, stdout=subprocess.PIPE, text=True,
                                  env={**os.environ, "DRS_LAUNCH": token})
        started = session._stat(leader.pid)[2]
        child = int(leader.stdout.readline())
        leader.wait()
        leader.stdout.close()
        self.addCleanup(subprocess.run, ["kill", "-9", str(child)], capture_output=True)
        write_json(session.state_file(), {"pid": leader.pid, "started": started, "boot": session._boot(), "token": "mine"})
        return child

    def running(self, pid):
        stat = session._stat(pid)
        return bool(stat) and stat[0] != "Z"

    def test_本体が消えて残った子は_目印が合うものだけ終了する(self):
        mine = self.leftover("mine")
        self.assertEqual(session.stop(), "kill")
        self.assertFalse(self.running(mine))
        other = self.leftover("other")
        self.assertEqual(session.stop(), "none")
        self.assertTrue(self.running(other))

    def test_初回の案内画面で止まらない(self):
        os.environ["FAKE_MODE"] = "welcome"
        session.start()
        self.assertEqual(session.stop(), "quit")

    def test_終了に応じないときは強制終了する(self):
        os.environ["FAKE_MODE"] = "stubborn"
        state = session.start()
        self.assertEqual(session.stop(), "kill")
        self.assertIsNone(session._stat(state["pid"]))

    def test_接続できないときは後始末をして止まる(self):
        os.environ["FAKE_MODE"] = "deaf"
        with self.assertRaisesRegex(SkillError, "接続できません"):
            session.start()
        self.assertEqual(session.resolve_processes(), [])
        self.assertFalse(session.state_file().exists())

    def test_応答しない呼び出しは制限時間で止まる(self):
        session.start()
        os.environ["FAKE_HANG"] = "build"
        begin = time.monotonic()
        with self.assertRaisesRegex(SkillError, "応答しません"):
            session.call("build", timeout=1)
        self.assertLess(time.monotonic() - begin, 5)

    def test_隔離できていなければ終了する(self):
        os.environ["FAKE_MODE"] = "foreign"
        with self.assertRaisesRegex(SkillError, "隔離"):
            session.start()
        self.assertFalse(session.port_in_use())
