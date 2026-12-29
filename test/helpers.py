"""利用者の環境に触れないように、置き場所をすべて一時フォルダーに向ける。"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills" / "davinci-resolve"
SCRIPTS = SKILL / "scripts"


def tool_python():
    from drs.environment import venv_python

    for python in (os.environ.get("DRS_TEST_PYTHON"), sys.executable, venv_python()):
        if python and Path(python).is_file() and subprocess.run([str(python), "-c", "import cv2, numpy"], capture_output=True).returncode == 0:
            return Path(python)
    return None


TOOL_PYTHON = tool_python()


def google_python():
    from drs.environment import youtube_python

    for python in (os.environ.get("DRS_TEST_YOUTUBE_PYTHON"), sys.executable, youtube_python()):
        code = "import googleapiclient, google_auth_oauthlib"
        if python and Path(python).is_file() and subprocess.run([str(python), "-c", code], capture_output=True).returncode == 0:
            return Path(python)
    return None


class TempCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="drs-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        before = dict(os.environ)
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(before)))
        os.environ |= {"DRS_CACHE": str(self.tmp / "cache"), "DRS_DATA": str(self.tmp / "data"),
                       "XDG_CONFIG_HOME": str(self.tmp / "config"), "XDG_STATE_HOME": str(self.tmp / "state")}
        (self.tmp / "cache").mkdir()


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True, stdin=subprocess.DEVNULL)


def make_video(path, seconds=4, fps="30", size="320x180", audio="sine=f=440"):
    sound = ["-f", "lavfi", "-i", f"{audio}:d={seconds}", "-c:a", "aac"] if audio else []
    ffmpeg("-f", "lavfi", "-i", f"testsrc2=s={size}:r={fps}:d={seconds}", *sound, "-c:v", "libx264", "-preset", "ultrafast",
           "-pix_fmt", "yuv420p", path)
    return path


def source(sid="s01", duration=600.0, fps="30000/1001", name="a.mp4", **extra):
    return {"id": sid, "path": f"/v/{name}", "size": 1, "mtime_ns": 1, "duration": duration, "fps": fps, "width": 3840, "height": 2160,
            "audio": {"codec": "aac", "channels": 2, "rate": 48000}, "created": None, **extra}
