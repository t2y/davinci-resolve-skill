"""偽の Resolve。ポートを開いて待つ。FAKE_MODE で、応答しない、終了しない、接続できない場合を作る。"""

import os
import signal
import socket
import subprocess
import sys
import time

mode = os.environ.get("FAKE_MODE", "")
if "stubborn" in mode:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if "welcome" in mode:
    # 本物と同じく、案内画面が閉じられるまで先へ進まない
    subprocess.run(["DaVinci_Resolve_Welcome", "-c", "import time; time.sleep(60)"], executable=sys.executable)
if "deaf" not in mode:
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", int(os.environ["DRS_PORT"])))
    s.listen()
flag = os.path.join(os.environ["DRS_CACHE"], "quit")
while not os.path.exists(flag):
    time.sleep(0.05)
sys.exit(0)
