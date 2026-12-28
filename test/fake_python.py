"""偽の ResolvePython。呼び出しの内容に、決まった答えを返す。"""

import json
import os
import sys
import time

job = json.load(open(sys.argv[2], encoding="utf-8"))
mode, action = os.environ.get("FAKE_MODE", ""), job["action"]
if action in os.environ.get("FAKE_HANG", "").split(","):
    time.sleep(60)
value = {"ping": "21.2.2", "projects": ["myproject"] if "foreign" in mode else ["drs-old"], "quit": True}.get(action, {})
if action == "quit" and "stubborn" not in mode:
    open(os.path.join(os.environ["DRS_CACHE"], "quit"), "w").close()
json.dump({"value": value}, open(job["result"], "w", encoding="utf-8"))
