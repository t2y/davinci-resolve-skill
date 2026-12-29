"""実際の API を呼ばずに、送信の途切れや失敗を起こす。`python fake_youtube.py <指示の JSON> <youtube の引数…>` で、偽の相手につないで実行する。"""

import hashlib
import json
import os
import re
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import urlopen

SCOPES = [f"https://www.googleapis.com/auth/youtube.{name}" for name in ("upload", "readonly")]
TOKEN, SESSION = "SECRET-access", "SECRET-session"


class Server(ThreadingHTTPServer):
    """`faults` は中身を送る要求ごとに、`refusals` は位置の問い合わせごとに、順に起こすこと。"""

    daemon_threads = True

    def __init__(self, faults=(), channel="CHANNEL"):
        super().__init__(("127.0.0.1", 0), Handler)
        self.faults, self.channel, self.privacy = list(faults), channel, "private"
        self.data, self.total, self.bodies, self.calls, self.videos, self.dead = bytearray(), 0, [], [], [], False
        self.act, self.stuck, self.refusals, self.granted = None, False, [], " ".join(SCOPES)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_port}"

    def count(self, call):
        return self.calls.count(call)

    def sha256(self):
        return hashlib.sha256(self.data).hexdigest()

    def finish(self):
        body = self.bodies[-1]
        self.videos.append({"id": f"VIDEO{len(self.videos) + 1}", "snippet": {**body["snippet"], "channelId": self.channel},
                            "status": {**body["status"], "privacyStatus": self.privacy, "uploadStatus": "uploaded"},
                            "fileDetails": {"fileSize": str(self.total)}, "processingDetails": {"processingStatus": "processing"}})


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, status, value=None, **headers):
        body = b"" if value is None else json.dumps(value).encode()
        self.send_response(status)
        for k, v in {"Content-Type": "application/json", **headers, "Content-Length": str(len(body))}.items():
            self.send_header(k.replace("_", "-"), v)
        self.end_headers()
        self.wfile.write(body)

    def refuse(self, status, reason):
        self.reply(status, {"error": {"code": status, "message": f"{SESSION} {TOKEN}", "errors": [{"reason": reason}]}})

    def drop(self):
        self.close_connection = True
        self.connection.close()

    def do_GET(self):
        s, path = self.server, urlsplit(self.path)
        name = path.path.rpartition("/")[2]
        s.calls.append(name)
        if name == "channels":
            item = {"id": s.channel, "snippet": {"title": "試しのチャンネル"}, "contentDetails": {"relatedPlaylists": {"uploads": "UPLOADS"}}}
            return self.reply(200, {"items": [item]})
        if name == "playlistItems":
            return self.reply(200, {"items": [{"contentDetails": {"videoId": v["id"]}} for v in s.videos]})
        wanted = parse_qs(path.query)["id"][0].split(",")
        self.reply(200, {"items": [v for v in s.videos if v["id"] in wanted]})

    def do_POST(self):
        s = self.server
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/token":
            s.calls.append("token")
            if s.faults[:1] == ["revoked"]:
                return self.reply(400, {"error": "invalid_grant", "error_description": "SECRET-refresh"})
            first = {"refresh_token": "SECRET-refresh", "scope": s.granted} if b"authorization_code" in raw else {}
            return self.reply(200, {"access_token": TOKEN, "expires_in": 3600, "token_type": "Bearer", **first})
        s.calls.append("insert")
        if s.faults[:1] == ["quota"]:
            s.faults.pop(0)
            return self.refuse(403, "quotaExceeded")
        body = json.loads(raw)
        # part に無い項目は保存されないので、食い違いを見逃さない
        if set(parse_qs(urlsplit(self.path).query)["part"][0].split(",")) != set(body):
            return self.refuse(400, "unexpectedPart")
        s.bodies.append(body)
        s.data, s.total, s.dead = bytearray(), int(self.headers["X-Upload-Content-Length"]), False
        self.reply(200, Location=f"https://www.googleapis.com/upload?upload_id={SESSION}")

    def do_PUT(self):
        s, ranged, left = self.server, self.headers["Content-Range"], int(self.headers["Content-Length"])
        sent = re.match(r"bytes (\d+)-", ranged)
        s.calls.append("send" if sent else "ask")
        fault = s.faults.pop(0) if sent and s.faults else None
        if fault == "dead" or s.dead:
            s.dead = True
            self.rfile.read(left)
            return self.refuse(404, "notFound")
        if not sent and s.refusals:
            return self.refuse(*s.refusals.pop(0))
        if sent and s.stuck:
            return self.drop()
        if sent:
            if int(sent[1]) != len(s.data):
                self.rfile.read(left)
                return self.refuse(400, "badRequest")
            stop = left // 2 if fault in ("drop", "act", 503, 401, 403, 400) else 0
            while left > stop:
                data = self.rfile.read(min(65536, left - stop))
                s.data += data
                left -= len(data)
            # act が真を返したら、切らずに受け取り続ける
            if fault == "drop" or fault == "act" and not s.act():
                return self.drop()
            while left and (data := self.rfile.read(min(65536, left))):
                left -= len(data)
            if left:
                return
            if fault in (503, 401, 403, 400):
                return self.refuse(fault, {503: "backendError", 401: "authError", 403: "rateLimitExceeded", 400: "badRequest"}[fault])
        if len(s.data) == s.total:
            if not s.videos or s.videos[-1].get("session") != len(s.bodies):
                s.finish()
                s.videos[-1]["session"] = len(s.bodies)
            if fault in ("lost", "lost-dead"):
                s.dead = fault == "lost-dead"
                return self.drop()
            return self.reply(200, s.videos[-1])
        self.reply(308, **({"Range": f"bytes=0-{len(s.data) - 1}"} if s.data else {}))


def main():
    """本物のコマンドを、相手だけを替えて動かす。"""
    job = json.loads(sys.argv[1])
    sys.path.insert(0, job["scripts"])
    from drs import youtube
    from youtube import main as run

    real = youtube.transport

    def transport():
        http = real()
        send, http.timeout = http.request, 5
        http.request = lambda uri, *a, **k: send(re.sub(r"^https://[^/]+", job["url"], uri), *a, **k)
        return http

    class Browser:
        """利用者の代わりに、許可の画面で選んだ結果だけを返す。"""

        def open(self, url, **_):
            asked = {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
            answer = {"code": "SECRET-code"} if job["consent"] == "yes" else {"error": "access_denied"}
            back = f"{asked['redirect_uri']}?{urlencode({**answer, 'state': asked['state']})}"
            if job["consent"] != "silent":
                threading.Thread(target=lambda: urlopen(back).read(), daemon=True).start()

    def browser(_=None):
        if job["consent"] == "none":
            raise webbrowser.Error
        return Browser()

    webbrowser.get = browser
    # 手元の相手は TLS を使わない
    os.environ["OAUTHLIB_INSECURE_TRANSPORT"] = "1"
    youtube.LOGIN_TIMEOUT = 0.5 if job["consent"] == "silent" else 20
    youtube.transport = transport
    waits = []
    youtube.time = type("Clock", (), {"monotonic": staticmethod(time.monotonic), "sleep": staticmethod(waits.append)})
    if job.get("umask") is not None:
        os.umask(job["umask"])
    code = run(sys.argv[2:])
    if job.get("waits"):
        Path(job["waits"]).write_text(json.dumps(waits), encoding="utf-8")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
