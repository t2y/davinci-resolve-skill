"""実際の YouTube には接続せず、手元の偽の相手とだけやり取りする。"""

import json
import os
import subprocess
import unittest
from pathlib import Path
from unittest import mock

from drs import cli, environment, youtube
from drs.project import Project
from drs.util import SkillError, file_sha256, write_json, write_private

from .fake_youtube import SESSION, TOKEN, Server
from .helpers import SCRIPTS, TempCase, google_python, make_video

GOOGLE_PYTHON = google_python()
META = {"title": "試しの題名", "description": "説明", "tags": ["a b"], "category_id": "19",
        "language": "ja", "audio_language": "en-US", "made_for_kids": False, "contains_synthetic_media": False,
        "paid_promotion": False}
SECRETS = (TOKEN, SESSION, "SECRET-refresh", "SECRET-client", "SECRET-code")
QUOTE = "この内容で上げてください"


class MetadataTest(TempCase):
    def test_公開範囲はprivateだけを受け付け必ず明示する(self):
        for value in (META, {**META, "privacy": "private"}):
            self.assertEqual(youtube.check_metadata(value)["status"]["privacyStatus"], "private")
        for privacy in ("public", "unlisted", None):
            with self.assertRaisesRegex(SkillError, "private だけ"):
                youtube.check_metadata({**META, "privacy": privacy})

    def test_題名のほかは省け_省いた項目は送らない(self):
        self.assertEqual(youtube.check_metadata({"title": "題名"}), {"snippet": {"title": "題名"}, "status": {"privacyStatus": "private"}})
        self.assertEqual(youtube.check_metadata(META), {
            "snippet": {"title": "試しの題名", "description": "説明", "tags": ["a b"], "categoryId": "19",
                        "defaultLanguage": "ja", "defaultAudioLanguage": "en-US"},
            "status": {"privacyStatus": "private", "selfDeclaredMadeForKids": False, "containsSyntheticMedia": False},
            "paidProductPlacementDetails": {"hasPaidProductPlacement": False}})
        with self.assertRaisesRegex(SkillError, "title"):
            youtube.check_metadata({k: v for k, v in META.items() if k != "title"})

    def test_子ども向けの動画を断る(self):
        with self.assertRaisesRegex(SkillError, "子ども向け"):
            youtube.check_metadata({**META, "made_for_kids": True})

    def test_受け付けられない内容を送る前に断る(self):
        for change, message in (({"publish_at": "x"}, "知らない項目"), ({"title": " "}, "題名"), ({"title": "あ" * 101}, "題名"),
                                ({"description": "あ" * 5001}, "説明文"), ({"description": "a<b"}, "< と >"), ({"tags": "a"}, "tags"),
                                ({"tags": ["a" * 60] * 9}, "500 文字"), ({"category_id": "travel"}, "番号"),
                                ({"language": "日本語"}, "符号.*: language"), ({"audio_language": ""}, "符号.*: audio_language"),
                                ({"description": None}, "description"), ({"made_for_kids": None}, "made_for_kids"),
                                ({"contains_synthetic_media": "false"}, "contains_synthetic_media"), ({"paid_promotion": "no"}, "paid_promotion")):
            with self.subTest(change=change), self.assertRaisesRegex(SkillError, message):
                youtube.check_metadata({**META, **change})

    def test_上限ちょうどは受け付ける(self):
        youtube.check_metadata({**META, "title": "あ" * 100, "description": "a" * 5000, "tags": ["a" * 99] * 4 + ["b" * 100]})


class DefaultsTest(TempCase):
    def add(self, value, defaults):
        path = youtube.defaults_path("default")
        write_json(path, defaults)
        return youtube.add_defaults(value, path)

    def test_動画ごとの値を優先し_書いていない項目だけを補う(self):
        value, used = self.add({"title": "題名", "tags": [], "made_for_kids": False},
                               {"description": "いつもの説明", "tags": ["a"], "category_id": "19", "language": "ja", "made_for_kids": True})
        self.assertEqual(value, {"title": "題名", "description": "いつもの説明", "tags": [], "category_id": "19", "language": "ja", "made_for_kids": False})
        self.assertEqual(used, ["category_id", "description", "language"])

    def test_既定値のファイルが無ければ何も補わない(self):
        self.assertEqual(youtube.add_defaults({"title": "題名"}, youtube.defaults_path("default")), ({"title": "題名"}, []))

    def test_既定値に題名と公開範囲を書けない(self):
        for defaults in ({"title": "題名"}, {"privacy": "private"}, {"privacy": "public"}, ["a"]):
            with self.subTest(defaults=defaults), self.assertRaisesRegex(SkillError, "default.json"):
                self.add({"title": "題名"}, defaults)

    def test_認証情報のフォルダーの外に置く(self):
        self.assertNotIn(youtube.config_root(), youtube.defaults_path("default").parents)


class FileTest(TempCase):
    def file(self, name="movie.mp4"):
        path = self.tmp / name
        path.write_bytes(b"x")
        return path

    def test_確かめ終わっていないdraftを断る(self):
        with self.assertRaisesRegex(SkillError, "finish"):
            youtube.check_file(self.file("movie-draft.mp4"))

    def test_長すぎる動画を断る(self):
        with mock.patch.object(youtube, "length_of", lambda _: 12 * 3600 + 1), self.assertRaisesRegex(SkillError, "12 時間"):
            youtube.check_file(self.file())

    def test_地図を使った動画は説明文に出典が要る(self):
        path = self.file()
        write_json(self.tmp / "movie-settings.json", {"map": {"credit": "地図の出典"}})
        with self.assertRaisesRegex(SkillError, "地図の出典"):
            youtube.check_finished(path, {}, None, "説明")
        youtube.check_finished(path, {}, None, "説明\n地図の出典")

    def test_作業フォルダーの同意と完成品を照合する(self):
        path = self.file()
        stat = path.stat()
        file = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        record = {"file": str(self.tmp / "output" / "movie-draft.mp4"), **file}
        write_json(self.tmp / "output" / "movie-settings.json", {"map": {"credit": "地図の出典"}})
        with self.assertRaises(SkillError):
            youtube.check_finished(path, file, self.tmp / "work", "地図の出典")
        with mock.patch.object(Project, "require"), mock.patch.object(Project, "record", lambda *a: record):
            youtube.check_finished(path, file, self.tmp / "work", "地図の出典")
            with self.assertRaisesRegex(SkillError, "地図の出典"):
                youtube.check_finished(path, file, self.tmp / "work", "説明")
            with self.assertRaisesRegex(SkillError, "違うファイル"):
                youtube.check_finished(path, {**file, "size": 2}, self.tmp / "work", "地図の出典")


class PrivateFileTest(TempCase):
    def test_umaskが緩くても本人だけが読める(self):
        before = os.umask(0)
        self.addCleanup(os.umask, before)
        path = youtube.config_root() / "main" / "token.json"
        write_private(path, {"a": 1})
        self.assertEqual([p.stat().st_mode & 0o777 for p in (path, path.parent, path.parent.parent)], [0o600, 0o700, 0o700])
        self.assertEqual(youtube.read_private(path), {"a": 1})

    def test_ほかの利用者が読めるものを使わない(self):
        path = youtube.config_root() / "main" / "token.json"
        for loose, mode in ((path, 0o640), (path.parent, 0o750)):
            write_private(path, {})
            path.parent.chmod(0o700)
            loose.chmod(mode)
            with self.assertRaisesRegex(SkillError, "chmod"):
                youtube.read_private(path)
        with self.assertRaisesRegex(SkillError, "chmod"):
            youtube.profile_folder("main")

    def test_プロファイルの名前で外のフォルダーを指せない(self):
        for name in ("../x", "a/b", "", "."):
            with self.assertRaises(SkillError):
                youtube.profile_folder(name)


class EntryTest(TempCase):
    def test_引数を変えずに専用のPythonへ渡す(self):
        python = self.tmp / "data" / "venv-youtube" / "bin" / "python"
        with self.assertRaisesRegex(SkillError, "setup"):
            cli.cmd_youtube(cli.parser().parse_args(["youtube", "channel"]))
        python.parent.mkdir(parents=True)
        python.touch()
        with mock.patch.object(os, "execv") as run:
            cli.main(["youtube", "upload", "a.mp4", "--quote", "-w と言われた", "--help"])
        run.assert_called_once_with(python, [str(python), str(environment.SCRIPTS / "youtube.py"), "upload", "a.mp4", "--quote", "-w と言われた", "--help"])

    def test_setupは2つのPythonを分けて作る(self):
        with mock.patch.object(environment, "_install") as install, mock.patch.object(environment, "fetch_model"):
            environment.setup(yes=True)
        self.assertEqual([(c.args[0].name, c.args[1]) for c in install.call_args_list],
                         [("venv", "requirements.txt"), ("venv-youtube", "requirements-youtube.txt")])

    def test_動画の道具と共通のパッケージは_同じ版を使う(self):
        # CI は両方を 1 つの環境に入れるので、ずれると、動画のテストが利用者と違う版で動く
        read = lambda n: dict(line.split()[0].split("==") for line in (SCRIPTS / n).read_text().splitlines() if "==" in line)
        video, upload = read("requirements.txt"), read("requirements-youtube.txt")
        shared = video.keys() & upload.keys()
        self.assertEqual({k: upload[k] for k in shared}, {k: video[k] for k in shared})


@unittest.skipUnless(GOOGLE_PYTHON, "Google のライブラリーが無い")
class ApiCase(TempCase):
    def setUp(self):
        super().setUp()
        self.video = make_video(self.tmp / "movie.mp4", 1, audio=None)
        with open(self.video, "ab") as f:
            f.write(os.urandom(12_000_000))
        self.meta = self.tmp / "meta.json"
        write_json(self.meta, META)
        self.folder = youtube.config_root() / "default"

    def serve(self, *faults, channel="CHANNEL", bound="CHANNEL"):
        server = Server(faults, channel)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.server = server
        write_private(self.folder / "channel.json", {"id": bound, "title": "試し"})
        write_private(self.folder / "token.json", {"client_id": "id", "client_secret": "SECRET-client", "refresh_token": "SECRET-refresh",
                                                   "token_uri": f"{server.url}/token"})
        return server

    def start(self, *args, **job):
        job = json.dumps({"consent": "yes", **job, "url": self.server.url, "scripts": str(SCRIPTS), "umask": 0, "waits": str(self.tmp / "waits.json")})
        return subprocess.Popen([GOOGLE_PYTHON, Path(__file__).with_name("fake_youtube.py"), job, *map(str, args)],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def call(self, *args, code=0, **job):
        process = self.start(*args, **job)
        out, err = process.communicate(timeout=40)
        for secret in SECRETS:
            self.assertNotIn(secret, out + err)
        self.assertEqual(process.returncode, code, err)
        self.err = err
        return json.loads(out) if out else None

    def show(self, *extra):
        return self.call("upload", self.video, "--metadata", self.meta, *extra)

    def send(self, *extra, code=0):
        return self.call("upload", self.video, "--metadata", self.meta, "--quote", QUOTE, *extra, code=code)

    def arrived(self, videos=1):
        self.assertEqual(self.server.sha256(), file_sha256(self.video))
        self.assertEqual(len(self.server.videos), videos)


class UploadTest(ApiCase):
    def test_同意のあとに1回の要求で非公開のまま送る(self):
        server = self.serve()
        shown = self.show()
        self.assertEqual((shown["uploaded"], shown["privacy"], shown["title"]), (False, "private", META["title"]))
        self.assertEqual(server.count("insert"), 0)
        done = self.send()
        self.assertEqual((done["video_id"], done["channel_id"], done["privacy"]), ("VIDEO1", "CHANNEL", "private"))
        self.assertEqual((server.count("insert"), server.count("send")), (1, 1))
        self.assertEqual(server.bodies[0]["status"], {"privacyStatus": "private", "selfDeclaredMadeForKids": False, "containsSyntheticMedia": False})
        self.assertEqual(server.bodies[0]["paidProductPlacementDetails"], {"hasPaidProductPlacement": False})
        self.arrived()
        for path in (youtube.state_root(), *youtube.state_root().iterdir()):
            self.assertEqual(path.stat().st_mode & 0o077, 0, path)

    def test_題名だけでも_任せる項目を示してから非公開で送る(self):
        server = self.serve()
        write_json(self.meta, {"title": "題名"})
        shown = self.show()
        self.assertEqual({k for k, v in shown.items() if v == youtube.OMITTED}, set(META) - {"title"})
        self.assertEqual(self.send()["privacy"], "private")
        self.assertEqual(server.bodies, [{"snippet": {"title": "題名"}, "status": {"privacyStatus": "private"}}])

    def test_既定値を示してから送り_同意のあとで変わったら止まる(self):
        server = self.serve()
        write_json(self.meta, {"title": "題名"})
        write_json(youtube.defaults_path("other"), {"description": "別のチャンネルの説明"})
        write_json(youtube.defaults_path("default"), {"description": "いつもの説明", "made_for_kids": False})
        shown = self.show()
        self.assertEqual((shown["description"], shown["made_for_kids"], shown["tags"]), ("いつもの説明", False, youtube.OMITTED))
        self.assertEqual(shown["from_defaults"], ["description", "made_for_kids"])
        write_json(youtube.defaults_path("default"), {"description": "変えた説明"})
        self.send(code=1)
        self.assertIn("もう一度同意", self.err)
        self.assertEqual(server.count("insert"), 0)
        self.show()
        self.send()
        self.assertEqual(server.bodies, [{"snippet": {"title": "題名", "description": "変えた説明"}, "status": {"privacyStatus": "private"}}])

    def test_同意が無いか内容が変わったら送らない(self):
        self.serve()
        self.send(code=1)
        self.show()
        write_json(self.meta, {**META, "title": "別の題名"})
        self.send(code=1)
        self.assertIn("もう一度同意", self.err)
        self.assertEqual(self.server.count("insert"), 0)

    def test_チャンネルが違えば送らない(self):
        self.serve(channel="OTHER")
        self.call("upload", self.video, "--metadata", self.meta, "--quote", QUOTE, code=1)
        self.assertIn("違うので、送りません", self.err)
        self.assertEqual(self.server.count("insert"), 0)

    def test_強制終了しても次の実行が続きから送る(self):
        server = self.serve("act")
        self.show()
        process = self.start("upload", self.video, "--metadata", self.meta, "--quote", QUOTE)
        server.act = process.kill
        process.communicate(timeout=40)
        self.assertLess(len(server.data), self.video.stat().st_size)
        self.send()
        self.assertEqual((server.count("insert"), server.count("send")), (1, 2))
        self.arrived()

    def test_失敗のあとは位置を尋ねて続きを送る(self):
        for fault in ("drop", 503, 401):
            with self.subTest(fault=fault):
                os.utime(self.video, ns=(1, self.video.stat().st_mtime_ns + 1))
                server = self.serve(fault)
                self.show()
                self.send()
                self.assertEqual((server.count("insert"), server.count("ask"), server.count("send")), (1, 1, 2))
                self.assertEqual(server.count("token"), 3 if fault == 401 else 2)
                self.arrived()

    def test_最後の応答を失っても2本にならない(self):
        server = self.serve("lost")
        self.show()
        self.assertEqual(self.send()["video_id"], "VIDEO1")
        self.assertNotIn("TimeoutError", self.err)
        self.assertTrue(self.send()["already_uploaded"])
        self.assertTrue(self.show()["already_uploaded"])
        self.assertEqual(server.count("insert"), 1)
        self.arrived()

    def test_位置の問い合わせを断られても_続きを尋ねられるようにしておく(self):
        for fault, status, reason, sends in (("lost", 403, "rateLimitExceeded", 0), ("lost", 429, "rateLimitExceeded", 0),
                                             ("lost", 400, "badRequest", 0), ("drop", 429, "rateLimitExceeded", 1)):
            with self.subTest(fault=fault, status=status):
                os.utime(self.video, ns=(1, self.video.stat().st_mtime_ns + 1))
                server = self.serve(fault)
                server.refusals = [(status, reason)]
                self.show()
                self.send(code=1)
                self.assertIn(str(status), self.err)
                before = server.count("send")
                self.assertEqual(self.send()["video_id"], "VIDEO1")
                self.assertEqual((server.count("insert"), server.count("send") - before), (1, sends))
                self.arrived()

    def test_中身を送って一時的に断られても_続きから送る(self):
        server = self.serve(403)
        self.show()
        self.send(code=1)
        self.send()
        self.assertEqual((server.count("insert"), server.count("send")), (1, 2))
        self.arrived()

    def test_進まなければ間を延ばしながら10回で止まる(self):
        self.serve().stuck = True
        self.show()
        self.send(code=1)
        waits = json.loads((self.tmp / "waits.json").read_text())
        self.assertEqual(len(waits), 9)
        self.assertGreater(waits[-1], waits[0])
        self.assertLessEqual(max(waits), 64)
        self.assertIn("続きから送れます", self.err)

    def test_断られたら繰り返さず理由の符号を示す(self):
        server = self.serve("quota")
        self.show()
        self.send(code=1)
        self.assertIn("quotaExceeded", self.err)
        self.assertEqual(server.count("insert"), 1)
        server.faults = [400]
        self.send(code=1)
        self.assertEqual((server.count("insert"), server.count("send")), (2, 1))
        self.send()
        self.arrived()

    def test_セッションが切れて動画も無ければ勝手に送り直さない(self):
        server = self.serve("dead")
        self.show()
        self.send(code=1)
        self.assertIn("YouTube Studio", self.err)
        self.send(code=1)
        self.assertEqual(server.count("insert"), 1)
        self.send("--again", code=1)
        self.assertTrue(self.show("--again")["again"])
        self.send("--again")
        self.assertEqual(server.count("insert"), 2)
        self.arrived()

    def test_セッションが切れても上がり終えていれば見つける(self):
        server = self.serve("lost-dead")
        self.show()
        self.assertEqual(self.send()["video_id"], "VIDEO1")
        self.assertEqual(server.count("insert"), 1)

    def test_上げ直しの途中で止まっても続きから送り1回の同意で3本目を作らない(self):
        server = self.serve()
        self.show()
        self.send()
        self.send("--again", code=1)
        self.show("--again")
        server.faults = ["act"]
        process = self.start("upload", self.video, "--metadata", self.meta, "--quote", QUOTE, "--again")
        server.act = process.kill
        process.communicate(timeout=40)
        self.assertEqual(self.send("--again")["video_id"], "VIDEO2")
        self.assertEqual(self.send("--again")["video_id"], "VIDEO2")
        self.assertEqual(server.count("insert"), 2)
        self.arrived(2)

    def test_送っている途中でファイルが変わったら止まる(self):
        with open(self.video, "ab") as f:
            f.write(os.urandom(40_000_000))
        server = self.serve("act")
        self.show()

        def change():
            os.utime(self.video, ns=(1, 1))
            return True

        server.act = change
        self.send(code=1)
        self.assertIn("ファイルが変わった", self.err)
        self.assertEqual(server.videos, [])
        self.call("upload", self.video, "--metadata", self.meta, code=1)
        self.assertIn("--again", self.err)
        self.show("--again")
        self.send("--again")
        self.arrived()

    def test_公開で上がったら知らせて失敗にする(self):
        self.serve().privacy = "public"
        self.show()
        self.send(code=1)
        self.assertIn("すぐに YouTube Studio", self.err)

    def test_同じ動画を同時に送らない(self):
        self.serve()
        self.show()
        with youtube.locked(next(youtube.state_root().glob("*.json"))):
            self.send(code=1)
        self.assertIn("別のコマンド", self.err)


class AccountTest(ApiCase):
    def test_失効したら認証を始めずに案内する(self):
        self.serve("revoked")
        self.call("channel", code=1)
        self.assertIn("auth login", self.err)
        status = self.call("auth", "status")
        self.assertEqual((status["logged_in"], status["usable"]), (True, False))

    def test_チャンネルと処理の状態を示す(self):
        self.serve()
        self.assertTrue(self.call("channel")["matches_profile"])
        self.assertTrue(self.call("auth", "status")["usable"])
        self.show()
        self.send()
        self.assertEqual(self.call("status", "VIDEO1")["processing"], "processing")
        self.call("status", "NONE", code=1)

    def client(self, kind="installed"):
        path = self.tmp / "client.json"
        write_json(path, {kind: {"client_id": "id", "client_secret": "SECRET-client", "auth_uri": "http://example.com/auth",
                                 "token_uri": f"{self.server.url}/token"}})
        return path

    def test_loginでチャンネルを結び付け標準出力はJSONだけにする(self):
        self.serve()
        self.call("auth", "logout")
        done = self.call("auth", "login", "--client", self.client())
        self.assertEqual((done["channel_id"], done["channel"]), ("CHANNEL", "試しのチャンネル"))
        self.assertEqual({p.name: p.stat().st_mode & 0o777 for p in self.folder.iterdir()},
                         dict.fromkeys(("client.json", "token.json", "channel.json"), 0o600))
        self.assertNotIn(TOKEN, (self.folder / "token.json").read_text())
        self.assertTrue(self.call("channel")["matches_profile"])
        self.call("auth", "login")

    def test_loginで許可が足りないか別のチャンネルなら結び付けない(self):
        self.serve(channel="OTHER")
        before = {p.name: p.read_bytes() for p in self.folder.iterdir()}
        self.call("auth", "login", "--client", self.client(), code=1)
        self.assertIn("別のチャンネル", self.err)
        self.server.granted = youtube.SCOPES[0]
        self.call("auth", "login", "--client", self.client(), code=1)
        self.assertIn("許可が足りません", self.err)
        for consent, message in (("no", "許可が選ばれなかった"), ("silent", "時間内に"), ("none", "ブラウザーを開けません")):
            self.call("auth", "login", "--client", self.client(), code=1, consent=consent)
            self.assertIn(message, self.err)
        self.call("auth", "login", "--client", self.client("web"), code=1)
        self.assertIn("Desktop app", self.err)
        self.assertEqual({p.name: p.read_bytes() for p in self.folder.iterdir()}, before)

    def test_logoutで認証情報が残らない(self):
        self.serve()
        self.assertEqual(self.call("auth", "logout")["removed"], ["token.json", "channel.json"])
        self.assertEqual(list(self.folder.iterdir()), [])
        self.assertFalse(self.call("auth", "status")["logged_in"])
        self.call("channel", code=1)

