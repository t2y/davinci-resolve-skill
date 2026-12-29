"""認証情報とセッションの URI は、それだけで動画を送れる秘密の値なので、画面にも例外の文にも出さない。"""

import contextlib
import fcntl
import http.client
import json
import mimetypes
import os
import random
import re
import shutil
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path

from .project import Project
from .util import SkillError, digest, hms, info, private_dir, read_json, run, write_private

SCOPES = ["https://www.googleapis.com/auth/youtube.upload", "https://www.googleapis.com/auth/youtube.readonly"]
REVOKE = "https://oauth2.googleapis.com/revoke"
MAX_BYTES = 256 * 1024**3
MAX_SECONDS = 12 * 3600
CHUNK_UNIT = 256 * 1024
TRIES = 10
LONGEST_WAIT = 64  # 秒
REPORT_EVERY = 5  # 秒
LOGIN_TIMEOUT = 600  # 秒
LANGUAGES = {"language", "audio_language"}
TEXT = {"title", "description", "category_id"} | LANGUAGES
FLAGS = {"made_for_kids", "contains_synthetic_media", "paid_promotion"}
SNIPPET = {"title": "title", "description": "description", "tags": "tags", "category_id": "categoryId",
           "language": "defaultLanguage", "audio_language": "defaultAudioLanguage"}
STATUS = {"made_for_kids": "selfDeclaredMadeForKids", "contains_synthetic_media": "containsSyntheticMedia"}
PAID = {"paid_promotion": "hasPaidProductPlacement"}
PARTS = {"snippet": SNIPPET, "status": STATUS, "paidProductPlacementDetails": PAID}
DEFAULTS = {k for names in PARTS.values() for k in names} - {"title"}
OMITTED = "未指定 (YouTube に任せる)"
HINTS = {
    "quotaExceeded": "API の 1 日の割り当てを使い切りました。太平洋時間の 0 時に戻ります",
    "uploadLimitExceeded": "チャンネルの 1 日のアップロードの上限に達しました。時間をおいてください",
    "youtubeSignupRequired": "この Google アカウントには YouTube のチャンネルがありません",
    "accessNotConfigured": "Google Cloud のプロジェクトで YouTube Data API v3 を有効にしてください",
    "insufficientPermissions": "許可が足りません。`resolve-skill youtube auth login` をやり直してください",
    "invalidTitle": "題名が受け付けられませんでした",
    "invalidDescription": "説明文が受け付けられませんでした",
    "invalidTags": "タグが受け付けられませんでした",
    "invalidCategoryId": "カテゴリーの番号が受け付けられませんでした",
}


def show(value) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def _root(variable: str, default: str, name: str = "youtube") -> Path:
    return Path(os.environ.get(variable) or Path.home() / default) / "davinci-resolve-skill" / name


def config_root() -> Path:
    return _root("XDG_CONFIG_HOME", ".config")


def defaults_path(profile: str) -> Path:
    """エージェントも読み書きするので、開いてはいけない認証情報とは、フォルダーを分ける。"""
    return _root("XDG_CONFIG_HOME", ".config", "youtube-defaults") / f"{profile}.json"


def state_root() -> Path:
    return _root("XDG_STATE_HOME", ".local/state")


def check_private(path: Path) -> None:
    if path.stat().st_mode & 0o077:
        raise SkillError(f"{path} をほかの利用者が読める設定になっています。`chmod {700 if path.is_dir() else 600}` で直してください")


def read_private(path: Path):
    for p in (config_root(), state_root(), path.parent, path):
        if p.exists():
            check_private(p)
    return read_json(path)


# --- 認証 ---


def profile_folder(name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise SkillError("プロファイルの名前には、英数字と - と _ だけを使ってください")
    folder = config_root() / name
    for p in (config_root(), folder):
        if p.exists():
            check_private(p)
    return folder


def transport():
    from googleapiclient.http import build_http

    return build_http()


def _client(path: Path) -> dict:
    value = read_json(path)
    if not isinstance(value, dict) or not {"client_id", "client_secret", "token_uri"} <= set(value.get("installed") or {}):
        raise SkillError("OAuth クライアントの JSON ではありません。種類が「Desktop app」のクライアントを作り、その JSON を指定してください")
    return value


def credentials(folder: Path):
    from google.oauth2.credentials import Credentials

    path = folder / "token.json"
    if not path.is_file():
        raise SkillError("認証がまだです。利用者に、端末で `resolve-skill youtube auth login` を実行してもらってください")
    return Credentials.from_authorized_user_info(read_private(path), SCOPES)


def refresh(creds, folder: Path) -> None:
    from google_auth_httplib2 import Request

    before = creds.refresh_token
    creds.refresh(Request(transport()))
    if creds.refresh_token != before:
        save_token(creds, folder)


def save_token(creds, folder: Path) -> None:
    # Access Token は毎回取り直せるので、残さない
    write_private(folder / "token.json", json.loads(creds.to_json(strip=["token", "expiry"])))


def service(creds):
    from google_auth_httplib2 import AuthorizedHttp
    from googleapiclient.discovery import build

    # 401 のあとの送り直しを任せると、読み終えた動画の続きから送られ、中身が壊れる
    return build("youtube", "v3", http=AuthorizedHttp(creds, http=transport(), refresh_status_codes=()), static_discovery=True)


def my_channel(youtube, part: str = "id,snippet") -> dict:
    items = youtube.channels().list(part=part, mine=True).execute().get("items") or []
    if len(items) != 1:
        raise SkillError("認証した相手のチャンネルを 1 つに決められません。`auth login` で、上げる先のチャンネルを選んでください")
    return items[0]


def connect(profile: str) -> tuple:
    folder = profile_folder(profile)
    creds = credentials(folder)
    refresh(creds, folder)
    return creds, service(creds), folder


def login(a) -> dict:
    from google_auth_oauthlib.flow import InstalledAppFlow, WSGITimeoutError
    from oauthlib.oauth2 import AccessDeniedError

    folder = profile_folder(a.profile)
    saved = folder / "client.json"
    if not a.client and not saved.is_file():
        raise SkillError("--client に、Google Cloud で保存した OAuth クライアントの JSON を指定してください")
    client = _client(Path(a.client).expanduser()) if a.client else read_private(saved)
    flow = InstalledAppFlow.from_client_config(client, SCOPES)
    info("ブラウザーで認証してください。アカウントを選ぶ画面では、上げる先のチャンネルを選びます")
    # ライブラリーが認証の URL を標準出力に書くので、JSON に混ざらないようにする
    lacking = "必要な許可が足りません。もう一度実行し、求められた許可をすべて選んでください"
    try:
        with contextlib.redirect_stdout(sys.stderr):
            creds = flow.run_local_server(host="127.0.0.1", port=0, timeout_seconds=LOGIN_TIMEOUT, prompt="select_account consent",
                                          authorization_prompt_message="ブラウザーが開かなければ、次の URL を開いてください:\n{url}")
    except Warning:
        # 許可の一部だけを選ぶと、oauthlib は警告の型をそのまま例外として投げる
        raise SkillError(lacking) from None
    except AccessDeniedError:
        raise SkillError("ブラウザーで許可が選ばれなかったので、認証していません。もう一度実行してください") from None
    except WSGITimeoutError:
        raise SkillError("時間内に認証が終わりませんでした。もう一度実行してください") from None
    except webbrowser.Error:
        raise SkillError("ブラウザーを開けません。画面のある端末で実行してください") from None
    if not creds.refresh_token or not set(SCOPES) <= set(creds.granted_scopes or creds.scopes or []):
        raise SkillError(lacking)
    found = my_channel(service(creds))
    bound = folder / "channel.json"
    if bound.is_file() and read_private(bound)["id"] != found["id"]:
        raise SkillError(f"プロファイル {a.profile} は別のチャンネルに結び付いています。別の --profile を付けるか、先に `auth logout` を実行してください")
    write_private(saved, client)
    save_token(creds, folder)
    write_private(bound, {"id": found["id"], "title": found["snippet"]["title"]})
    return {"profile": a.profile, "channel_id": found["id"], "channel": found["snippet"]["title"]}


def auth_status(a) -> dict:
    from google.auth.exceptions import RefreshError

    folder = profile_folder(a.profile)
    if not (folder / "token.json").is_file():
        return {"profile": a.profile, "logged_in": False}
    result = {"profile": a.profile, "logged_in": True, "scopes": SCOPES, "channel_id": read_private(folder / "channel.json")["id"]}
    try:
        refresh(credentials(folder), folder)
        return {**result, "usable": True}
    except RefreshError as e:
        return {**result, "usable": False, "reason": explain(e)}


def logout(a) -> dict:
    folder = profile_folder(a.profile)
    if a.revoke:
        from urllib.parse import urlencode

        reply, _ = transport().request(REVOKE, "POST", body=urlencode({"token": credentials(folder).refresh_token}),
                                       headers={"Content-Type": "application/x-www-form-urlencoded"})
        if reply.status != 200:
            raise SkillError("Google の側の許可を取り消せなかったので、手元の認証情報も残しました。"
                             "Google アカウントの設定で許可を消してから、--revoke を付けずに実行してください")
    gone = [name for name in ("token.json", "channel.json", "client.json") if (folder / name).is_file()]
    for name in gone:
        (folder / name).unlink()
    return {"profile": a.profile, "removed": gone, "revoked": a.revoke}


def channel(a) -> dict:
    _, youtube, folder = connect(a.profile)
    found = my_channel(youtube)
    return {"profile": a.profile, "channel_id": found["id"], "channel": found["snippet"]["title"],
            "matches_profile": found["id"] == read_private(folder / "channel.json")["id"]}


def explain(e: Exception) -> str:
    """例外の文には URI や応答の中身が入ることがあるので、種類と理由の符号だけを使う。"""
    from google.auth.exceptions import RefreshError
    from googleapiclient.errors import HttpError

    if isinstance(e, HttpError):
        reason = reason_of(e)
        return f"YouTube が {e.resp.status} ({reason or '理由は不明'}) を返しました。{HINTS.get(reason, '')}".rstrip()
    if isinstance(e, RefreshError):
        return "認証が失効したか、取り消されています。利用者に、端末で `resolve-skill youtube auth login` を実行してもらってください"
    if isinstance(e, network_errors()):
        return f"通信できませんでした ({type(e).__name__})"
    return f"想定していない問題が起きました ({type(e).__name__})"


def reason_of(e) -> str | None:
    # 例外の error_details には、API の文書に載っている符号が入らないことがある
    try:
        reason = json.loads(e.content)["error"]["errors"][0]["reason"]
    except (ValueError, LookupError, TypeError):
        return None
    return reason if re.fullmatch(r"\w{1,60}", str(reason)) else None


def network_errors() -> tuple:
    import httplib2
    from google.auth.exceptions import TransportError

    return OSError, http.client.HTTPException, httplib2.HttpLib2Error, TransportError


# --- 上げる内容 ---


def add_defaults(value, path: Path) -> tuple[dict, list]:
    if not path.is_file() or not isinstance(value, dict):
        return value, []
    defaults = read_json(path)
    if not isinstance(defaults, dict):
        raise SkillError(f"{path} は、JSON のオブジェクトで書いてください")
    unknown = set(defaults) - DEFAULTS
    if unknown:
        raise SkillError(f"{path} に書けない項目があります: {', '.join(sorted(unknown))}。書けるのは {', '.join(sorted(DEFAULTS))} です")
    return {**defaults, **value}, sorted(set(defaults) - set(value))


def check_metadata(value) -> dict:
    if not isinstance(value, dict):
        raise SkillError("メタデータは、JSON のオブジェクトで書いてください")
    unknown = set(value) - TEXT - FLAGS - {"tags", "privacy"}
    if unknown:
        raise SkillError(f"メタデータに知らない項目があります: {', '.join(sorted(unknown))}")
    if value.get("privacy", "private") != "private":
        raise SkillError("公開範囲は private だけです。公開するときは、上げたあとに利用者が YouTube Studio で変えてください")
    if "title" not in value:
        raise SkillError("メタデータに title (題名) を書いてください")
    wrong = [k for k in sorted(TEXT & set(value)) if not isinstance(value[k], str)]
    if wrong:
        raise SkillError(f"文字で書いてください: {', '.join(wrong)}")
    wrong = [k for k in sorted(FLAGS & set(value)) if not isinstance(value[k], bool)]
    if wrong:
        raise SkillError(f"true か false で書いてください: {', '.join(wrong)}")
    if value.get("made_for_kids"):
        raise SkillError("子ども向けの動画には別の決まりがあるので、扱いません。YouTube Studio から上げてください")
    tags = value.get("tags", [])
    if not isinstance(tags, list) or not all(isinstance(t, str) and t.strip() for t in tags):
        raise SkillError("tags は、文字の並びで書いてください")
    title, text = value["title"], value.get("description", "")
    if not title.strip() or len(title) > 100:
        raise SkillError(f"題名は 1 文字から 100 文字にしてください (今は {len(title)} 文字)")
    if len(text) > 5000:
        raise SkillError(f"説明文は 5,000 文字までです (今は {len(text)} 文字)")
    if set("<>") & set(title + text):
        raise SkillError("題名と説明文に < と > は使えません")
    if sum(len(t) + 2 * (" " in t) for t in tags) + max(0, len(tags) - 1) > 500:
        raise SkillError("タグは合計で 500 文字までです")
    if not re.fullmatch(r"\d+", value.get("category_id", "0")):
        raise SkillError('category_id は "19" のような番号で書いてください')
    wrong = [k for k in sorted(LANGUAGES & set(value)) if not re.fullmatch(r"[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*", value[k])]
    if wrong:
        raise SkillError(f'言語は "ja" や "en-US" のような符号で書いてください: {", ".join(wrong)}')
    if len(text.encode()) > 5000:
        info("注意: 説明文が 5,000 バイトを超えています。YouTube に断られたら短くしてください")
    # 空の値を送ると、YouTube の既定に任せられず、空に決めたことになる
    given = lambda names: {api: value[ours] for ours, api in names.items() if ours in value}
    return {"snippet": given(SNIPPET),
            # 省くと、公開で上がる
            "status": {"privacyStatus": "private", **given(STATUS)},
            # 空で送ると、申告していないのに「いいえ」と申告したことになる
            **({"paidProductPlacementDetails": paid} if (paid := given(PAID)) else {})}


def length_of(path: Path) -> float | None:
    """アップロードだけなら ffmpeg は要らない。"""
    if not shutil.which("ffprobe"):
        return None
    done = run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path], capture=True, check=False, timeout=60)
    try:
        return float(done.stdout)
    except ValueError:
        raise SkillError(f"{path} を動画として読めません") from None


def check_file(path: Path) -> dict:
    if not path.is_file():
        raise SkillError(f"{path} がありません")
    if path.name.endswith("-draft.mp4"):
        raise SkillError("確かめ終わっていない draft です。利用者の同意を得て `resolve-skill finish` を実行してから、完成品を指定してください")
    stat, seconds = path.stat(), length_of(path)
    if not 0 < stat.st_size <= MAX_BYTES:
        raise SkillError("上げられる大きさは、1 バイトから 256 GiB までです")
    if seconds and seconds > MAX_SECONDS:
        raise SkillError("上げられる長さは 12 時間までです")
    if seconds and seconds > 15 * 60:
        info("注意: 15 分を超える動画を上げるには、YouTube で電話番号の確認を済ませておく必要があります")
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "seconds": seconds}


def check_finished(path: Path, file: dict, work, text: str) -> None:
    folders = [(path.parent, path.stem)]
    if work:
        project = Project(work)
        project.require("draft")
        record = project.record("draft")
        if [file["size"], file["mtime_ns"]] != [record["size"], record["mtime_ns"]]:
            raise SkillError("利用者が同意した draft と違うファイルです。`resolve-skill finish` で作った完成品を指定してください")
        folders.append((Path(record["file"]).parent, Path(record["file"]).stem.removesuffix("-draft")))
    for folder, stem in folders:
        settings = folder / f"{stem}-settings.json"
        credit = ((read_json(settings).get("map") if settings.is_file() else None) or {}).get("credit")
        if credit and credit not in text:
            raise SkillError(f"地図の出典が説明文にありません。利用者に確かめて、次の文を加えてください: {credit}")


# --- 送信 ---


def record_path(channel_id: str, file: dict) -> Path:
    return state_root() / f"{digest([channel_id, file['size'], file['mtime_ns']])[:24]}.json"


@contextlib.contextmanager
def locked(path: Path):
    private_dir(state_root())
    check_private(state_root())
    with open(os.open(path.with_suffix(".lock"), os.O_CREAT | os.O_RDWR, 0o600), "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SkillError("同じ動画を、別のコマンドが送っています。終わるのを待ってください") from None
        yield


def changed_uploads(path: Path, channel_id: str, file: dict) -> list:
    """送っている途中で中身を差し替えられると、記録の名前が変わり、前の続きだと分からなくなる。"""
    others = [p for p in state_root().glob("*.json") if p != path]
    return [p for p in others if (r := read_private(p)).get("uri") and r["path"] == file["path"] and r["channel"] == channel_id]


def upload(a) -> dict:
    path = Path(a.file).expanduser().resolve()
    profile_folder(a.profile)
    metadata, defaulted = add_defaults(read_json(Path(a.metadata).expanduser()), defaults_path(a.profile))
    file, body = check_file(path), check_metadata(metadata)
    check_finished(path, file, a.work, body["snippet"].get("description", ""))
    creds, youtube, folder = connect(a.profile)
    found, bound = my_channel(youtube), read_private(folder / "channel.json")
    if found["id"] != bound["id"]:
        raise SkillError("認証した相手が、プロファイルに結び付けたチャンネルと違うので、送りません。`auth login` をやり直してください")
    target = record_path(found["id"], file)
    with locked(target):
        record = read_private(target) if target.is_file() else {"channel": found["id"], "old": []}
        record["path"] = file["path"]
        save = lambda: write_private(target, record)
        stale = changed_uploads(target, found["id"], file)
        if stale and not a.again:
            raise SkillError("前に送りかけたあとで、動画のファイルが変わっています。新しい内容を最初から送るなら、利用者に確かめて --again を付けてください")
        content = {"file": file, "channel": found["id"], "body": body}
        # 送り始めると印が変わるので、上げ直しへの同意は 1 回しか使えない
        history = record.get("video") or record.get("uri") or record.get("lost")
        mark = digest(history or "new")
        asked = record.get("asked", {})
        restart = a.again and record.get("restarted") != asked.get("again")
        if record.get("video") and not a.again:
            info("この動画は、すでに上げています")
            return result(record, file, already=True)
        if a.quote is None:
            record["asked"] = {"content": digest(content), "again": mark if a.again else None}
            save()
            info("まだ送っていません。内容を利用者に示し、同意を得てから --quote を付けて実行してください")
            return {"uploaded": False, "channel": found["snippet"]["title"], "channel_id": found["id"], "privacy": "private", "file": str(path),
                    "size_gb": round(file["size"] / 1e9, 2), "length": hms(file["seconds"]) if file["seconds"] else None,
                    **{ours: body.get(part, {}).get(api, OMITTED) for part, names in PARTS.items() for ours, api in names.items()},
                    "from_defaults": defaulted,
                    "resumes": bool(record.get("uri")) and not a.again, "again": a.again and bool(history)}
        if not a.quote.strip():
            raise SkillError("利用者の発言をそのまま引用してください")
        if asked.get("content") != digest(content) or a.again and (not asked.get("again") or restart and asked["again"] != mark):
            raise SkillError("示した内容と違うか、まだ示していません。--quote を付けずに実行し、内容を示して、もう一度同意を得てください")
        if record.get("video") and not restart:
            return result(record, file, already=True)
        if restart:
            record["old"] += [record["video"]] if record.get("video") else []
            record |= {"video": None, "uri": None, "lost": False, "restarted": mark}
        if record.get("uri") and record["sent_body"] != digest(body):
            raise SkillError("送りかけの動画とメタデータが違います。元に戻すか、利用者に確かめて --again で最初から送ってください")
        record |= {"quote": a.quote, "at": datetime.now().astimezone().isoformat(timespec="seconds"), "sent_body": digest(body)}
        save()
        for old in stale:
            old.unlink()
        reply = find_lost(youtube, file, record, save) if record.get("lost") else send(creds, youtube, folder, file, body, record, save)
        got = {"channel": reply.get("snippet", {}).get("channelId"), "privacy": reply.get("status", {}).get("privacyStatus")}
        record |= {"video": reply["id"], "uri": None, "privacy": got["privacy"]}
        save()
        if got != {"channel": found["id"], "privacy": "private"}:
            raise SkillError(f"動画 {reply['id']} は上がりましたが、チャンネルか公開範囲が指定と違います。すぐに YouTube Studio で確かめてください")
        return result(record, file)


def result(record: dict, file: dict, already: bool = False) -> dict:
    return {"uploaded": True, "already_uploaded": already, "video_id": record["video"], "url": f"https://youtu.be/{record['video']}",
            "channel_id": record["channel"], "privacy": record["privacy"], "file": file["path"]}


class Source:
    """ファイルを読みながら、進み具合を知らせ、差し替えられていないかを確かめる。"""

    def __init__(self, stream, file: dict, started):
        self.stream, self.file, self.started = stream, file, started
        self.begin = self.said = None
        self.ended = False

    def seek(self, *where):
        return self.stream.seek(*where)

    def tell(self):
        return self.stream.tell()

    def read(self, n=-1):
        now = time.monotonic()
        if self.begin is None:
            self.started()
            self.begin, self.said = (now, self.tell()), now
        data = self.stream.read(n)
        if not data:
            # httplib2 は、応答の前に切れると、読み終えた中身を黙って送り直し、相手は来ない中身を待ち続ける
            if self.ended:
                raise ConnectionResetError
            self.ended = True
        place, size = self.tell(), self.file["size"]
        if now - self.said >= REPORT_EVERY or place >= size:
            self.check()
        if now - self.said >= REPORT_EVERY:
            self.said = now
            speed = (place - self.begin[1]) / max(0.001, now - self.begin[0])
            info(f"  {place / size:.1%} ({place / 1e9:.2f} / {size / 1e9:.2f} GB)、{speed * 8 / 1e6:.0f} Mbps、残り {hms((size - place) / max(1, speed))}")
        return data

    def check(self):
        try:
            stat = os.stat(self.file["path"])
        except FileNotFoundError:
            stat = None
        if not stat or [stat.st_size, stat.st_mtime_ns] != [self.file["size"], self.file["mtime_ns"]]:
            raise SkillError("送っている間に、動画のファイルが変わったので止めました")


def wait(failures: int, reply=None) -> None:
    asked = str((reply or {}).get("retry-after", ""))
    time.sleep(int(asked) if asked.isdigit() else min(LONGEST_WAIT, 2**failures) * random.uniform(0.5, 1))


def send(creds, youtube, folder: Path, file: dict, body: dict, record: dict, save) -> dict:
    from googleapiclient.errors import HttpError
    from googleapiclient.http import MediaIoBaseUpload

    # 分けるたびに応答を待つので、1 回で送る。ライブラリーの「分割なし」の指定は、途中から送ると長さを誤る
    whole = -(-file["size"] // CHUNK_UNIT) * CHUNK_UNIT
    kind = mimetypes.guess_type(file["path"])[0] or ""
    failures, best, renewed = 0, 0, False
    # 1 回の送信は長いので、期限が残り少ない Access Token で始めない。接続の直後なので、最初は取り直さない
    fresh = time.monotonic()
    with open(file["path"], "rb") as stream:
        while True:
            request, reply, sending = None, None, False
            try:
                if time.monotonic() - fresh > 60:
                    refresh(creds, folder)
                    fresh = time.monotonic()

                def started():
                    # 中身を送る前に残さないと、送り終えた直後に止まったとき、上がったかどうかを確かめられない
                    if record.get("uri") != request.resumable_uri:
                        record["uri"] = request.resumable_uri
                        save()

                media = MediaIoBaseUpload(Source(stream, file, started), kind if kind.startswith("video/") else "application/octet-stream",
                                          chunksize=whole, resumable=True)
                request = youtube.videos().insert(part=",".join(body), body=body, media_body=media)
                if record.get("uri"):
                    request.resumable_uri = record["uri"]
                    done, place, reply = locate(request, file["size"])
                    if done:
                        return done
                    request.resumable_progress = place
                    if place > best:
                        failures, best, renewed = 0, place, False
                    info(f"  {place / file['size']:.1%} から続けます")
                if failures and reply is not None and "retry-after" in reply:
                    wait(failures, reply)
                # ライブラリーのやり直しは、2 回目に空の中身を送る
                sending = True
                _, done = request.next_chunk(num_retries=0)
                if done:
                    return done
                cause = "途中までしか届きませんでした"
            except HttpError as e:
                status, reply = int(e.resp.status), e.resp
                if status == 401 and not renewed:
                    renewed, fresh = True, float("-inf")
                    continue
                if status in (404, 410) and record.get("uri"):
                    return find_lost(youtube, file, record, save)
                if status not in (500, 502, 503, 504):
                    if sending and status == 400:
                        # 動画の中身が断られたので、続きは送れず、動画もできていない
                        record["uri"] = None
                        save()
                    elif record.get("uri"):
                        # ここで URI を捨てると、上がり終えていても、次の実行が同じ動画をもう 1 本作る
                        info("送信の記録は残しました。時間をおいて同じコマンドを実行すると、届いた所を尋ねて続けます")
                    raise
                cause = explain(e)
            except network_errors() as e:
                cause = explain(e)
                # 送りかけの接続を使い回すと、次の要求が動画の中身の続きとして受け取られる
                youtube.close()
                youtube = service(creds)
            failures += 1
            if failures >= TRIES:
                raise SkillError(f"{cause}。{TRIES} 回続けて進まなかったので止めました。同じコマンドで続きから送れます")
            info(f"  {cause}。間をおいて続けます ({failures}/{TRIES})")
            wait(failures, reply)


def locate(request, size: int) -> tuple:
    """別のプロセスが送った続きの位置は、サーバーに尋ねるまで分からない。"""
    from googleapiclient.errors import HttpError

    reply, content = request.http.request(request.resumable_uri, "PUT", headers={"Content-Range": f"bytes */{size}", "Content-Length": "0"})
    if reply.status in (200, 201):
        return json.loads(content), size, reply
    if reply.status != 308:
        raise HttpError(reply, content)
    return None, int(reply["range"].rpartition("-")[2]) + 1 if "range" in reply else 0, reply


def find_lost(youtube, file: dict, record: dict, save) -> dict:
    """セッションが切れると、上がり終えていたかを尋ねられない。最初から送ると、同じ動画が 2 本になるおそれがある。"""
    record |= {"uri": None, "lost": True}
    save()
    uploads = my_channel(youtube, "contentDetails")["contentDetails"]["relatedPlaylists"]["uploads"]
    items = youtube.playlistItems().list(part="contentDetails", playlistId=uploads, maxResults=50).execute().get("items", [])
    ids = [i["contentDetails"]["videoId"] for i in items]
    videos = youtube.videos().list(part="snippet,status,fileDetails", id=",".join(ids)).execute().get("items", []) if ids else []
    same = [v for v in videos if str(v.get("fileDetails", {}).get("fileSize")) == str(file["size"]) and v["id"] not in record["old"]]
    if len(same) == 1:
        record["lost"] = False
        return same[0]
    raise SkillError("送信のセッションが切れていて、上がり終えたかどうかが分かりません。利用者に YouTube Studio で確かめてもらい、"
                     "無ければ --again を付けて、最初から送り直してください")


def status(a) -> dict:
    _, youtube, _ = connect(a.profile)
    items = youtube.videos().list(part="snippet,status,processingDetails", id=a.video).execute().get("items") or []
    if not items:
        raise SkillError("その ID の動画が見つかりません")
    state, work = items[0]["status"], items[0].get("processingDetails", {})
    return {"video_id": items[0]["id"], "url": f"https://youtu.be/{items[0]['id']}", "channel_id": items[0]["snippet"]["channelId"],
            "privacy": state.get("privacyStatus"), "upload": state.get("uploadStatus"), "processing": work.get("processingStatus"),
            "progress": work.get("processingProgress"),
            "reason": state.get("failureReason") or state.get("rejectionReason") or work.get("processingFailureReason")}
