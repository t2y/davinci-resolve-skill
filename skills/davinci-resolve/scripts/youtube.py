#!/usr/bin/env python3
"""完成した動画を YouTube に非公開で上げる。`resolve-skill youtube` から呼ばれる。"""

import argparse
import logging

from drs import youtube
from drs.util import SkillError, info


def parser():
    p = argparse.ArgumentParser(prog="resolve-skill youtube", description="完成した動画を YouTube に非公開で上げる")
    sub = p.add_subparsers(dest="command", required=True)

    def add(parent, name, func, text):
        q = parent.add_parser(name, help=text, description=text)
        q.set_defaults(func=func)
        q.add_argument("--profile", default="default", help="チャンネルごとの認証情報の名前")
        return q

    auth = sub.add_parser("auth", help="認証").add_subparsers(dest="action", required=True)
    q = add(auth, "login", youtube.login, "ブラウザーで認証し、チャンネルを結び付ける")
    q.add_argument("--client", help="Google Cloud で保存した OAuth クライアントの JSON。2 回目からは省ける")
    add(auth, "status", youtube.auth_status, "認証情報が使えるかを確かめる")
    q = add(auth, "logout", youtube.logout, "手元の認証情報を消す")
    q.add_argument("--revoke", action="store_true", help="Google の側の許可も取り消す")
    add(sub, "channel", youtube.channel, "認証したチャンネルを表示する")
    q = add(sub, "upload", youtube.upload, "内容を示して止まる。--quote を付けると、非公開で上げる")
    q.add_argument("file")
    q.add_argument("--metadata", required=True, help="題名や説明文を書いた JSON")
    q.add_argument("-w", "--work", help="作業フォルダー。draft への同意も確かめる")
    q.add_argument("--quote", help="示した内容に同意した、利用者の発言の引用")
    q.add_argument("--again", action="store_true", help="上げ終えた動画や、続きを送れない動画を、最初から上げ直す")
    add(sub, "status", youtube.status, "上げた動画の処理の状態").add_argument("video", help="動画 ID")
    return p


def main(argv=None) -> int:
    # ライブラリーの記録に、認証情報やセッションの URI が入ることがある
    logging.disable(logging.CRITICAL)
    a = parser().parse_args(argv)
    try:
        youtube.show(a.func(a))
        return 0
    except KeyboardInterrupt:
        info("中断しました。アップロードの途中なら、同じコマンドで続きから送れます")
        return 130
    except ModuleNotFoundError:
        info("エラー: 必要なパッケージがありません。`resolve-skill setup` を済ませ、`resolve-skill youtube` から実行してください")
        return 1
    except Exception as e:
        info(f"エラー: {e if isinstance(e, SkillError) else youtube.explain(e)}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
