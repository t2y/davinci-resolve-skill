"""davinci-resolve-skill の処理本体。標準ライブラリだけで動き、numpy などが要る処理は、別のプロセスで動かすファイルに分ける。"""

__version__ = "0.1.0"
# 動作を確かめた版。違う版では警告して続ける。
VERIFIED_RESOLVE = "21.2.2"
