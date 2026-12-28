"""davinci-resolve-skill の処理本体。利用者の Python に何も入れなくてよいように、標準ライブラリで足りない処理は、専用の Python の別プロセスに分ける。"""

__version__ = "0.1.0"
# 動作を確かめた版。違う版では警告して続ける。
VERIFIED_RESOLVE = "21.2.2"
