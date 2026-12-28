"""機能の一覧。機能を足すときは、部品のファイルを作ってここに登録する。"""

from . import audio, blur, condense, stabilize

REGISTRY = {op.name: op for op in (condense.OPERATION, stabilize.OPERATION, blur.OPERATION, audio.OPERATION)}
