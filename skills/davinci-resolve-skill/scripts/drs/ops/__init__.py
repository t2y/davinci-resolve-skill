"""機能の一覧。機能を足すときは、部品のファイルを作ってここに登録する。"""

from . import audio, condense

REGISTRY = {op.name: op for op in (condense.OPERATION, audio.OPERATION)}
