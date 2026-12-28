"""機能の一覧。"""

from . import audio, blur, condense, map, stabilize

REGISTRY = {op.name: op for op in (condense.OPERATION, stabilize.OPERATION, blur.OPERATION, map.OPERATION, audio.OPERATION)}
