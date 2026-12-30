from . import audio, blur, caption, condense, erase, map, stabilize

REGISTRY = {op.name: op for op in (condense.OPERATION, stabilize.OPERATION, erase.OPERATION, blur.OPERATION, map.OPERATION, caption.OPERATION, audio.OPERATION)}
