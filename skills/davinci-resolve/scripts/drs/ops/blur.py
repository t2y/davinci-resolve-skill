from ..params import Operation, Param

OPERATION = Operation(
    name="blur",
    summary="人の頭や全身を探し、追いながらぼかす。場所と時刻を指定したぼかしも加えられる",
    stage="before",
    params={
        "target": Param("choice", "off", "ぼかす範囲。face は顔、head は髪や帽子の一部まで、body は全身。off は人を探さない", choices=("off", "face", "head", "body")),
        "margin": Param("number", 0.15, "範囲の広げ方。0.15 なら 15% 広げる", 0, 1),
        "cells": Param("integer", 6, "ぼかす範囲を何マスに分けるか。小さいほど強く、元の形が分からなくなる", 1, 16),
        "interval": Param("number", 0.1, "人を探す間隔 (素材の秒)。間は前後から補う。長くすると速いが、ずれや見落としが増える", 0.02, 1),
        "score": Param("number", 0.3, "人とみなす点数。小さいほど見落としが減り、人でない物もぼかす", 0.1, 0.9),
        "add": Param("areas", [], '自動で隠せない所。[{"points": [[時刻, 左, 上, 幅, 高さ], …], "from": 時刻, "to": 時刻}]。位置と大きさは画面に対する 0 から 1 の割合'),
        "drop": Param("drops", [], '間違えて見つけた所。[{"id": "p1234-453312-84", "why": "撮影者の手", "from": 時刻, "to": 時刻}]。'
                                   '番号は people で確かめる。from と to を省くと、その番号の全部を外す'),
    },
    preview="軽い写しには入れない。本番の前に、見本で確かめる",
    sample="人が多く写る所を選び、ぼかす前と後を並べる",
)
