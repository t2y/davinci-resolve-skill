"""揺れの補正の機能の宣言。計算は numpy と OpenCV が要るので motion.py にある。"""

from ..params import Operation, Param

OPERATION = Operation(
    name="stabilize",
    summary="画面の回転と上下左右の揺れを抑える。早送りの区間は、間引く前の動きを使う",
    stage="before",
    params={
        "method": Param("choice", "auto", "auto は揺れの大きい場面だけを補正する。resolve は Resolve の補正を使う。off は行わない", choices=("auto", "resolve", "off")),
        "from_shake": Param("number", 0.5, "これ以上揺れる場面を補正する。画面の端のずれの大きさ (画面の幅に対する %)", 0, 20),
        "max_zoom": Param("number", 1.2, "補正で空く端を隠すための拡大の上限 (倍)。足りないときは補正を弱める", 1, 2),
        "smooth_seconds": Param("number", 0.5, "滑らかにする時間の幅 (完成品の秒)。長いほど動きがゆっくりになる", 0.1, 5),
        "fast_max_zoom": Param("number", 1.3, "早送りの区間での、拡大の上限 (倍)", 1, 2),
        "fast_smooth_seconds": Param("number", 1.5, "早送りの区間での、滑らかにする時間の幅 (完成品の秒)。ゆっくりした傾きも速く見えるので、等速より長くする", 0.1, 5),
    },
    preview="軽い写しに、本番と同じ補正をかける",
    sample="同じ区間の補正前と補正後を並べる。揺れの大きい所を自動で選ぶ",
)
