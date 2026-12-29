from ..params import Operation, Param

OPERATION = Operation(
    name="erase",
    summary="写り込んだ物を、場所と時刻と手本で指示して取り除く。隠れていた所は、前後のコマに写っている景色で埋める",
    stage="before",
    params={
        "objects": Param("objects", [], '取り除く物。[{"name": 名前, "area": [左, 上, 幅, 高さ], "from": 時刻, "to": 時刻, '
                                        '"samples": [{"source": 素材, "at": 時刻, "point": [横, 縦]}]}]。位置と大きさは画面に対する 0 から 1 の割合'),
        "fill": Param("choice", "similar", "前後のコマに写っていない所の埋め方。similar は似た所を写す。real は写さない", choices=("similar", "real")),
        "least": Param("number", 0.4, "自然に埋められた割合の下限。1 秒ほどの間これを下回る所では、物を消さずに残す", 0, 1),
        "keep": Param("ranges", [], "消さずに元のまま残す時間 (素材の中の時刻)。埋め直さないので、崩れた所をすぐに戻せる"),
    },
    preview="軽い写しには入れない。物が写っている時刻だけを知らせる",
    sample="取り除く前と後を並べる",
)
