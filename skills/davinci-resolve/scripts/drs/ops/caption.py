from ..params import Operation, Param

OPERATION = Operation(
    name="caption",
    summary="言い間違いの訂正や地名などの文字を、指定した時刻に画面へ出す",
    stage="before",
    params={
        "lines": Param("captions", [], '出す文字。[{"text": 文字, "from": 時刻, "to": 時刻}]。時刻は素材の中の時刻。改行もできる'),
        "size": Param("number", 0.045, "文字の大きさ (画面の高さに対する割合)", 0.02, 0.2),
        "place": Param("choice", "bottom", "出す所。bottom は下の中央、top は上の中央", choices=("bottom", "top")),
    },
    preview="下見に、本番と同じ時刻と位置で出す",
    sample="文字の無い映像と、文字を出した映像を並べる",
)
