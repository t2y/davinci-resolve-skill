"""地図の機能の宣言。GPX の読み取りと地図の取得は track.py、描画は card.py にある。"""

from ..params import Operation, Param

PLACES = ("auto", "top-left", "top-right", "bottom-left", "bottom-right")

OPERATION = Operation(
    name="map",
    summary="GPX の時刻と撮影の時刻を照らし合わせ、歩いているルートと現在地を、要所で画面の隅の地図に出す",
    stage="before",
    params={
        "track": Param("path", None, "GPX ファイル。指定すると地図を出す", whole=True),
        "offset_seconds": Param("number", 0, "カメラの時計の直し (秒)。カメラが遅れていれば正の数", -86400, 86400, whole=True, sampled=True),
        "show": Param("choice", "auto", "auto は要所だけに出す。on はその場面に必ず出す。off は出さない", choices=("auto", "on", "off")),
        "seconds": Param("number", 6, "1 回に出す長さ (完成品の秒)", 2, 3600),
        "every_km": Param("number", 0.5, "前に出した所から、これだけ進んだら、また出す (km)", 0.05, 1000, whole=True),
        "width": Param("number", 0.23, "地図の幅 (画面の幅に対する割合)", 0.1, 0.5, whole=True, sampled=True),
        "place": Param("choice", "auto", "出す隅。auto は、人や細かい物の少ない隅を選ぶ", choices=PLACES),
        "hide_ends_m": Param("number", 0, "ルートの始めと終わりから、直線でこの距離より近い所を隠す (m)。自宅などを知られたくないときに使う", 0, 100000, whole=True, sampled=True),
    },
    preview="下見に、本番と同じ場面と位置で出す",
    sample="地図を出す場面で、出す前と後を並べる",
)
