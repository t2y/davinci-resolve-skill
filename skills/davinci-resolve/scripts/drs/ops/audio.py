from ..params import Operation, Param

_TREATMENT = ("original", "voice", "ambience", "music", "mute")

OPERATION = Operation(
    name="audio",
    summary="声の大きさをそろえ、声の無い所の雑音を下げる。区間の種類ごとに音の残し方を選ぶ",
    stage="before",
    params={
        "normal": Param("choice", "voice", "等速の区間の音。voice は声を整える、original は元のまま", choices=_TREATMENT),
        "fast": Param("choice", "ambience", "早送りの区間の音", choices=("ambience", "music", "mute")),
        "music": Param("path", None, "曲のファイルか、曲を入れたフォルダー。フォルダーの曲をつなぎ、足りなければ繰り返す", whole=True),
        "music_seed": Param("integer", 0, "曲の順番を決める番号。番号ごとに違う順番になる。0 は名前の順", 0, 999999, whole=True),
        "music_db": Param("number", -10, "music を選んだ区間の曲の大きさ (会話との差、dB)", -60, 6),
        "music_under_db": Param("number", -60, "ほかの区間でも小さく流し続ける曲の大きさ (会話との差、dB)。-60 は流さない", -60, 6),
        "music_fade": Param("number", 1.5, "曲の音量を変えるときにかける時間 (秒)", 0.1, 10, whole=True),
        "mics": Param("choice", "auto", "録音の形。separate は左右が別の話者、shared は同じ音", choices=("auto", "separate", "shared")),
        "level_voices": Param("boolean", True, "話者ごと、場面ごとに声の大きさをそろえる"),
        "gate_db": Param("number", 12, "声の無い所を下げる幅 (dB)", 0, 60),
        "voice_isolation": Param("integer", 0, "声に重なる息や風を、Resolve の声の分離で減らす強さ。0 は行わない", 0, 100),
        "ambience_db": Param("number", -45, "声の下に敷く環境音の大きさ (dBFS)", -90, -20),
        "fast_ambience_db": Param("number", -34, "早送りの区間の環境音の大きさ (dBFS)", -90, -10),
        "pan": Param("number", 0, "2 人の声を左右に振り分ける幅。0 は両方とも中央", 0, 1),
        "others_voice": Param("choice", "keep", "2 人以外と思われる声の扱い", choices=("keep", "remove")),
        "restore": Param("ranges", [], "下げずに元の音を残す時間 (素材の中の時刻)"),
        "mute": Param("ranges", [], "環境音に置き換える時間 (素材の中の時刻)"),
        "target_lufs": Param("number", -14, "等速の場面の音量 (LUFS)。早送りの音と曲は、これを基準に決まる", -40, -5, whole=True),
        "true_peak": Param("number", -1, "できた動画の音のピークの上限 (dBTP)", -9, 0, whole=True),
    },
    removed={"denoise": "ほとんど効果が無かったためです。代わりに voice_isolation (0 から 100) を使ってください"},
    preview="下見の動画に、本番と同じ処理をした音を付ける",
    sample="同じ区間の処理前と処理後の音を並べる",
)
