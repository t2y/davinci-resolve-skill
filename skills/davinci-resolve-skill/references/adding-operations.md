# 機能とプロファイルを足す

## プロファイルを足す

動画の性質が違うだけなら、コードは変えない。

1. `profiles/<名前>.json` に、`description` と `params` を書く。既定値と違うものだけを書く。
2. 場面や音の選び方の助言があれば、`references/profiles/<名前>.md` に書く。

自分だけで使うなら、好きな場所に JSON を置き、`--profile ./my.json` で指定する。

## 機能を足す

1. `scripts/drs/ops/<名前>.py` に `OPERATION` を宣言する。

   ```python
   OPERATION = Operation(
       name="title", summary="場面の頭に文字を出す", stage="before",
       params={"size": Param("integer", 48, "文字の大きさ", 8, 200)},
       preview="軽い写しに、同じ文字を出す",
       sample="文字の大きさを変えた 2 案を並べる",
   )
   ```

2. `scripts/drs/ops/__init__.py` の `REGISTRY` に登録する。
3. 下見、見本、本番での処理を `scripts/drs/build.py` に加える。映像の画素を変える機能は、`scripts/drs/video.py` の `render_scene()` に加え、書き出しの回数を増やさない。
4. `references/edit-plan.md` に、パラメーターの表を足す。
5. `test/` にテストを足す。

`stage` は処理の時期で、`before` は Resolve に渡す前、`resolve` は Resolve の中、`after` は書き出したあとを表す。

## 守ること

- 機能のコードで、プロファイルの名前や動画の種別によって分岐しない。違いはパラメーターにする。
- 既定値は、動画の種別を仮定しない控えめな値にする。
- `preview` と `sample` の作り方を必ず決める。本番の画質でしか確かめられない機能は、短い見本で確かめられるようにする。
- 時間のかかる結果は `Project.cached()` で保存する。結果を左右する入力と設定を、すべてキーに入れる。結果の形や処理を変えたら、`scripts/drs/project.py` の `PIPELINE` を増やす。
- Resolve の API が返す成功をそのまま信じず、並べた結果と書き出したファイルを確かめる。
- numpy が要る処理は `scripts/drs/dsp.py`、`scripts/drs/motion.py`、`scripts/drs/people.py` のように分け、`setup` が用意した Python で動かす。
