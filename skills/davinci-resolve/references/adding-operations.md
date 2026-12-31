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
3. 処理を加える。場所は、次の「コードの構成」で選ぶ。
   画素を変える機能は、`video.py` の `Effects` に結果の置き場所を足し、`render_scene()` でかける。書き出しの回数は増やさない。
   結果は `scenes.py` の `shots()` で場面ごとに作り、`report()` で結果の表示に加える。下見（`preview.py`）と見本（`samples.py`）での出し方も決める。
4. `references/edit-plan.md` に、パラメーターの表を足す。全体で決まるものには「（全体）」を付ける。宣言と表が食い違うと、テストが失敗する。
5. `test/` にテストを足す。

完成品の全体で 1 つに決まるパラメーターには、`whole=True` を付ける。場面の `params` と見本の案に書くと、エラーで止まるようになる。
見本でなら違いを比べられるものには、`sampled=True` も付ける。

`stage` は処理の時期で、`before` は Resolve に渡す前、`resolve` は Resolve の中、`after` は書き出したあとを表す。

## コードの構成

`scripts/drs/` の中を、役割ごとに分けている。

| 役割 | ファイル |
|---|---|
| コマンドの引数と表示、1 本の動画だけの処理 | `cli.py` |
| 機能とパラメーターの宣言 | `ops/`、`params.py` |
| 素材の調査と解析 | `media.py`、`analyze.py` |
| 要望書と構成案の検査、同意の記録、結果の使い回し | `editplan.py`、`project.py` |
| 段階ごとの処理 | `preview.py`（下見）、`samples.py`（見本）、`check.py`（書き出し前の確認）、`build.py`（本番と完成） |
| 段階に共通の処理 | `scenes.py`（場面、補正、ぼかし、物の取り除き、地図）、`sound.py` と `music.py`（音）、`video.py`（中間ファイル）、`estimate.py`（時間とディスクの見込み）、`load.py`（並べて動かす数）、`verify.py`（できた動画の検証） |
| ぼかし、物の取り除き、地図と文字 | `blur.py`、`erase.py`、`track.py`、`overlay.py` |
| 確認用の画像の取り出しと、並べた一覧 | `stills.py` |
| 別のプロセスで動かす計算 | `motion.py`、`people.py`、`fill.py`、`dsp.py`、`card.py` |
| Resolve の起動と操作 | `session.py`、`inside_resolve.py` |
| 環境の確認と追加の道具 | `environment.py` |
| YouTube へのアップロード | `youtube.py`。引数は `scripts/youtube.py` が読み、`venv-youtube/` の Python で動かす |

場面の時刻は、秒を `start` と `stop`、素材のコマ番号を `first` と `end_frame` で表す。

## 守ること

- 機能のコードで、プロファイルの名前や動画の種別によって分岐しない。違いはパラメーターにする。
- 既定値は、動画の種別を仮定しない控えめな値にする。
- `preview` と `sample` の作り方を必ず決める。本番の画質でしか確かめられない機能は、短い見本で確かめられるようにする。
- 時間のかかる結果は `Project.cached()` で保存する。結果を左右する入力と設定を、すべてキーに入れる。結果の形や処理を変えたら、`scripts/drs/project.py` の `PIPELINE` を増やす。
- Resolve の API が返す成功をそのまま信じず、並べた結果と書き出したファイルを確かめる。
- numpy が要る処理は、表の「別のプロセスで動かす計算」のように分け、`setup` が用意した Python で動かす。
