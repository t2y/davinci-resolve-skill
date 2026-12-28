# Resolve を画面なしで使うときの落とし穴

公式の手順書に載っていないか、画面なしで結果が違ったものだけを書く。
Linux の 21.2.2 で確かめた。

公式の文書は、Resolve を起動しなくても読める。

- `/opt/resolve/Developer/Scripting/` の `README.md`、`CHANGELOG.md`、`DaVinciResolveScript.pyi`
- `/opt/resolve/bin/ResolveMCP` の `get_docs`。編集の手順をまとめた `SKILLS.md` を含む

| 症状 | 避け方 | 調べ直す方法 |
|---|---|---|
| AAC の音声が、エラーにならずに無音になる | PCM の WAV にしてから取り込む | AAC の動画を書き出し、音量を測る |
| 素材のファイルが多いと GPU のメモリーが足りなくなり、書き出しが `Render Failed`（`Failed to encode the video frame.`）で止まる。8 GB の GPU で、4K の 13 個で起きた | 同じ形式の素材を、`ffmpeg -c copy` で 1 本につないで渡し、区間で使い分ける（13 個で 5.9 GB が、1 本で 4.0 GB になった） | 同じ場面を、別々のファイルと 1 本のファイルで書き出し、`nvidia-smi` で比べる |
| `RippleDeleteSilence()` が `True` を返し、有音の部分も含めてクリップを消す | 使わない。残す区間を `AppendToTimeline()` で並べる | 音と無音が交互の動画で、残った長さを見る |
| `CreateTimelineFromClips()` に複数の区間を渡しても、1 つしか並ばない | 空のタイムラインに `AppendToTimeline()` で並べる | 3 区間を渡し、長さを見る |
| `Stabilize()` に、拡大率や強さの引数が無い | 自前の補正（`stabilize.method` の `auto`）を使う | 同じ区間を書き出し、残った回転を測る |
| `AddTransition()` が、前後に余分なコマの無い場面では `None` を返す | 場面の前後を数コマ余分に書き出し、余りのある所にだけ加える | 端まで使ったクリップに加える |
| `SetSpeed()` が `True` を返しても、クリップの長さが変わらない。素材に続きがあれば、その分を先まで使う | 早送りは中間ファイルで作る。使うなら、完成品の長さだけを並べてから速さを変える | 3 倍にして `GetDuration()` を見る |
| 音声だけのタイムラインを `RenderWithQuickExport()` で書き出すと、`Render Complete` と返るのに、ファイルができない | 黒い映像を同じ長さだけ並べる | 音声だけを並べて書き出し、フォルダーを見る |
| `AddRenderJob()` が応答しなくなる | `RenderWithQuickExport()` を使う | 制限時間を付けて呼ぶ |
| `RenderWithQuickExport()` が、同じ名前のファイルを黙って置き換える | 作業用のフォルダーに書き出し、検証してから移す | 同じ名前で 2 回書き出す |
| プロセス名が `GUI Thread` になり、`pgrep -x resolve` で見つからない | 実行ファイルのパスで探す | 起動して `ps -eo comm,args` を見る |
| 設定の場所だけを分けても、利用者の動画フォルダーに書き込む | `HOME` も分けて起動する | 起動の前後で動画フォルダーを比べる |
| 設定が空の初回に、案内画面 `DaVinci_Resolve_Welcome` が操作を待ち、`-nogui` でも起動が止まることがある | 自分が起動した案内のプロセスだけを終了する。本体は起動を続ける | 空の設定で起動し、子プロセスを見る |
| `resolve --help` が使い方を出さずに異常終了し、プロセスが残る | 実行しない | |
| 起動中、ポート 1144 が全部のネットワークに向けて開く | 使う工程だけ起動する | `ss -ltnp` を見る |

設定の場所を分ける環境変数（`BMD_RESOLVE_CONFIG_DIR` など）は、`Developer/Scripting` の README に載っていない。
版が上がると使えなくなるおそれがあるので、`resolve-skill` は起動のたびに、知らないプロジェクトが見えないことを確かめる。

## 版が変わったとき

1. `CHANGELOG.md` で、使っている API（`AppendToTimeline`、`AddTransition`、`Stabilize`、`SetVoiceIsolationState`、`RenderWithQuickExport`、`ExportProject`）の変更を読む。
2. Resolve を終了し、リポジトリの `mise run e2e` を実行する。
3. 上の表を調べ直し、変わったものを直す。
4. `scripts/drs/__init__.py` の `VERIFIED_RESOLVE` を更新する。
