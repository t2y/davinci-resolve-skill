---
name: davinci-resolve
description: 画面なしの DaVinci Resolve Studio と ffmpeg を使って、動画を編集するときに使う。長い動画を目標の長さに短縮する（ダイジェスト、見せ場の切り出し、早送り）、カメラの揺れを抑える、写っている人の顔や頭をぼかす、たまたま写り込んだ物を取り除く、GPX の記録からルートと現在地の地図を出す、訂正や地名の文字を出す、2 人の声の音量をそろえる、息切れや風などの雑音を下げる、動画をつないで書き出す、完成した動画を YouTube に非公開でアップロードする。解析、ヒアリング、下見、見本、本番の順に、利用者の同意を得ながら進める。Edit long videos with DaVinci Resolve Studio in headless mode, such as condensing, highlight reels, speed-up, stabilization, blurring faces and people, removing unwanted objects, GPX route map overlay, captions, voice leveling, noise reduction and private upload to YouTube. 利用者の Resolve のプロジェクトや設定には触れない。
license: MIT
compatibility: Linux、DaVinci Resolve Studio 21.2.2、ffmpeg、Python 3.12 以上が必要。
metadata:
  version: "0.4.0"
  author: t2y
---

# DaVinci Resolve Studio で動画を編集する

コマンドは、この skill の `scripts/resolve-skill` である。
以下では `resolve-skill` と書く。
結果は標準出力に JSON で（`doctor` だけは文字の一覧で）、途中の知らせとエラーは標準エラーに出る。

## 守ること

- **人間の発言が無いのに、同意を記録しない。** `approve --quote` には、利用者の発言をそのまま引用する。返事を待つ間は先へ進まない。
- **元の動画を変えない。** 作業フォルダーと出力先は、元の動画とは別の場所にする。
- **利用者の Resolve に触れない。** 「起動中」のエラーが出たら、利用者に終了を頼む。自分で終了させない。声の分離（`audio.voice_isolation`）を使うプロファイルでは、下見と見本でも Resolve を使う。始める前に伝える。
- **黙って上書きしない。** 「すでにあります」のエラーが出たら、利用者に確かめてから `--overwrite` を付ける。
- **公開してよいとは言わない。** ぼかしには見落としがある。[references/privacy.md](references/privacy.md) に従って確かめ、最後の判断は、利用者が draft を見て行う。
- **始める前に伝える。** 縮小画像を見ると、その画像は AI のサービスに送られる。他人や会話が入る動画では、よいかどうかを先に確かめる。
- **YouTube には、内容への同意を得てから非公開で上げる。** 認証は利用者が行う。認証情報を開かない。
- 公式の MCP サーバーの `launch_resolve` は使わない。利用者の環境で起動するためである。

## 準備

`resolve-skill doctor` を実行する。
`ng` があれば、[references/setup.md](references/setup.md) に従う。
`setup` は追加の道具を入れるので、入れるものを利用者に示し、同意を得てから `setup --yes` を実行する。

## 進め方の選び方

| 頼まれたこと | 使うもの |
|---|---|
| 1 本の動画の音を整える | `resolve-skill audio in.mp4 -o out.mp4` |
| 1 本の動画の揺れを抑える | `resolve-skill stabilize in.mp4 -o out.mp4` |
| 1 本の動画に写る人をぼかす | `resolve-skill blur in.mp4 -o out.mp4`。`out-review/` の画像を見て、[references/privacy.md](references/privacy.md) に従って見落としを直す |
| 1 本の動画から、写り込んだ物を取り除く | `resolve-skill erase in.mp4 -o out.mp4 --set 'objects=[…]'`。[references/erase.md](references/erase.md) に従う |
| 1 本の動画に、GPX のルートと現在地の地図を出す | `resolve-skill map in.mp4 -o out.mp4 --set track=track.gpx`。[references/map.md](references/map.md) に従う |
| 数分の動画を短くする | `resolve-skill condense in.mp4 -o out.mp4 --set target_seconds=60` |
| 完成した動画を YouTube に非公開で上げる | `resolve-skill youtube upload out.mp4 --metadata youtube.json`。[references/youtube.md](references/youtube.md) に従う |
| 長い動画、複数の動画、内容を相談しながら作るもの | 次の「段階を踏む編集」 |

単独のコマンドは、5 分より長くかかる見込みなら、何も始めずに止まり、段階を踏むように知らせる。
使った設定は、出力と同じ場所の `-settings.json` に残る。

## 段階を踏む編集

重い処理の前に、軽い成果物で利用者に確かめてもらう。
各段階で何を示し、何を尋ねるかは [references/workflow.md](references/workflow.md) にある。

1. **始める**：`resolve-skill new -w <作業フォルダー> <動画やフォルダー> --profile <名前>`
   作業フォルダーには、まだ無い名前か、空のフォルダーを指定する。
   動画の性質に合うプロファイルを選ぶ。会話の入る登山の動画なら `hiking`、迷えば `default` とする。
   重複、続きのファイル、fps の混在が出たら、利用者に伝える。
2. **解析**：`resolve-skill analyze -w <作業フォルダー>`
   終わったら、`analysis.json` と `sheets/` の画像を見て、動画の内容と性質をつかむ。
3. **ヒアリング**：[references/hearing.md](references/hearing.md) に従って尋ね、答えを `brief.json` に書く。早送りにしたくない所は、`highlights` にファイルと時刻で書く。
   内容を示し、同意を得たら `resolve-skill approve -w <作業フォルダー> brief --quote "<発言>"`
4. **構成案**：`resolve-skill suggest -w <作業フォルダー>` で `edit.json` の下書きを作る。
   下書きは声と動きだけで選んだものなので、画像を見て必ず手直しする。形式は [references/edit-plan.md](references/edit-plan.md) にある。
   `resolve-skill plan -w <作業フォルダー>` で検査し、一覧を示して、同意を `plan` に記録する。
   ぼかしを使うなら、場面が決まったら、同意を記録する前に `resolve-skill people -w <作業フォルダー>` を実行し、[references/privacy.md](references/privacy.md) に従って、人でない物を `blur.drop` で外す。映像を作ったあとで直すより、ずっと早い。
5. **下見**：`resolve-skill preview -w <作業フォルダー>`
   `preview.mp4` を利用者に見てもらう。揺れの補正と地図も入っているが、場面のつなぎの重ね合わせと、ぼかしは入っていない。取り除く物を指示されていれば、`to_erase` の時刻と、`look` で範囲を重ねた画像を見せる。難しい所は無理に取り除かず、切るか残す。他人の声の候補があれば、残すかどうかを尋ねる。同意を `preview` に記録する。
6. **見本**：`resolve-skill sample -w <作業フォルダー>`
   処理の前（`before`）と後（`after`）で、音、揺れ、ぼかし、取り除いた所、地図を比べてもらう。迷う所は `--variant audio.gate_db=10` や `--variant blur.target=body` で別の案を作る。
   取り除く物を指示した場面は、少なくとも 1 か所が自動で入る。ほかの所も確かめるなら `--at` で指定する。
   早送りは `--at 3@0:12:30 --speed 4 --speed 8` のように、速さを変えて比べてもらう。同意を `sample` に記録する。
7. **書き出し前の確認**：`resolve-skill check -w <作業フォルダー>`
   ぼかしか、物の取り除きを使うときに実行する。全場面の映像を先に作り、`review/` に一覧を残す。かかる時間を先に伝える。作った映像は本番で使い回すので、全体の時間はほとんど増えない。
   結果の `erase_suspects`（崩れやすい所）、`large_doubtful`（広くぼかしたが、人か怪しい所）、`blur_changes`（前の版から変わったぼかし）を先に見る。怪しい順に並べるための目安で、すべては挙がらない。
   続けて一覧の画像をすべて見て、見落としや崩れた所を [references/privacy.md](references/privacy.md) と [references/erase.md](references/erase.md) に従って直し、直す所が無くなるまで `check` を繰り返す。2 回目からは、変わった場面だけが一覧に出る。
8. **本番**：`resolve-skill build -w <作業フォルダー>`
   かかる時間を先に伝える。できるのは `-draft.mp4` である。Resolve で仕上げを続けたい利用者には `--drp` を付ける。
9. **完成**：利用者が draft を最後まで確かめたら、同意を `draft` に記録し、`resolve-skill finish -w <作業フォルダー>`
   YouTube に上げるなら、[references/youtube.md](references/youtube.md) に従い、別に同意を得る。

「場面 12 を短く」のような直しは、`edit.json` のその場面だけを変え、4 からやり直す。
変えていない場面は使い回されるので、早く終わる。
内容を変えると、その段階と後の段階の同意は無効になる。

## うまくいかないとき

- エラーの文に、理由と次に行うことが書いてある。同じコマンドを、変えずに繰り返さない。
- Resolve が応答しないときは、`resolve-skill stop` で終了する。この skill が起動したものだけが対象になる。
- Resolve の API で分かっている落とし穴は [references/pitfalls.md](references/pitfalls.md) にある。
- 段階が終わるたびに、次の工程の時間を見積もって `times.md` に書き、終わったら実績と比べる（[references/workflow.md](references/workflow.md)）。
- やり直し、見積もりからの大きな外れ、間違った報告があれば、[references/retrospective.md](references/retrospective.md) に従って、仕組みの面から原因を調べ、利用者の同意を得て issue にまとめる。
- 中間ファイルは大きく、ぼかしていない顔や会話を含む。使い終わったら、利用者に確かめて `resolve-skill clean -w <作業フォルダー>` で消す。`--drp` で渡したプロジェクトは中間ファイルを使うので、その場合は消さない。

## 機能を足す

[references/adding-operations.md](references/adding-operations.md) に従う。
