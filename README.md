# davinci resolve skill

AI エージェントが、画面なしの DaVinci Resolve Studio と ffmpeg を使って動画を編集するための skill です。
[Agent Skills](https://agentskills.io) の形式で配布します。主に Claude Code で使うことを想定しています。

Blackmagic Design が提供するものではありません。

## できること

| 機能 | 内容 | 状態 |
|---|---|---|
| `condense` | 長い動画を目標の長さにする。見せ場を等速で残し、つなぎを早送りにする | 使える |
| `audio` | 2 人の声の大きさをそろえ、声の無い間の息切れや風を下げる。声に重なる雑音は、Resolve の声の分離で減らす。用意した曲を、会話に合わせた音量で流す | 使える |
| `stabilize` | カメラの回転と揺れを抑える。早送りの区間にも使える | 使える |
| `map` | GPX の時刻と撮影の時刻を照らし合わせ、ルートと現在地の地図を要所に出す | 使える |
| `caption` | 言い間違いの訂正や地名などの文字を、指定した時刻に出す | 使える |
| `blur` | 写っている人を探し、顔、頭、全身のどれかをぼかす。場所と時刻も指定できる | 使える |
| `erase` | 帽子のへりのように、たまたま写り込んだ物を、言葉で指示して取り除く。隠れていた所は、前後の映像に写っている景色で埋める | 使える |

完成した動画は、`youtube` コマンドで、自分の YouTube チャンネルに非公開で上げられます。
途中で止まっても続きから送れます。公開はしないので、上げたあとに YouTube Studio で変えてください。
Google Cloud の設定と認証の手順は [YouTube に非公開で上げる](skills/davinci-resolve/references/youtube.md) にあります。
データの扱いは [プライバシーポリシー](docs/privacy-policy.md) に書いています。

各機能は、動画の種別に依存しません。
違いはパラメーターで与え、よく使う値の組はプロファイルにまとめます。
登山の動画用に `hiking` を同梱しています。

**自動のぼかしには見落としがあります。公開する前に、必ず動画を最後まで見て確かめてください。**
確かめ方は [ぼかしと、公開前の確認](skills/davinci-resolve/references/privacy.md) にあります。

## 進め方

動画の編集は時間がかかるので、いきなり完成品を作りません。
エージェントが動画を解析して要望を尋ね、構成案、軽い下見、短い見本の順に見せます。
あなたが同意した内容だけで、本番を作ります。

## 構成図

構成図は [archify](https://github.com/tt-a1i/archify) で作り、`docs/diagrams/` に置いています。
補足の説明は HTML 版にあります。clone してブラウザーで開いてください（GitHub の上では、HTML がソースとして表示されます）。

### アーキテクチャ

エージェントが実行するコマンドと、同意の確認、場面ごとの処理、隔離した DaVinci Resolve の関係です。

![davinci-resolve-skill のアーキテクチャ](docs/diagrams/architecture.png)

HTML 版：[docs/diagrams/architecture.html](docs/diagrams/architecture.html)

### 段階を踏む編集の流れ

解析から完成までの順番と、同意が無いときに止まる所です。

![段階を踏む編集の流れ](docs/diagrams/editing-workflow.png)

HTML 版：[docs/diagrams/editing-workflow.html](docs/diagrams/editing-workflow.html)

## 安全のための作り

- 元の動画は読むだけです。
- 設定、プロジェクトの保管先、ホームを分けて Resolve を起動します。普段のプロジェクトと設定には触れません。
- あなたの Resolve が起動中なら、何もせずに止まります。
- 終了するのは、この skill が起動したものだけです。
- 書き出した動画は、長さ、映像、音量を測ってから渡します。
- YouTube には、内容とチャンネルを示し、あなたの同意を得てから、必ず非公開で上げます。認証情報は本人だけが読めるファイルに置き、画面には出しません。

起動中の Resolve は、ポート 1144 をネットワークに向けて開きます。
この skill は、書き出しと声の分離の間だけ起動しますが、信頼できないネットワークでは使わないでください。

エージェントが見る縮小画像は、AI のサービスに送られます。
他人が写った動画を扱う前に、それでよいかを確かめてください。

## 前提とインストール

Linux、DaVinci Resolve Studio 21.2.2、ffmpeg、Python 3.12 以上が必要です。
何も無い状態からの手順は [環境の構築と再構築](skills/davinci-resolve/references/setup.md) にあります。

```bash
npx skills add t2y/davinci-resolve-skill -g -a claude-code
~/.claude/skills/davinci-resolve/scripts/resolve-skill setup --yes
~/.claude/skills/davinci-resolve/scripts/resolve-skill doctor
```

NVIDIA の GPU があれば、`setup --gpu --yes` にすると、ぼかす人を探す処理が 10 倍ほど速くなります（取得 1.5 GB）。

## 使い方

エージェントに、普通の言葉で頼みます。

```text
~/Videos/hike の動画を、会話を残しながら 1 時間くらいにまとめたい
A.mp4 の 01:30 から 03:45 までは山頂なので、早送りにしないで
16:40 から 17:20 の左上に、帽子のへりが写り込んでいるので取り除いて
完成した動画を YouTube に非公開で上げて
```

1 本の動画に 1 つの機能だけを使うこともできます。

```bash
resolve-skill audio in.mp4 -o out.mp4 --set gate_db=20
resolve-skill stabilize in.mp4 -o out.mp4 --set max_zoom=1.3
resolve-skill blur in.mp4 -o out.mp4 --set target=face
resolve-skill erase in.mp4 -o out.mp4 --set 'objects=[{"area": [0, 0, 0.5, 0.6], "samples": [{"at": 12.5, "point": [0.05, 0.1]}]}]'
resolve-skill map in.mp4 -o out.mp4 --set track=track.gpx
resolve-skill condense in.mp4 -o out.mp4 --set target_seconds=60
```

## 地図を使うとき

地図は、国土地理院の「地理院タイル」にルートを追記したものです。
画面には出典が必ず入ります。公開するときは、書き出しの結果に出る出典の文を、動画の説明にも載せてください。

## 使っているもの

| もの | ライセンス | 用途 |
|---|---|---|
| [Silero VAD](https://github.com/snakers4/silero-vad) | MIT | 声の有無の判定 |
| [ONNX Runtime](https://onnxruntime.ai) | MIT | モデルの実行 |
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX)（[OpenCV Zoo](https://github.com/opencv/opencv_zoo) の配布版） | Apache-2.0 | 人の検出 |
| [RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) | Apache-2.0 | 頭の位置の推定 |
| [OpenCV](https://opencv.org) | Apache-2.0 | 揺れの測定と補正、ぼかし、物の取り除き |
| NVIDIA の CUDA のライブラリー（`setup --gpu` だけ） | NVIDIA の利用許諾 | GPU での検出 |
| [NumPy](https://numpy.org) | BSD-3-Clause | 音声と揺れの計算 |
| [google-api-python-client](https://github.com/googleapis/google-api-python-client)、google-auth、google-auth-oauthlib | Apache-2.0 | YouTube へのアップロード |

これらは同梱せず、`setup` が公式の配布元から取ります。

## ライセンス

MIT
