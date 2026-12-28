# 環境の構築と再構築

新しい PC で、何も無い状態から使えるようにするまでの手順を書く。

## 確かめた環境

| 道具 | 版 | 用途 |
|---|---|---|
| Linux（x86_64） | カーネル 7.0 | |
| DaVinci Resolve Studio | 21.2.2 | 場面の組み立てと書き出し |
| ffmpeg | 8.0.1 | 変換、下見、検証 |
| Python | 3.14.4（3.12 以上） | コマンドの本体 |
| Node.js | 26 | skill のインストールだけに使う |
| NVIDIA のドライバー | 580 | 任意。変換が速くなる |

macOS と Windows は未対応である。

扱える動画は MP4、MOV、MKV に入ったものである。
MTS などは、画質を変えずに MKV へ入れ替えるコマンドを表示して止まる。

## 手順

1. **DaVinci Resolve Studio** を、Blackmagic Design の公式サイトの手順で入れ、ライセンスを有効にする。
   一度は画面で起動し、最初の設定を終えて終了する。
   無料版は確かめていない。
2. **ffmpeg と Python** を、OS のパッケージで入れる。
   Ubuntu では次のとおりである。

   ```bash
   sudo apt install ffmpeg python3 python3-venv fontconfig fonts-noto-cjk
   ```

   フォントは、下見の画面に日本語を表示するために使う。無ければ英語で表示する。
3. **skill** を入れる。

   ```bash
   npx skills add <この skill のリポジトリ> -g -a claude-code
   ```

4. **追加の道具** を入れる。
   まず一覧と大きさを表示して確かめ、よければ `--yes` を付ける。

   ```bash
   ~/.claude/skills/davinci-resolve-skill/scripts/resolve-skill setup
   ~/.claude/skills/davinci-resolve-skill/scripts/resolve-skill setup --yes
   ```

5. **確認** する。すべてが `ok` か `warn` なら使える。

   ```bash
   ~/.claude/skills/davinci-resolve-skill/scripts/resolve-skill doctor
   ```

## 置き場所と消し方

| 場所 | 中身 | 消してよいか |
|---|---|---|
| `~/.local/share/davinci-resolve-skill/` | Python のパッケージ、モデル | よい。`setup --yes` で元に戻る |
| `~/.cache/davinci-resolve-skill/work/` | 軽い写し、中間ファイル | よい。次の実行で作り直すので時間がかかる。`--drp` で渡したプロジェクトは、ここのファイルを使う |
| `~/.cache/davinci-resolve-skill/resolve/` | 隔離した Resolve の設定とプロジェクト | よい。次の起動が遅くなる |
| 利用者が選んだ作業フォルダー | 要望書、構成案、同意の記録、下見、完成品 | 残す。作り直しに要る |

上の 2 か所を環境変数 `DRS_DATA` と `DRS_CACHE` で変えられる。
OS のパッケージ以外で管理者権限が要るものは無い。

## 固定した版の更新

Python のパッケージは `scripts/requirements.txt` に、モデルは `scripts/models.json` に、版とハッシュを固定している。

1. PyPI の JSON（`https://pypi.org/pypi/<名前>/<版>/json`）から、wheel の SHA-256 を取り、`requirements.txt` を書き換える。
2. モデルは、配布元のタグを URL に入れ、取得したファイルの SHA-256 と大きさを `models.json` に書く。
3. `DRS_DATA` を空のフォルダーに向けて `setup --yes` を実行し、テストを通す。

入れているパッケージは、NumPy と ONNX Runtime（声の判定と音声の計算）、OpenCV（揺れの測定と補正）と、それらが使うものである。
skill を更新して `doctor` の `追加の道具` が `ng` になったら、`setup --yes` をやり直す。

Resolve を更新したら、[pitfalls.md](pitfalls.md) の「版が変わったとき」に従う。

## 困ったとき

| 症状 | 確かめること |
|---|---|
| `追加の道具` が `ng` | `setup --yes` をやり直す。直らなければ `~/.local/share/davinci-resolve-skill/` を消してからやり直す |
| Resolve に接続できない | 画面で起動し、ライセンスと最初の設定が済んでいるかを見る。`~/.cache/davinci-resolve-skill/resolve.log` も見る |
| 解析が遅い | `doctor` の `NVENC` を見る。GPU が使えないと CPU で変換する |
