# このリポジトリを開発するエージェントへ

画面なしの DaVinci Resolve Studio で動画を編集する skill を、Agent Skills の形式で配布する。
利用者向けの説明は `README.md` にある。

## 構成

| パス | 中身 |
|---|---|
| `skills/davinci-resolve/` | 配布物。手順（`SKILL.md`、`references/`）、値の組（`profiles/`）、コマンド（`scripts/`） |
| `docs/diagrams/` | archify で作った構成図。元データ（`*.archify.json`）、HTML、README 用の画像（`*.png`） |
| `test/` | Resolve を起動しないテスト |
| `test/e2e/` | 実際の Resolve を使うテスト |
| `test/local/` | 手元にある実際の動画を使うテスト。動画とデータは含まない |
| `scripts/check-public` | 公開してはいけない情報の検査 |

コードの構成は `skills/davinci-resolve/references/adding-operations.md` の「コードの構成」にある。

`npx skills` が利用者に配るのは `skills/davinci-resolve/` の中だけである。

## 確認方法

コミットする前に、次の 3 つを通す。

```bash
mise run lint
mise run test
mise run check-public
```

`mise run test` は、テストを 1 件ずつ、空いているプロセスに渡して並べて実行する。
作業中は `python3 -m test 名前の一部` で関係するテストだけを流し、コミットする前に全部を流す。
CI は、テストを 8 つの組に分けて流す。全体の時間は、いちばん長い組と、いちばん長い 1 件で決まる。
条件を変えた確認を 1 件の中で順に行わず、条件ごとに別のテストにする。
長いテストを足したり分けたりしたら、`python3 -m test --times` で `test/seconds.json` を書き直す。組を分ける時間の目安になる。
テストを足すときは、確かめることに関係のない重い処理（揺れの測定など）を省き、動画は必要な長さだけにする。

`mise run test` には ffmpeg と numpy が要る。
揺れの補正とぼかしのテストは OpenCV も使う。無ければ `resolve-skill setup --yes` が入れた Python を使い、それも無ければ飛ばす。
Resolve の中の処理（`inside_resolve.py`、`session.py`）か、書き出しの流れを変えたら、`mise run e2e` も通す。
実行する前に、Resolve が動いていないことを確かめる。動いていれば、人が使っているものとみなして触らない。

## 手元の動画を使うテスト

合成した映像では、実際の動画での速さと見落としは分からない。
それを確かめるテストは `test/local/` に置き、`mise run test` と CI から分ける。

| コマンド | 使うもの | CI |
|---|---|---|
| `mise run test` | テストの中で作る映像 | 動く |
| `mise run e2e` | 実際の Resolve | 動かない |
| `mise run local` | 手元の動画と、それに付けた印 | 動かない |

動画、画像、印、測った結果は、リポジトリの外の 1 つのフォルダーに置き、場所を `DRS_LOCAL_DATA` で渡す。
リポジトリの中のフォルダーを渡すと、テストは止まる。
データが無いときは、飛ばさずに失敗する。何も確かめていないのに、合格に見えるのを防ぐためである。

```json
{"clips": [{"name": "a-road", "file": "a-road.mp4", "role": "tune"}, {"name": "b-steps", "file": "b-steps.mp4", "role": "check"}]}
```

- 上の内容を、フォルダーの `cases.json` に書く。`file` は、フォルダーからの相対パスか、絶対パスである。
- `role` は、式やしきい値を決めるのに使う動画を `tune`、確かめるためだけに使う動画を `check` とする。`check` の結果を見て、値を決め直さない。
- 測った速さは `results.jsonl` に、コミットと一緒に残る。PC によって違うので合否には使わず、同じ PC の前の結果と比べる。
- テストの名前、失敗の文、コミットに、動画の中身、場所、日付を書かない。

速さか、人の検出、ぼかし、取り除きに関わる処理を変えたら、`mise run local` も通す。データを持たない人は、PR にそう書く。

## 構成図

`docs/diagrams/` の図は、役割と流れを示す。
コードの行番号とコミットは書かない。コードを直すたびに、図も直すことになるためである。
役割、段階、ファイルの分け方が変わったら、`*.archify.json` を直し、次の手順で作り直す。

1. archify skill の `finalize` で HTML を作る。

   ```bash
   node <archify skill のディレクトリ>/bin/archify.mjs finalize architecture docs/diagrams/architecture.archify.json docs/diagrams/architecture.html --quality showcase --out-dir <一時ディレクトリ>
   node <archify skill のディレクトリ>/bin/archify.mjs finalize workflow docs/diagrams/editing-workflow.archify.json docs/diagrams/editing-workflow.html --quality showcase --out-dir <一時ディレクトリ>
   ```

2. `node <archify skill のディレクトリ>/bin/export-svg.mjs <HTML> <一時ファイル>.svg light` で図だけを書き出し、ブラウザーで 2 倍の大きさの画像にして、`*.png` を差し替える。

`*.delivery.json` は手元の絶対パスを含むので、コミットしない（`.gitignore` で除いている）。

## 守ること

- 機能のコードで、動画の種別やプロファイルの名前によって分岐しない。足し方は `references/adding-operations.md` に従う。
- 利用者の Resolve のプロジェクト、設定、プロセスに触れない。隔離した起動を通さずに Resolve を動かさない。
- 実際の動画、画像、撮影場所、会話、ホームの絶対パスを、ファイルにもコミットにも書かない。例は `~/Videos/in.mp4` のように書く。
- Blackmagic の文書とコードを写さない。場所と読み方を示す。
- コードのコメントと docstring には、意図と背景（そうする理由、そうしないと起きること）だけを書く。処理、引数、戻り値、呼び出し元のように、コードを読めば分かることや、実装を変えると合わなくなることは書かない。理由が無ければ、何も書かない。定数の単位は書いてよい。
- 文書は日本語で書く。コミットメッセージは英語で書く。
- Python のパッケージとモデルは、版とハッシュを固定する。変えたら `references/setup.md` も直す。
- `SKILL.md` の frontmatter には、Agent Skills の仕様にあるキーだけを書く。`name` はディレクトリ名と一致させ、`description` は 1024 文字以内にする。

## リリース

版を上げるときは、`SKILL.md` の `metadata.version`、`scripts/drs/__init__.py` の `__version__`、`CHANGELOG.md` を一緒に変える。
どの版にも当てはまる更新のときの注意は、`references/setup.md` に書き、`CHANGELOG.md` には書かない。
