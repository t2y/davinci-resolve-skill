# YouTube に非公開で上げる

完成した動画を、自分の YouTube チャンネルへ非公開で上げる。
公開はしない。公開するときは、上げたあとに、利用者が YouTube Studio で変える。

## エージェントの手順

1. 動画が完成品であることを確かめる。段階を踏む編集なら `finish` を済ませる。ぼかしを使った動画は、[privacy.md](privacy.md) の「アップロードの前」も確かめる。
2. `resolve-skill youtube auth status` で、認証が使えるかを見る。使えなければ、次の「初めて使うときの準備」を利用者に頼む。
3. 題名と、ほかに指定したい項目を利用者と決め、メタデータの JSON を書く。
4. `--quote` を付けずに実行する。何も送らずに、上げる内容とチャンネルを表示する。

   ```bash
   resolve-skill youtube upload ~/Videos/out.mp4 --metadata ~/Videos/youtube.json
   ```

   作業フォルダーで作った動画には `-w <作業フォルダー>` も付ける。draft への同意と、同意したファイルと同じかどうかも確かめる。
5. 表示された内容を、既定値から入った項目（`from_defaults`）と「未指定」の項目も含めて利用者に示し、同意を得る。
6. 同じコマンドに `--quote "<利用者の発言>"` を付けて実行する。長くかかるので、始める前に伝える。
7. `resolve-skill youtube status <動画 ID>` で、YouTube の側の処理が終わったかを見る。

内容かファイルを変えると、同意は無効になる。4 からやり直す。

**認証情報の置き場所（`~/.config/davinci-resolve-skill/youtube/`）と、送信の記録の置き場所（`~/.local/state/davinci-resolve-skill/youtube/`）の中を、エージェントは開かない。**
どちらにも、それだけで動画を送れる秘密の値が入っている。
Google Cloud で保存したクライアントの JSON も開かない。

## メタデータ

必須の項目は `title` だけである。

```json
{"title": "題名"}
```

ほかの項目は、動画ごとに決めたいものだけを書く。毎回同じものは、次の「チャンネルの既定値」に書く。

```json
{
  "title": "題名",
  "description": "説明文",
  "tags": ["登山", "日帰り"],
  "category_id": "19",
  "language": "ja",
  "audio_language": "ja",
  "made_for_kids": false,
  "contains_synthetic_media": false,
  "paid_promotion": false
}
```

| 項目 | 内容 |
|---|---|
| `title` | 必須。100 文字まで |
| `description` | 5,000 文字まで。日本語では、5,000 バイトを超えると断られることがある。地図を使った動画には、`build` の結果の `map.credit` の文が要るので、省けない |
| `tags` | 合計で 500 文字まで |
| `category_id` | 番号で書く。19 は旅行とイベント、17 はスポーツ、22 はブログ |
| `language` | 題名と説明文の言語。`ja` や `en-US` のような符号で書く |
| `audio_language` | 動画の中で話している言語。書き方は `language` と同じ |
| `made_for_kids` | 子ども向けか。`true` の動画は扱わない |
| `contains_synthetic_media` | 実在の人、場所、出来事を、本物のように見える形で作り変えたか |
| `paid_promotion` | 有料プロモーション（企業などから、お金や商品の提供を受けて紹介する内容）を含むか |

`title` と `description` に `<` と `>` は使えない。
公開範囲は、書かなくても `private` で送る。

メタデータにも既定値にも無い項目は送らず、YouTube に任せる。
[YouTube のヘルプ](https://support.google.com/youtube/answer/2660027)では、YouTube Studio の「アップロード動画のデフォルト設定」が使われるのは、ブラウザーから上げた動画だけである。
実際にこのコマンドで上げた動画にも、説明文、タグ、カテゴリーのデフォルト設定は入らなかった。

`made_for_kids`、`contains_synthetic_media`、`paid_promotion` は投稿者の申告なので、エージェントが推測で書かない。
`erase` で物を取り除いた動画では、その内容を伝えて、`contains_synthetic_media` を書くかどうかと、その値を利用者に決めてもらう。既定値があっても尋ね、決めた値を動画ごとのメタデータに書く。
説明文に、利用者が同意していない文を足さない。

### チャンネルの既定値

YouTube Studio のデフォルト設定の代わりに、`~/.config/davinci-resolve-skill/youtube-defaults/<プロファイル>.json` を使う。
`--profile` を付けないときは `default.json` である。

```json
{
  "description": "いつもの説明文",
  "tags": ["登山"],
  "category_id": "19",
  "language": "ja",
  "audio_language": "ja",
  "made_for_kids": false,
  "contains_synthetic_media": false,
  "paid_promotion": false
}
```

- 書けるのは、上の 8 項目だけである。どれも省ける。
- 動画ごとのメタデータに同じ項目があれば、そちらを使う。`description` と `tags` は、足さずに置き換える。地図の出典を足すときは、いつもの説明文も含めて、全体を動画ごとのメタデータに書く。
- 値は、利用者に聞いて書く。YouTube Studio の設定は読み取らないので、Studio で変えたら、このファイルも直す。
- 秘密の値は入らないので、エージェントが読み書きしてよい。

## 初めて使うときの準備

利用者が行う。エージェントは代わりに行わない。

1. 15 分を超える動画を上げるなら、YouTube で[電話番号の確認](https://support.google.com/youtube/answer/71673)を済ませる。
2. チャンネルを持つ Google アカウントで、Google Cloud の [Personal の設定画面](https://console.cloud.google.com/auth/overview/personal)を開く。種類に「Desktop app」を選んでクライアントを作り、JSON を保存する。クライアントの秘密の値は、あとから表示できない。
3. 同じプロジェクトで、[YouTube Data API v3](https://console.cloud.google.com/apis/library/youtube.googleapis.com) を有効にする。
4. `resolve-skill setup --yes` を済ませる。
5. **AI のセッションの外の端末で**、次を実行する。

   ```bash
   ~/.claude/skills/davinci-resolve/scripts/resolve-skill youtube auth login --client ~/Downloads/client_secret.json
   ```

   ブラウザーで、上げる先のチャンネルを選んで許可する。
   終わったら、表示されたチャンネルが正しいことを確かめ、保存した JSON を消す。

Personal は、クライアントを作った Google アカウントだけが使える区分で、Google の審査も、7 日での失効も無い。

### ブランドアカウントのチャンネルを使うとき

Google アカウントから追加で作ったチャンネルは、ブランドアカウントに属していることが多い。
Personal のクライアントでブランドアカウントのチャンネルを選ぶと、`client_user_mismatch` で断られた。
次の手順で「External」のクライアントを作る。

1. チャンネルを管理している個人の Google アカウントで、別のプロジェクトを作り、[対象](https://console.cloud.google.com/auth/audience)を「External」にする。
2. [ブランディング](https://console.cloud.google.com/auth/branding)に、アプリ名、サポート用のメールアドレス、ホームページの URL、プライバシーポリシーの URL を入れる。4 つがそろわないと、次の「Publish app」を押せない。この skill がデータをどう扱うかは、[プライバシーポリシー](https://github.com/t2y/davinci-resolve-skill/blob/main/docs/privacy-policy.md)にある。
3. 対象の画面で「Publish app」を押し、公開の状態を「In production」にする。「Testing」のままでは、認証が 7 日で失効する。テストユーザーを加えても、ブランドアカウントを認証できなかった例もある。
4. 「Desktop app」のクライアントを作り、「初めて使うときの準備」の 3（API を有効にする）と 5（`auth login`）を行う。確認されていないアプリだという警告が出るが、自分だけで使うなら審査は要らない。

認証のあとに表示されるチャンネルの ID が、YouTube の[詳細設定](https://www.youtube.com/account_advanced)に出る ID と同じことを確かめる。個人のアカウントのほうのチャンネルを選んでいることがある。
違っていたら、`auth logout` のあとで `auth login --client <JSON>` をやり直す。`auth logout` はクライアントの情報も消すので、保存した JSON は、チャンネルを確かめるまで消さない。

### チャンネルが複数あるとき

`auth login --profile <名前>` のように名前を付けて分ける。
ほかのコマンドにも、同じ `--profile` を付ける。

## 送信の途中で止まったとき

同じコマンドをもう一度実行すると、届いた所から続ける。
パソコンを再起動したあとでもよいが、続けられる期間には限りがある。YouTube は日数を公表していないので、早めに再開する。

1 回の要求で全体を送るので、速さは回線の上りの速さでほぼ決まる。
進み具合は、5 秒ごとに標準エラーへ出る。

動画の中身を 2 本送らないように、次のときは止まる。

| 状態 | 動作 |
|---|---|
| すでに上げた動画 | 送らずに、前の動画 ID を返す |
| 続けられる期間が過ぎた | 最近上げた動画から、同じ大きさのものを探す。無ければ止まる |
| YouTube に一時的に断られた | 記録を残して止まる。時間をおいて同じコマンドを実行すると、届いた所を尋ねて続ける |
| 送りかけたあとで、ファイルかメタデータが変わった | 止まる |

同じ所で止まり続けるときや、最初から送り直すときは、同じ動画がチャンネルに無いことを利用者に確かめてもらい、`--again` を付けて手順の 4 からやり直す。
ファイルが変わったかは、大きさと更新時刻で見分ける。

## 困ったとき

| 表示 | すること |
|---|---|
| 認証が失効した | 利用者に `auth login` をやり直してもらう。6 か月使わないと失効する。クライアントも、6 か月使わないと Google に消される |
| `accessNotConfigured` | YouTube Data API v3 を有効にする |
| `uploadLimitExceeded` | チャンネルの 1 日の上限に達した。翌日に続ける |
| `quotaExceeded` | API の 1 日の割り当てを使い切った。太平洋時間の 0 時に戻る |
| 上がったのに処理が終わらない、断られた | `youtube status` の `reason` を見る |

使うのをやめるときは、`resolve-skill youtube auth logout --revoke` で、Google の側の許可も取り消す。
`--revoke` は、同じプロジェクトのほかのプロファイルの許可も取り消す。
