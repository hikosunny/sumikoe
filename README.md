# 澄み声 (Sumikoe)

ドラマや配信の映像から、声クローン用の台詞クリップを作るツールです。主な対象は、BGM と効果音が乗った話し声です。

英語の説明は下の [English](#english) にあります。

## これは何か

mp4 や mkv をそのまま入れると、次の順で処理します。

1. **音声を抽出する**（ffmpeg）。映像の音声トラックを 48 kHz の WAV にします。
2. **Inworld Voice Isolator** で、音色と息遣いを残したままノイズと部屋の響きを落とします。オフライン、48 kHz。
3. **分離**する。標準は、API キーが無いときは **Demucs**（無料・手元）、キーがあるときは **Gaudio の DME**（`gsep_dme_dtrack_v1`、結果は `dtrack`）です。歌のボーカルが欲しいときだけ Gaudio を GSEP-Music-HQ に切り替えます。
4. **クリップ化する**。文の切れ目で 3〜15 秒に切り、残った BGM が大きい区間は捨て、音量を揃えて WAV と一覧（CSV / JSON）にします。

段階はどれか飛ばせます。順番は入れ替えられません。Isolator のあとに、Demucs か Gaudio のどちらかがかかります。

## なぜ Isolator のあとに Gaudio か

Voice Isolator はノイズと残響を落とすモデルで、音楽の分離器ではありません。Gaudio の DME は台詞・音楽・効果音を分けるモデルです。

先に Isolator をかけると、部屋鳴りと広帯域の雑音が薄くなった状態で DME が動きます。BGM と効果音が残りにくく、声の音色は残ります。逆にすると、湿った混ざり音のまま分離することになります。

同じ素材で聴き比べた結果、Isolator だけより **Isolator のあとに分離**した方が台詞はきれいでした。Demucs を Gaudio の代わりにかけたときも、仕上がりは近いものでした。

## 分離の選び方

| | Demucs | Gaudio |
| --- | --- | --- |
| 費用 | 無料。MIT。手元で動く | 分単位の有料 API。登録時のクレジットは文書上 $20 |
| キー | 不要 | `GAUDIO_API_KEY` |
| 何を残すか | `htdemucs` の vocals（`--demucs-model htdemucs_ft` で精度寄り） | 台詞なら DME の `dtrack`。歌なら `vocal` |
| インストール | `pip install -e ".[demucs]"` | 追加パッケージは不要 |

キーが無く、`SUMIKOE_SEPARATOR` も空なら Demucs です。キーがあるときは Gaudio です。`--separator demucs` または `--separator gaudio` で固定できます。

Demucs は 44.1 kHz で分離します。Isolator の 48 kHz は渡すときに合わせ、書き出しのサンプルレートでまた変換します。デバイスは `--device` で、auto なら CUDA、次に Apple Metal、なければ CPU です。

```bash
sumikoe process episode.mkv -o dataset --separator demucs --mock-isolate
sumikoe process episode.mkv -o dataset --separator gaudio --gaudio-mode dme
sumikoe process episode.mkv -o dataset --separator demucs --mock-demucs --mock-isolate
```

## 必要なもの

- Python 3.10 以上
- ffmpeg（`ffmpeg` と `ffprobe` が PATH にあること）
- Demucs で分離するなら `pip install -e ".[demucs]"`（初回にモデルを取ります）
- Gaudio で分離するなら [Gaudio Developers](https://www.gaudiolab.com/developers) の API キー。利用は分単位の課金で、登録時のクレジットは文書上 $20 です
- 本番の Isolator には `pip install "sumikoe[isolate]"`（初回に Hugging Face から重みを取ります）

Isolator と Demucs は CUDA があれば GPU、対応する PyTorch なら Apple Metal、なければ CPU です。Gaudio の分離はクラウド側です。クリップ化は CPU です。

## セットアップ

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[isolate]"
```

キーなしで流れだけ試すなら、`[isolate]` は不要です。

```bash
pip install -e .
```

```bash
cp .env.example .env
# .env に GAUDIO_API_KEY を書く。このファイルはコミットしない。
```

## Gaudio の API キー

1. [Gaudio Developers](https://www.gaudiolab.com/developers) でアカウントを作ります。個人プロジェクトと、開始時のクレジットが付きます（文書上は $20）。
2. プロジェクトの Manager として、ダッシュボードの API Keys でキーを発行します。キーは作成時に一度だけ表示されます。
3. シェルにだけ渡します。

```bash
export GAUDIO_API_KEY="your-key"
```

作業ディレクトリの `.env` でも読めます。コマンドライン引数より環境変数、環境変数よりその場で渡した値、の順です。キーはログ、マニフェスト、ZIP に書きません。署名付きのアップロード URL もログに出しません。

認証の説明: <https://www.gaudiolab.com/docs/developers/guide/api_references/authentication>

## 使い方

台詞が標準です。モックを付けると API も Isolator のモデルも使いません。

```bash
# ローカルで最後まで（分離はしない）
sumikoe process episode.mkv extra.mp4 -o dataset --mock-gaudio --mock-isolate --prefix scene

# 本番。Isolator と DME の両方がかかる
export GAUDIO_API_KEY="your-key"
sumikoe process episode.mkv -o dataset

# 歌のボーカルが欲しいときだけ
sumikoe process song.wav -o dataset --gaudio-mode vocal

# ブラウザ UI（日本語が標準。English ボタンで切り替え）
sumikoe ui
```

UI は `http://127.0.0.1:7860` です。ファイルをドロップし、各段階の前後を聴いて、データセットの ZIP を落とします。複数ファイルを一度に処理できます。画面を開いたとき、Gaudio と Isolator のモックにはチェックが入っています。本番にするときはそのチェックを外します。段階そのものを飛ばすチェックは、最初はオフです。

処理中は抽出、Isolator、Gaudio のアップロード、待機、ダウンロード、クリップ化が、経過時間つきで順に出ます。CPU の Isolator はおおよそ実時間の 4 倍です。30 秒の音声なら 2 分前後を見てください。画面のプログレスも同じ段階を示します。

クリップ名はファイル名の先頭 24 文字です。長いハッシュはそのまま残りません。`--prefix scene` のように短くも指定できます。UI の「クリップ名の接頭辞」も同じです。

終わりの行は、捨てたクリップ数とは別に、カットした無音の合計秒も出します。`破棄 0` は「不合格のクリップがなかった」だけで、無音を残したという意味ではありません。

`--share` はページを公開します。API キーの入力欄もその URL から届くので、普段は付けないでください。

状態の確認:

```bash
sumikoe doctor
```

`GAUDIO_API_KEY` は「設定されている」とだけ出て、値は出ません。

## 処理の詳細と初期値

| 項目 | 初期値 |
| --- | --- |
| Gaudio | 台詞 DME。`POST/GET https://restapi.gaudiolab.io/developers/api/v1/gsep_dme_dtrack_v1/jobs`。ボディは `{"audioUploadId": "..."}`。ダウンロードは `downloadUrl.dtrack.wav` |
| 楽曲ボーカル（任意） | `gsep_music_hq_v1`、`type` は `vocal`、幹は `vocal` |
| アップロード | `POST .../v1/files/upload-multipart/create` → 署名付き URL へ PUT → `.../upload-multipart/complete`。API には `x-ga-apikey`。PUT には付けません |
| クリップ | 最短 3 秒、最長 15 秒、目安 8 秒。350 ms 以上の無音を文の切れ目にする |
| 残った BGM | 大きいフレームと小さいフレームの差が 6 dB 未満なら捨てる。`--min-contrast-db 0` で無効 |
| 書き出し | モノラル、44100 Hz、RMS -20 dBFS、ピークは -1 dBFS 以内。WAV |
| 映像 | mp4 / mkv など。`--audio-stream 0` が最初の音声トラック |

台詞（DME）の公開されている上限はおおよそ 200 分・10GB です。楽曲ボーカルは 20 分・1GB です。長いドラマの回は DME のままにしてください。

実アカウントでの確認: モデル ID は `gsep_dme_dtrack_v1`、台詞の幹は `dtrack`、30 秒のジョブは約 40 秒で終わりました。待ち時間は混み具合で変わります。自動テストはライブ API を呼びません。

強いコンプレッションで強弱がほとんどない声は、BGM ではないのに捨てられることがあります。そのときは `--min-contrast-db` を下げてください。

## モック

`--mock-gaudio` は API を呼ばず、音声をそのまま次に渡します。分離結果ではありません。`--mock-isolate` は重みをダウンロードしません。テストと、キーがないときのデモ用です。

## 権利と同意

**権利と同意がある声だけをクローンしてください。** 澄み声は、音源の利用権や話者の同意を確認しません。データセットの ZIP にも同じ注意を入れています。

Gaudio を本番で使うと、その段階の音声は Gaudio のサーバに送られます。文書上、アップロードしたファイルは最長 3 日、ダウンロード URL は 48 時間です。Isolator はローカルです。

## 開発

```bash
pip install -e ".[dev]"
pytest
```

ライセンスは Apache-2.0 です。Voice Isolator のコードと重みも Apache-2.0 です。Gaudio の API はこのリポジトリには含まれません。

## レイアウト

```
src/sumikoe/    パイプライン、CLI、Gradio UI
tests/          抽出、クリップ化、Gaudio クライアント（偽サーバ）、CLI と UI
```

---

# English

Sumikoe (澄み声, “clear voice”) turns drama and stream recordings into dialogue clips for voice cloning. The main case is speech under BGM and effects.

## What it does

Drop an mp4 or mkv and it runs, in this order:

1. **Extract** the audio with ffmpeg to a 48 kHz WAV. Video is a normal input, not an afterthought.
2. **Inworld Voice Isolator**, offline at 48 kHz. It lowers noise and reverb and keeps timbre and breaths.
3. **Separate.** With no API key the default is **Demucs** (free, on this machine). With `GAUDIO_API_KEY` set, the default is **Gaudio DME** (`gsep_dme_dtrack_v1`, stem `dtrack`). Switch Gaudio to the music vocal stem only when you want a sung vocal.
4. **Cut clips** on sentence pauses (about 3–15 seconds), drop spans where leftover music or effects are still loud, normalize loudness, and write WAV plus a CSV and JSON manifest.

Any stage can be skipped. The order cannot be changed. After the isolator, either Demucs or Gaudio runs.

## Why the isolator runs before Gaudio

The Voice Isolator is not a music separator. It removes noise and reverb. Gaudio DME then separates dialogue from music and effects.

Isolation first hands DME a drier signal, so the bed and effects peel away more cleanly while the speaker stays. The other order separates a wet mix.

A listening check on real material agreed: **isolation, then separation** was cleaner than the isolator alone. Putting Demucs in Gaudio's place was comparable.

## Choosing a separator

| | Demucs | Gaudio |
| --- | --- | --- |
| Cost | Free. MIT. Runs locally | Paid per minute. Signup credit is $20 in their docs |
| Key | None | `GAUDIO_API_KEY` |
| What you keep | vocals from `htdemucs` (`--demucs-model htdemucs_ft` for the slower fine-tuned bag) | DME `dtrack` for dialogue, or `vocal` for a sung stem |
| Install | `pip install -e ".[demucs]"` | No extra package |

With no key and no `SUMIKOE_SEPARATOR`, the separator is Demucs. With a key, it is Gaudio. `--separator demucs` or `--separator gaudio` forces one.

Demucs separates at 44.1 kHz. Isolator audio is 48 kHz and is resampled on the way in, then again to the export rate. `--device auto` uses CUDA, then Apple Metal, then CPU.

```bash
sumikoe process episode.mkv -o dataset --separator demucs --mock-isolate
sumikoe process episode.mkv -o dataset --separator gaudio --gaudio-mode dme
sumikoe process episode.mkv -o dataset --separator demucs --mock-demucs --mock-isolate
```

## Requirements

- Python 3.10+
- ffmpeg and ffprobe on `PATH`
- `pip install -e ".[demucs]"` to separate with Demucs (the model downloads on first use)
- A [Gaudio Developers](https://www.gaudiolab.com/developers) API key to separate with Gaudio. Usage is billed per minute. Their docs include $20 of signup credit
- `pip install "sumikoe[isolate]"` for the real isolator (weights download from Hugging Face on first use)

The isolator and Demucs use CUDA when it is available, Apple Metal on a supported PyTorch, and the CPU otherwise. Gaudio runs in the cloud. Clip cutting is CPU.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[isolate]"
```

To try the flow with no key and no model:

```bash
pip install -e .
```

```bash
cp .env.example .env
# put GAUDIO_API_KEY in .env. Do not commit that file.
```

## Gaudio API key

1. Create an account at [Gaudio Developers](https://www.gaudiolab.com/developers). A personal project is created for you, with starting credits (the docs say $20).
2. As a project Manager, create a key under API Keys in the dashboard. It is shown once.
3. Pass it only through the shell.

```bash
export GAUDIO_API_KEY="your-key"
```

A `.env` file in the working directory is also read. An explicit value wins over the environment, which wins over `.env`. The key is never written to logs, manifests, or the zip. Presigned upload URLs are not logged either.

Authentication: <https://www.gaudiolab.com/docs/developers/guide/api_references/authentication>

## Usage

Dialogue is the default. The mock flags avoid the API and the isolator weights.

```bash
# Local end-to-end. Nothing is actually separated.
sumikoe process episode.mkv extra.mp4 -o dataset --mock-gaudio --mock-isolate --prefix scene

# Real run. Both the isolator and DME are on.
export GAUDIO_API_KEY="your-key"
sumikoe process episode.mkv -o dataset

# Sung vocal, only when you want that instead of dialogue.
sumikoe process song.wav -o dataset --gaudio-mode vocal

# Browser UI. Japanese is the default. The button switches to English.
sumikoe ui
```

The UI is at `http://127.0.0.1:7860`. Drop files, listen to before and after each stage, and download a zip of the dataset. Several files run as one batch. The mock boxes start checked so the page can be tried with no key. Uncheck them for a real run. The boxes that skip a stage start unchecked, so both stages run.

While it runs, each stage prints with the time it took: extract, isolator, Gaudio upload, waiting, download, and clipping. On CPU the isolator takes about 4× realtime, so a 30 second file is around two minutes. The UI progress bar shows the same stages.

Clip names use the first 24 characters of the file name, so a long hash is not kept. `--prefix scene` sets the name, and the UI has the same field.

The last line reports trimmed silence separately from rejected clips. `0 dropped` means no clip failed the checks. It does not mean the pauses were kept.

`--share` publishes the page, including the API key field. Leave it off.

```bash
sumikoe doctor
```

`GAUDIO_API_KEY` is reported as set or missing. The value is not printed.

## Defaults

| Item | Default |
| --- | --- |
| Gaudio | Dialogue DME. `POST/GET https://restapi.gaudiolab.io/developers/api/v1/gsep_dme_dtrack_v1/jobs` with `{"audioUploadId": "..."}`. Download `downloadUrl.dtrack.wav` |
| Music vocal (optional) | `gsep_music_hq_v1`, `type` `vocal`, stem `vocal` |
| Upload | `POST .../v1/files/upload-multipart/create`, PUT each chunk to the presigned URL, `POST .../upload-multipart/complete`. API calls send `x-ga-apikey`. The PUT does not |
| Clips | 3 s minimum, 15 s maximum, 8 s target. Silence of 350 ms or more is a sentence break |
| Leftover bed | Drop a clip when loud frames are less than 6 dB above quiet frames. `--min-contrast-db 0` disables that |
| Export | Mono, 44100 Hz, RMS −20 dBFS, peak at or under −1 dBFS. WAV |
| Video | mp4, mkv, and other common containers. `--audio-stream 0` is the first audio track |

Published caps: dialogue (DME) is about 200 minutes and 10 GB. The music vocal stem is 20 minutes and 1 GB. Leave a long episode on DME.

Confirmed on a real account: the model id is `gsep_dme_dtrack_v1`, the dialogue stem is `dtrack`, and a 30 second job finished in about 40 seconds. Queue time varies. The automated tests do not call the live API.

Heavily compressed dialogue with almost no dynamics can be dropped even when no bed is left. Lower `--min-contrast-db` if that happens.

## Mocks

`--mock-gaudio` does not call the API. It passes the audio through and is not a separation. `--mock-isolate` does not download weights. Both exist so tests and a demo run without a key.

## Rights and consent

**Only clone voices you have the rights and consent to use.** Sumikoe does not check either one. The dataset zip repeats that note.

A real Gaudio call uploads that stage’s audio to Gaudio. Their docs say uploaded files are kept for up to 3 days and download URLs last 48 hours. The isolator stays on your machine.

## Development

```bash
pip install -e ".[dev]"
pytest
```

The license is Apache-2.0. The Voice Isolator’s code and weights are Apache-2.0 as well. The Gaudio API is not part of this repository.

## Layout

```
src/sumikoe/    pipeline, CLI, Gradio UI
tests/          extract, clips, Gaudio client against a fake server, CLI and UI
```
