# Phase 7　研究リプレイから試作映像を作る

リポジトリ直下の [phase7-preview.bat](../phase7-preview.bat) をダブルクリックする。ローカルの再生ページが開くので、再生ボタンか章名を選ぶ。直接開く場合は `artifacts/phase7/preview.mp4`。音声は自作の合成音楽と効果音のみ。ナレーションは入れていない。

基点は `43e6274405c224adc999d70170224aa21a59d629`。[第一期最終報告書](season1-final-report.md)、[素材索引](season1-video-materials.md)、[OSS調査](oss-review.md)、[帰属](../THIRD_PARTY_NOTICES.md) を参照。原記録の読み出しと操作再生のみを行う。学習や新たな方策評価は行わない。

## 110秒の編集構成

| 秒 | 内容 | 記録と読み方 |
|---|---|---|
| 0〜10 | 耐久試験の最後の20個 | million、トリプルちゃん。100万はゲームの固定数。学習量の表示とは別 |
| 10〜25 | 未学習の比較 | R-Aは50操作で9固定、R-Bは21固定、DQN-0は12固定。3記録全体の尺を揃えた。左2件は環境20000、右は10008 |
| 25〜40 | CNN-Binary | 学習seed 726215、環境10000。学習0・50万・100万固定で同じ固定番号を同期。学習前は31個で終了し、その後は最終盤面に「ゲーム終了」を表示。残りは48個まで |
| 40〜53 | 消し方の比較 | H-B3（20000）と D454643389_1000000-median（30015）の冒頭52固定。別々の実例で、画面の差は再生中の2ゲームの得点差 |
| 53〜60 | 独立L集計 | 50環境、上限1万、CNNは最終5モデル平均。各ゲームの実得点/100固定を集計。消去構成は消去イベントを分母にした割合 |
| 60〜80 | 五つ子の判断 | split、456,037個目の直前と分岐。両方の選択肢を紹介してから5モデルを並べる。棒は7・10・9列目、正方形は1〜2・5〜6列目。矢印と枠は選択位置。Qの絶対値のモデル間比較はしない |
| 80〜90 | 3行消去の準備 | prepared-triple の自己継続、747,377〜747,387。ここでの決め手は5列目の縦I |
| 90〜100 | 4行消去 | tetra、1,263〜1,273。決め手は1列目の縦I。両例とも最終配置は通常の約3倍の尺 |
| 100〜110 | 研究規模と上限 | 335,000,000固定、215新規ラン、CNN-Binaryの100万固定耐久25/25。独立Lの上限と混同しない |

得点・消去構成は `phase6/analysis/summary.csv`、検証曲線は `phase517/analysis/validation.csv` のA、研究規模は `phase6/season/scale.csv`、耐久は `phase514/analysis/games.csv` が根拠。いずれも `artifacts/` からの相対パス。学習曲線は各画面の保存点を印で示す。再生中の得点と消去行数は、消去後に元のゲームの情報を表示する。学習時の固定報酬を加算しない。

## 再生成

Windows x64、Python 3.10、既存の第一期研究環境を使用。Git管理外の研究アーカイブが必要。信頼できる自分のローカル保存状態だけを読み込む。ffmpeg.exe のグローバル導入は不要。制作依存を実験用venvから分離している。Noto Sans JP Bold と Bahnschrift は Windows Fonts にあるものを使用。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-evaluation.txt
& $py -m pip install --only-binary=:all: --target artifacts/phase7/runtime -r requirements-video.txt
& $py -m falling_blocks.phase7
& $py -m falling_blocks.film_player_check
& $py -m pytest -q
```

- 既に導入済みなら上のインストール2行は不要。監督中は独立した読み取り専用GUIを自動起動する。閉じても処理は続く。再表示は `& $py -m falling_blocks.film_run monitor`。
- `phase6/season/materials.csv` の41件を初回に照合し、素材・モデルのSHA256、再構成コマンド、再生件数を `materials-audit.json` に記録。既存のJSONL、圧縮JSONL、耐久の保存点＋行動列、分岐JSONをサポートする。次回は索引とファイルハッシュを照合する。
- 1プロセスのロックと場面ごとの完了記録を使用。中断したら同じコマンドで再開する。完成した場面はハッシュが一致すれば再使用し、未完了の場面は先頭から生成。メモリ不足時は最後の完了場面を確保し、進行中のフレーム供給を一時停止する。開始条件は空きRAM 2.5 GiB、VRAM 1,900 MiB、コミット2 GiB＋作業枠。実測コミット1 GiB未満で待機する。OS設定は変更しない。
- 復旧単位は編集上の場面。極端に長いゲームは固定範囲を分割する。キャッシュにはH.264の場面と画質照合用96×54輝度データを保存する。全画面PNGの連番は作らない。初回照合・生成中の状態は `status.json`。既存の研究記録は変更しない。

### 素材を切り出す

```powershell
& $py -m falling_blocks.phase7 --id tetra --start 1263 --end 1273 --seconds 9
& $py -m falling_blocks.phase7 --id R-A --start 2 --end 7 --rate 6
& $py -m falling_blocks.phase7 --id improved --seconds 12
& $py -m falling_blocks.phase7 --id split --seconds 6
& $py -m falling_blocks.phase7 --redo 8 9
```

ID指定は `artifacts/phase7/edits/<ID>/` へ出力。固定番号は実ゲームの1始まりで両端を含む。範囲は素材索引の窓内。R-AのCLI固定番号はその個数を固定するまでの実際の操作範囲へ変換する。速度 `--rate` は1秒当たりの記録数（R-Aは操作数）、`--seconds` は全体の尺を優先する。1ステップ未満のフレーム数しか確保できない編集を拒否する。最後の例は試作の第8・第9場面のみ強制再描画し、再結合・再検査する。

### 編集用JSON

[原稿](../configs/phase7-preview.json)を別名でコピーして編集する。標準出力の `preview-timeline.json` は実際に使用した原稿。編集版は `& $py -m falling_blocks.phase7 --timeline edit.json --name cut2` で `edits/cut2/` に生成する。既定試作は上書きしない。

- `scenes` は順序付き。各 `frames` は60分の1秒単位。`chapter`・`title`、フェード長 `fade`、最終手に割く倍率 `slow`、末尾停止フレーム `tail`、静止解説 `still`（単一手の before / after）を指定できる。
- 汎用レイアウトは `style` を省略し、`tracks` に1・2・3・5件を指定。各項目は `id`、`start`、`end`、任意の `title` と `color`。JSON上のR-Aは素材索引と同じ操作番号。交代時は `receiver` に引き継いだ学習seedを設定する。`sync: true` で同じ開始固定番号から同期。短いトラックは終了状態で止める。
- `fields` で汎用の表示項目を選べる。score、lines、count、efficiency、latest、queue、skip、rank。表示できる項目は画面数で変わる。単画面は詳細、5画面は分岐判断を優先。専用演出の hero、early、growth、chart、question、split、strategy、credits は該当の資料と組み合わせる。
- `rows` は拡大する下段数。通常は20。3画面は20段固定。白枠は決定済み配置、金枠は消去対象行。落下経路・移動・回転入力を創作しない。直接操作は保存した操作中ピースも描く。`holes` は空洞、`well` は最も深い井戸を示す。消去見送りは当時の合法候補で消去可能だった手のうち消去しなかったもの。Qは保存された分岐初手だけに表示する。
- `captions` はシーン内の開始フレーム `at`、必要なら終了 `end`、`ja` と `en` を別々に持つ。`language` で焼き込み言語を選択。別途 ja.vtt と en.vtt を出力。試作は日本語焼き込みで、字幕の二重表示を避けるためVTTは外部編集用にした。
- 音声は48 kHzステレオ、各フレーム800サンプル。合成曲と操作音は `audio.original` で切替。`music`、`effects`、`narration` が個別ゲイン。将来の例は `clips: [{"file":"voice.wav","bus":"narration","at":600,"gain":0.9}]`。許諾済み素材を `artifacts/phase7/audio/` に置く。開始は映像先頭からのフレーム番号。音声が尺を超えると拒否する。

## 試作マスターの検査記録

出力は `artifacts/phase7/`。配布用にローカルページを移す場合は index.html、preview.mp4、preview-contact-sheet.png、screenshots ディレクトリ、preview-timeline.json、quality-report.json、ja.vtt、en.vtt を同じ相対配置に保つ。batはリポジトリから直接開く用途。

- 台帳41件、165,214記録を再生照合。操作・固定・分岐の延べ記録数で、独立ゲーム数ではない。全IDの冒頭を描画し、improvedの2分岐40手と直接操作の固定範囲指定も確認。試作には12 IDを使用した。
- 1920×1080、16:9、60 fps固定、6,600フレーム、110秒。FFmpeg 9.0.2の libx264、CRF 15、yuv420p、BT.709、Bフレームなし、faststart。映像はRGBのパイプで直接転送した。5,280,000サンプルの合成音源をAACに変換。映像・音声とも開始時刻0、再生尺110秒。復号されたAAC末尾のパディング768サンプルは有効尺に含めない。
- 全映像パケットの時刻、全フレームの復号、元画像の縮小輝度と比較、進行マーカーの位置、字幕と盤面の分離、文字の収録範囲を確認。マーカー誤差最大1画素。メイン領域の連続静止を別途検査。2秒以上の静止は集計図、分岐前の質問、締めの説明画面に限定。比較表示では固定時刻の一致を検査し、362件の編集イベントで元の操作・得点・行数を照合。全フレームの文字をOCRで読んだものではない。
- 10場面から各3枚のPNGを抽出。コンタクトシートと主要フレームを目視確認。Edge 159の分離したブラウザで全10場面への移動・再生・末尾到達を確認した。表示幅1440と390で横方向のはみ出しなし。WindowsのWPFおよびWindows Media PlayerのOCXでも消音状態で再生・シークを確認。ブラウザとOSでの検査は再生位置を確認するもので、実機スピーカーの聴感評価は含めない。
- 素材照合59.34秒、採用場面の描画・エンコード合計108.88秒、再開後の結合と全件検査等101.96秒。最後の計測にはメモリ待機を含む。開発、試し描画、テスト、プレイヤー確認は別。試作MP4は20,976,209バイト。映像・素材索引・検査結果・編集データと静止画等が約33.3 MiB、環境依存・キャッシュ等を含む作業フォルダ全体で約355 MiB。
- 最終MP4 SHA256 は `5bcafc92f614eb30b5340ce4dada5065093680728d4c2d0af945e1145212de7e`。フォント、エンコーダ、OSにより再生成時のバイト列は変わり得る。詳細は quality-report.json と edits.json を参照。再生成後はブラウザ試験や代表画像の目視確認もやり直す。

本編制作、公開、追加学習は今回の範囲に含めていない。
