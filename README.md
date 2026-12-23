# Tetris-Learning-AI

落ち物パズルで、AIが試行錯誤を通じて獲得する配置戦略を比較する研究プロジェクトです。Phase 0 でゲーム環境と記録を整備し、Phase 1 で5つのベースラインと共通評価ランナーを追加しました。

## Phase 8.5　10,000固定ノーカットチャレンジ

[phase85-preview.bat](phase85-preview.bat) からトリプルちゃん、テトラちゃん、左右同期の対戦映像を選べます。環境seed 20000の保存履歴を毎秒5固定で再生します。各33分36秒で、プレイは33分20秒です。MP4、サムネイル、コンタクトシートと検査記録はローカルの `artifacts/phase85/` にあります。

[制作手順と実測結果](docs/phase85-production.md) · [編集設定](configs/phase85.json)

## Phase 7　第一期の試作映像

ローカル環境では [phase7-preview.bat](phase7-preview.bat) をダブルクリックすると、110秒の日本語テロップ付き映像、章別の再生ボタン、検査結果と静止画を開けます。MP4 は `artifacts/phase7/preview.mp4` にあります。研究用の行動記録を使って描画し、追加学習・新規評価は行っていません。

[制作手順と品質検証](docs/phase7-production.md) · [編集用タイムライン](configs/phase7-preview.json) · [素材41件の索引](docs/season1-video-materials.md)

動画、音声、モデル、履歴、ローカル再生ページはGit管理外です。生成には元の研究アーカイブが必要です。Phase 8の本編制作は未着手です。

## Phase 6　第一期最終独立評価

未使用だった200環境で、学習済みCNN-BinaryとH-B3を比較しました。独立Lの主指標は最終モデル **839.29点/100固定**、H-B3 **439.75点/100固定** でした。両方式とも全件が1万固定に到達しました。上限以降の生存時間は未観測です。

[第一期最終報告書](docs/season1-final-report.md) · [事前プロトコル](docs/phase6-protocol.md) · [モデルと評価条件](docs/phase6-manifest.json) · [素材索引](docs/season1-video-materials.md)

Phase 6で独立評価用の予約seedを使用しました。今後この集合を未使用の評価集合として扱えません。評価結果によるモデルや係数の変更は行っていません。

### ローカルでの照合

Windows x64の既存研究環境と、Git管理外の信頼できる `artifacts/` が必要です。Phase 1、5.12〜5.17の保存済みモデル・行動・選択情報、CPU版PyTorchと第一期の集計データを参照します。公開ソースだけではモデルや履歴を復元できません。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m falling_blocks.phase6_report
& $py -m falling_blocks.phase6_materials split
& $py -m pytest -q
```

新しい実験は不要です。既存の監督記録からの障害復旧は `& $py -m falling_blocks.phase6`、GUIの再表示は末尾に `monitor` を追加します。完了済みの評価は再実行しません。開始前に使った履歴監査・学習台帳・リプレイ棚卸しは順に `phase6_freeze`、`phase6_scale`、`phase6_census` です。初回の事前監査結果を保護しています。統計と図表は `artifacts/phase6/analysis/` と `artifacts/phase6/season/` にあります。

## Phase 5.17　複数行消去の学習報酬と得点効率

第一期の追加学習を完了しました。CNN-Binaryの3行・4行報酬を変更しても、最終P0の正式Lは全条件で **839.93点/100固定**、1万固定到達率100%でした。5学習seedすべてで対応する16保存点の重みが一致しました。学習報酬や損失に差が出ても更新に影響しにくかった理由を、保存済みのTD誤差から調べました。

[研究レポート](docs/phase517-report.md) · [事前プロトコル](docs/phase517-protocol.md)

Windowsの既存研究環境で、Phase 5.12のDのモデル、訓練記録、検証・正式評価データを使用します。ローカル出力は `artifacts/phase517/` です。モデル・履歴・評価データはリポジトリに含まれません。

```powershell
# 一括実行または中断再開。完了済みなら再実行しない
.\.venv\Scripts\python.exe -m falling_blocks.phase517
# 進捗画面のみ再表示
.\.venv\Scripts\python.exe -m falling_blocks.phase517 monitor
# 完了後の保存点・TD誤差監査とレポート用CSV生成
.\.venv\Scripts\python.exe -m falling_blocks.phase517_audit
.\.venv\Scripts\python.exe -m falling_blocks.phase517_report --export
# 保存済みのCSVから各表を照合
.\.venv\Scripts\python.exe -m falling_blocks.phase517_report
.\.venv\Scripts\python.exe -m pytest -q
```

## Phase 5.16　モデルを交代して複数手の準備を検証

454643389が作った3行準備候補から20固定以内に3行を消した割合は本人76%、他4モデル平均37.75%でした。一方、別のモデルの盤面を454643389が引き継いで500固定操作すると、元のモデルが続けた場合より平均563.90点高くなりました。既存の5環境で条件別に抽出した比較です。

[研究レポート](docs/phase516-report.md) · [事前プロトコル](docs/phase516-protocol.md) · [Tスピン研究設計](docs/tspin-research-design.md)

信頼できるローカルのPhase 5.12最終モデル、5.13〜5.14の履歴と復元状態、5.15の共通局面と集計、既存CPU版PyTorch環境を使用します。これらと新規の `artifacts/phase516/` はGit管理外です。追加学習は行いません。

```powershell
# 開始・再開。GUIは自動表示。閉じた場合は引数 monitor で再表示
.\.venv\Scripts\python.exe -m falling_blocks.phase516
# 主分析完了後の補足集計と初回の表出力
.\.venv\Scripts\python.exe -m falling_blocks.phase516_holes
.\.venv\Scripts\python.exe -m falling_blocks.phase516_report --export
# この実験の保存済み集計と全表の照合
.\.venv\Scripts\python.exe -m falling_blocks.phase516_report
```

主な出力は `analysis/relay-matrix.csv`、`analysis/swap-matrix.csv`、`analysis/trend.csv`、`analysis/examples/`。処理時間と容量の表は実行ごとに変わります。

## Phase 5.15　同一盤面で比較するCNN-Binaryの配置戦略

5モデル・25ゲーム・2,500万固定を再分析し、共通1万局面と1手だけ変更した2,500組を比較しました。全モデルが3行消去可能なときに3行を選びました。454643389はその機会が千固定当たり46.55回あり、他の4モデルの13.03〜17.91回を上回りました。5列目の井戸を残しやすい一方、1手だけ維持を選ぶことによる得点改善は同モデルで確認できませんでした。

[研究レポート](docs/phase515-report.md) · [実験プロトコル](docs/phase515-protocol.md) · [5モデルの紹介と比較素材](docs/phase515-profiles.md)

既存のPhase 5.12モデル、Phase 5.13〜5.14の保存状態と行動列、CPU版PyTorch評価環境が必要です。これらはGit管理外です。信頼できるローカルの復元ファイルを使ってください。新規出力は `artifacts/phase515/` に保存されます。

```powershell
# 開始・再開。進捗GUIは自動表示し、完了済みの処理は省略
.\.venv\Scripts\python.exe -m falling_blocks.phase515
.\.venv\Scripts\python.exe -m falling_blocks.phase515 monitor
# 初回のみ実行集計と補足表を出力
.\.venv\Scripts\python.exe -m falling_blocks.phase515_report --export
# 既存結果・集計表とレポートの照合
.\.venv\Scripts\python.exe -m falling_blocks.phase515_report
# 生成元の学習seed、環境seed、1始まりの固定番号を指定して全5モデルの候補Qと配置をJSON出力
.\.venv\Scripts\python.exe -m falling_blocks.phase515_material 454643389 20000 25028
```

主な出力は `analysis/models.csv`、`columns.csv`、`matrices.csv`、`hypotheses.csv`、`effects.csv` です。横並び画像と復元データは `analysis/examples/`、重複する公開状態を補充した感度分析は `analysis/distinct/` にあります。

## Phase 5.14　100万固定までの耐久試験

前回の55件のうち49件を保存点から延長し、既に自然終了した6件も集計に含めました。100万固定まで生存したのは CNN-Binary が25/25件、MLP-Binary が14/25件、H-B3 が5/5件です。100固定当たりの実得点は順に840.21、751.18、440.12点でした。上限で打ち切ったゲームの寿命は未確定です。[研究レポート](docs/phase514-report.md)と[事前プロトコル](docs/phase514-protocol.md)に、学習seed別の戦略と終了前の代替配置の結果をまとめました。

Phase 5.13の成果物と依存環境をそのまま使います。CPU版PyTorchの評価環境、学習済みモデル、旧復元状態はGit管理外です。監督プロセスが読み取り専用GUIを起動します。中断時は同じコマンドで再開できます。完了済みのゲームは再実行しません。

```powershell
.\.venv\Scripts\python.exe -m falling_blocks.phase514
.\.venv\Scripts\python.exe -m falling_blocks.phase514 monitor
# 完了後の初回のみ、終了例の追加作図と実行集計を出力
.\.venv\Scripts\python.exe -m falling_blocks.phase514_report --export
# 保存済みCSVと研究レポートの全表、行動列と両分岐を照合
.\.venv\Scripts\python.exe -m falling_blocks.phase514_report
```

新規出力は `artifacts/phase514/` です。`analysis/representatives.csv` に代表例、`analysis/branches.csv` に分岐位置を記録しました。再生引数は方式（B・D・H）、学習seed（Hは0）、環境seed、1始まりの固定番号です。先頭10万固定と早期終了例では `artifacts/phase513/` の履歴も必要です。復元ファイルは信頼できるローカル出力に限って使用してください。

```powershell
# 終了直前の全代表候補と選択値を再構成
.\.venv\Scripts\python.exe -m falling_blocks.phase514_replay B 454643389 20003 41636
# 同じ盤面から実際の行動列と1手だけ変えた分岐をJSONLで再生
.\.venv\Scripts\python.exe -m falling_blocks.phase514_replay B 454643389 20003 41636 --length 500
.\.venv\Scripts\python.exe -m falling_blocks.phase514_replay B 454643389 20003 41636 --alternative
# 7桁境界を含む末尾の再生
.\.venv\Scripts\python.exe -m falling_blocks.phase514_replay D 454643389 20000 999999 --length 2
```

## Phase 5.13　10万固定の耐久試験

CNN-Binary は25件全て、H-B3 は5件全てが上限到達。MLP-Binary は25件中19件が到達しました。100固定当たりの平均実得点はそれぞれ840.23、440.50、750.96です。共通の5環境での延長試験です。[研究レポート](docs/phase513-report.md)と[実験プロトコル](docs/phase513-protocol.md)に、打ち切り、消去構成、終了直前の盤面と代替配置の比較を記載しました。

Phase 1・5 の H-B3 履歴、Phase 5.12 の最終モデルと正式L、既存のCPU版PyTorch評価環境を使用します。これらと `artifacts/phase513/` はGit管理外です。試験は最初のコマンドで開始・再開し、完了済みのゲームは再実行しません。GUIは自動起動します。

```powershell
.\.venv\Scripts\python.exe -m falling_blocks.phase513
.\.venv\Scripts\python.exe -m falling_blocks.phase513 monitor
# 初回集計後の補足検査と表の出力。既存の結果照合は最後の行だけで実行可能
.\.venv\Scripts\python.exe -m falling_blocks.phase513_cases
.\.venv\Scripts\python.exe -m falling_blocks.phase513_report --export
.\.venv\Scripts\python.exe -m falling_blocks.phase513_verify
```

### 任意の手からの再生

`analysis/representatives.csv` に代表例、`analysis/peak-recovery.csv` に復旧事例があります。引数順は方式（B、D、H）、ルート（Hは0）、環境seed、1始まりの決定番号。長さを省略すると、その手の全候補盤面と評価値を返します。`--length` 付きでは指定した手から公開観測と結果をJSON Linesで出力します。復元にはこの実験で作った信頼できるローカルの `.block` だけを使用してください。

```powershell
.\.venv\Scripts\python.exe -m falling_blocks.phase513_replay D 726215 20000 11647
.\.venv\Scripts\python.exe -m falling_blocks.phase513_replay B 454643389 20003 41471 --length 95
```

## Phase 5.12　Afterstate の CNN と二値化

最終モデルを介入なしで評価したところ、CNN-Binary は正式Lの全250ゲームで1万固定に到達し、100固定当たり839.93点を記録しました。MLP-Binary も平均9,815.23固定まで伸び、1ランの学習時間はCNN-Binaryの約18%でした。[研究レポート](docs/phase512-report.md)と[実験プロトコル](docs/phase512-protocol.md)に、上限による打ち切り、P4の効果、共通盤面での候補順位と感度をまとめています。

Phase 5.6 の AS-D、5.7〜5.11 の評価記録、既存の CPU 評価用 PyTorch 環境が必要です。これらは Git 管理外です。出力は `artifacts/phase512/` に分離します。1行目は起動・再開共通で、2行目は自動起動するGUIを閉じた場合の再表示用です。3行目で保存済みの評価・代表再生・レポート全表を照合します。

```powershell
.\.venv\Scripts\python.exe -m falling_blocks.phase512
.\.venv\Scripts\python.exe -m falling_blocks.phase512 monitor
.\.venv\Scripts\python.exe -m falling_blocks.phase512_verify
```

`analysis/` の `summary.csv` が方式別、`paired-summary.csv` が対応差、`effect-summary.csv` が2×2の効果です。`maps-*.png` に特徴マップ、`sensitivity.png` に位置別感度、`replays/index.csv` に代表再生を保存します。

## Phase 5.11　探索混入と実効TD長

探索手の直前で切る F と、探索とは独立に同じ確率で切る G を比較しました。実効段数は各期間で近く、最終モデルの単独生存は全5ルートで A（1-step）、B（3-step）、G、F の順でした。[研究レポート](docs/phase511-report.md)と[事前プロトコル](docs/phase511-protocol.md)に、同じ盤面・行動での割引収益と Q の変化、旧記録で確認できない項目を記載しています。

Phase 5.10 の実行環境と A/B の学習・検証・正式評価・分岐データを使います。出力先は `artifacts/phase511/` です。実行または再開には先頭のコマンドを使用します。GUI は自動起動し、2行目は再表示用です。

```powershell
.\.venv\Scripts\python.exe -m falling_blocks.phase511
.\.venv\Scripts\python.exe -m falling_blocks.phase511 monitor
.\.venv\Scripts\python.exe -m falling_blocks.phase511_verify
.\.venv\Scripts\python.exe -m pytest -q
```

統計CSV、比較グラフとリプレイ索引は `artifacts/phase511/analysis/` に保存します。新規実行後の実測時間と公開表の出力は `python -m falling_blocks.phase511_report --export` で行えます。照合は掲載した実験記録に対して行うため、再実行で計時値などが異なる場合も差分として検出します。

## Phase 5.10　Afterstate の教師値と消去判断

100万固定での単独性能は、既存の AS-D 1-step が3・5・10-step と Double を上回りました。[研究レポート](docs/phase510-report.md)に共通盤面と自方式の訪問盤面での比較を、[事前プロトコル](docs/phase510-protocol.md)に教師値と選択規則を掲載しています。

実行には Windows の既存仮想環境、CUDA、Phase 4 の CPU 版 PyTorch、Phase 5.6 の AS-D モデルと学習・評価記録、5.7 の検証・分岐記録、5.8 の監査・集計・計測結果が必要です。これらの大容量データは Git 管理外です。

```powershell
.\.venv\Scripts\python.exe -m falling_blocks.phase510
.\.venv\Scripts\python.exe -m falling_blocks.phase510 monitor
.\.venv\Scripts\python.exe -m falling_blocks.phase510_verify
.\.venv\Scripts\python.exe -m pytest -q
```

先頭のコマンドは新規実行と再開を兼ね、独立した進捗GUIを起動します。2行目は表示を閉じたときの再表示用です。出力は `artifacts/phase510/` に分離し、`analysis/` に統計CSVとPNG、`analysis/replays/index.csv` に照合済みリプレイの索引を保存します。公開表を生成する際は完了後に `python -m falling_blocks.phase510_report --export` で実行時間等を記録します。照合コマンドは今回の実測記録を対象とするため、別の実行で時間などが変われば差異を検出します。

## Phase 5.9　介入頻度・判断基準と危険盤面からの復旧

AS-D・500万固定の正式Lで9方策を比較しました。価値差の小さい見送りを消去に替えるP4は、介入率が近いランダム介入と逆方向介入を全5学習ルートで上回りました。平均生存と得点効率のパレート集合にはP0・P4・H2が残りました。[研究結果と比較表](docs/phase59-report.md)および[校正・選択・危険判定の事前規定](docs/phase59-protocol.md)を参照してください。

既存のWindows環境、Phase 4のCPU版PyTorch、Phase 5.7の保存モデルと評価履歴、Phase 5.8の評価・監査成果物が必要です。再開を含む実行、実行記録の出力と公開表の照合、統計と代表例の検証、全テストを順に実行できます。

```powershell
.\.venv\Scripts\python.exe -m falling_blocks.phase59
.\.venv\Scripts\python.exe -m falling_blocks.phase59_report --export
.\.venv\Scripts\python.exe -m falling_blocks.phase59_verify
.\.venv\Scripts\python.exe -m pytest -q
```

監督プロセスが独立GUIを起動します。表示を再度開くには `phase59-monitor.bat` を使います。出力は `artifacts/phase59/` のみです。`choice.json` に選択条件、`analysis/` に集計CSVとグラフ、`analysis/replays/` に同一盤面からの成功・失敗例と復旧例を保存します。照合は本研究の保存記録を対象とし、別の実行で計時値などが異なる場合も差分として検出します。以下は復旧例で危険域に入った直後の候補を再構成するコマンドです。

```powershell
.\.venv\Scripts\python.exe -m falling_blocks.phase59_clips artifacts/phase59/analysis/replays/recovery-H4.jsonl 350
```

## Phase 5.8　消去見送りの監査と推論時の介入

Phase 5.7のAS-C/Dの重みを固定し、推論時の7方策を比較しました。検証で選んだ共通閾値20を使うと、AS-D・500万固定の正式L平均生存は1,857.00から2,938.04固定に伸びました。[研究レポート](docs/phase58-report.md)と[事前規定](docs/phase58-protocol.md)に選択手順と得点効率の変化をまとめました。旧レポートのAS-D・500万固定に関する即時消去側の予測Vを880.67、500固定までの実績Vを900.50に訂正しています。

Phase 5.7のモデル、検証行動、反実仮想記録、正式パネル、集計CSVとPhase 4のCPU版PyTorch環境が必要です。既存データのあるWindows環境で次のコマンドを実行します。

```powershell
.\.venv\Scripts\python.exe -m falling_blocks.phase58
.\.venv\Scripts\python.exe -m falling_blocks.phase58_verify
.\.venv\Scripts\python.exe -m pytest -q
```

1行目は起動と再開を兼ねます。監督処理が進捗GUIを開きます。表示だけを開く場合は `phase58-monitor.bat` を使います。保存先は `artifacts/phase58/` です。`audit-summary.json` に旧結果の照合、`choice.json` に選択根拠、`analysis/` にCSV・図・代表リプレイを保存します。生成データはGit管理外です。

2行目は完了後の集計と再生の読み取り専用照合です。`analysis/replay-index.csv` と `analysis/primary-replay-index.csv` の各行の `step` は分岐手の1始まりの番号です。同名のJSONに候補一覧を保存しています。任意の手を再構成する例を示します。

```powershell
$clip = Import-Csv artifacts/phase58/analysis/replay-index.csv | Select-Object -First 1
.\.venv\Scripts\python.exe -m falling_blocks.phase58_clips "artifacts/phase58/analysis/$($clip.file)" $clip.step
```

## Phase 5.7　長時間学習と消去見送りの比較

AS-CとAS-Dの各5ルートを100万から500万固定まで継続しました。AS-DのL平均生存は1,003.72から1,857.00固定へ伸びました。検証で抽出した4,000状態の分岐実験では、AIが消去を見送った局面で最初の1手だけ即時消去に替えると、100固定以内の平均得点と100固定到達率が両条件・両時点で改善しました。[研究レポート](docs/phase57-report.md) と [事前規定・再現方法](docs/phase57-protocol.md) を参照してください。

再現には下記のPython環境・CUDA版PyTorch、Phase 5.6の完全状態、検証・正式パネル、比較資料と、Phase 5.6が参照する既存成果物が必要です。大容量データはリポジトリに含めていません。

```powershell
.\.venv\Scripts\python.exe -m falling_blocks.phase57
.\.venv\Scripts\python.exe -m falling_blocks.phase57_verify
.\.venv\Scripts\python.exe -m pytest -q
```

1行目は通常起動・再開を兼ね、完了した処理はスキップします。2行目は完了後の読み取り専用照合です。表示だけを開くには `phase57-monitor.bat` を使います。`phase57-resume.bat` は今回のページファイル変更前のローカル記録があるPC向けで、反映と保存点の確認後に監督処理を起動します。

`artifacts/phase57/analysis/` に統計CSV、グラフ、`replay-index.csv` を保存します。分岐ペアは同じ接頭辞の `-A.jsonl` と `-B.jsonl` です。下記は分岐手の候補を確認する例です。Aは見送り、Bは即時消去です。

```powershell
.\.venv\Scripts\python.exe -m falling_blocks.phase56_evaluation artifacts/phase57/runs/D/seed-454643389/evaluation/replays/D-454643389-5000000-win-B.jsonl 122
```

## Phase 5.6　Afterstateと継続消去

公開情報から全合法代表配置の消去後盤面を求め、共通MLPで各候補の将来価値を評価しました。公開ピース情報付き・標準報酬のAS-Cは100万固定時点で、S平均279.42行・727.85固定、L平均442.11行・1,144.46固定でした。Sでは42.9%が1,000固定で打ち切られています。[研究結果](docs/phase56-report.md) と [学習・評価プロトコル](docs/phase56-protocol.md) に対応比較と限界をまとめています。

Phase 5.4の実行環境と既存成果物に加え、`artifacts/phase5/analysis/by-root.csv` と `artifacts/phase54-55/analysis/by-root.csv` を参照します。通常起動と再開は同じコマンドです。監督処理はパイロット、学習、検証選択、S/L、集計を順に実行し、完了済みの実験は再実行しません。読み取り専用の進捗表示は `phase56-monitor.bat` で開けます。

```powershell
.\.venv\Scripts\python.exe -m falling_blocks.phase56
.\.venv\Scripts\python.exe -m pytest -q
```

出力先は `artifacts/phase56/` です。`analysis/replay-index.csv` の相対パスを使い、例えばAS-Cの代表プレイの12手目を次のように再構成できます。出力JSONの `ranking` に消去前後の盤面、即時報酬、予測値、割引後の寄与、合計、順位、選択フラグが入ります。

```powershell
.\.venv\Scripts\python.exe -m falling_blocks.phase56_evaluation artifacts/phase56/runs/C/seed-726215/evaluation/replays/C-726215-1000000-S-common.jsonl 12
```

## Phase 5.4・5.5　報酬設計と生存性能

重複排除DQNで生存報酬4条件と盤面のポテンシャルによる整形4条件を比較しました。各条件5学習ルート、100万固定です。生存報酬＋1で平均生存は30.22から37.09固定に伸び、平均消去は0.981から0.746行に下がりました。[研究レポート](docs/phase54-55-report.md) と [実験プロトコル](docs/phase54-55-protocol.md) に、標準スコアでの評価、検証選択、条件付きの生存分析を掲載しています。

実行には下記のセットアップとCUDA版PyTorch、`artifacts/phase23-26` の条件Cのモデル・復旧状態・評価、`artifacts/phase5` の比較用履歴が必要です。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-evaluation.txt
.\.venv\Scripts\python.exe -m falling_blocks.phase54
```

監督処理は同じコマンドで再開できます。進捗は `phase54-monitor.bat` から確認できます。出力は `artifacts/phase54-55/` 配下です。比較CSV・PNGは `analysis/`、代表リプレイの索引は `analysis/replay-index.csv`、モデルと完全再開用チェックポイントは `runs/<条件>/seed-<学習ルート>/` に保存します。

## Phase 5　長時間学習と行動分析

GA-A、NEAT-Cを各5学習ルートで500万固定まで継続し、通常DQNと重複排除DQNの保存済み結果と比較しました。[研究結果](docs/phase5-report.md) と [実験プロトコル](docs/phase5-protocol.md) に、18方式の比較、世代境界の復元方法、初回消去後の生存と盤面推移をまとめています。

既存のローカル成果物が必要です。Phase 1〜4の `artifacts/phase1-formal`、`phase2-formal`、`phase21`、`phase23-26`、`phase3`、`phase4` に正式評価・モデル・Phase 3の直近2世代と完了時の完全状態を保持してください。これらはGit管理外です。下記はセットアップ後のPowerShellで実行します。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-evaluation.txt
.\.venv\Scripts\python.exe -m falling_blocks.phase5
```

中断時は同じコマンドで再開できます。進捗は別ウィンドウで `phase5-monitor.bat` を起動して確認します。出力先は `artifacts/phase5/`。比較CSVとPNGは `analysis/`、同一環境seedの再生データは `replays/`、用途別索引は `analysis/replays.csv`、各ランの復旧用状態は `runs/` にあります。

## セットアップ

Windows PowerShell でリポジトリのルートから実行します。検証環境は CPython 3.10.6 x64、Gymnasium 1.2.3 です。VS Code では Python インタープリターに `.venv\Scripts\python.exe` を選択します。

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

ゲームとpytestはCPUで動作します。GPUの疎通を確認する場合は、対応するNVIDIAドライバーを備えた環境で次を実行します。CUDA 12.8 は PyTorch wheel のランタイムです。

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.ones(4, device='cuda').sum().item())"
```

## プレイと検証

```powershell
# 手動プレイ
.\.venv\Scripts\python.exe -m falling_blocks manual --seed 0
# 直接操作型をヘッドレス実行し、1エピソードを記録
.\.venv\Scripts\python.exe -m falling_blocks random --mode A --seed 0 --record artifacts/run-a.jsonl
# 配置指定型を描画付きで実行
.\.venv\Scripts\python.exe -m falling_blocks random --mode B --seed 0 --show
# 全遷移を照合。--show を付けると再生ウィンドウを表示
.\.venv\Scripts\python.exe -m falling_blocks replay artifacts/run-a.jsonl
# テストと性能測定
.\.venv\Scripts\python.exe -m pip install -r requirements-evaluation.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m falling_blocks.benchmark --display --output artifacts/benchmark.json
```

| キー | 操作 |
| --- | --- |
| ← / → | 左右移動 |
| ↑ / Z | 時計回り / 反時計回り |
| ↓ | ソフトドロップ |
| Space | ハードドロップ |
| C | HOLD |
| Esc | 終了 |

窓では 1 秒に約 8 回入力を処理します。キューが空の刻みでは NOOP で重力が進みます。ヘッドレスでは待機時間を挟みません。`--episodes` はランダムプレイで使えます。`--record` は1エピソードを新規ファイルに保存するため、繰り返すときは別名を指定します。`--max-steps` でエピソード長を制限できます。

## ベースライン評価

同じ環境seedで直接操作・配置指定のランダム方策と、即時消去・地形・総合加重の方策を比較します。評価と全テストには `requirements-evaluation.txt` を導入します。

```powershell
# 検証seedで方策込みの処理速度と並列数を計測
.\.venv\Scripts\python.exe -m falling_blocks.experiment pilot --output artifacts/phase1-pilot-rerun
# 保存済みの並列数と固定プロトコルで正式評価を再現
.\.venv\Scripts\python.exe -m falling_blocks.experiment formal --config configs/phase1.json --workers-file configs/phase1-workers.json --output artifacts/phase1-formal-rerun
```

出力先には新しいディレクトリ名を指定します。正式評価はCSV、PNG、代表プレイのJSONLを生成します。JSONLは既存の `falling_blocks replay` コマンドで検証・再生できます。最終評価seedはモデルや係数の選択に使用しません。

## DQN・DDQNの学習

CUDA対応PyTorchを導入し、リポジトリのルートで実行します。正式実行は6条件を順に学習し、同じ出力先で再実行すると保存済みの学習状態から復元します。100 seedの検証選択後、Phase 1と同じ最終評価を実施します。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-evaluation.txt
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m falling_blocks.phase2 pilot --output artifacts/phase2-pilot-rerun
.\.venv\Scripts\python.exe -m falling_blocks.phase2 all
```

実行設定は `configs/phase2.json` と `configs/phase2-execution.json`。学習用状態、モデル、学習ログと検証リプレイは `artifacts/phase2-formal/` 以下の各条件、正式評価と図は同ディレクトリ内の `comparison/` に保存します。正式評価は Phase 1 の `episodes.csv` を参照し、別の場所にある場合は `--baselines` を指定します。

### 5学習seedでの再現性検証

Phase 2の成果物を読み取り、追加4ルート×6条件を `artifacts/phase21/` で実行します。同じコマンドで未完了ランを再開できます。集約結果・グラフ・成長比較リプレイは `analysis/` に保存します。

```powershell
.\.venv\Scripts\python.exe -m falling_blocks.phase21 all
.\.venv\Scripts\python.exe -m falling_blocks.q_reproducibility_report
```

### DQN高割引率の検証

Phase 2.1の既存結果を参照し、同じ5学習seedでDQNのγ=0.9975と0.999を追加学習します。検証seedだけで割引率の推奨を固定してから、継続比較用のS/Lパネルで評価します。独立評価用の予約seedは今回の実行には含めません。

```powershell
.\.venv\Scripts\python.exe -m falling_blocks.phase22 all
.\.venv\Scripts\python.exe -m falling_blocks.q_high_discount_report
```

新しい出力と再開状態は `artifacts/phase22/` に保存します。同じ出力先を指定すると完了済みランを省略できます。

### PER・等価配置・500万固定への継続

Phase 2.3〜2.6は既存DQN-Cと3つの変更条件を5学習ルートで比較します。RTX 4060搭載機で共通設定を使う場合、以下で実験から評価・分析まで実行できます。同じコマンドで中断後の回復状態から再開します。

```powershell
.\.venv\Scripts\python.exe -m falling_blocks.q_study all
```

新規の出力は `artifacts/phase23-26/` に保存します。`long-selection.json` に検証100 seedで確定した継続条件を、`analysis/` にCSV、PNG、検証済みJSONLの索引を記録します。`30000〜30199` は独立評価用の予約seedです。研究成果の検証・レポート生成・GitHub反映まで自動実行する場合は `q_study` に代えて `falling_blocks.q_study_delivery` を実行します。

## 開発資料

Phase 3.0〜3.1のGA・NEATは、`phase3-monitor.bat` で読み取り専用の進捗画面を開けます。学習・評価の再開には同じコマンドを使います。RTX 4060はGAのバッチ推論パイロットに使用し、正式構成はCPU並列を含む実測値で決定します。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-evaluation.txt
.\.venv\Scripts\python.exe -m falling_blocks.evolution_study
```

成果物は `artifacts/phase3/` に保存します。正式結果のGitHub公開まで行う場合は実行コマンドに `--publish` を追加します。

Phase 4.0〜4.1のCNN・盤面表現比較は以下で開始・再開します。進捗画面は `phase4-monitor.bat` でも起動できます。データ、モデル、グラフ、リプレイは `artifacts/phase4/` に保存します。

```powershell
.\.venv\Scripts\python.exe -m falling_blocks.phase4 all
.\.venv\Scripts\python.exe -m pytest -q
```

CUDAのモデルと最適化状態を維持したまま、プロセスのコミット使用量を抑える必要がある場合は、`phase4 all --inline-resume` が同じ8レーンを1プロセス内で収集する構成を測定してから再開します。

- [ゲーム・観測・行動・報酬の仕様](docs/environment-spec.md)
- [OSS評価と動画公開時の権利確認](docs/oss-review.md)
- [実験設計](docs/experiment-design.md)
- [Phase 0 検証結果](docs/phase0-report.md)
- [ベースライン方策](docs/baseline-policies.md)
- [評価プロトコル](docs/evaluation-protocol.md)
- [Phase 1 評価結果](docs/phase1-report.md)
- [Phase 2 学習・評価プロトコル](docs/phase2-protocol.md)
- [Phase 2 評価結果](docs/phase2-report.md)
- [Phase 2.1 再現性検証プロトコル](docs/phase21-protocol.md)
- [Phase 2.1 再現性検証結果](docs/phase21-report.md)
- [Phase 2.2 高割引率のプロトコル](docs/phase22-protocol.md)
- [Phase 2.2 高割引率の評価結果](docs/phase22-report.md)
- [Phase 2.3〜2.6 実験プロトコル](docs/phase23-26-protocol.md)
- [Phase 3.0〜3.1 進化型ネットワークの実験プロトコル](docs/phase30-31-protocol.md)
- [Phase 4.0〜4.1 CNN・盤面表現の実験プロトコル](docs/phase40-41-protocol.md)
- [Phase 4.0〜4.1 研究結果](docs/phase4-report.md)
- [Phase 3.0 研究結果](docs/phase30-report.md)
- [Phase 3.1 研究結果](docs/phase31-report.md)
- [Phase 2.3 研究結果](docs/phase23-report.md)
- [Phase 2.4 研究結果](docs/phase24-report.md)
- [Phase 2.5 研究結果](docs/phase25-report.md)
- [Phase 2.6 研究結果](docs/phase26-report.md)
- [ロードマップ](docs/roadmap.md)
- [第三者ライセンス](THIRD_PARTY_NOTICES.md)
