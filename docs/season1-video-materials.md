# 第一期　研究資料と再生索引

[最終報告](season1-final-report.md)と併用する。映像・音声の制作やエンコードは行っていない。パスはすべてローカルの `artifacts/` からの相対パス。行動列とモデルをこのリポジトリに同梱していない。元の信頼できる保存状態だけを読む。

## 照合と再生

`phase6/season/materials.csv` は全41項目の再生コマンド、環境seed、開始固定番号、長さ、相対パス、素材とモデルのSHA256を持つ。下表のIDをコマンド末尾に指定すると保存済み行動からゲームを再構成し、各手の情報を標準出力にJSONで返す。NNの再推論は発生しない。分岐では receiver で経路を区別する。固定番号は1始まり。R-Aのみ直接操作なので番号は遷移番号。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m falling_blocks.phase6_materials split
& $py -m falling_blocks.phase6_materials prepared-triple
& $py -m falling_blocks.phase6_materials D454643389_1000000-high
```

- **出発点**　R-AとR-Bで操作粒度を示し、H-B2とH-B3の生存と消去構成を比較する。DQN-0、DQN-100000、DQN-700000は各検証時点の中央値付近のプレイで、環境seedが異なる。DQNとDQN-dedup、GA-A、NEAT-Cは環境20000の比較に使える。
- **初回消去**　first はPhase 2.3の1ランの実学習中、累計1,100固定のイベント。再生内26固定目に1行消去。学習更新開始前で探索を含むため、初期重みのハッシュは参照用。学習済み方策の例としてはDQN-700000の11固定目に1行を消す。これは当該系列の保存した中央値例での初観測であり、全モデルを通じた初成功時刻とは言えない。
- **成長**　ASとCNNの0・50万・100万を同じ検証環境10000で比較する。ASは5.6 D、CNNは5.12 D。固定上限1,000。
- **複数手の準備と個性**　split の先頭行動は5通り。prepared-triple は454643389の盤面を引き継ぐ2経路、improved は981238613の盤面からの交代例。初手の全候補とQ値、分岐行動は記載JSON、対応するPNGは同じ名前。tetra は981238613の1,273固定目に4行を消すまでの11手。
- **耐久と失敗**　million は5.14の最終20固定。failure と recovery はMLP-Binaryの別ゲーム。復元には5.13の先頭区間と5.14の延長区間の保存点を使用する。任意位置の例は `python -m falling_blocks.phase514_replay D 454643389 20000 999981 --length 20`。新たな耐久実験を行わない。
- **独立評価**　median と high は各モデルの独立Lで効率中央値に最も近いゲームと得点最大のゲーム。代表例の最高値は全ゲームの平均と明確に区別する。終了例は未観測。共有モデルは一度だけ収録した。同じ環境での直接比較には `phase6/history/<モデルID>/<環境seed>/actions.bin` と保存点、各ゲームの集計には `phase6/analysis/games.csv` を用いる。

## 数値の根拠

|説明に使う数値|CSV|資料|
|---|---|---|
|直接出力型重複排除DQNのS平均30.22固定|phase5/analysis/by-root.csv|[停滞期](phase5-report.md)|
|AS-CがSで727.85固定|phase56/analysis/by-root.csv|[Afterstate](phase56-report.md)|
|CNN-Binaryの従来Lは839.93点/100固定|phase517/analysis/roots.csv|[その後の照合](phase517-report.md)|
|100万耐久でCNNの25件が全て上限到達|phase514/analysis/games.csv|[耐久](phase514-report.md)|
|5モデルの空列率、井戸の形成、2行消去機会|phase6/season/profiles.csv|[個性の観察](phase515-report.md)|
|自己継続と他者引き継ぎの3行成功率76%と37.75%|phase516/analysis/relay-matrix.csv|[交代の条件](phase516-report.md)|
|最終839.29、H-B3 439.75、差399.55点/100固定|phase6/analysis/bootstrap.csv|[独立評価](season1-final-report.md)|
|独立Lで2・3行同時消去が得点の95.69%|phase6/analysis/summary.csv の points2 と points3|[得点構成](season1-final-report.md)|
|学習固定3億3,500万、延長30区間|phase6/training-total.csv|[総規模](season1-final-report.md)|

いずれも本環境の実ゲーム得点。愛称と擬人化は説明用で、AIの意図を証明しない。独立Lの1万固定と耐久の100万固定を混ぜない。公開前には[第三者表記](../THIRD_PARTY_NOTICES.md)と[OSS調査](oss-review.md)を確認する。

## 収録箇所

|ID|環境seed|再生範囲|モデル|素材ファイル|
|---|---:|---:|---|---|
|R-A|20000|1–50|固定方策|`phase5/replays/R-A-0-0-20000.jsonl`|
|R-B|20000|1–21|固定方策|`phase5/replays/R-B-0-0-20000.jsonl`|
|H-B2|20000|1–1000|固定方策|`phase5/replays/H-B2-0-0-20000.jsonl`|
|H-B3|20000|1–1000|固定方策|`phase5/replays/H-B3-0-0-20000.jsonl`|
|GA-A|20000|1–31|M1|`phase5/replays/GA-A-726215-993513-20000.jsonl`|
|NEAT-C|20000|1–28|M2|`phase5/replays/NEAT-C-726215-989313-20000.jsonl`|
|DQN|20000|1–22|M3|`phase5/replays/DQN-726215-1000000-20000.jsonl`|
|DQN-dedup|20000|1–33|M4|`phase5/replays/DQN-dedup-726215-1000000-20000.jsonl`|
|DQN-0|10008|1–12|M5|`phase2-formal/DQN-C/validation20/0000000/median-seed10008.jsonl`|
|DQN-100000|10001|1–28|M6|`phase2-formal/DQN-C/validation20/0100000/median-seed10001.jsonl`|
|DQN-700000|10013|1–28|M7|`phase2-formal/DQN-C/validation20/0700000/median-seed10013.jsonl`|
|first|2288|1–26|M8|`phase23-26/short/B/seed-726215/events/first_clear.jsonl`|
|AS-0|10000|1–27|M9|`phase56/runs/D/seed-726215/evaluation/replays/D-726215-0-growth.jsonl`|
|CNN-0|10000|1–31|M10|`phase512/analysis/replays/D-726215-0-growth.jsonl`|
|AS-500000|10000|1–121|M11|`phase56/runs/D/seed-726215/evaluation/replays/D-726215-500000-growth.jsonl`|
|CNN-500000|10000|1–1000|M12|`phase512/analysis/replays/D-726215-500000-growth.jsonl`|
|AS-1000000|10000|1–553|M13|`phase56/runs/D/seed-726215/evaluation/replays/D-726215-1000000-growth.jsonl`|
|CNN-1000000|10000|1–1000|M14|`phase512/analysis/replays/D-726215-1000000-growth.jsonl`|
|split|20000|456037–456037|M14, M15, M16, M17, M18|`phase516/analysis/examples/split.json`|
|prepared-triple|20003|747375–747394|M16, M18|`phase516/analysis/examples/prepared-triple.json`|
|improved|20003|285030–285049|M16, M17|`phase516/analysis/examples/improved.json`|
|tetra|20000|1263–1273|M17|`phase514/games/D_981238613-20000/actions.bin`|
|million|20000|999981–1000000|M16|`phase514/games/D_454643389-20000/actions.bin`|
|failure|20000|30939–30958|M19|`phase513/games/B_726215-20000/actions.bin`|
|recovery|20003|41405–41471|M20|`phase513/games/B_454643389-20003/actions.bin`|
|D726215_900000-median|30012|1–10000|M21|`phase6/analysis/D726215_900000-30012.jsonl.gz`|
|D726215_900000-high|30022|1–10000|M21|`phase6/analysis/D726215_900000-30022.jsonl.gz`|
|D726215_1000000-median|30031|1–10000|M14|`phase6/analysis/D726215_1000000-30031.jsonl.gz`|
|D726215_1000000-high|30027|1–10000|M14|`phase6/analysis/D726215_1000000-30027.jsonl.gz`|
|D170902193_1000000-median|30012|1–10000|M15|`phase6/analysis/D170902193_1000000-30012.jsonl.gz`|
|D170902193_1000000-high|30045|1–10000|M15|`phase6/analysis/D170902193_1000000-30045.jsonl.gz`|
|D454643389_1000000-median|30015|1–10000|M16|`phase6/analysis/D454643389_1000000-30015.jsonl.gz`|
|D454643389_1000000-high|30028|1–10000|M16|`phase6/analysis/D454643389_1000000-30028.jsonl.gz`|
|D981238613_1000000-median|30033|1–10000|M17|`phase6/analysis/D981238613_1000000-30033.jsonl.gz`|
|D981238613_1000000-high|30009|1–10000|M17|`phase6/analysis/D981238613_1000000-30009.jsonl.gz`|
|D1742201237_900000-median|30025|1–10000|M22|`phase6/analysis/D1742201237_900000-30025.jsonl.gz`|
|D1742201237_900000-high|30022|1–10000|M22|`phase6/analysis/D1742201237_900000-30022.jsonl.gz`|
|D1742201237_1000000-median|30010|1–10000|M18|`phase6/analysis/D1742201237_1000000-30010.jsonl.gz`|
|D1742201237_1000000-high|30013|1–10000|M18|`phase6/analysis/D1742201237_1000000-30013.jsonl.gz`|
|H-B3-median|30035|1–10000|固定方策|`phase6/analysis/H-B3-30035.jsonl.gz`|
|H-B3-high|30001|1–10000|固定方策|`phase6/analysis/H-B3-30001.jsonl.gz`|

## モデルファイルの照合値

固定方策にモデルファイルはない。複数モデルで分岐する資料は元の盤面を作ったモデルも記録した。

|ID|保存パス|SHA256|
|---|---|---|
|M1|`phase3/runs/GA-A/seed-726215/models/g000095.pkl`|`a7c0c06e2e80f43d800caeb83e3984b2f09812048fd1e405c76718828e5e2abd`|
|M2|`phase3/runs/NEAT-C/seed-726215/models/g000087.pkl`|`c7d02a6236956d2fdc40881e83101b88088731cfb485c6b2c8a2e670c09f0c4d`|
|M3|`phase2-formal/DQN-C/models/1000000.pt`|`e7913d0eb10cfa2a77a3f269b90324ad3f775fab34c2e510b0f08102bc73a56d`|
|M4|`phase23-26/short/C/seed-726215/models/1000000.pt`|`ea7480d146ce01ad61acf4e73c0135c4422e89a5520b2240ccbe4e7d8870219f`|
|M5|`phase2-formal/DQN-C/models/0000000.pt`|`f704797ec7e185c1abd93065860a3b4242ae8e7ada470ecc707f32a423fa3c16`|
|M6|`phase2-formal/DQN-C/models/0100000.pt`|`10dff37b592da835a8ccb2706f7638067ffd50b4517f70860001e65f0e0f9b66`|
|M7|`phase2-formal/DQN-C/models/0700000.pt`|`5d8c1e84ad1185cbcd9544d478f6853320bc63c756b61d75047c2183283859e8`|
|M8|`phase23-26/short/B/seed-726215/models/0000000.pt`|`c8b349db833eab97bb1587fc70086f848c600d3a41cb1cbe8ef32d566b3da198`|
|M9|`phase56/runs/D/seed-726215/models/0000000.pt`|`7840c12b8aa8a43f36d0dc4a86d5e9d7bef82ef7e95efecf5fa9e6a9e6554e93`|
|M10|`phase512/training/D-726215/models/0000000.pt`|`6889f09a6db640ed4bc734997f1f294a26c7ac6f2dea889aca53b0223a217730`|
|M11|`phase56/runs/D/seed-726215/models/0500000.pt`|`0bb42efa2c7414f0e49218533008645ab81211bfb94210a6a23f6ce1e473357a`|
|M12|`phase512/training/D-726215/models/0500000.pt`|`25fe4c1c4ecff8df59dbb9e976af11990e9c10671d4e4bb92b8723c996a863ac`|
|M13|`phase56/runs/D/seed-726215/models/1000000.pt`|`1e7e1b206e5a92d189cb54787e989f776b5c26855a7f76102c0d62a5c8721bac`|
|M14|`phase512/training/D-726215/models/1000000.pt`|`a1e1763e2fefaba7f5581430581e62c7601743ea2095fb6bbb3b3bb580d82139`|
|M15|`phase512/training/D-170902193/models/1000000.pt`|`2f9ad49075fab53fe7cea95c0e4c0e7184aff4f4e7cf27e7a96c761d9fb5d48d`|
|M16|`phase512/training/D-454643389/models/1000000.pt`|`938d823a70bd21e1eeec1f935251db93da11cad5c3cf210bd39564a79e32dbab`|
|M17|`phase512/training/D-981238613/models/1000000.pt`|`bca12aca7aaf89b2f936d10f380816aa4b476bb164d694264d655474bd2de8a8`|
|M18|`phase512/training/D-1742201237/models/1000000.pt`|`2236d4a7d805d6d765d6a228fb97f6876689b23a08e7705b1f81bebb1f5df617`|
|M19|`phase512/training/B-726215/models/1000000.pt`|`3daeca343d531b0a5f6bc0b6f009d393356941a6781a243f279e754d43ceb43d`|
|M20|`phase512/training/B-454643389/models/1000000.pt`|`5545bc648d71015b52fb2c16e512c56701364dbe14bcd04ccbbd73c8d13f3e7f`|
|M21|`phase512/training/D-726215/models/0900000.pt`|`b3b8a95773f3c87c8f7b854cf4b65942071c305d973f9cd804f8d766d938c818`|
|M22|`phase512/training/D-1742201237/models/0900000.pt`|`be9ec22fead24a1d2d072d0b05089d0a4f1b2e34cbf94f277b753ea085f2dbd8`|
