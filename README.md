# Tetris-Learning-AI

落ち物パズルで、AIが試行錯誤を通じて獲得する配置戦略を比較する研究プロジェクトです。Phase 0 では、学習環境、手動・ランダムプレイ、記録と再現、性能測定を整備しました。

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

## 開発資料

- [ゲーム・観測・行動・報酬の仕様](docs/environment-spec.md)
- [OSS評価と動画公開時の権利確認](docs/oss-review.md)
- [実験設計](docs/experiment-design.md)
- [Phase 0 検証結果](docs/phase0-report.md)
- [ロードマップ](docs/roadmap.md)
- [第三者ライセンス](THIRD_PARTY_NOTICES.md)
