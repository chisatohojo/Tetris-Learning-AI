# OSS採用評価

## 採用判断

Tetris Gymnasium **0.3.1** を採用する。固定タグの commit は `070ba153471ae884607a0c34b1b18e6c78598c82`。PyPI wheel 内の Python ソース19ファイルをタグのチェックアウトと改行正規化後にバイト比較し、全件一致した。配布 wheel の SHA-256 は `652ca1c7cf17415cde3cbe5631af9370d532ee235da63f6324f50f1045908692`。 [タグ](https://github.com/Max-We/Tetris-Gymnasium/releases/tag/0.3.1) / [PyPI](https://pypi.org/project/tetris-gymnasium/0.3.1/)

| 観点 | 確認結果 |
| --- | --- |
| メンテナンス | 固定タグは2026-06-01。調査時点の上流 main は同日付 `5ef067026180db7d46e6f8a9c7c9f1b96a642301` のドキュメントCI更新。固定版を継続利用し、互換性テスト後に更新する。 |
| Python・Gymnasium | 上流宣言は Python 3.10 以上4未満、Gymnasium 0.28.1 以上2未満、NumPy 2系。Windows x64 の Python 3.10.6 では Gymnasium 1.4.0 の import が typing の TypeError で失敗した。Gymnasium 1.2.3 と NumPy 2.2.6 を実機検証し、依存関係を固定した。 |
| Windows・描画 | 上流の命令型ロジックは Windows 上で実行可能。上流描画は OpenCV、研究側は pygame-ce の独自描画。ヘッドレスでは pygame-ce の import や画面初期化が不要。OpenCV・JAX・Chex は上流wheelの依存として導入する。 |
| 再現性 | 上流既定の7-bagは明示的な正整数seedで再現可能。seed=0 の条件分岐をアダプターで補正し、seed=0・正整数をテスト。seed省略時にも、生成したエピソード用seedをログに保存できる。 |
| 配置指定・学習適性 | 生の観測、HOLD、NEXTが利用可能。上流のグループ化ラッパーは候補結果盤面を観測に使い、合法マスクは主に枠衝突を扱う。研究側は上端の盤面衝突も考慮した合法マスクを診断情報に返す。 |
| 並列・性能 | Windows の spawn を使った Gymnasium AsyncVectorEnv で1 / 2 / 4 / 8環境を実測。結果は [Phase 0 レポート](phase0-report.md)。 |
| 関数型実装 | 上流にJAXの関数型実装もある。Phase 0 のゲーム仕様・速度評価は命令型に限定した。将来利用する場合はルール・シード・観測の整合性を検証する。 |

seed=0、HOLD出現判定、配置マスクの差はアダプターで対応可能と判断した。代替OSSの比較を要する採用阻害要因はなかった。 [依存宣言](https://github.com/Max-We/Tetris-Gymnasium/blob/070ba153471ae884607a0c34b1b18e6c78598c82/pyproject.toml) / [乱数器](https://github.com/Max-We/Tetris-Gymnasium/blob/070ba153471ae884607a0c34b1b18e6c78598c82/tetris_gymnasium/components/tetromino_randomizer.py) / [グループ化ラッパー](https://github.com/Max-We/Tetris-Gymnasium/blob/070ba153471ae884607a0c34b1b18e6c78598c82/tetris_gymnasium/wrappers/grouped.py) / [公式ドキュメント](https://max-we.github.io/Tetris-Gymnasium/)

## ライセンスと権利

- Tetris Gymnasium は MIT。商用利用、改変、再配布が可能で、ソフトウェアの複製または実質的部分の再配布には著作権・許諾表示を残す。上流が明示する Viet Nguyen の既存ロジックも MIT。両帰属を [THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES.md) に掲載した。 [上流 LICENSE](https://github.com/Max-We/Tetris-Gymnasium/blob/070ba153471ae884607a0c34b1b18e6c78598c82/LICENSE) / [元ロジックの LICENSE](https://github.com/uvipen/Tetris-deep-Q-learning-pytorch/blob/master/LICENSE)
- 上流のロゴ、説明画像、サンプル画像は研究側へ取り込まない。上流wheelはパッケージのソースを配布する。このリポジトリの描画は独自の色、パネル、文字レイアウトを使用する。依存wheelの同梱ライブラリとフォントには各配布物の条件が適用される。公開対象は研究コード・テスト・文書・依存指定。
- MITの許諾は対象ソフトウェアに及ぶ。動画は独自描画で収録し、概要欄に上流名・版・ライセンスリンクを記載する。公式ロゴ、BGM、画像、画面素材の使用を避け、タイトルとサムネイルで公式・提携の誤認を避ける。説明のため名称に触れるときも必要な範囲に絞る。公開前に動画素材・表題・公開地域・収益化形態に応じて権利を再確認する。米国の Xio 判決はルールと画面表現を区別し、当事案の画面表現とトレードドレスに関する請求を認めた。 [公式サイトの権利表記](https://play.tetris.com/) / [米国連邦地方裁判所の意見書](https://www.govinfo.gov/app/details/USCOURTS-njd-3_09-cv-06115/USCOURTS-njd-3_09-cv-06115-0)
