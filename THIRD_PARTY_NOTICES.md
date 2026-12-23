# 第三者ライセンス

## Tetris Gymnasium

独立依存として PyPI 0.3.1 を使用する。ソース commit は `070ba153471ae884607a0c34b1b18e6c78598c82`。以下に上流の著作権・許諾表示と、元コードの帰属を掲げる。 [固定版 LICENSE](https://github.com/Max-We/Tetris-Gymnasium/blob/070ba153471ae884607a0c34b1b18e6c78598c82/LICENSE) / [Viet Nguyen LICENSE](https://github.com/uvipen/Tetris-deep-Q-learning-pytorch/blob/master/LICENSE)

```text
The MIT License

Copyright (c) 2024 Maximilian Weichart


Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.

Parts of the tetris game logic are adapted from https://github.com/uvipen/Tetris-deep-Q-learning-pytorch/blob/master/LICENSE (Copyright (c) 2020 Viet Nguyen)
```

## Python依存

固定版は [requirements.txt](requirements.txt) を参照。以下は Windows で導入したwheelのライセンスメタデータと同梱文書に基づく。依存のwheel、フォント、DLLはGitで配布しない。今後それらを同梱配布する場合は、各配布物のライセンス・NOTICE・同梱物一覧を維持する。

| ライセンス | 依存 |
| --- | --- |
| MIT | Tetris Gymnasium、Gymnasium、Farama-Notifications、exceptiongroup、iniconfig、opt_einsum、pluggy、pytest、tomli |
| BSD-3-Clause | NumPy、SciPy、cloudpickle、colorama、toolz |
| BSD-2-Clause | Pygments |
| Apache-2.0 | absl-py、chex、jax、jaxlib、ml_dtypes、opencv-python |
| Apache-2.0 OR BSD-2-Clause | packaging |
| PSF-2.0 | typing_extensions |
| LGPL 系 | pygame-ce（LGPL-2.1）、同梱 DLL とフォントには個別条件あり |

- OpenCV wheel の `LICENSE-3RD-PARTY.txt` には FFmpeg（LGPL）などの同梱コードの表記がある。NumPy・SciPy wheel の LICENSE も OpenBLAS などの同梱ライブラリを含む。ml_dtypes wheel は Eigen のライセンスを別ファイルに収録している。 [OpenCV wheelの配布元](https://github.com/opencv/opencv-python#licensing)
- pygame-ce は SDL（zlib）のほか SDL 関連DLLを使用する。Windowsではインストール済みの Segoe UI を指定し、利用できない場合は pygame-ce の既定フォントを使う。pygame-ce wheel の既定フォントは FreeSans Bold で、再配布時は同梱物の条件を確認する。 [pygame-ce LGPL](https://github.com/pygame-community/pygame-ce/blob/main/docs/LGPL.txt) / [GNU FreeFont](https://www.gnu.org/software/freefont/)
- Phase 0のGPU疎通検査とPhase 2の学習に使う PyTorch は BSD-3-Clause を主とする。CUDA対応wheelに含まれる NVIDIA コンポーネントと他の第三者コードには個別の条件がある。ゲーム実行の依存は requirements.txt、学習用の追加インストール手順はREADMEに記載。 [PyTorch v2.10.0 LICENSE](https://github.com/pytorch/pytorch/blob/v2.10.0/LICENSE)

## Phase 1 評価の追加依存

[requirements-evaluation.txt](requirements-evaluation.txt) の追加パッケージは公式wheelから導入する。Matplotlibは独自のPSF系ライセンスで、同梱の DejaVu・STIX フォントは各ライセンスに従う。グラフはMatplotlib既定の DejaVu Sans で描画し、リポジトリにはフォントやwheelを同梱しない。

| ライセンス | パッケージ |
| --- | --- |
| BSD-3-Clause | contourpy、cycler、kiwisolver、psutil |
| MIT | fonttools、pyparsing、six |
| MIT-CMU | Pillow |
| BSD-3-Clause（全体）、Apache-2.0（対象ソースにも適用） | python-dateutil |
| Apache-2.0 | tzdata |

fonttoolsの追加帰属はwheelの `LICENSE.external` に、Matplotlibのフォント条件は `mpl-data/fonts/ttf/LICENSE_DEJAVU` と `LICENSE_STIX` に収録される。

## Phase 3 NEAT

CodeReclaimersの `neat-python` 2.0.0 はBSD-3-Clause。Python 3.10 x64で公式wheelを使用し、wheelは配布対象外とする。再配布時は同梱の著作権表示、ライセンス条件、免責条項を維持する。 [neat-python v2.0.0 LICENSE](https://github.com/CodeReclaimers/neat-python/blob/v2.0.0/LICENSE) · [PyPI 2.0.0](https://pypi.org/project/neat-python/2.0.0/)

## Phase 7 映像制作環境

制作環境のwheelメタデータで確認したもの。imageio-ffmpeg 0.8.2 は BSD-2-Clause、PyAV 17.1.0 は BSD-3-Clause、Playwright 1.55.0 は Apache-2.0。関連依存は greenlet（MIT AND PSF-2.0）、pyee（MIT）、typing-extensions（PSF-2.0）。

imageio-ffmpeg に同梱された FFmpeg 9.0.2 の実行ファイルは `-L` で GNU GPL、ビルド構成で `--enable-gpl --enable-version3` を確認。映像は libx264、音声は AAC を使用。ライブラリと同梱バイナリの条件を分けて管理する。これらのツール、PyAV同梱ライブラリ、ブラウザ、Windowsの Noto Sans JP・Bahnschrift のフォントファイルはリポジトリに含めない。

盤面・図表は自作描画、試作音楽と効果音は `film_audio.py` で波形から合成。外部の楽曲、ゲーム画像・ロゴや録音の引用はない。ゲーム環境の帰属は上記を参照。

## Phase 8.5　耐久映像

Phase 7と同じ映像制作依存とシステムフォントを使用。H.264の試験にlibx264とNVIDIA NVENC、正式映像の圧縮にNVENC、音声にAACを使用した。GPUドライバー、エンコーダー、ブラウザー、プレイヤーのバイナリは同梱しない。背景とブロックは自作描画、音楽と効果音は `endurance_audio.py` で合成した。
