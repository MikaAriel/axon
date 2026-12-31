<h1 align="center">
  <img src="docs/assets/readme/axon.jpg" width="100%" alt="AXON · メモリ管理、数値計算、データ転送">
</h1>

<p align="center">
  <a href="README.md">한국어</a> · <a href="README.en.md">English</a> · <strong>日本語</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

**AXON は Linux 上で繰り返し計算と AI 推論を行う C++23 ランタイムです。** NumPy 配列や静的な FP32 モデルの実行計画を一度準備し、入力が変わっても重みと作業メモリを再利用します。CPU 単体で動作し、CUDA にも対応しています。AI 推論サービスやロボットのセンサー処理、産業機器や防衛・航空宇宙分野の試験用ソフトウェアにも活用できます。

[AI の応用分野](#ai-の応用分野) · [クイックスタート](#python-と-numpy-の連携) · [C++ SDK](docs/guide.ja.md#cpp-sdk) · [モデル推論](docs/guide.ja.md#モデル推論とメモリの再利用) · [ユーザーガイド](docs/guide.ja.md)

## PyTorch との推論性能比較

同じ FP32 入力で **Attention** の遅延中央値を比べると、CPU 1 スレッドで 33.34 → 6.82 µs、RTX PRO 4000 で 35.87 → 17.42 µs でした。棒の長さは PyTorch の遅延を AXON の遅延で割った値です。長いほど AXON が高速です。

![PyTorch に対する AXON の高速化率。全 8 条件で p50 は 1.20～4.89 倍、p99 は 1.20～5.66 倍](docs/assets/readme/pytorch.svg)

**リクエストごとの遅延（µs）** · p50 は中央値、p99 はリクエストの 99% が完了するまでの時間です。ウォームアップ後にホストが出力全体を読み取るまでを計測しました。

| モデル | 実行環境 | PyTorch p50 / p99 | AXON p50 / p99 | p50 高速化率 |
| --- | --- | ---: | ---: | ---: |
| MLP 8×64 · Python | CPU 1 スレッド | 27.81 / 32.45 | 7.38 / 7.92 | **3.77×** |
| Attention 32×64 | CPU 1 スレッド | 33.34 / 39.09 | 6.82 / 6.91 | **4.89×** |
| MNIST B32 | CPU 1 スレッド | 138.19 / 165.14 | 83.47 / 96.49 | **1.66×** |
| MNIST B32 | CPU 4 スレッド | 77.00 / 100.28 | 27.06 / 47.37 | **2.85×** |
| MNIST B128 | CPU 1 スレッド | 409.33 / 483.04 | 340.17 / 403.64 | **1.20×** |
| MNIST B128 | CPU 4 スレッド | 187.30 / 229.06 | 102.42 / 114.04 | **1.83×** |
| Attention 32×64 | RTX PRO 4000 | 35.87 / 39.48 | 17.42 / 23.17 | **2.06×** |
| Attention 32×64 | RTX A4000 | 40.04 / 49.06 | 29.75 / 38.43 | **1.35×** |

PyTorch 2.10.0 は Xeon w3-2423 で eager 実行、GPU で CUDA Graph を使用しました。AXON は MLP で Python API、それ以外で C++ を使用しました。GPU での Attention は固定 K/V を GPU に保持し、クエリと結果を毎回転送しました。

**最大遅延**は MNIST の 4 スレッド実行で両バッチとも AXON の方が長くなりました。バッチ 128 では PyTorch が 373.47 µs、AXON が 1,852.48 µs でした。

<details>
<summary>初回結果までの時間・スループット・最大遅延・メモリ</summary>

各欄は **PyTorch → AXON** の順です。初回の時間はプロセス起動から最初の出力の読み取りまでです。モデルは事前に変換し、1 バッチを 1 リクエストと数えました。

| モデル | 実行環境 | 初回 (ms) | リクエスト/秒 | 最大 (µs) |
| --- | --- | ---: | ---: | ---: |
| MLP 8×64 · Python | CPU 1 スレッド | 2,161.51 → 323.22 | 35,404 → 135,141 | 106.99 → 49.08 |
| Attention 32×64 | CPU 1 スレッド | 2,222.06 → 45.48 | 29,264 → 146,297 | 62.89 → 26.37 |
| MNIST B32 | CPU 1 スレッド | 2,169.22 → 49.49 | 7,082 → 11,703 | 244.94 → 138.92 |
| MNIST B32 | CPU 4 スレッド | 2,107.02 → 53.14 | 12,791 → 38,051 | 158.85 → 1,022.29 |
| MNIST B128 | CPU 1 スレッド | 2,145.81 → 57.94 | 2,364 → 2,960 | 824.19 → 575.57 |
| MNIST B128 | CPU 4 スレッド | 2,107.35 → 62.14 | 5,289 → 9,542 | 373.47 → 1,852.48 |
| Attention 32×64 | RTX PRO 4000 | 3,038.13 → 225.36 | 27,138 → 52,571 | 637.43 → 598.13 |
| Attention 32×64 | RTX A4000 | 2,632.69 → 210.01 | 20,630 → 31,819 | 694.16 → 670.70 |

プロセスの最大 RSS と GPU メモリの単位は MiB です。GPU メモリは NVML で約 50 ms ごとに記録したため、短いピークを見逃す場合があります。

| モデル | 実行環境 | 最大 RSS | VRAM 観測最大値 |
| --- | --- | ---: | ---: |
| MLP 8×64 · Python | CPU 1 スレッド | 739.9 → 227.9 | — |
| Attention 32×64 | CPU 1 スレッド | 742.9 → 188.2 | — |
| MNIST B32 | CPU 1 スレッド | 741.7 → 194.5 | — |
| MNIST B32 | CPU 4 スレッド | 737.9 → 195.0 | — |
| MNIST B128 | CPU 1 スレッド | 751.0 → 204.3 | — |
| MNIST B128 | CPU 4 スレッド | 752.0 → 204.8 | — |
| Attention 32×64 | RTX PRO 4000 | 1,275.2 → 360.9 | 416 → 228 |
| Attention 32×64 | RTX A4000 | 1,165.9 → 367.2 | 278 → 164 |

各実行経路でプロセスを 10 回起動し、それぞれ 2,000 件を計測しました。p50 と p99 はプロセスごとのパーセンタイルの中央値です。スループットは累計 1,024 件から 4,096 件までの区間で別途計測しました。モデル変換と学習の時間は含みません。

</details>

[測定条件と精度検証（韓国語）](benchmarks/inference/pytorch.ko.md) · [測定データ](benchmarks/inference/kernel-results/measurements.json.gz)

## AI の応用分野

| 分野 | 活用例 | AXON の機能 |
|---|---|---|
| AI 推論サービス | CPU と GPU で推論し、リクエストごとの遅延を測定 | [推論セッション](docs/inference-session.ko.md) |
| フィジカル AI（Physical AI）・ロボティクス | センサー入力の前処理、ロボットの状態推定や方策モデルの推論 | [周期実行スロット](docs/rt-slots.ko.md) |
| エッジ AI・組み込み機器 | Linux 端末でメモリを再利用しながらローカル推論を反復 | [組み込み向けランタイム](docs/embedded-runtime.ko.md) |
| 産業 AI・スマートファクトリー | 設備の異常検知、外観検査モデルへの画像転送 | [フレーム転送](docs/cpu-frames.ko.md) |
| 防衛・航空宇宙ソフトウェア | 試験データの反復処理、機器の状態診断や保守記録の分析 | [数値計算カーネル](docs/numeric-kernels.ko.md) |

対象機器と想定負荷で、計算の正確性・遅延・期限超過を検証してください。ハードリアルタイム性の保証や安全認証は含まれません。

## Python と NumPy の連携

Linux で Python 3.10 以上、対応する開発用ヘッダー、C++23 コンパイラを用意し、リポジトリのルートからインストールします。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
```

```python
import axon
import numpy as np

rt = axon.Runtime(device="cpu")
x = np.ones((256, 3), dtype=np.float32)
w = np.array([[1], [2], [3]], dtype=np.float32)
plan = rt.prepare_product(x, w)

print(plan(x)[0, 0])      # 6.0
print(plan(2 * x)[0, 0])  # 12.0
```

実行計画は重みをコピーし、出力配列を再利用します。結果を保存するには、次の呼び出しの前に `.copy()` を使います。

## モデルの実行とドキュメント

対応する PyTorch モデルを AXIR に変換すると、Python なしで C++ から実行できます。[モデルの実行手順](docs/guide.ja.md#モデル推論とメモリの再利用)

[CUDA 転送](docs/guide.ja.md#cuda-のデータ転送) · [データベース](docs/guide.ja.md#データベース) · [ビルド設定](docs/guide.ja.md#ビルド) · [開発への参加](CONTRIBUTING.md) · [MIT ライセンス](LICENSE)
