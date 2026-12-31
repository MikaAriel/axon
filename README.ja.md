<h1 align="center">
  <img src="docs/assets/readme/axon.jpg" width="100%" alt="AXON · メモリ管理、数値計算、データ転送">
</h1>

<p align="center">
  <a href="README.md">한국어</a> · <a href="README.en.md">English</a> · <strong>日本語</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

**AXON は Linux 上で繰り返し計算と AI 推論を行う C++23 ランタイムです。** NumPy 配列や静的な FP32 モデルの実行計画を一度準備し、入力が変わっても重みと作業メモリを再利用します。CPU 単体で動作し、CUDA にも対応しています。

[クイックスタート](#python-と-numpy-の連携) · [C++ SDK](docs/guide.ja.md#cpp-sdk) · [モデル推論](docs/guide.ja.md#モデル推論とメモリの再利用) · [ユーザーガイド](docs/guide.ja.md)

## PyTorch との推論性能比較

同じ FP32 モデルと入力で、ウォームアップ後の **リクエストあたりの処理時間の中央値** を比較しました。ホストで出力全体を読み取る時間を含み、短いほど高速です。

| モデル | 実行環境 | PyTorch | AXON | 高速化率 |
|---|---|---:|---:|---:|
| MLP 8×64 · Python | CPU 1 スレッド | 27.81 µs | 7.38 µs | **3.77×** |
| Attention 32×64 | CPU 1 スレッド | 33.34 µs | 6.82 µs | **4.89×** |
| MNIST · バッチ 128 | CPU 4 スレッド | 187.30 µs | 102.42 µs | **1.83×** |
| Attention 32×64 | RTX PRO 4000 | 35.87 µs | 17.42 µs | **2.06×** |
| Attention 32×64 | RTX A4000 | 40.04 µs | 29.75 µs | **1.35×** |

PyTorch は Xeon w3-2423 で eager 実行、GPU で CUDA Graph を使用しました。AXON は MLP で Python API、それ以外で C++ を使用しました。モデルの準備と学習時間は含みません。

[全 8 条件の結果・p99・測定方法](benchmarks/inference/pytorch.ko.md)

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
