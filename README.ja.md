<h1 align="center">
  <img src="docs/assets/readme/axon.jpg" width="100%" alt="AXON · メモリ管理、数値計算、データ転送">
</h1>

<p align="center">
  <a href="README.md">한국어</a> · <a href="README.en.md">English</a> · <strong>日本語</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="#ビルド"><img src="docs/assets/readme/cpp.svg" alt="C++23 でのビルド"></a>
  <a href="docs/embedded-runtime.ko.md"><img src="docs/assets/readme/linux.svg" alt="Linux へのインストールとメモリ予算"></a>
  <a href="docs/numeric-kernels.ko.md"><img src="docs/assets/readme/cpu.svg" alt="ARM と x86 の数値計算カーネル"></a>
  <a href="include/axon/numeric.hpp"><img src="docs/assets/readme/blas.svg" alt="BLAS と FFT"></a>
  <a href="docs/cuda-engine.ko.md"><img src="docs/assets/readme/cuda.svg" alt="CUDA 対応ビルド"></a>
  <a href="include/axon/net.hpp"><img src="docs/assets/readme/grpc.svg" alt="gRPC と共有メモリ"></a>
</p>

<p align="center">
  <strong>あなたの Python プロジェクトを AXON で高速化してみませんか？</strong><br>
  AXON は、反復計算、AI 推論、低遅延データ処理のためのオープンソース C++23 ランタイムです。<br>
  使い慣れた NumPy 配列を利用しながら、準備した実行計画と作業領域を再利用できます。組み込み Linux ボードから CPU・GPU サーバーまで、あなたのプロジェクトに合った実行方法を探してみましょう。
</p>

<p align="center">
  <a href="#ai-の応用分野">AI の応用分野</a> ·
  <a href="#クイックスタート">クイックスタート</a> ·
  <a href="#python-と-numpy-の連携">Python</a> ·
  <a href="#ライブラリの構成">ライブラリの構成</a> ·
  <a href="#メモリ構成と命令の実行順序">メモリと実行順序</a> ·
  <a href="#モデル推論とメモリの再利用">モデル推論</a> ·
  <a href="#cuda-のデータ転送">CUDA</a> ·
  <a href="#協調計算と分散実行">協調計算と分散実行</a> ·
  <a href="#データベース">データベース</a> ·
  <a href="#ビルド">ビルド</a> ·
  <a href="#テスト済みハードウェア">ハードウェア</a> ·
  <a href="#プロファイル">プロファイル</a>
</p>

<p align="center">
  <a href="#バッファとオブジェクトの事前確保"><img src="docs/assets/readme/memory.svg" width="23%" alt="Memory · バッファとオブジェクトプール"></a>
  <a href="docs/arrays.ko.md"><img src="docs/assets/readme/compute.svg" width="23%" alt="Compute · 共通の配列 API と計算グラフ"></a>
  <a href="docs/rt-slots.ko.md"><img src="docs/assets/readme/realtime.svg" width="23%" alt="Realtime · 固定スロットと CPU の分離"></a>
  <a href="#転送経路"><img src="docs/assets/readme/transport.svg" width="23%" alt="Transport · 転送経路"></a>
</p>

## AXON へようこそ

Python アプリケーションで同じ計算を何度も実行していませんか？ センサーデータの処理や AI 推論では、演算だけでなくメモリの確保やデータ転送にも時間がかかります。AXON は、その両方の効率化を支えるライブラリです。

- **Python の処理を効率化:** NumPy を使いながら、準備済みの行列演算や FFT を繰り返し実行できます。[Python の例から始める](#python-と-numpy-の連携)
- **AI モデルを軽量に実行:** 対応する静的 FP32 モデルを C++ やオプションの CUDA で推論できます。[モデル推論を試す](#モデル推論とメモリの再利用)
- **自分の機器で遅延を測定:** メモリプール、固定スロット、実行経路とプロファイルを活用して比較できます。[プロファイルを見る](#プロファイル)
- **プロジェクトに合わせて拡張:** 組み込み Linux、サーバー、共有メモリ、ネットワーク、DB から必要な機能を選べます。[ライブラリの構成を見る](#ライブラリの構成)

すべての設定を理解してから始める必要はありません。小さな例から試し、必要な機能を少しずつ取り入れてみましょう。AXON は MIT ライセンスのオープンソースです。皆様の活用事例やフィードバックを歓迎します。

## AI の応用分野

AXON は、**Physical AI（フィジカル AI）、ロボティクス、エッジ AI、AI 推論サービス、防衛・航空宇宙ソフトウェア開発**における反復計算とデータ転送の基盤として利用できます。これらの分野の開発者の皆様による活用と、実際のワークロードや計測結果の共有を歓迎します。

| 分野 | 応用例 | AXON の関連機能 |
|---|---|---|
| Physical AI・ロボティクス | センサー入力の前処理、ロボットの状態推定・方策モデルの推論 | [周期実行スロット](docs/rt-slots.ko.md)、[数値計算カーネル](docs/numeric-kernels.ko.md)、[モデル推論](docs/inference.md) |
| エッジ AI・組み込み AI | 組み込み Linux 機器でのローカル推論、反復的なセンサー処理 | [軽量ランタイム](docs/embedded-runtime.ko.md)、メモリプール、[自動プロファイリング](docs/automatic-profiling.ko.md) |
| 産業 AI・スマートファクトリー | 設備監視、異常検知、マシンビジョンモデルの入出力処理 | [フレーム転送](docs/cpu-frames.ko.md)、[配列とグラフ](docs/arrays.ko.md)、[CUDA](docs/cuda-engine.ko.md) |
| 防衛・航空宇宙ソフトウェア開発 | 開発・試験環境での反復計算、設備の状態監視、保守データ分析 | [ランタイム資源](docs/embedded-runtime.ko.md)、[数値計算カーネル](docs/numeric-kernels.ko.md)、[ローカルデータ転送](docs/local-pipeline.ko.md) |
| AI 推論基盤 | CPU/GPU 推論、複数リクエストの遅延計測、異種デバイス間のデータ転送 | [推論セッション](docs/inference-session.ko.md)、[遅延契約](docs/inference-latency.ko.md)、[DB・推論パイプライン](docs/database-inference.ko.md) |

これらは既存ランタイムの応用分野であり、完成したロボット制御・ビジョンスタック、すべてのモデルへの対応、ハードリアルタイム保証、安全認証を意味するものではありません。実際の導入では、対象機器と負荷で正確性、遅延、デッドライン超過を検証することが大切です。[実測記録](benchmarks/)と[コントリビューションガイド](CONTRIBUTING.md)もご参照ください。

## クイックスタート

まずは、使い慣れた言語や処理に近い例から試してみませんか？

| アプリケーションでの用途 | 最初に使う API | 再利用するリソース |
|---|---|---|
| 毎回異なる NumPy 配列に同じ重みを掛ける | [`rt.prepare_product(x, w)`](#python-と-numpy-の連携) | 重みのコピー、作業領域、出力配列 |
| 同じ配列の入力値だけを更新する | [`rt.prepare_matmul`](#固定バッファと-fft)、`rt.prepare_chain` | 入出力のバインディングと中間バッファ |
| 静的な FP32 モデルを C++ で実行する | [推論 SDK の使い方](#モデル推論とメモリの再利用)・[AXIR への変換](docs/inference.md) | 常駐する重み、最後の読み出し後に再利用する作業領域 |
| 目標遅延に応じて実行経路を選ぶ | [`Session` の準備と検証](docs/inference-session.ko.md)・[リソースと期限の管理](docs/inference-latency.ko.md) | デバイス別プロファイル、固定スロット |
| TensorRT エンジンを実行する | [`TensorRTSlot` と転送の比較](docs/inference-tensorrt.ko.md) | 固定した GPU アドレスとページロック済みの入出力 |
| C++ でフレームを周期的に処理する | [`Runtime::prepare_gemv`](#cpp-sdk)、[`SlotWorker`](docs/rt-slots.ko.md) | 数値計算の実行計画、固定スロット、メモリプール |
| 重みを GPU に常駐させて入力を入れ替える | [`rt.prepare_cuda_slots`](#cuda-のデータ転送) | GPU 配列、転送バッファ、実行ストリーム |
| プロセス間やサーバー間でリクエストを渡す | [`Peer`, `Server`](#転送経路) | リクエスト用スロットと通信チャネル |
| 値の取得と一括書き込み | [`db::Pool`](#データベース) の `execute()` と `execute_batch()` | 接続プール |
| DB の入力で推論し、結果の受け取りを確認 | [`db::InferencePipeline`](docs/database-inference.ko.md) | プリペアドステートメント、FP32 入力バッファ、推論セッション |
| 周期タスクから別スレッドに DB 書き込みを依頼する | [`db::Worker`](#データベース) | 固定スロットと DB 接続 |

### Python パッケージのインストール

Python で手軽に AXON を試すなら、CPU パッケージが便利です。

Linux 上で CPython 3.10 以上と対応する開発用ヘッダー、C++23 コンパイラを用意し、リポジトリのルートでインストールします。配布パッケージ名は `axon-runtime` で、コードでは `import axon` を使います。

```bash
python3 -m venv .venv
. .venv/bin/activate
CMAKE_BUILD_PARALLEL_LEVEL=2 python -m pip install .
python -m pip check
```

[CPU 用 wheel](docs/install-python.ko.md) は NumPy 2.x、内蔵 CPU カーネル、ローカルワーカーを使います。CUDA、外部 BLAS、oneTBB または gRPC が必要な場合は [CMake ビルド](#ビルド)も選べます。

<a id="cpp-sdk"></a>

### C++ SDK

ネイティブアプリケーションにも直接組み込めます。小さな行列ベクトル積の例から始めてみましょう。

<details>
<summary>CPU 用 SDK のインストールから行列ベクトル積の実行まで</summary>

Linux 上で CMake 3.20 以上、Make、C++23 対応のコンパイラと標準ライブラリを使用します。リポジトリのルートで次のコマンドを実行すると、CPU 用 SDK を `build/cpu/sdk` にインストールし、利用可能な CPU と命令セットを表示します。`cpu` プリセットは Unix Makefiles を使い、gRPC を必要としません。

```bash
cmake --preset cpu
cmake --build --preset cpu
cmake --install build/cpu --component sdk
./build/cpu/sdk/bin/axon_profile --inspect
mkdir -p build/example
```

`build/example/CMakeLists.txt` でインストール済みの SDK をリンクします。

```cmake
cmake_minimum_required(VERSION 3.20)
project(axon_demo LANGUAGES CXX)
find_package(axon CONFIG REQUIRED)
add_executable(axon_demo main.cpp)
target_link_libraries(axon_demo PRIVATE axon::axon)
```

次の例を `build/example/main.cpp` に保存します。2×3 行列とベクトルの積を計算します。

```cpp
#include <axon/axon.hpp>
#include <cstdio>

int main() {
    auto runtime = axon::Runtime::start({.profile = axon::Profile::embedded, .numeric_only = true});

    const float a[]{1, 2, 3, 4, 5, 6}, x[]{1, 2, 3};
    float y[2]{};
    const auto matrix = axon::math::matrix(a, 3);
    auto plan = runtime.prepare_gemv(matrix, x, y);
    if (plan.execute(matrix, x, y) != AXON_OK) return 1;
    std::printf("%g %g\n", y[0], y[1]);
}
```

リポジトリのルートでビルドして実行すると `14 32` と表示されます。

```bash
cmake -S build/example -B build/demo -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/cpu/sdk"
cmake --build build/demo --parallel 2
./build/demo/axon_demo
```

`Runtime::start` は初期化済みのランタイムを返します。`math::matrix(a, 3)` は連続した要素を 3 列ずつ読み、行数を求めます。行列のサイズとメモリ配置が同じなら `plan` を再利用できます。`numeric_only` は整数演算の調整と oneTBB の初期化を省きます。バッチを並列実行する場合はこの指定を省略できます。

配列 API では `auto ctx = runtime.arrays();` の後、`ctx.borrow_host(a, 3)` で既存の配列をコピーせずに参照し、`ctx.empty_host<float>(2)` で 2 要素の列ベクトルを確保できます。参照元は最後のスライスを使い終わるまで同じアドレスで保持する必要があります。

</details>

## Python と NumPy の連携

1 回の計算には `axon.matmul(x, w, out=out)` を使います。フレームごとに同じ計算を繰り返す場合は、**ループの外で実行計画を準備**してみましょう。準備した作業領域を繰り返し利用できます。次の例では、256 個のセンサーからそれぞれ受け取った 3 つの測定値に、同じ重みを適用します。フレームごとに配列のアドレスが変わっても、1 回の呼び出しで全行を処理できます。

```python
import axon
import numpy as np

rt = axon.Runtime(device="cpu")
x = np.ones((256, 3), dtype=np.float32)
w = np.array([[1], [2], [3]], dtype=x.dtype)
plan = rt.prepare_product(x, w, expected_calls=1000)

for frame in (x, 2 * x):
    print(plan(frame)[0, 0])  # 6.0, 12.0
```

- `prepare_product` は準備時に重み `w` をコピーするので、元の配列を書き換えても計算に使う値は変わりません。`expected_calls` は経路の選択に使う予想呼び出し回数です。
- `plan(frame)` は既定の出力配列を再利用します。結果を残すには `out = np.empty((256, 1), dtype=x.dtype)` のように別の配列を用意し、`plan(frame, out=out)` と指定します。
- 式を渡す場合は `rt.prepare(lambda frame, weights: frame @ weights, x, w, constants="weights")` でも重みを固定できます。`constants=(1,)` も同じ第 2 引数を指します。毎回重みを変える場合は `constants` を省いて準備し、`plan(frame, w)` を呼び出します。
- `prepare` は、2 次元行列を左から順に掛ける式に対応しています。CPU では C++ 側で形状、データ型、アラインメント、出力の書き込み可否を確認し、GIL を解放して計算します。任意の Python 関数全体をコンパイルする機能はありません。
- ネイティブバイトオーダーの `float32` または `float64` で、アラインメントを満たす C 連続配列に対応しています。上の式では、可変入力のうち出力と重なるものだけを作業領域にコピーします。コピーしたバイト数は `plan.transfer_stats["last_snapshot_bytes"]` で確認できます。
- 実行中は配列を変更・解放せずに保持する必要があります。同時に呼び出す場合は、呼び出しごとに実行計画と出力を用意します。

[入出力の要件](docs/python-boundary.ko.md) · [デバイスの自動選択](docs/automatic-runtime.ko.md) · [フレームへの直接書き込み](docs/cpu-frames.ko.md)

### 固定バッファと FFT

配列のアドレスも固定できる場合は、最初に入出力を一度だけバインドします。`execute()` は毎回同じ配列を使います。次の例では、プールから取得した配列を行列積の出力と実数 FFT の入力で共有します。

```python
import axon
import numpy as np

rt = axon.Runtime(device="cpu")
a = np.arange(1, 769, dtype=np.float32).reshape(256, 3)
x = np.empty(3, dtype=a.dtype)
pool = axon.BufferPool(block_bytes=1024, slots=1)
out = pool.empty(256, dtype=a.dtype)
product = rt.prepare_matmul(a, x, out=out, expected_calls=1000)
fft = axon.prepare_fft(out, op="rfft")
graph = axon.graph([product, fft])

for weights in ((1, 2, 3), (3, 2, 1)):
    x[:] = weights
    spectrum = graph.execute()
    print(out[:2].tolist(), spectrum.shape)
```

出力の先頭 2 要素は順に `[14.0, 32.0]` と `[10.0, 28.0]` で、スペクトルの形状は `(129,)` です。バッファを固定する行列積では、入力と出力が重ならないようにします。実行計画とすべてのビューが参照を解放すると、ブロックがプールに戻ります。 実行したカーネルとプロバイダーは `product.kernel` と `product.provider` で、選択理由は `rt.last_selection` で確認できます。

| 目的 | 方法 |
|---|---|
| 元の行列が変わっても準備時の重みを維持する | 同じ Runtime の `rt.constant(B)` を `rt.prepare_matmul` に渡す |
| 複数の行列を順に掛けるときに中間配列を再利用する | `rt.prepare_chain([A, B, C], out=out)` で準備し、`execute()` を呼び出す |
| `(X @ W) @ V` の中間配列のサイズを抑える | CPU で式を準備するときに [`tile_rows=4096`](docs/cpu-tiles.ko.md) のように行数を指定。FP32 で中間配列が 32 列なら 512 KiB を使用 |
| 別のプロセスにフレームを渡す | [`axon_frames.FrameWriter`](docs/cpu-frames.ko.md) で Linux の memfd に直接書き込み、シールしてから読み取り専用でマッピング |

[Python API](docs/python.ko.md) · [センサーと FFT の例](docs/sensor.ko.md) · [数値計算カーネルと SIMD](docs/numeric-kernels.ko.md)

## ライブラリの構成

必要な機能から取り入れられるよう、AXON はモジュールごとに構成されています。

| モジュール | 主な API | 機能 |
|---|---|---|
| [ランタイム](include/axon/runtime.hpp) | `Runtime`, `RuntimeResources` | CPU の対応命令とリソース上限の確認、計算カーネルの選択、ワーカーとメモリ予算の管理 |
| [メモリ](include/axon/memory.hpp) | `Pool`, `Arena`, `Frame` | サイズ別のブロック事前確保、オブジェクトとフレームの再利用、スレッド間での一括返却 |
| [数値計算](include/axon/numeric.hpp) | `NumericPlan`, `NumericBatchPlan` | 行列ベクトル積と行列積（組み込み SIMD カーネル、OpenBLAS、oneMKL）、実数・複素数の FFT と逆変換（組み込みカーネル、oneMKL） |
| [配列と計算グラフ](docs/arrays.ko.md) | `ArrayContext`, `ArrayPlan` | CPU・CUDA 配列の管理、ページロックされたホストメモリと GPU メモリの確保、演算間での中間バッファの再利用 |
| [モデル推論](docs/inference.md) | [`Engine`](include/axon/inference.hpp), [`Session`](include/axon/inference_session.hpp) | AXIR の検証、CPU・CUDA 候補の実測と選択、リクエストの受付制御 |
| [リアルタイム処理](docs/rt-slots.ko.md) | `PeriodicTimer`, `SlotWorker` | 周期実行、固定スロットを使ったタスクの投入と結果の回収、CPU の固定、メモリのロック |
| [ローカル通信](docs/local-pipeline.ko.md) | `LocalPeer`, `SlotHub` | プロセス内のワーカーとメッセージキュー、プロセス間で共有するメモリスロット |
| [ネットワーク](include/axon/net.hpp) | `Peer`, `Server` | Unix ドメインソケット、共有メモリ、相互 TLS 認証による gRPC 通信、mDNS によるサービス探索、オプションの RDMA 転送 |
| [データベース](docs/database.ko.md) | `db::Pool`, `db::Statement`, `db::Worker` | 接続プール、トランザクション、プリペアドステートメント、バッチ書き込み、カーソル、固定スロットワーカー |
| [C インターフェース](include/axon/runtime.h) | `axon_runtime`, `axon_buffer_pool` | ランタイム、[メモリ](include/axon/memory.h)、[数値計算](include/axon/numeric.h)、[配列](include/axon/array.h)の C API |

## メモリ構成と命令の実行順序

計算だけでなく、メモリ確保やコピーも処理時間に影響します。図と例で AXON の再利用の仕組みを見てみましょう。

同じ計算を繰り返すときは、**バッファの所有者** と **その値を最後に読み取る命令** をあらかじめ決めます。ここでは先ほどの Python の例に加え、C++ のプールと CUDA のスロットを図で説明します。矢印は所有権の移動や演算間の依存関係を示します。データのコピーが発生する箇所には `memcpy`、`H2D`、`D2H` と記しています。

### ブロックのライフサイクル

C++ の [`memory::Pool`](include/axon/memory/pool.hpp) は、64 バイト境界に整列したブロックをサイズ別に管理します。`try_acquire(n)` が成功すると、指定した範囲をゼロで埋めた `Buffer` が返ります。書き込み権限は単一の所有者に限定されます。取得したブロックには次の 3 通りの使い方があります。

```mermaid
flowchart TD
    P[("Pool · size class")] -->|"try_acquire(n)"| B["Buffer · 1 writer"]
    B -->|"freeze()"| F["Frame · N readers"]
    B -->|"move"| A["Arena · PMR"]
    B -->|"~Buffer()"| R["Release block"]
    F -->|"last reference"| R
    A -->|"~Arena()"| R
    R -->|"local pool · remote thread"| Q["pending"]
    Q -->|"owner collects"| S[("Free list")]
    R -->|"direct return"| S
```

- **直接使用** — `Buffer` を破棄するとブロックが返却されます。返却後や `freeze()` の呼び出し後は、それまでの書き込み用ビューは無効になります。
- **読み取り専用で共有** — `std::move(buf).freeze()` は、同じブロックを読み取り専用の [`Frame`](include/axon/memory/frame.hpp) に渡します。最後の参照がなくなるとブロックが返却されます。プロセス間で受け渡す場合は、別途 memfd をシールします。
- **リクエスト内で複数回割り当て** — [`Arena`](include/axon/memory/arena.hpp) は受け取ったブロック内で順に領域を割り当てます。すべてのオブジェクトを破棄してから `reset()` を呼ぶと、同じ領域を先頭から再利用できます。空きが足りない場合は割り当てに失敗します。Arena を破棄するとブロックがプールに戻ります。

### バッファとオブジェクトの事前確保

何度もメモリを確保する代わりに、プールで用意した領域を再利用できます。

[`memory::Pool`](include/axon/memory/pool.hpp) のサイズクラスは `{ブロックサイズ（バイト）, 初期個数, 最大個数}` で指定します。`{1024, 8, 8}` は 1 KiB のブロックを最初に 8 個確保します。`{1024, 2, 8}` は 2 個から始めて最大 8 個まで増やします。8 個すべてが使用中の場合、`pool.try_acquire(1024)` はエラー `status::busy` を返します。この場合、より大きなサイズクラスやヒープからの代替割り当ては行いません。

`PoolStats` はデータ領域をブロック単位で集計します。[`MemoryBudget`](include/axon/memory/budget.hpp) を指定すると、プールの管理情報も予算に含まれます。

`embedded` は実行方針を指定します。ランタイムのフレームプールは既定で無効です。1 KiB のブロックを 8 個固定で確保するには `./build/axon_profile --memory-budget 8192 --frame-bytes 1024 --simultaneous 8 --pool-policy required` を指定します。

### スレッドごとのプールとリクエスト用の記憶領域

複数スレッドが関わるアプリケーションには、ブロックの返却やリクエスト領域の管理も役立ちます。

[`Pool::local`](src/pool.cpp) では、プールを作成したスレッドだけがブロックを取得できます。別のスレッドが最後の参照を解放すると、そのブロックは `pending` に入ります。作成元のスレッドが次にブロックを取得するときか、`stats()` を呼んだときにまとめて回収します。同じプールのフレームは `pool.release_frames(frames, 32)` で一括返却できます。[`Peer` の設定](bulk.example.yaml)では、`frame_pool` でフレームの格納領域、`queue_slots` でキューの容量、`request_slots` で応答待ちのリクエスト用スロット数を指定します。

完成したペイロードは `pool.copy_body(body)` でプールのブロックに 1 回だけコピーします。ヘッダーと本文が別々なら `peer.copy_body(prefix, body)` でまとめられます。一部だけを書き込む場合は `pool.try_frame(size, fill)` を使うと残りの領域はゼロのままです。

### 実行計画とメモリ上限

アプリケーションに適した実行方法と必要なメモリを比較してみましょう。

Python では、呼び出し元が渡す NumPy 配列、実行計画が保持する作業領域、デバイスメモリの寿命がそれぞれ異なります。

| 格納領域 | 確保方法 | 再利用できるタイミング |
|---|---|---|
| フレームと `out` | 呼び出し元が NumPy で用意 | 同期呼び出しから戻った後。結果を保持する場合は、次の呼び出しに別の `out` を指定 |
| [`BufferPool`](src/python_pool.cpp) のブロック | 固定スロットを借りて NumPy 配列として公開 | 配列と、それを保持するビューや実行計画からの参照がすべてなくなった後 |
| [`HostArena`](python/_axon_planner.py) | 準備時に指定のプールを使用。指定がなければ適切なサイズの空きブロックを探し、必要に応じて予算内で追加 | 返却済みのブロックを次の準備時に再利用。プールも Arena もなければ[一部の一時配列](python/_axon_policy.py)は `np.empty` で確保 |
| C++ の [`GraphPlan`](src/graph.cpp) | 準備時に実行スロットごとに作業用ブロックを確保 | グラフ内で最後の読み取りを終えた領域を別の中間値に割り当て可能。実行後はスロットを返却し、ブロックは実行計画が保持 |
| CUDA スロット | 準備時にデバイス上の入力・中間値・出力の領域を確保し、必要に応じてページロックしたホストバッファも確保 | 同期実行の完了後、またはデバイス上の結果を借りた場合はその返却後 |

Python の既定値は `device="cpu"` と `policy="auto"` です。[実行ポリシー](docs/automatic-runtime.ko.md#실행-정책)は `latency`、`throughput`、`realtime` からも選べます。利用可能な CPU とメモリ上限は `rt.hardware_profile` で確認できます。

- **CPU** — [数値計算カーネル](docs/numeric-kernels.ko.md)は、配列の形状と CPU の対応命令に応じてスカラー、NEON、AVX2・FMA、AVX-512 のいずれかを選びます。出力が 2～7 列の FP32 行列積には専用の AVX2 カーネルもあります。外部プロバイダーを組み込んだビルドでは OpenBLAS と oneMKL を比較できます。
- **バッチ** — [`Runtime::prepare_numeric_batch()`](docs/execution.ko.md) では、独立したジョブの逐次実行と oneTBB による並列実行を比較できます。`batch_capacity` と `batch_slots` で、出力の重複検査に必要な作業領域を予約します。
- **グラフ** — C++ の [`GraphPlan`](docs/graph-lifetime.ko.md) は、最後の参照が終わった一時領域を再利用します。`GraphLayout::compact` を指定すると、使用期間が重ならない CPU の一時バッファをより小さな領域にまとめます。まとめられない場合は既定の配置を維持します。
- **メモリ** — Python の `Runtime(memory_limit="64MiB")` は AXON が管理するホストメモリに上限を設けます。予約量とピーク値は `rt.memory_stats()` で確認できます。外部の NumPy 配列、プロセス全体の RSS、GPU メモリは別途確認が必要です。
- **周期実行** — [固定スロットと PREEMPT_RT](docs/rt-slots.ko.md) を使う場合は、実行前にプールとワーカーを準備します。Python の固定バッファ用実行計画では、完了後に `deadline_us` で指定した期限を確認します。`TimeoutError` が発生しても出力はすでに書き込まれている場合があります。ハードリアルタイム性は保証しません。

[実行ポリシー](docs/runtime-policy.ko.md) · [準備コストと損益分岐点](docs/tuning-costs.ko.md) · [組み込み向けの構成](docs/embedded-runtime.ko.md) · [Python の準備・転送コストの比較](docs/benchmark-python-total.ko.md)

### CPU で呼び出しごとに新しい配列を受け取る

最初の例の `rt.prepare_product(x, w, expected_calls=1000)` は引数の順に行列を掛けるため、式の解析を省きます。`rt.prepare(fn, …)` が使う [Runtime の式キャッシュ](python/_axon_runtime.py)にはオペランドの順序だけを記録します。どちらの場合も重みのコピー、既定の出力、入力を退避する領域は実行計画が所有します。準備時には入力例の `x` も退避領域にコピーします。図の条件付きコピーは、その後の呼び出しごとに判定します。

```mermaid
sequenceDiagram
    participant App as Python
    participant Plan as Runtime / plan
    participant Mem as CPU buffers
    participant Op as C++ kernel
    App->>Plan: prepare_product(x, w, expected_calls=1000)
    Plan->>Mem: copy x and w, reserve default out
    Plan->>Op: bind product
    loop per frame
        App->>Plan: plan(frame)
        Plan->>Plan: use default out unless out= supplied
        Plan->>Plan: busy, shape, dtype, strides, access
        alt frame overlaps out
            Plan->>Mem: memcpy frame to input slot
        else disjoint
            Plan->>Plan: bind frame directly
        end
        Plan->>Op: release GIL, run
        Op->>Mem: write out
        Op-->>Plan: status
        Plan-->>App: reacquire GIL, return out
    end
```

上の図は正常に完了する場合の流れです。[C++ のエントリーポイント](src/python_expression.inc)は、出力が書き込み不可の場合や形状が一致しない場合に計算を始める前にエラーを返します。入力 `frame` が出力と一部でも重なる場合は、その入力全体を先に退避します。FP32 の `256 × 3` の例では、`last_snapshot_bytes` は重なりがなければ 0、あれば 3,072 です。準備時にコピーした重みはこの値に含まれません。

### 固定バッファで行列積と FFT をつなぐ

2 番目の例では、`product` の出力と `fft` の入力に **同じ `out` 配列** を指定します。[`graph.execute()`](src/python.cpp) は最初にすべてのステップのバインディングを確認し、GIL を一度だけ解放して登録順に実行します。途中で失敗した場合は後続のステップをスキップします。

```mermaid
flowchart LR
    A["a · FP32<br/>256 × 3"] --> M["GEMV"]
    X["x · FP32<br/>3"] --> M
    M --> B[("out · FP32<br/>1,024 B")]
    B --> F["RFFT"]
    F --> Y["complex64<br/>129 bins"]
```

プールが提供する 1,024 バイトには 256 個の中間値が入ります。スペクトルの 129 要素には別の配列で 1,032 バイトを使います。入力とカーネルの作業領域も別途必要です。CPU の `prepare_chain` は左から順に積を求め、最大 2 個の中間バッファを交互に使います。例えば `A @ B @ C @ D @ E` では `scratch[0] → scratch[1] → scratch[0] → out` の順に書き込みます。

<details>
<summary>CPU 命令の実行順序の例 · AVX2 と FMA でセンサーデータを 8 行ずつ処理</summary>

ここでは、[カーネル選択処理](src/matmul.cpp)で `gemv_short_avx2_fma` が選ばれた場合を示します。[`short_gemv<3>`](src/matmul_simd.inc) は 3 個の重みをそれぞれ 8 レーンに展開し、8 行ずつ 32 回処理します。各レーンがセンサー 1 個分の結果を計算します。

```text
a[8 × 3]  →  3 × loadu  →  permute + shuffle  →  c0, c1, c2
s0         =  c0 × x[0]
s1         =  fmadd(c1, x[1], s0)
s2         =  fmadd(c2, x[2], s1)
out[8]    ←  storeu(s2)
```

`c0` から `c2` は、それぞれ 8 行の同じ列の値を集めたベクトルです。FMA が使えない場合は乗算と加算を分けます。NEON 経路では 4 行ずつ処理し、ベクトル幅に満たない残りの行はスカラー演算で処理します。この順序はソースコード上のデータ依存関係を示しています。CPU が実際に命令を発行する順序は異なる場合があります。

</details>

### モデル推論とメモリの再利用

Python を推論ホストに残さずモデルを実行したい場合にも、AXON の対応モデルでネイティブ推論を試せます。

**[第 2 回カーネル比較](benchmarks/inference/kernel-followup.ko.md)**では、同じ FP32 入力を使い、ホストが出力をすべて読み取るまでを測定しました。各欄は 10 プロセスで得た p50 / p99 の中央値（µs）です。Attention は単一ヘッドで、クエリ 32 行、幅 64、固定 K/V 64 トークンです。

| モデルと実行環境 | PyTorch | AXON 従来 | AXON 新候補 |
|---|---:|---:|---:|
| Attention · Xeon w3-2423、1 スレッド | eager 33.34 / 39.09 | AVX2 23.05 / 25.35 | AVX-512 6.82 / 6.91 |
| Attention · RTX PRO 4000 | Graph 35.87 / 39.48 | 融合グラフ 17.42 / 23.17 | warp グラフ 19.66 / 28.23 |
| Attention · RTX A4000 | Graph 40.04 / 49.06 | 融合グラフ 29.75 / 38.43 | warp グラフ 29.93 / 38.61 |
| MNIST バッチ 128 · Xeon、4 スレッド | eager 187.30 / 229.06 | 32 列 102.42 / 114.04 | 64 列 102.60 / 114.95 |

- CPU の Attention では、eager と AVX-512 の p50 の比はペアごとの中央値で 4.89 倍でした。GPU の warp と CPU の 64 列パネルには一貫した改善が見られませんでした。MNIST バッチ 128 の 1 スレッドでは ONNX Runtime が両パネルより高速でした。
- [周期 1 ms、期限 500 µs の別試験](benchmarks/inference/kernel-results/arrivals.csv)では、AVX-512 で 1 件が 723.76 µs かかり、検証に失敗しました。Session が選んだ AVX2 の `blocked` は最終確認の 128 件すべてで期限を守りました。ハードリアルタイムの保証はありません。
- 推論機能を有効にした [Python 版](docs/inference.md#python-api)では、`axon.prepare` で候補を測定できます。`axon.load_cpu("demo.axir")` は測定を省き、固定 CPU エンジンを読み込みます。

[準備時間・処理量・メモリ](benchmarks/inference/kernel-results/inference.csv) · [ペア比較と信頼区間](benchmarks/inference/kernel-results/pairs.csv) · [測定記録](benchmarks/inference/kernel-results/measurements.json.gz)

[第 1 回最適化後の再測定](benchmarks/inference/optimized.ko.md) · [測定表](benchmarks/inference/optimized-results/inference.csv)。RTX PRO 4000 の 8×64 MLP で、出力の消費までの p50 は従来の AXON で 51.13 µs、待機を 1 回にした場合は 19.43 µs、PyTorch CUDA Graph は 35.19 µs でした。

**最適化前の測定**

[PyTorch とのベアメタル比較](benchmarks/inference/metal.ko.md) · [推論結果](benchmarks/inference/metal-results/inference.csv) · [学習データの供給](benchmarks/inference/metal-results/training.csv)。変換済みの 8×64 MLP では起動から 1,024 回の処理完了までの時間は AXON の方が短く、両 GPU とも起動後の反復推論は PyTorch CUDA Graph の方が高速でした。学習時の重み更新は PyTorch が行いました。

[`axon::prepare`](docs/automatic-profiling.ko.md) は初回の自動計測とユーザー専用キャッシュを有効にします。周期と期限を指定する場合、同じ実行ファイルと負荷で事前に `--profiling qualify` を実行し、起動時は `--profiling auto` を使います。記録がない場合や期限切れの場合は起動を拒否します。CLI と `Session::prepare` の既定値は従来の `standard` です。 [遅延監視](docs/performance-guard.ko.md) と [DB 経路選択](docs/database-inference.ko.md) も利用できます。CUDA はアイドル状態の GPU に対する明示的な許可が必要です。

信頼できる `torch.export` モデルを [AXIR に変換](docs/inference.md#run-a-synthetic-model)すると、実行時に Python や PyTorch は不要です。対象は固定形状の FP32 推論です。学習や動的形状には対応せず、未対応の演算は拒否します。

OpenSSL の開発用ヘッダーを用意し、リポジトリのルートで CPU 版の推論ツールをビルドします。合成モデルの変換には PyTorch と NumPy が必要です。`export_model` には `.eval()` 済みの信頼できる CPU モデルと、CPU 上の連続した 2 次元 FP32 入力を 1 個渡します。[高次元の中間テンソルを扱う変換](docs/inference.md#packed-tensor-graphs)には `packed=True` を指定できます。出力には新しいファイル名を使ってください。

```sh
cmake --preset inference
cmake --build --preset inference

root=$PWD
(
  cd "$(mktemp -d)" || exit 1
  PYTHONPATH="$root/python" python3 - <<'PY'
import torch
from axon_export import export_model

torch.manual_seed(5)
model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.SiLU(),
                            torch.nn.Linear(32, 8)).eval()
x = torch.randn(4, 16)
export_model(model, x, "demo.axir")
x.numpy().astype("<f4").tofile("input.f32")
PY

  "$root/build/inference/axon_infer" demo.axir input.f32 output.f32 --device cpu --warmup 5 --repeats 100
  "$root/build/inference/axon_infer_session" demo.axir input.f32 result.f32 --device cpu --cpu-threads 2 --mode latency --profiling auto --profiles "$PWD"
  "$root/build/inference/axon_infer_session" demo.axir input.f32 strict.f32 --device cpu --mode strict --profiling standard \
    --deadline-us 10000 --period-us 2000 --concurrency 2 --burst 2 --async
)
```

C++ では `axon::inference` をリンクします。`Engine::load` で準備したモデルを `run` で繰り返し実行できます。経路を選ぶ場合は `Session::prepare` を使います。`latency` は遅延、`throughput` は処理量を重視し、`strict` は期限までの残り時間に応じて受付を制限します。`Session::explain()` は選択理由と除外理由を JSON で返します。

[`axon::inference` の Session API](include/axon/inference_session.hpp) で `using namespace std::chrono_literals;` を宣言すると、`auto session = axon::prepare("demo.axir", {.latency = 1ms});` で目標遅延を指定できます。`auto y = session.make_output();` でループの前に出力を確保し、毎回 `session.run(x, y)` で再利用します。

`--expected-calls` は準備後の予想実行回数、`--samples` は計測区間ごとの標本数です。初期値はそれぞれ 128 です。[別プロセスでの総時間の比較](benchmarks/inference/total.md)には準備と全出力の消費を含めます。`Session::try_consume` でアプリの処理完了まで計測し、`delivery_late` で期限超過を確認できます。

**CPU と CUDA**　[CPU 版](docs/inference-cpu.ko.md)は形状に応じて行分割やスレッド数を比較します。[合成アテンションの実測](benchmarks/inference/grouped.md)では、AVX2/FMA の 1 スレッドで入力から得た K の転置コピーを省きました。出力全体の FP64 合計までの p50 は、6 グループ × 5 トークン × 幅 64 で 25.04～25.06 µs から 13.64～13.66 µs に短縮しました。2 × 64 × 64 では一時領域を 16,384 バイト節約できても、199.27～199.34 µs から 240.04～241.66 µs に延びました。

CUDA 版の `Session` では、利用が許可された空き GPU 1 台の完全な UUID を `CUDA_VISIBLE_DEVICES` に指定し、`--device auto --cuda-idle` を使います。条件に合う演算の融合や CUDA Graph の再生を実測します。再生はキューワーカー、分割転送、Green Context と併用できません。SM を分割しても L2、HBM、PCIe は共有されます。

**TensorRT**　[オプションの実行器](docs/inference-tensorrt.ko.md)は、別途取得した SHA-256 で検証したエンジンを使います。入出力は静的な 2 次元 FP32 配列が各 1 個です。`run_pinned` は入力転送、推論、出力転送を同じストリームに投入し、最後に 1 回同期します。[合成 FP32 MLP](benchmarks/inference/tensorrt-synthetic.csv) で転送量を固定し、各段階で同期する場合と比較しました。出力全体の合計までの p50 は RTX A4000 で 31.03～36.85 µs から 20.23～22.00 µs に、RTX PRO 4000 Blackwell で 31.06～31.44 µs から 15.07～15.13 µs に短縮しました。TensorRT の実機検証は SM86 と SM120 で行い、SM70 と SM75 は未検証です。

**周期リクエストの検証**　期限と周期を指定すると、`standard` と `qualify` は[予定時刻を固定した試験](benchmarks/inference/arrivals.md)を実行します。合格記録を保存するのは `qualify` です。`auto` は記録を照合し、短い動作確認を行います。別の C++ 実行ファイルには独自の検証が必要です。

[CPU での再起動試験 10 組](benchmarks/inference/automatic.md)で、準備時間の中央値は全件再生で 227.68 ms、合格記録の再利用で 16.70 ms でした。準備後の 1 件の推論と結果集計はそれぞれ 85.82 µs と 78.72 µs でした。

検証では予定時刻から結果の消費までを測り、満杯や拒否を含む全件を集計します。選択用の測定後に同じ到着予定を再検証し、条件を満たす経路がなければ CLI は `qualified=false` と終了コード 2 を返します。[CPU と GPU の合成行列積試験](benchmarks/inference/arrivals-gpu.md)では、2 スロットに同時に 3 件を送ると 128 件中 42 件が満杯で受け付けられませんでした。合格は測定条件下での結果であり、最悪実行時間やハードリアルタイム性を保証しません。

### CUDA のデータ転送

GPU を使うときは演算の速さだけでなく、データを移動する時間も含めて比較できます。

CUDA 対応ビルドで CPU と GPU を自動選択するには `device="auto"` を指定します。[`ArrayContext::tune()`](docs/arrays.ko.md) は、ホスト側の入力を転送し同期するコストも含めて比較します。`copy_never` を指定すると、AXON によるコピーが必要な計画を拒否します。

`W` と `V` をあらかじめ GPU に転送し、`rt.prepare_cuda_slots([x, W, V], stage_host=True, mode="chained", transfer="whole")` で用意した 1 つのスロットを例にします。[`slot.execute(x, out=out)`](src/python_exchange.inc) は入力と出力を確認し、次の順序で 1 フレームを処理します。

```mermaid
sequenceDiagram
    participant H as NumPy
    participant P as Pinned RAM
    participant G as GPU stream
    participant D as Device buffers
    Note over G,D: W, V resident
    H->>P: memcpy x
    P->>G: H2D
    G->>D: X
    G->>D: T = X @ W
    G->>D: Y = T @ V
    D-->>P: D2H Y
    Note over H,P: wait for completion
    P-->>H: validate out, memcpy Y
```

[転送と演算](src/array.cpp)を同じストリームに順番に投入し、最後に 1 回だけ完了を待ちます。上の経路ではフレームごとにホスト内のコピーが 2 回、ホストとデバイス間の転送が 2 回発生します。同一コンテキストで作成した別々のページロック済みバッファを `stage_host=False` で直接接続できる場合は、ホスト内のコピーを 2 回とも省けます。[`borrow()`](python/_axon_runtime.py) を使うと D2H を省けます。スロットを返却する前に GPU 側で結果を使う処理を完了してください。

| データの配置と使い方 | 推奨する方法 |
|---|---|
| 重みは固定し、NumPy の入力は毎回入れ替える | [`rt.cuda.upload`](docs/python-device.ko.md) で重みを一度だけ転送し、`rt.prepare_cuda_slots(..., stage_host=True)` でページロックしたホストバッファを再利用 |
| データ生成側が入力バッファに直接書き込める | `rt.cuda.pinned` でページロックした配列を作成し、[スロット](docs/host-transfer.ko.md)に渡す |
| 次の演算も同じ GPU で実行する | `with slot.borrow(x) as y:` の中でデバイス上の結果を使い、スロットを返却する前に処理を完了 |
| 独立した FP32 バッチで固定の重みを使う | [`axon_duplex.prepare`](docs/adaptive-duplex.ko.md) は既定で 1 スロットを要求。`mode="apply"` で検証済みの場合のみ 2 スロットを使用。出力は `ticket.wait()` の後に使用 |

通常の `rt.prepare_gemm_pipeline` では、`update_weights` がアイドル時にバージョンを確認し、変更した範囲だけを転送します。固定重み専用の `axon_duplex` では、重みが変わったら実行計画を準備し直します。

[CUDA エンジン](docs/cuda-engine.ko.md) · [グラフの実行と再生](docs/gpu-policy.ko.md) · [ホストとの転送](docs/host-transfer.ko.md) · [GPU トレース](docs/gpu-tracing.ko.md)

### 協調計算と分散実行

複数の計算デバイスがあるなら、処理の分担やデータ転送を試すこともできます。

次の実験用モジュールは、ソースからビルドするときに明示的に有効にします。標準の CPU 用 wheel とインストール用 C++ SDK には、これらの C++ ターゲットは含まれません。

| モジュール | 機能と適用範囲 |
|---|---|
| [PCIe 転送](docs/pcie-copy.ko.md) | デバイスの対応状況とメモリ上限を確認し、ページロックメモリを使う DMA、マッピングしたホストメモリ、オプションの GDRCopy を比較します。 |
| [`RowPlan`](docs/heterogeneous.ko.md) | FP32 または FP64 の `W @ X` を出力行ごとに CPU と GPU に分けて計算します。[常駐する重み](docs/residency.ko.md)はバージョンを確認して変更した範囲だけを更新します。 |
| [`SplitAttention`](docs/split-attention.ko.md) | 固定の K と V をトークン単位で分割し、両デバイスで求めたスコアの最大値、指数関数の値の総和、重み付き和を統合してから正規化します。 |
| [AXON Fabric](docs/fabric.ko.md) | [ワーカーごとのデータ](docs/fabric-resident.ko.md)を保持し、[実行計画](docs/fabric-planner.ko.md)で準備、待機、通信、計算、結果の統合にかかるコストを比較します。検証済みのリモート候補がない場合は、有効なローカル経路を使います。 |

<details>
<summary>CPU と GPU で 1 つの行列積の出力行を分担する手順</summary>

[`RowPlan` の `Schedule::overlap`](src/heterogeneous.cpp) では、GPU 側の転送と演算を先に投入してから、CPU が残りの行を計算します。`g` は GPU が担当する行数です。

```mermaid
flowchart TD
    X["X"] --> U["H2D · X"]
    U --> G["GPU · W[:g] @ X"]
    G --> D["D2H · Y[:g]"]
    X --> C["CPU · W[g:] @ X"]
    C --> H["Y[g:]"]
    D --> J["CPU complete + GPU fence"]
    H --> J
    J --> O["Y"]
```

両方の経路が同じ `X` を読み、異なる行に書き込みます。部分結果を足し合わせる処理はありません。両方の処理が完了すると `Y` を使用できます。実際に並行して実行できる時間は、デバイスとメモリ帯域幅によって変わります。

</details>

[Fabric の転送](docs/fabric-transport.ko.md)では、送信済みかどうかが不明なリクエストは他のデバイスに再送せず、リクエスト ID で結果を照会します。[UCX・NCCL・NIXL との連携](docs/fabric-vendor.ko.md)は環境ごとに設定します。VRAM はデバイスごとに管理します。

### データベース

データベースから入力を読み取り結果を保存する処理にも活用できます。まずは小さな SQLite の例を試してみましょう。

必要なドライバーを有効にすると `axon::db` を利用できます。`db::Pool` ごとにドライバーと接続先を 1 つずつ指定します。接続の取得、`:name` パラメーターのバインド、トランザクション、一括書き込みには共通 API を使い、SQL 構文は各データベースに従います。

`AXON_WITH_SQLITE=ON` で `axon::db` をリンクすると、次の例をメモリ上で実行できます。PostgreSQL では `Pool::postgresql(dsn)` を使います。同じ SQL を繰り返す場合は接続とプリペアドステートメントを再利用できます。[推論パイプライン](docs/database-inference.ko.md) では `run()` と `run_at()` で完了を待てます。

```cpp
#include <axon/db.hpp>

int main() {
    auto db = axon::db::Pool::sqlite(":memory:");
    db.execute("CREATE TABLE samples(id INTEGER PRIMARY KEY, value REAL)");
    db.execute_batch("INSERT INTO samples VALUES (:id, :value)", {{1, 21.5}, {2, 22.0}});
    auto value = db.execute("SELECT value FROM samples WHERE id = :id", {{"id", 2}}).scalar<double>();
    return value == 22.0 ? 0 : 1;
}
```

- [`db::query_array()`](include/axon/db/array.hpp) は取得したデータをプールのブロックに書き込み、同じ領域を読み取り専用の FP64 配列として公開します。プールが枯渇すると行を読む前に `status::busy` を返します。
- [`db::Worker`](include/axon/db/worker.hpp) は専用スレッドで書き込みを行います。周期タスクでは `try_submit()` で固定スロットに投入し、`try_take()` でコミット結果を確認します。

DB と推論を有効にして `axon::db_inference` をリンクします。`auto result = app.run(cycle, std::chrono::milliseconds{50});` は受理後に期限を過ぎても完了を待ちます。`result && result->on_time()` は新しい結果の保存と受け取り確認が期限内に完了した場合にのみ真になります。配信状態が不明な場合は再送前に `ReceiptStore` で確認してください。

[合成データによる CPU 試験](benchmarks/db/20261230/README.md) では、256 行 × 4 列の入力で毎秒 50 件の要求と 100 件のバックグラウンド書き込みを行い、準備済みの全件取得 → 差分取得の順で示しました。全体の時間は到着予定時刻から推論・保存を経て受け取り確認を記録するまでです。単位は ms です。

| DB | 読み取り p50 | 全体 p50 | 全体 p99 |
|---|---:|---:|---:|
| PostgreSQL | 0.634 → 0.239 | 2.441 → 1.923 | 3.254 → 2.585 |
| SQLite | 0.368 → 0.056 | 3.295 → 2.959 | 4.025 → 3.468 |

どちらの DB も検証 1 回あたり 64 件で、自動選択に必要な 10,000 件に届かず、判定は `not_qualified` です。別の PostgreSQL 1,024 行の試験では差分取得で全体の p50 が増加しました。

### 転送経路

複数のプロセスやサーバーを使うアプリケーションには、環境に合った転送経路を選べます。

- mDNS の既定のサービスタイプは `_axon-bulk._tcp.local.` です。既存の環境と接続する場合は、両端の `discovery.service` に同じサービスタイプを指定します。
- `Runtime::network_config()` は独立したリクエストの数とリソースの上限に応じてチャネル数を決めます。`Peer::ask_ordered()` は同じキーのリクエストを同じチャネルに送り、送信順序を保ちます。
- mDNS でサービスの接続先やプロトコルの互換性に変更があった場合、既存の候補を取り下げて再探索します。送信済みのリクエストは元の接続で処理します。
- `rdma_pool` は受信サーバーで指定した数のブロックを予約します。RDMA のペイロードは平文で送信されるため、使用環境は信頼できる隔離ネットワークに限られます。

## ビルド

すべての機能を導入する必要はありません。目的に合ったビルド構成から始められます。

単独ビルドでは標準の Bulk 構成と軽量構成のどちらでも [CMake SDK](docs/packaging.ko.md) をインストールできます。`inference` プリセットの場合は `cmake --install build/inference --component sdk` で SDK を `build/inference/sdk` にインストールします。ソースから組み込む場合は、アプリケーションの `axon/` にリポジトリを配置し、上の例の `find_package` を次の 2 行に置き換えます。[統合ヘッダー](include/axon/axon.hpp) から有効なモジュールを利用できます。

```cmake
set(AXON_WITH_BULK OFF)
add_subdirectory(axon)
```

| CMake オプション | 既定値 | 機能 |
|---|---|---|
| `AXON_CPU_TARGET` | `PORTABLE` | 複数機種向けの基本命令セット。対象機でビルドする場合のみ `NATIVE` を選択可能 |
| `AXON_WITH_RUNTIME_C` | `ON` | C ランタイムと配列のブリッジ。`axon::runtime_c` を個別にリンク |
| `AXON_WITH_PYTHON` | `OFF` | CPython 拡張モジュールによる NumPy バッファの利用 |
| `AXON_WITH_TBB`, `AXON_WITH_OPENBLAS`, `AXON_WITH_ONEMKL` | `AUTO` | 利用可能なバッチ並列処理・数値計算モジュールの自動検出 |
| `AXON_WITH_ARMV6_TILES` | `OFF` | ARMv6 向けの連続した正方行列用タイル積 (16³, 32³, 64³) |
| `AXON_WITH_AVX512` | `ON` | x86-64 で AVX-512F 行列積カーネルと調整候補を組み込む |
| `AXON_WITH_CUDA` | `OFF` | [CUDA ドライバー、cuBLAS、cuFFT](docs/cuda-engine.ko.md) |
| `AXON_WITH_CUDA_OPS` | `OFF` | CUDA ビルドで NVRTC を使い、[行演算、バッチ行列積、テンソル変換](include/axon/abi/operators.h)をコンパイル |
| `AXON_WITH_INFERENCE` | `OFF` | [静的 FP32 推論 SDK と CLI](docs/inference.md)。CUDA 版では `AXON_WITH_CUDA` と `AXON_WITH_CUDA_OPS` も有効化 |
| `AXON_WITH_TENSORRT` | `OFF` | [TensorRT 10.4 以降の 10.x](docs/inference-tensorrt.ko.md)。CUDA 版の推論 SDK が必要。SM70 は 10.4 のみ |
| `AXON_WITH_PCIE` | `OFF` | 64 ビット Linux 用の実験的な CUDA 転送スロット。`AXON_WITH_GDRCOPY` と `AXON_WITH_CUDA_BATCH_COPY` は別途指定 |
| `AXON_WITH_HETEROGENEOUS` | `OFF` | `axon::heterogeneous` による行分割とメモリ常駐。GPU を使う分割アテンションには CUDA と CUDA_OPS が必要 |
| `AXON_WITH_ADAPTIVE` | `OFF` | C++ の[ワークロードイベント](docs/adaptive-events.ko.md)。[CUPTI](docs/adaptive-activity.ko.md) は `AXON_ADAPTIVE_WITH_CUPTI` で別途有効化 |
| `AXON_WITH_FABRIC` | `OFF` | `axon::fabric` による分散実行計画。Peer/Server の転送には Bulk が必要。`AXON_FABRIC_WITH_UCX` と `AXON_FABRIC_WITH_NCCL` を選択可能 |
| `AXON_WITH_LOCAL`, `AXON_WITH_SHM_SLOTS` | `OFF` | ローカルワーカーと共有スロットを個別に有効化。共有スロットには `axon::shm_slots` を別途リンク |
| `AXON_WITH_BULK` | `ON` | gRPC、Protobuf、yaml-cpp を使った通信と [YAML によるランタイム設定](runtime.example.yaml) |
| `AXON_WITH_MDNS` | 環境依存 | Bulk で `avahi-core` を検出すると既定で有効 |
| `AXON_WITH_RDMA` | `OFF` | Bulk で rdma-core の rsockets を使用 |
| `AXON_WITH_DB` | `OFF` | 独自ドライバー向けの共通 DB モジュール |
| `AXON_WITH_POSTGRESQL`, `AXON_WITH_SQLITE` | `OFF` | PostgreSQL と SQLite のドライバーを個別に有効化 |
| `AXON_WITH_MYSQL`, `AXON_WITH_DUCKDB`, `AXON_WITH_ODBC`, `AXON_WITH_ADBC` | `OFF` | MySQL・MariaDB、DuckDB、ODBC、Arrow ADBC との連携 |

`AXON_WITH_ADAPTIVE` または `AXON_WITH_FABRIC` を有効にすると、`AXON_WITH_HETEROGENEOUS` も有効になります。Python の CPU 実行を計測する機能は、これらの C++ オプションを指定しなくても wheel から利用できます。CUDA 用の Python 拡張モジュールを使うには、[CMake で Python と CUDA を両方有効にします](docs/python.ko.md#빌드와-설치)。

OpenBLAS モジュールには専用の PIC 静的ライブラリ `libaxon_ob_openblas.a` が必要です。oneMKL は Linux x86-64 に対応しています。検出条件は[数値計算モジュールの設定](cmake/NumericProviders.cmake)で確認できます。

C では `AXON_RUNTIME_OPTIONS_INIT` でオプションを初期化し、`axon_runtime_create` と `axon_runtime_destroy` を使います。既存の[バージョン付き ABI シンボル](include/axon/abi/runtime.h)も引き続き利用できます。

## テスト済みハードウェア

実際に確認した機器と機能を公開しています。お使いの機器に近い計測結果を探す際に役立ちます。

各行に、リンク先の記録で動作を確認した機器と機能を示します。ビルドやドライバーが変わった場合は、使用する環境で改めて検証する必要があります。

| ハードウェア | 実行環境 | テスト範囲 |
|---|---|---|
| [Raspberry Pi Zero W Rev 1.1](benchmarks/devices/INDEX.md) | ARMv6 · Raspberry Pi OS 13 | 固定プール、ローカルワーカー、行列積、Python RFFT、温度センサー |
| [Intel Xeon E5-2696 v4](benchmarks/runtime.ko.md) | KVM ゲスト · x86-64 Linux | フレームプール、キャリブレーションキャッシュ、[Python の実行計画と CPU グラフ](benchmarks/adaptive-execution-20261228/README.ko.md) |
| [Intel Xeon E5-2696 v4](benchmarks/rt-scaling/INDEX.md) | KVM ゲスト · Debian 13 PREEMPT_RT | 1～4 個のワーカーで行列ベクトル積と行列積を 1 ms 周期で実行 |
| [Intel Xeon w3-2423](benchmarks/performance-20261227/xeon/counter-summary.csv) | Linux · x86-64 | AVX2・AVX-512、CPU と L1D のカウンター |
| [NVIDIA DGX Spark · GB10](benchmarks/execution/dgx-spark-gb10/) | Linux · AArch64 · CUDA | NEON、CUDA グラフ、[統合メモリ環境での転送](benchmarks/pcie-20261228/README.md)、[協調計算](benchmarks/heterogeneous-20261228/README.md) |
| [NVIDIA Tesla V100-SXM2-16GB](benchmarks/execution/xeon-e5-2696-v4-kvm-v100/) | Linux · CUDA 12.6 | ページロックメモリ、GPU 常駐配列、cuBLAS、グラフ再生 |
| [NVIDIA GeForce RTX 2080 Ti](benchmarks/execution/xeon-e5-2696-v4-kvm-2080ti/) | KVM · Linux · CUDA | デバイス配列、ページロックとメモリマッピング、グラフ実行、行分割 |
| [NVIDIA RTX A4000 × 2 · RTX PRO 4000 Blackwell](benchmarks/python-fleet-20261227/) | Linux · CUDA | GPU ごとの Python 連携、[一部のデバイスでの GDRCopy](benchmarks/pcie-20261228/README.md)、[Fabric と NCCL](benchmarks/fabric-20261228/README.md) |

[QEMU での機能テスト](benchmarks/runtime.ko.md)では、Arm Cortex-A7・Cortex-A53 と x86 の `Nehalem`・`max` モデルで、対応命令の検出と実行カーネルの選択を確認しました。実機の性能は別途測定する必要があります。

## プロファイル

自分のワークロードに合った経路を測定し、検証済みの設定を再利用できます。

**測定と適用は別の手順です。** `benchmarks/` には機器ごとの測定記録があり、`profiles/` にはレビュー手順があります。現在のリポジトリには、標準配布用のポリシー JSON はありません。ファイルを指定しなくても既定の実行経路を利用できます。

| 種類 | 用途 | 設定項目または保存先 |
|---|---|---|
| 実行プロファイル | ランタイムが実装を選ぶ基準を指定 | `RuntimeOptions.profile` または [`runtime.profile`](runtime.example.yaml) |
| キャリブレーションキャッシュ | 同じ機器・処理条件で CPU の調整値を再利用 | `<cache-dir>/axon-<キーのチェックサム>.profile` |
| [DB キャリブレーションキャッシュ](docs/database.ko.md) | SQLite と PostgreSQL のバッチサイズ、PostgreSQL のパイプライン設定を選択 | `<cache-dir>/axon-db-<key>.profile` |
| [デバイス](docs/device-profiles.ko.md) | 行列サイズ別に直接実行・固定プール・ワーカーを比較 | `benchmarks/devices/<target>/<UTC>.json` |
| [CPU アプリケーションポリシー](docs/adaptive-execution.ko.md) | 呼び出し回数と開始時の状態ごとに検証した、固定バッファでの行列積の実行経路 | `<private-dir>/<storage-key>.json` · `adaptive.Profiles` |
| [GPU 演算ポリシー](docs/gpu-admission.ko.md) | デバイスとビルドに合う演算を選択 | `AXON_GPU_PROFILE` または `AXON_GPU_PROFILE_DIR/<device_key>.json` |
| [ホスト転送ポリシー](docs/host-transfer.ko.md) | CUDA スロットの転送方法を選択 | `~/.local/share/axon/gpu/transfers/installed/<device_key>.json` または `AXON_TRANSFER_PROFILE_DIR` |
| [Python](docs/python.ko.md#python-프로파일) | 形状と呼び出し回数ごとの実行経路を記録 | `benchmarks/python/<target>/<UTC>.json` |
| [CPU パネル](benchmarks/panels/) | 固定行列のタイルサイズ、行間隔、先読み距離を比較 | `benchmarks/panels/<target>/<YYYYMMDD>-<fingerprint>.json` |
| [CUDA グラフ](benchmarks/execution/) | 段階実行・連続実行・再生を比較 | `benchmarks/execution/<target>/<UTC>.json` |
| 機器別 RT プロファイル | Linux PREEMPT_RT でワーカー数ごとの周期処理の特性を記録 | `benchmarks/rt-scaling/<target>/<UTC 時刻>.json` |

[機器別プロファイル一覧](benchmarks/PROFILES.md)から元の JSON を参照できます。測定ファイルを追加しても実行設定は変わりません。複数回の起動で検証した設定の登録手順は、[デバイス](profiles/devices/)、[CPU パネル](profiles/panels/)、[Python](profiles/python/)、[CUDA グラフ](profiles/execution/)の各ページで確認できます。

SDK と wheel には測定データを含めません。[測定データの ZIP の作成と検証](docs/benchmark-archive.ko.md)も参考になります。

```bash
python3 tools/profile_catalog.py
python3 tools/profile_catalog.py --kind panel --json
python3 tools/profile_catalog.py --kind device --target raspberry-pi-zero-w --json
```

### アプリケーションでのプロファイルの利用

普段の処理を観測し、改善が確認できた候補だけを適用する方法を試せます。

既存の [Python 実行ポリシー](profiles/python/)は `AXON_PYTHON_PROFILE` で指定します。次の例では、別途用意した[アプリケーションポリシー](docs/adaptive-execution.ko.md)に従って、固定バッファで実行する CPU 行列積を準備します。ディレクトリが空の場合は既定の経路で実行します。

```python
from pathlib import Path
import axon
import axon_adaptive as adaptive
import numpy as np

root = Path.home() / ".local" / "share" / "axon" / "sensor"
root.mkdir(mode=0o700, parents=True, exist_ok=True)
rt = axon.Runtime(profile=adaptive.Profiles(root, app="sensor"), device="cpu")
w = np.ones((512, 16), dtype=np.float32)
w.flags.writeable = False
x = np.ones((16, 1), dtype=w.dtype)
out = np.empty((512, 1), dtype=w.dtype)
plan = rt.prepare_matmul(w, x, out, expected_calls=512)
print(rt.adaptive_status, rt.last_selection["reason"])
watch = adaptive.observe_plan(plan, sample_every=32, capacity=32)
for i in range(512):
    x.fill(i)
    watch.execute()
seen, dropped, lines = watch.finish()
print(seen, dropped, len(lines.splitlines()))  # 512 0 16
plan.execute()
```

1. **計測** — [`adaptive.observe_plan`](docs/adaptive-workload.ko.md) は指定した計画だけを計測します。上の例では 512 回の呼び出しを 32 回に 1 回の割合で記録し、記録は 16 件、取りこぼしは 0 件です。`finish()` の後は元の `plan.execute()` を使います。
2. **検証と保存** — [`assess_total` と `publish_total`](docs/adaptive-total.ko.md) では、準備の開始から最後の結果を使い終えるまでの実測値を使います。独立した検証用データを 6 組以上用意し、各組で総時間が短縮され、p99 が悪化しないことを確認します。各組の総時間の比率は、中央値が 0.9 以下であることが条件です。計算結果の正しさ、サンプル数、メモリ上限も確認します。
3. **適用と復元** — Runtime の作成時にユーザー専用ディレクトリから最大 128 件を読み込みます。ファイルの変更後や `rollback_total` の実行後は `rt.reload_adaptive()` を呼び出し、実行計画を準備し直します。実行中の計画は変更されません。期限切れ、破損、条件の不一致がある場合は既定の経路を使います。

### デバイスプロファイルの作成

新しい機器でも、計測結果を残しておくと実行方法を比較しやすくなります。

`target` にはボードと OS を識別できる名前を指定できます。`--raw` は各リクエストの時間を保存します。ARMv6 用のビルドでは `-DAXON_WITH_ARMV6_TILES=ON` も指定できます。

```bash
cmake -S . -B build-board -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_LOCAL=ON
cmake --build build-board --target axon_profile axon_device_bench --parallel 2
target=board-a
root=benchmarks/devices
file="$root/$target/$(date -u +%Y%m%dT%H%M%SZ).json"
python3 tools/device_profile.py run build-board "$file" --target "$target" \
  --side 32 --precision 32 --modes direct fixed worker --depths 1 4 --queues 1 8 --raw
python3 tools/device_profile.py check "$file"
python3 tools/device_profile.py index "$root"
python3 tools/profile_catalog.py --write-index
python3 tools/profile_catalog.py --check-index
```

### 実行環境に応じた自動設定

`Runtime::initialize()` は利用可能な CPU、対応命令、メモリ上限、処理の設定を読み取って実行計画を作成します。[`axon_profile`](tools/profile.cpp) の `--profile` と C++ の `axon::Profile` では、同じ名前を使用します。

| 値 | 選択基準 |
|---|---|
| `balanced` | 既定値です。実行時間の中央値と 95 パーセンタイルの両方を考慮します。 |
| `embedded` | 実行時間の中央値が下がり、95 パーセンタイルが増えない実装を優先します。 |
| `latency` | 時間のかかる呼び出しの遅延を抑えることを優先します。 |
| `throughput` | 繰り返し処理のスループットを優先し、独立したタスクの並列実行を許可します。 |

### キャリブレーションキャッシュの作成

繰り返し起動するプログラムでは、検証済みの調整値を再利用できます。

`--inspect` は機器情報の表示のみを行います。次の例では 64×256 の行列ベクトル積と 1,024 点の実数 FFT のカーネルを調整します。キャッシュディレクトリは実行ユーザーだけがアクセスできるようにします。

```bash
cache_dir="$HOME/.cache/axon"
mkdir -p -m 700 "$cache_dir"
./build/axon_profile --profile embedded --cache-dir "$cache_dir" \
  --tune-kernels --numeric matmul,f32,auto,64,1,256 --numeric rfft,f32,auto,1024
```

`--cache-only` では検証済みの値を使い、一時領域を必要とする候補が選ばれる可能性がある場合に限ってその領域を確保します。

初回の保存時には `cache=written` と表示されます。同じビルド、機器、処理設定で再実行し、キャッシュを読み込むと `cache=hit` と表示されます。`--retune` は調整値を再計算し、`--cache-only` は一致するキャッシュがない場合に調整を省略します。

C++ では初期化前に `RuntimeOptions.cache_directory` にパスを設定します。空のままならファイルに保存しません。

### DB キャリブレーションキャッシュの作成

一時データベースを使って、バッチサイズの違いを比較できます。

<details>
<summary>SQLite でバッチサイズを選ぶ</summary>

SQLite 3.37 以上の開発用ファイルを用意すると、[`axon_db_profile`](tools/db_profile.cpp) で一時ファイルを使ってバッチサイズを比較できます。結果を JSON で出力し、一時データベースを削除します。

```bash
cmake -S . -B build-sqlite -DCMAKE_BUILD_TYPE=Release \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_SQLITE=ON -DBUILD_TESTING=OFF
cmake --build build-sqlite --parallel 2 --target axon_db_profile
cache_dir="$HOME/.cache/axon"
mkdir -p -m 700 "$cache_dir"
./build-sqlite/axon_db_profile --driver sqlite --profile embedded --cache-dir "$cache_dir"
```

アプリケーションの初期化時に同じ条件のキーで [`load_batch_profile()` と `configure_batch()`](include/axon/db/profile.hpp) を呼び出します。`configure_batch()` は PostgreSQL のパイプラインの上限を設定します。アプリケーション側で推奨行数 `rows` を基に書き込みをまとめます。`rows=0` は条件を満たす候補がないことを示します。[PostgreSQL のプロファイル作成手順](docs/database.ko.md#db-프로파일-만들기)

</details>

### 機器別 RT プロファイルの作成

周期処理では平均速度だけでなく、遅延やデッドライン超過も観測できます。

<details>
<summary>PREEMPT_RT でワーカー数と CPU 配置を記録する</summary>

[`tools/rt_scaling.py`](tools/rt_scaling.py) は 1 ms ごとに行列ベクトル積を計算するワーカーの数を変えながら、遅延時間、デッドライン超過回数、CPU 使用率を記録します。機器情報、カーネルのバージョン、CPU の割り当ても同じ JSON ファイルに保存します。機器別の記録用ファイルのため、ランタイムは自動で読み込みません。

対象の機器には Python 3、PREEMPT_RT カーネル、`SCHED_FIFO` の設定権限、メモリのロック権限が必要です。先ほどのビルドに周期実行ツールを追加し、`axon_rt_profile` が出力する `allowed_cpus` で利用可能な論理 CPU 番号を確認します。

```bash
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build --parallel 2 --target axon_periodic_bench axon_rt_profile axon_profile
./build/axon_rt_profile
```

`target` には機器と OS を識別する名前を 1～80 文字で指定します。使用できる文字は半角の英小文字、数字、ハイフンで、先頭は英小文字または数字にします。既定では、ワーカー数が 1 から `--cpus` に列挙した論理 CPU 数までの各構成を記録します。特定のワーカー数だけを記録するには、`--counts 1,2,4` のように指定します。

```bash
target=board-a-debian-rt
root=benchmarks/rt-scaling
file="$root/$target/$(date -u +%Y%m%dT%H%M%SZ).json"
python3 tools/rt_scaling.py run build "$file" --target "$target" --cpus 0,1,2,3
python3 tools/rt_scaling.py check "$file"
python3 tools/rt_scaling.py index "$root"
python3 tools/profile_catalog.py --write-index
```

新しい機器のディレクトリは自動で作成されます。同じ機器で再度収集する際は、新しい UTC 時刻をファイル名に使います。生成した JSON と更新した [`INDEX.md`](benchmarks/rt-scaling/INDEX.md) を一緒に Git に登録します。

</details>

## 関連資料

AXON を使った皆様のプロジェクトをぜひ教えてください。問題報告、改善案、再現可能な計測結果やコントリビューションを歓迎します。

[CPU と CUDA のカーネル選択](docs/isa-qualification.ko.md)と[データベースの比較試験](benchmarks/db/isa/README.md)を韓国語で公開しています。

[コントリビューションガイド](CONTRIBUTING.md) · [ライセンス](LICENSE) · [Python の入出力](docs/python.ko.md) · [プロファイル一覧](benchmarks/PROFILES.md) · [測定データと再現手順](benchmarks/adaptive-execution-20261228/README.ko.md)
