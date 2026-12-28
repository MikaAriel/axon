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
  <strong>AXON</strong> は Linux ボードとサーバーで周期的な処理を実行する C++23 フレームワークです。入出力バッファと計算プランを一度準備し、各周期で入力値を更新して同じプランを実行します。GPU、通信、データベースは必要なモジュールだけをビルドできます。
  Python からは NumPy 配列を AXON に渡し、複数行を 1 回の呼び出しで処理できます。
</p>

<p align="center">
  <a href="#クイックスタート">クイックスタート</a> ·
  <a href="#python-と-numpy-の連携">Python</a> ·
  <a href="#ライブラリの構成">ライブラリの構成</a> ·
  <a href="#データベース">データベース</a> ·
  <a href="#ビルド">ビルド</a> ·
  <a href="#テスト済みハードウェア">テスト済みハードウェア</a> ·
  <a href="#プロファイル">プロファイル</a> ·
  <a href="#機器別-rt-プロファイルの作成">RT プロファイルの作成</a>
</p>

<p align="center">
  <a href="#バッファとオブジェクトの事前確保"><img src="docs/assets/readme/memory.svg" width="23%" alt="Memory · バッファとオブジェクトプール"></a>
  <a href="docs/arrays.ko.md"><img src="docs/assets/readme/compute.svg" width="23%" alt="Compute · 共通の配列 API と計算グラフ"></a>
  <a href="docs/rt-slots.ko.md"><img src="docs/assets/readme/realtime.svg" width="23%" alt="Realtime · 固定スロットと CPU の分離"></a>
  <a href="#転送経路"><img src="docs/assets/readme/transport.svg" width="23%" alt="Transport · 転送経路"></a>
</p>

## クイックスタート

Linux 上で CMake 3.20 以上と C++23 対応のコンパイラおよび標準ライブラリを使用します。AXON リポジトリのルートで次のコマンドを実行すると、gRPC を使わずに CPU 用 SDK を `build/sdk` にインストールし、利用可能な CPU と命令セットを表示します。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DAXON_WITH_BULK=OFF -DBUILD_TESTING=OFF -DCMAKE_INSTALL_LIBDIR=lib
cmake --build build --parallel 2
cmake --install build --prefix "$PWD/build/sdk"
./build/sdk/bin/axon_profile --inspect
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
    axon::Runtime runtime({.profile = axon::Profile::embedded, .numeric_only = true});
    runtime.initialize();

    const float a[]{1, 2, 3, 4, 5, 6}, x[]{1, 2, 3};
    float y[2]{};
    const axon::math::MatrixView<float> matrix{a, 2, 3};
    auto plan = runtime.prepare_gemv(matrix, x, y);
    if (plan.execute(matrix, x, y) != AXON_OK) return 1;
    std::printf("%g %g\n", y[0], y[1]);
}
```

リポジトリのルートでビルドして実行すると `14 32` と表示されます。

```bash
cmake -S build/example -B build/demo -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/sdk"
cmake --build build/demo --parallel 2
./build/demo/axon_demo
```

行列のサイズとメモリ配置が同じなら `plan` を再利用できます。`numeric_only` は整数演算の調整と oneTBB の初期化を省きます。バッチを並列実行する場合はこの指定を外してください。

## Python と NumPy の連携

Python で処理の流れを制御し、AXON の CPython 拡張モジュールで NumPy 配列を処理します。例えば、256 個のセンサーからそれぞれ 3 つの測定値を受け取り、同じ重みを適用する場合は行列全体を一度に渡します。AXON は入力を直接読み、指定した出力配列に結果を書き込みます。

Linux で内蔵 CPU カーネルを使う場合は、AXON のソースルートで [Python パッケージ](docs/install-python.ko.md)をインストールします。CPython 3.10 以上、対応する開発用ヘッダー、C++23 コンパイラーが必要です。NumPy 2.x もインストールされます。

```bash
python3 -m venv .venv
. .venv/bin/activate
CMAKE_BUILD_PARALLEL_LEVEL=2 python -m pip install .
```

CUDA や外部 BLAS を使う場合は [CMake ビルド](docs/python.ko.md#빌드와-설치)で必要なモジュールを有効にします。

```python
import axon
import numpy as np

a = np.arange(1, 769, dtype=np.float32).reshape(256, 3)
x = np.empty(3, dtype=np.float32)
pool = axon.BufferPool(block_bytes=1024, slots=1)
out = pool.empty(256)
plan = axon.prepare_matmul(a, x, out=out)

for weights in ((1, 2, 3), (3, 2, 1)):
    x[:] = weights
    plan.execute()
    print(out[:2].tolist())  # [14.0, 32.0], [10.0, 28.0]
```

1 回の計算には `axon.matmul(a, x, out=out)` を使います。繰り返し処理では `prepare_matmul` がカーネルを選択し、配列を保持します。同じ配列の値を更新して `execute()` を呼びます。選択結果は `plan.provider` と `plan.kernel` で確認できます。

複数の行列は 3 次元配列にまとめて渡せます。次の例では先ほどの `out` を FFT の入力として再利用します。グラフは両方の計画のバッファを確認し、GIL を一度だけ解放して順に実行します。

```python
fft = axon.prepare_fft(out, op="rfft")
graph = axon.graph([plan, fft])
spectrum = graph.execute()
print(spectrum.shape)  # (129,)
```

C 順序で連続した `float32` または `float64` の CPU 配列を使い、出力は入力と重ならないようにします。実行中は入力の変更や出力へのアクセスを避けてください。実行計画とすべてのビューが参照を解放すると、ブロックがプールに戻ります。

### 固定行列の再利用

同じ重みを繰り返し使う場合は、`rt.constant(B)` で現在の値を一度コピーします。元の行列の変更を毎回反映する場合は、`B` を直接渡します。

```python
import axon
import numpy as np

A = np.ones((128, 128), dtype=np.float64)
B = np.eye(128, dtype=A.dtype)

rt = axon.Runtime()
w = rt.constant(B)
plan = rt.prepare_matmul(A, w, expected_calls=10000)
result = plan.execute()
print(rt.last_selection)
```

`expected_calls` は予想実行回数です。`execute()` は呼び出すたびに 1 回計算します。選択された実行経路とその理由は `rt.last_selection` で確認できます。

`Runtime` の既定値は `policy="auto"` です。`"latency"`、`"throughput"`、`"realtime"` も選べます。`memory_limit="64MiB"` は AXON が管理するホストメモリの上限です。`deadline_us=1000` を指定すると、実行後に経過時間を確認します。指定時間以上かかった場合は、出力を書き込んだ後に `TimeoutError` が発生します。

[実行方法の自動選択（韓国語）](docs/automatic-runtime.ko.md) · [C++ の実行ポリシー（韓国語）](docs/runtime-policy.ko.md)

[信号処理の例](docs/python.ko.md#행렬곱에서-실수-fft로-연결하기)では中間配列とスペクトルをプールから確保します。[センサーの例](docs/sensor.ko.md)では直近の温度データから周波数ごとの振幅を計算します。

小さな行列積とリアルタイム処理には内蔵カーネルを使います。AVX2 と FMA に対応した CPU で M・N・K がすべて 256 以上、実行予定が 20 回以上の通常の密行列積では、利用可能な BLAS を優先し、使えない場合は内蔵カーネルを使います。`Runtime(calibrate=True)` でプロバイダーを比較できます。`rt.prepare_chain` は連続した行列積の中間バッファを再利用します。[固定ホストメモリと GPU 常駐配列](docs/python-device.ko.md)は `rt.cuda` で確保します。

検証した [Python 実行ポリシー](profiles/python/)のパスを `AXON_PYTHON_PROFILE` に指定します。

[使い方とバッファの寿命（韓国語）](docs/python.ko.md) · [NumPy・ctypes との性能比較](tools/benchmark_python.py)

### 複数の行列積をまとめて準備する

`prepare` は左から順に計算する 2 次元行列の積を一つの実行計画にまとめます。`constants=(1,)` は第 2 引数の値を準備時にコピーします。省略すると毎回両方の入力を渡します。既定のデバイスは CPU です。CUDA ビルドで `device="auto"` を指定すると、予定呼び出し回数と準備予算に応じて CPU と GPU を比較します。出力配列は再利用されます。結果を別々に保存するには `out=` を指定します。

```python
import axon
import numpy as np

X = np.ones((128, 128), dtype=np.float32)
W = np.eye(128, dtype=X.dtype)
rt = axon.Runtime(device="auto")
plan = rt.prepare(lambda x, w: (x @ w) @ w, X, W,
                  constants=(1,), expected_calls=1000)
result = plan(X)
print(plan.selection["device"])
```

## ライブラリの構成

| モジュール | 主な API | 機能 |
|---|---|---|
| [ランタイム](include/axon/runtime.hpp) | `Runtime`, `RuntimeResources` | CPU の対応命令とリソース上限の確認、計算カーネルの選択、ワーカーとメモリ予算の管理 |
| [メモリ](include/axon/memory.hpp) | `Pool`, `Arena`, `Frame` | サイズ別のブロック事前確保、オブジェクトとフレームの再利用、スレッド間での一括返却 |
| [数値計算](include/axon/numeric.hpp) | `NumericPlan`, `NumericBatchPlan` | 行列ベクトル積と行列積（組み込み SIMD カーネル、OpenBLAS、oneMKL）、実数・複素数の FFT と逆変換（組み込みカーネル、oneMKL） |
| [配列と計算グラフ](docs/arrays.ko.md) | `ArrayContext`, `ArrayPlan` | CPU・CUDA 配列の管理、ページロックされたホストメモリと GPU メモリの確保、演算間での中間バッファの再利用 |
| [リアルタイム処理](docs/rt-slots.ko.md) | `PeriodicTimer`, `SlotWorker` | 周期実行、固定スロットを使ったタスクの投入と結果の回収、CPU の固定、メモリのロック |
| [ローカル通信](docs/local-pipeline.ko.md) | `LocalPeer`, `SlotHub` | プロセス内のワーカーとメッセージキュー、プロセス間で共有するメモリスロット |
| [ネットワーク](include/axon/net.hpp) | `Peer`, `Server` | Unix ドメインソケット、共有メモリ、相互 TLS 認証による gRPC 通信、mDNS によるサービス探索、オプションの RDMA 転送 |
| [データベース](docs/database.ko.md) | `db::Pool`, `db::Statement`, `db::Worker` | 接続プール、トランザクション、プリペアドステートメント、バッチ書き込み、カーソル、固定スロットワーカー |
| [C インターフェース](include/axon/runtime.h) | `axon_runtime`, `axon_buffer_pool` | ランタイム、[メモリ](include/axon/memory.h)、[数値計算](include/axon/numeric.h)、[配列](include/axon/array.h)の C API |

### バッファとオブジェクトの事前確保

[`memory::Pool`](include/axon/memory/pool.hpp) のサイズクラスは `{ブロックサイズ（バイト）, 初期個数, 最大個数}` で指定します。`{1024, 8, 8}` は 1 KiB のブロックを最初に 8 個確保します。`{1024, 2, 8}` は 2 個から始めて最大 8 個まで増やします。8 個すべてが使用中の場合、`pool.try_acquire(1024)` はエラー `status::busy` を返します。

`embedded` は実行方針を指定します。ランタイムのフレームプールは既定で無効です。1 KiB のブロックを 8 個固定で確保するには `./build/axon_profile --memory-budget 8192 --frame-bytes 1024 --simultaneous 8 --pool-policy required` を指定します。

### スレッドごとのプールとリクエスト用の記憶領域

`Pool::local` ではプールを作成したスレッドだけがブロックを取得でき、他のスレッドから返却されたブロックをまとめて回収します。同じプールのフレームは `pool.release_frames(frames, 32)` で一括返却できます。[`Peer` の設定](bulk.example.yaml)では、`frame_pool` でフレームの格納領域、`queue_slots` でキューの容量、`request_slots` で応答待ちのリクエスト用スロット数を指定します。

完成したペイロードは `pool.copy_body(body)` でプールのブロックに 1 回だけコピーします。ヘッダーと本文が別々なら `peer.copy_body(prefix, body)` でまとめられます。一部だけを書き込む場合は `pool.try_frame(size, fill)` を使うと残りの領域はゼロのままです。

### バッチ実行とデバイスの選択

自動モードで oneTBB が利用できる場合、`Runtime::prepare_numeric_batch()` はジョブ数と予想されるアイドル時間を基に逐次実行と並列実行を比較します。`run_numeric_batch()` は調整時の待ち時間を挟まずに準備した計画を実行します。

`batch_capacity` と `batch_slots` で[出力の重複検査](docs/execution.ko.md)に必要な領域を事前に確保できます。連続した出力ブロックの順番が入れ替わった場合はビットマップを使い、間隔が不規則な場合はアドレス順に索引を並べて検査します。

`runtime.arrays()` は既定で入力のあるデバイスを使います。ホスト入力では `ArrayContext::tune()` で転送と同期を含めた CPU と CUDA の実行コストを比較できます。`copy_never` を有効にすると、AXON によるコピーが必要な計画を拒否します。

[C++ の `TuningCosts`](docs/tuning-costs.ko.md) または [Python の `tuning_costs`](docs/benchmark-python-total.ko.md) を渡すと、予想実行回数で準備・転送・再配置のコストを回収できる場合に限り、自動調整で新しい候補を探索します。

[Python の CUDA 実行計画](docs/gpu-policy.ko.md)では、固定重みのバッチ用に転送バッファーを事前に確保し、GPU 上の入力に転置した重みと列ごとのバイアスを適用できます。[GPU プロファイルの導入と復元](docs/gpu-admission.ko.md)では、デバイスとビルドごとに検証した実行規則を管理します。

### データベース

必要なドライバーを有効にすると `axon::db` を利用できます。`db::Pool` ごとにドライバーと接続先を 1 つずつ指定します。接続の取得、`:name` パラメーターのバインド、トランザクション、一括書き込みには共通 API を使い、SQL 構文は各データベースに従います。

- [`db::query_array()`](include/axon/db/array.hpp) は取得したデータをプールのブロックに書き込み、同じ領域を読み取り専用の FP64 配列として公開します。プールが枯渇すると行を読む前に `status::busy` を返します。
- [`db::Worker`](include/axon/db/worker.hpp) は専用スレッドで書き込みを行います。周期タスクでは `try_submit()` で固定スロットに投入し、`try_take()` でコミット結果を確認します。

### 転送経路

- mDNS の既定のサービスタイプは `_axon-bulk._tcp.local.` です。既存の環境と接続する場合は、両端の `discovery.service` に同じサービスタイプを指定します。
- `Runtime::network_config()` は独立したリクエストの数とリソースの上限に応じてチャネル数を決めます。`Peer::ask_ordered()` は同じキーのリクエストを同じチャネルに送り、送信順序を保ちます。
- mDNS でサービスの接続先やプロトコルの互換性に変更があった場合、既存の候補を取り下げて再探索します。送信済みのリクエストは元の接続で処理します。
- `rdma_pool` は受信サーバーで指定した数のブロックを予約します。RDMA のペイロードは平文で送信されるため、信頼できる隔離ネットワークで使用してください。

## ビルド

単独ビルドでは標準の Bulk 構成と軽量構成のどちらでも [CMake SDK](docs/packaging.ko.md) をインストールできます。SDK のみをインストールするには `cmake --install build --component sdk --prefix "$PWD/build/sdk"` を実行します。ソースから組み込む場合は、アプリケーションの `axon/` にリポジトリを配置し、上の例の `find_package` を次の 2 行に置き換えます。[統合ヘッダー](include/axon/axon.hpp) から有効なモジュールを利用できます。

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
| `AXON_WITH_CUDA_OPS` | `OFF` | CUDA ビルドで NVRTC を使い、[行演算とバッチ行列積の計 18 種](include/axon/abi/operators.h)をコンパイル |
| `AXON_WITH_LOCAL`, `AXON_WITH_SHM_SLOTS` | `OFF` | ローカルワーカーと共有スロットを個別に有効化。共有スロットには `axon::shm_slots` を別途リンク |
| `AXON_WITH_BULK` | `ON` | gRPC、Protobuf、yaml-cpp を使った通信と [YAML によるランタイム設定](runtime.example.yaml) |
| `AXON_WITH_MDNS` | 環境依存 | Bulk で `avahi-core` を検出すると既定で有効 |
| `AXON_WITH_RDMA` | `OFF` | Bulk で rdma-core の rsockets を使用 |
| `AXON_WITH_DB` | `OFF` | 独自ドライバー向けの共通 DB モジュール |
| `AXON_WITH_POSTGRESQL`, `AXON_WITH_SQLITE` | `OFF` | PostgreSQL と SQLite のドライバーを個別に有効化 |
| `AXON_WITH_MYSQL`, `AXON_WITH_DUCKDB`, `AXON_WITH_ODBC`, `AXON_WITH_ADBC` | `OFF` | MySQL・MariaDB、DuckDB、ODBC、Arrow ADBC との連携 |

OpenBLAS モジュールには専用の PIC 静的ライブラリ `libaxon_ob_openblas.a` が必要です。oneMKL は Linux x86-64 に対応しています。検出条件は[数値計算モジュールの設定](cmake/NumericProviders.cmake)で確認できます。

C では `AXON_RUNTIME_OPTIONS_INIT` でオプションを初期化し、`axon_runtime_create` と `axon_runtime_destroy` を使います。既存の[バージョン付き ABI シンボル](include/axon/abi/runtime.h)も引き続き利用できます。

## テスト済みハードウェア

| ハードウェア | 実行環境 | テスト範囲 |
|---|---|---|
| [Raspberry Pi Zero W Rev 1.1](benchmarks/devices/INDEX.md) | ARMv6 · Raspberry Pi OS 13 | 固定プール、ローカルワーカー、行列積、Python RFFT、温度センサー |
| [Intel Xeon E5-2696 v4](benchmarks/runtime.ko.md) | KVM ゲスト · x86-64 Linux | フレームプール、スレッド間通信、キャリブレーションキャッシュの再利用 |
| [Intel Xeon E5-2696 v4](benchmarks/rt-scaling/INDEX.md) | KVM ゲスト · Debian 13 PREEMPT_RT | 1～4 個のワーカーで行列ベクトル積と行列積を 1 ms 周期で実行 |
| [Intel Xeon w3-2423](benchmarks/performance-20261227/xeon/counter-summary.csv) | Linux · x86-64 | AVX2・AVX-512、CPU と L1D のカウンター |
| [NVIDIA DGX Spark · GB10](benchmarks/execution/dgx-spark-gb10/) | Linux · AArch64 · CUDA | NEON、NumPy 連携、CUDA グラフ |
| [NVIDIA Tesla V100-SXM2-16GB](benchmarks/execution/xeon-e5-2696-v4-kvm-v100/) | Linux · CUDA 12.6 | ページロックメモリ、GPU 常駐配列、cuBLAS、グラフ再生 |
| [NVIDIA GeForce RTX 2080 Ti](benchmarks/execution/xeon-e5-2696-v4-kvm-2080ti/) | KVM · Linux · CUDA | Python デバイス配列、転送、グラフ実行 |
| [NVIDIA RTX A4000 × 2 · RTX PRO 4000 Blackwell](benchmarks/python-fleet-20261227/) | Linux · CUDA | GPU ごとの Python 連携、バッファ再利用、グラフ実行 |

[QEMU での機能テスト](benchmarks/runtime.ko.md)では、Arm Cortex-A7・Cortex-A53 と x86 の `Nehalem`・`max` モデルで、対応命令の検出と実行カーネルの選択を確認しました。実機の性能は別途測定する必要があります。

## プロファイル

| 種類 | 用途 | 設定項目または保存先 |
|---|---|---|
| 実行プロファイル | ランタイムが実装を選ぶ基準を指定 | `RuntimeOptions.profile` または [`runtime.profile`](runtime.example.yaml) |
| キャリブレーションキャッシュ | 同じ機器・処理条件で CPU の調整値を再利用 | `<cache-dir>/axon-<キーのチェックサム>.profile` |
| [DB キャリブレーションキャッシュ](docs/database.ko.md) | SQLite と PostgreSQL のバッチサイズ、PostgreSQL のパイプライン設定を選択 | `<cache-dir>/axon-db-<key>.profile` |
| [デバイス](docs/device-profiles.ko.md) | 行列サイズ別に直接実行・固定プール・ワーカーを比較 | `benchmarks/devices/<target>/<UTC>.json` |
| [アプリの負荷](docs/adaptive-workload.ko.md) | 指定した実行計画を計測し、独立検証後に次の準備時に適用 | `<private-dir>/<workload-key>.json` |
| [Python](docs/python.ko.md#python-프로파일) | 形状と呼び出し回数ごとの実行経路を記録 | `benchmarks/python/<target>/<UTC>.json` |
| [CPU パネル](benchmarks/panels/) | 固定行列のタイルサイズ、行間隔、先読み距離を比較 | `benchmarks/panels/<target>/<YYYYMMDD>-<fingerprint>.json` |
| [CUDA グラフ](benchmarks/execution/) | 段階実行・連続実行・再生を比較 | `benchmarks/execution/<target>/<UTC>.json` |
| 機器別 RT プロファイル | Linux PREEMPT_RT でワーカー数ごとの周期処理の特性を記録 | `benchmarks/rt-scaling/<target>/<UTC 時刻>.json` |

[プロファイル一覧](benchmarks/PROFILES.md)から元の JSON を参照できます。記録を追加しても実行設定は変わりません。複数回の起動で検証した設定は[デバイス](profiles/devices/)、[CPU パネル](profiles/panels/)、[Python](profiles/python/)、[CUDA グラフ](profiles/execution/)ごとに管理します。

SDK と wheel には測定データを含めません。[測定データの ZIP の作成と検証](docs/benchmark-archive.ko.md)を参照してください。

```bash
python3 tools/profile_catalog.py
python3 tools/profile_catalog.py --kind panel --json
python3 tools/profile_catalog.py --kind device --target raspberry-pi-zero-w --json
```

### デバイスプロファイルの作成

`target` はボードと OS を識別できる名前に変更してください。`--raw` は各リクエストの時間を保存します。ARMv6 用のビルドでは `-DAXON_WITH_ARMV6_TILES=ON` も指定できます。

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

`--inspect` は機器情報の表示のみを行います。次の例では 64×256 の行列ベクトル積と 1,024 点の実数 FFT のカーネルを調整します。キャッシュディレクトリは実行ユーザーだけがアクセスできるようにします。

```bash
cache_dir="$HOME/.cache/axon"
mkdir -p -m 700 "$cache_dir"
./build/axon_profile --profile embedded --cache-dir "$cache_dir" \
  --tune-kernels --numeric matmul,f32,auto,64,1,256 --numeric rfft,f32,auto,1024
```

初回の保存時には `cache=written` と表示されます。同じビルド、機器、処理設定で再実行し、キャッシュを読み込むと `cache=hit` と表示されます。`--retune` は調整値を再計算し、`--cache-only` は一致するキャッシュがない場合に調整を省略します。

C++ では初期化前に `RuntimeOptions.cache_directory` にパスを設定します。空のままならファイルに保存しません。

### DB キャリブレーションキャッシュの作成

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

### 機器別 RT プロファイルの作成

[`tools/rt_scaling.py`](tools/rt_scaling.py) は 1 ms ごとに行列ベクトル積を計算するワーカーの数を変えながら、遅延時間、デッドライン超過回数、CPU 使用率を記録します。機器情報、カーネルのバージョン、CPU の割り当ても同じ JSON ファイルに保存します。機器別の記録用ファイルのため、ランタイムは自動で読み込みません。

対象の機器には Python 3、PREEMPT_RT カーネル、`SCHED_FIFO` の設定権限、メモリのロック権限が必要です。先ほどのビルドに周期実行ツールを追加し、`axon_rt_profile` が出力する `allowed_cpus` で利用可能な論理 CPU 番号を確認します。

```bash
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build --parallel 2 --target axon_periodic_bench axon_rt_profile axon_profile
./build/axon_rt_profile
```

`target` には機器と OS を識別する名前を 1～80 文字で指定します。使用できる文字は半角の英小文字、数字、ハイフンで、先頭は英小文字または数字にします。既定では、ワーカー数が 1 から `--cpus` に列挙した論理 CPU 数までの各構成を記録します。特定のワーカー数だけを記録するには、`--counts 1,2,4` のように指定します。

```bash
target=pi5-debian-rt
root=benchmarks/rt-scaling
file="$root/$target/$(date -u +%Y%m%dT%H%M%SZ).json"
python3 tools/rt_scaling.py run build "$file" --target "$target" --cpus 0,1,2,3
python3 tools/rt_scaling.py check "$file"
python3 tools/rt_scaling.py index "$root"
python3 tools/profile_catalog.py --write-index
```

新しい機器のディレクトリは自動で作成されます。同じ機器で再度収集する際は、新しい UTC 時刻をファイル名に使います。生成した JSON と更新した [`INDEX.md`](benchmarks/rt-scaling/INDEX.md) を一緒に Git に登録します。
