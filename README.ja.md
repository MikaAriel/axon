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
  <strong>AXON</strong> は、メモリプール、CPU・GPU での数値計算、リアルタイム処理、プロセス間通信を提供する Linux 向けの C++23 フレームワークです。
</p>

<p align="center">
  <a href="#ライブラリの構成">ライブラリの構成</a> ·
  <a href="#ビルド">ビルド</a> ·
  <a href="#プロファイル">プロファイル</a> ·
  <a href="#キャリブレーションキャッシュの作成">キャッシュの作成</a> ·
  <a href="#機器別-rt-プロファイルの作成">RT プロファイルの作成</a>
</p>

<p align="center">
  <a href="#バッファとオブジェクトの事前確保"><img src="docs/assets/readme/memory.svg" width="23%" alt="Memory · バッファとオブジェクトプール"></a>
  <a href="docs/arrays.ko.md"><img src="docs/assets/readme/compute.svg" width="23%" alt="Compute · 共通の配列 API と計算グラフ"></a>
  <a href="docs/rt-slots.ko.md"><img src="docs/assets/readme/realtime.svg" width="23%" alt="Realtime · 固定スロットと CPU の分離"></a>
  <a href="#転送経路"><img src="docs/assets/readme/transport.svg" width="23%" alt="Transport · 転送経路"></a>
</p>

## ライブラリの構成

| モジュール | 主な API | 機能 |
|---|---|---|
| [ランタイム](include/axon/runtime.hpp) | `Runtime`, `RuntimeResources` | CPU の対応命令とリソース上限の確認、計算カーネルの選択、ワーカーとメモリ予算の管理 |
| [メモリ](include/axon/memory.hpp) | `Pool`, `Arena`, `Frame` | サイズ別のブロック事前確保、オブジェクトとフレームの再利用、スレッド間での一括返却 |
| [数値計算](include/axon/numeric.hpp) | `NumericPlan` | 行列ベクトル積と行列積（組み込み SIMD カーネル、OpenBLAS、oneMKL）、実数・複素数の FFT と逆変換（組み込みカーネル、oneMKL） |
| [配列と計算グラフ](docs/arrays.ko.md) | `ArrayContext`, `ArrayPlan` | CPU・CUDA 配列の管理、ページロックされたホストメモリと GPU メモリの確保、演算間での中間バッファの再利用 |
| [リアルタイム処理](docs/rt-slots.ko.md) | `PeriodicTimer`, `SlotWorker` | 周期実行、固定スロットを使ったタスクの投入と結果の回収、CPU の固定、メモリのロック |
| [ローカル通信](docs/local-pipeline.ko.md) | `LocalPeer`, `SlotHub` | プロセス内のワーカーとメッセージキュー、プロセス間で共有するメモリスロット |
| [ネットワーク](include/axon/net.hpp) | `Peer`, `Server` | Unix ドメインソケット、共有メモリ、相互 TLS 認証による gRPC 通信、mDNS によるサービス探索、オプションの RDMA 転送 |
| [データベース](docs/database.ko.md) | `db::Pool`, `db::Statement`, `db::Worker` | 接続プール、トランザクション、プリペアドステートメント、バッチ書き込み、カーソル、固定スロットワーカー |
| [C インターフェース](include/axon/runtime.h) | `axon_runtime`, `axon_buffer_pool` | ランタイム、[メモリ](include/axon/memory.h)、[数値計算](include/axon/numeric.h)、[配列](include/axon/array.h)の C API |

### バッファとオブジェクトの事前確保

[`memory::Pool`](include/axon/memory/pool.hpp) のサイズクラスは `{ブロックサイズ（バイト）, 初期個数, 最大個数}` で指定します。`{1024, 8, 8}` は 1 KiB のブロックを最初に 8 個確保します。`{1024, 2, 8}` は 2 個から始めて最大 8 個まで増やします。8 個すべてが使用中の場合、`pool.try_acquire(1024)` はエラー `status::busy` を返します。

### スレッドごとのプールとリクエスト用の記憶領域

`Pool::local` ではプールを作成したスレッドだけがブロックを取得でき、他のスレッドから返却されたブロックをまとめて回収します。同じプールのフレームは `pool.release_frames(frames, 32)` で一括返却できます。[`Peer` の設定](bulk.example.yaml)では、`frame_pool` でフレームの格納領域、`queue_slots` でキューの容量、`request_slots` で応答待ちのリクエスト用スロット数を指定します。

### 転送経路

- mDNS の既定のサービスタイプは `_axon-bulk._tcp.local.` です。既存の環境と接続する場合は、両端の `discovery.service` に同じサービスタイプを指定します。
- `Runtime::network_config()` は独立したリクエストの数とリソースの上限に応じてチャネル数を決めます。`Peer::ask_ordered()` は同じキーのリクエストを同じチャネルに送り、送信順序を保ちます。
- mDNS でサービスの接続先やプロトコルの互換性に変更があった場合、既存の候補を取り下げて再探索します。送信済みのリクエストは元の接続で処理します。
- `rdma_pool` は受信サーバーで指定した数のブロックを予約します。RDMA のペイロードは平文で送信されるため、信頼できる隔離ネットワークで使用してください。

## ビルド

Linux 上で CMake 3.20 以上と C++23 対応コンパイラを使用します。AXON リポジトリのルートで次のコマンドを実行すると、CPU 用ランタイムとプロファイル作成ツールがビルドされます。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DAXON_WITH_BULK=OFF -DBUILD_TESTING=ON
cmake --build build --parallel 2 --target axon_profile axon_rt_profile
```

アプリケーションの `axon/` ディレクトリに AXON を配置し、[統合ヘッダー](include/axon/axon.hpp) `<axon/axon.hpp>` をインクルードします。親プロジェクトの `CMakeLists.txt` で、サービスのターゲットに AXON をリンクします。

```cmake
set(AXON_WITH_BULK OFF)
add_subdirectory(axon)
target_link_libraries(my_service PRIVATE axon::axon)
```

| CMake オプション | 既定値 | 機能 |
|---|---|---|
| `AXON_WITH_TBB`, `AXON_WITH_OPENBLAS`, `AXON_WITH_ONEMKL` | `AUTO` | 利用可能なバッチ並列処理・数値計算モジュールの自動検出 |
| `AXON_WITH_CUDA` | `OFF` | [CUDA ドライバー、cuBLAS、cuFFT](docs/cuda-engine.ko.md) |
| `AXON_WITH_LOCAL`, `AXON_WITH_SHM_SLOTS` | `OFF` | ローカルワーカーと共有スロットを個別に有効化 |
| `AXON_WITH_BULK` | `ON` | gRPC、Protobuf、yaml-cpp を使った通信と [YAML によるランタイム設定](runtime.example.yaml) |
| `AXON_WITH_RDMA` | `OFF` | Bulk で rdma-core の rsockets を使用 |
| `AXON_WITH_DB` | `OFF` | 独自ドライバー向けの共通 DB モジュール |
| `AXON_WITH_POSTGRESQL`, `AXON_WITH_SQLITE` | `OFF` | PostgreSQL と SQLite のドライバーを個別に有効化 |
| `AXON_WITH_MYSQL`, `AXON_WITH_DUCKDB`, `AXON_WITH_ODBC`, `AXON_WITH_ADBC` | `OFF` | MySQL・MariaDB、DuckDB、ODBC、Arrow ADBC との連携 |

## プロファイル

| 種類 | 用途 | 設定項目または保存先 |
|---|---|---|
| 実行プロファイル | ランタイムが実装を選ぶ基準を指定 | `RuntimeOptions.profile` または [`runtime.profile`](runtime.example.yaml) |
| キャリブレーションキャッシュ | 同じ機器・処理条件で CPU の調整値を再利用 | `<cache-dir>/axon-<キーのチェックサム>.profile` |
| [DB キャリブレーションキャッシュ](docs/database.ko.md) | SQLite・PostgreSQL のバッチサイズとパイプライン設定を選択 | `<cache-dir>/axon-db-<key>.profile` |
| 機器別 RT プロファイル | Linux PREEMPT_RT でワーカー数ごとの周期処理の特性を記録 | `benchmarks/rt-scaling/<target>/<UTC 時刻>.json` |

### 実行環境に応じた自動設定

`Runtime::initialize()` は利用可能な CPU、対応命令、メモリ上限、処理の設定を読み取って実行計画を作成します。[`axon_profile`](tools/profile.cpp) の `--profile` と C++ の `axon::Profile` では、同じ名前を使用します。

| 値 | 選択基準 |
|---|---|
| `balanced` | 既定値です。実行時間の中央値と 95 パーセンタイルの両方を考慮します。 |
| `embedded` | 実行時間の中央値が下がり、95 パーセンタイルが増えない実装を優先します。 |
| `latency` | 時間のかかる呼び出しの遅延を抑えることを優先します。 |
| `throughput` | 繰り返し処理のスループットを優先し、独立したタスクの並列実行を許可します。 |

### キャリブレーションキャッシュの作成

`--inspect` は利用可能な CPU の一覧、対応命令、キャッシュサイズ、NUMA 構成を標準出力に表示します。調整値を保存するには、専用ディレクトリを作成し、`--cache-dir` で指定します。

```bash
./build/axon_profile --inspect
cache_dir="$HOME/.cache/axon"
mkdir -p -m 700 "$cache_dir"
./build/axon_profile --profile embedded --cache-dir "$cache_dir"
```

初回の保存時には `cache=written` と表示されます。同じビルド、機器、処理設定で再実行し、キャッシュを読み込むと `cache=hit` と表示されます。`--retune` は調整値を再計算し、`--cache-only` は一致するキャッシュがない場合に調整を省略します。

次の C++ の例では、第 1 引数で受け取ったパスを `RuntimeOptions.cache_directory` に設定します。パスを指定しない場合、ランタイムは調整値をファイルに保存しません。

```cpp
#include <axon/axon.hpp>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    axon::Runtime runtime({
        .profile = axon::Profile::embedded,
        .cache_directory = argv[1]
    });
    runtime.initialize();
}
```

### 機器別 RT プロファイルの作成

[`tools/rt_scaling.py`](tools/rt_scaling.py) は 1 ms ごとに行列ベクトル積を計算するワーカーの数を変えながら、遅延時間、デッドライン超過回数、CPU 使用率を記録します。機器情報、カーネルのバージョン、CPU の割り当ても同じ JSON ファイルに保存します。機器別の記録用ファイルのため、ランタイムは自動で読み込みません。

対象の機器には Python 3、PREEMPT_RT カーネル、`SCHED_FIFO` の設定権限、メモリのロック権限が必要です。先ほどのビルドに周期実行ツールを追加し、`axon_rt_profile` が出力する `allowed_cpus` で利用可能な論理 CPU 番号を確認します。

```bash
cmake --build build --parallel 2 --target axon_periodic_bench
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
```

新しい機器のディレクトリは自動で作成されます。同じ機器で再度収集する際は、新しい UTC 時刻をファイル名に使います。生成した JSON と更新した [`INDEX.md`](benchmarks/rt-scaling/INDEX.md) を一緒に Git に登録します。
