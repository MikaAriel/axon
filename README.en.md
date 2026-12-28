<h1 align="center">
  <img src="docs/assets/readme/axon.jpg" width="100%" alt="AXON · Memory management, numerical computing and data transfer">
</h1>

<p align="center">
  <a href="README.md">한국어</a> · <strong>English</strong> · <a href="README.ja.md">日本語</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="#build"><img src="docs/assets/readme/cpp.svg" alt="C++23 build"></a>
  <a href="docs/embedded-runtime.ko.md"><img src="docs/assets/readme/linux.svg" alt="Linux setup and memory budgets"></a>
  <a href="docs/numeric-kernels.ko.md"><img src="docs/assets/readme/cpu.svg" alt="ARM and x86 numerical kernels"></a>
  <a href="include/axon/numeric.hpp"><img src="docs/assets/readme/blas.svg" alt="BLAS and FFT"></a>
  <a href="docs/cuda-engine.ko.md"><img src="docs/assets/readme/cuda.svg" alt="CUDA build"></a>
  <a href="include/axon/net.hpp"><img src="docs/assets/readme/grpc.svg" alt="gRPC and shared memory"></a>
</p>

<p align="center">
  <strong>AXON</strong> is a C++23 framework for recurring work on Linux boards and servers. Prepare buffers and a computation plan once, update the inputs each cycle and run the same plan. GPU, network and database modules are optional.
  Python applications can pass NumPy arrays to AXON and process many rows in a single call.
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#python-and-numpy">Python</a> ·
  <a href="#modules">Modules</a> ·
  <a href="#databases">Databases</a> ·
  <a href="#build">Build</a> ·
  <a href="#tested-hardware">Tested hardware</a> ·
  <a href="#profiles">Profiles</a> ·
  <a href="#create-an-rt-profile-for-a-device">Device RT profiles</a>
</p>

<p align="center">
  <a href="#preallocate-buffers-and-objects"><img src="docs/assets/readme/memory.svg" width="23%" alt="Memory · Buffer and object pools"></a>
  <a href="docs/arrays.ko.md"><img src="docs/assets/readme/compute.svg" width="23%" alt="Compute · Arrays and computation graphs"></a>
  <a href="docs/rt-slots.ko.md"><img src="docs/assets/readme/realtime.svg" width="23%" alt="Realtime · Fixed slots and CPU isolation"></a>
  <a href="#transport"><img src="docs/assets/readme/transport.svg" width="23%" alt="Transport · Communication paths"></a>
</p>

## Quick start

Use Linux, CMake 3.20 or later, and a C++23 compiler and standard library. From the AXON repository root, install the CPU SDK in `build/sdk` without gRPC and inspect the available CPUs and instruction sets.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DAXON_WITH_BULK=OFF -DBUILD_TESTING=OFF -DCMAKE_INSTALL_LIBDIR=lib
cmake --build build --parallel 2
cmake --install build --prefix "$PWD/build/sdk"
./build/sdk/bin/axon_profile --inspect
mkdir -p build/example
```

Link the installed SDK in `build/example/CMakeLists.txt`.

```cmake
cmake_minimum_required(VERSION 3.20)
project(axon_demo LANGUAGES CXX)
find_package(axon CONFIG REQUIRED)
add_executable(axon_demo main.cpp)
target_link_libraries(axon_demo PRIVATE axon::axon)
```

Save the following code in `build/example/main.cpp` to multiply a 2×3 matrix by a vector.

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

Build and run from the repository root. The program prints `14 32`.

```bash
cmake -S build/example -B build/demo -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/sdk"
cmake --build build/demo --parallel 2
./build/demo/axon_demo
```

Reuse `plan` for the same matrix dimensions and layout. `numeric_only` skips integer calibration and oneTBB initialization. Omit it for parallel batches.

## Python and NumPy

Python controls the workflow and AXON's CPython extension operates on NumPy arrays. For example, to apply the same weights to three readings from each of 256 sensors, pass the whole matrix in one call. AXON reads the inputs directly and writes into the output array you provide.

For the built-in CPU kernels on Linux, install the [Python package](docs/install-python.ko.md) from the AXON source root. Use CPython 3.10 or later with its development headers and a C++23 compiler. The package installs NumPy 2.x.

```bash
python3 -m venv .venv
. .venv/bin/activate
CMAKE_BUILD_PARALLEL_LEVEL=2 python -m pip install .
```

For CUDA or external BLAS providers, enable the required modules in a [CMake build](docs/python.ko.md#빌드와-설치).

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

Use `axon.matmul(a, x, out=out)` for a single product. For repeated work, `prepare_matmul` selects a kernel and retains the arrays. Update their contents in place and call `execute()`. Inspect `plan.provider` and `plan.kernel` to see the selection.

Use a 3D array for a stack of matrices. The following graph reuses `out` from the example as the FFT input. It checks the buffers of both plans, releases the GIL once and runs the plans in order.

```python
fft = axon.prepare_fft(out, op="rfft")
graph = axon.graph([plan, fft])
spectrum = graph.execute()
print(spectrum.shape)  # (129,)
```

Use C-contiguous `float32` or `float64` CPU arrays with an output that does not overlap the inputs. While a call is running, keep the inputs unchanged and avoid accessing the output. Pool blocks return when the plan and all array views release their references.

### Reuse a fixed matrix

Use `rt.constant(B)` to copy the current weights once. Pass `B` directly if each call should read its latest values.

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

`expected_calls` estimates how often you will use the plan. Each `execute()` computes one product. Inspect `rt.last_selection` to see which path AXON chose and why.

The `Runtime` policy defaults to `policy="auto"`. Other choices are `"latency"`, `"throughput"` and `"realtime"`. Set `memory_limit="64MiB"` to cap AXON-managed host memory. With `deadline_us=1000`, AXON checks elapsed time after execution. If it reaches or exceeds the deadline, AXON raises `TimeoutError` after writing the output.

[Automatic execution (Korean)](docs/automatic-runtime.ko.md) · [C++ runtime policies (Korean)](docs/runtime-policy.ko.md)

The [signal processing example](docs/python.ko.md#행렬곱에서-실수-fft로-연결하기) allocates the intermediate array and spectrum from a pool. The [sensor example](docs/sensor.ko.md) computes a spectrum from a sliding window of temperature readings.

Small products and real-time plans use built-in kernels. For a regular dense CPU product with M, N and K each at least 256 and at least 20 expected calls, AXON tries an installed BLAS on AVX2/FMA systems and falls back to the built-in kernel. Use `Runtime(calibrate=True)` to compare providers. `rt.prepare_chain` reuses temporary arrays across a CPU matrix chain. Use `rt.cuda` for [pinned host memory and device-resident arrays](docs/python-device.ko.md).

Set `AXON_PYTHON_PROFILE` to the path of a reviewed [Python policy](profiles/python/).

[Usage and buffer lifetime (Korean)](docs/python.ko.md) · [Compare against NumPy and ctypes](tools/benchmark_python.py)

### Prepare a chain of matrix products

`prepare` binds left-associated 2D matrix products as one plan. `constants=(1,)` snapshots the second argument. Omit it to pass both inputs on each call. CPU is the default. In a CUDA build, `device="auto"` compares CPU and GPU when the expected call count and preparation budget allow. The plan reuses the result array. Pass `out=` to retain separate results.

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

## Modules

| Module | Main APIs | Features |
|---|---|---|
| [Runtime](include/axon/runtime.hpp) | `Runtime`, `RuntimeResources` | Detect CPU features and resource limits, select kernels, and manage workers and memory budgets |
| [Memory](include/axon/memory.hpp) | `Pool`, `Arena`, `Frame` | Preallocate blocks by size class, reuse objects and frames, and batch returns across threads |
| [Numerical computing](include/axon/numeric.hpp) | `NumericPlan`, `NumericBatchPlan` | Matrix–vector and matrix–matrix products with AXON SIMD kernels, OpenBLAS or oneMKL. Forward and inverse real and complex FFTs with AXON or oneMKL |
| [Arrays and graphs](docs/arrays.ko.md) | `ArrayContext`, `ArrayPlan` | Manage CPU and CUDA arrays, allocate pinned host and GPU memory, and reuse intermediate buffers across operations |
| [Real-time tasks](docs/rt-slots.ko.md) | `PeriodicTimer`, `SlotWorker` | Schedule periodic work, submit jobs and collect results through fixed slots, pin threads to CPUs, and lock memory |
| [Local communication](docs/local-pipeline.ko.md) | `LocalPeer`, `SlotHub` | In-process workers and message queues, shared memory slots between processes |
| [Networking](include/axon/net.hpp) | `Peer`, `Server` | Unix domain sockets, shared memory, gRPC with mutual TLS, mDNS service discovery and optional RDMA |
| [Database](docs/database.ko.md) | `db::Pool`, `db::Statement`, `db::Worker` | Connection pooling, transactions, prepared statements, batch writes, cursors and fixed-slot workers |
| [C interface](include/axon/runtime.h) | `axon_runtime`, `axon_buffer_pool` | C APIs for the runtime, [memory](include/axon/memory.h), [numerical operations](include/axon/numeric.h) and [arrays](include/axon/array.h) |

### Preallocate buffers and objects

Each [`memory::Pool`](include/axon/memory/pool.hpp) size class takes `{block size in bytes, initial count, maximum count}`. Use `{1024, 8, 8}` to preallocate eight 1 KiB blocks or `{1024, 2, 8}` to start with two and grow to eight. When all eight blocks are in use, `pool.try_acquire(1024)` reports `status::busy`.

`embedded` selects a runtime policy. The runtime frame pool is disabled by default. Reserve eight fixed 1 KiB blocks with `./build/axon_profile --memory-budget 8192 --frame-bytes 1024 --simultaneous 8 --pool-policy required`.

### Thread-local pools and request storage

With `Pool::local`, only the creating thread can acquire blocks. It collects blocks returned by other threads in batches. Use `pool.release_frames(frames, 32)` to return multiple frames to the same pool.

In the [`Peer` configuration](bulk.example.yaml), `frame_pool` defines frame storage, `queue_slots` sets the queue capacity and `request_slots` reserves storage for requests awaiting a response.

Use `pool.copy_body(body)` to copy a complete payload into a pool block once. Use `peer.copy_body(prefix, body)` for a separate header and payload. For partial writes, `pool.try_frame(size, fill)` keeps unwritten bytes at zero.

### Batch execution and device selection

In automatic mode with oneTBB available, `Runtime::prepare_numeric_batch()` compares serial and parallel execution for the job count and expected idle time. `run_numeric_batch()` reuses the selected plan without adding the calibration delay.

Use `batch_capacity` and `batch_slots` to reserve space for [output overlap checks](docs/execution.ko.md) in advance. AXON uses a bitmap for shuffled contiguous blocks and a sorted address index for irregular layouts.

By default, `runtime.arrays()` follows the input device. For host inputs, `ArrayContext::tune()` can compare CPU and CUDA execution including transfers and synchronization. Set `copy_never` to reject plans that require AXON to copy data.

Pass [`TuningCosts` in C++](docs/tuning-costs.ko.md) or [`tuning_costs` in Python](docs/benchmark-python-total.ko.md) to limit automatic tuning to cases where the expected calls can repay setup, transfer and repacking costs.

[Python CUDA plans](docs/gpu-policy.ko.md) can reserve transfer buffers for fixed-weight batches and apply a transposed weight and per-column bias to resident inputs. [GPU profile installation and rollback](docs/gpu-admission.ko.md) manage rules verified for each device and build.

### Databases

Enable a driver to build `axon::db`. Each `db::Pool` uses one driver and one database. Connection leasing, `:name` parameter binding, transactions and batch writes share an API. SQL syntax follows the selected database.

- [`db::query_array()`](include/axon/db/array.hpp) fills a pool block and exposes it as a read-only FP64 array. If the pool is exhausted, it reports `status::busy` before reading a row.
- [`db::Worker`](include/axon/db/worker.hpp) runs writes on a dedicated thread. In a periodic task, submit to a fixed slot with `try_submit()` and collect the commit outcome with `try_take()`.

### Transport

- The default mDNS service type is `_axon-bulk._tcp.local.`. To connect to an existing deployment, set `discovery.service` to the same service type on both ends.
- `Runtime::network_config()` sets the channel count based on the number of independent requests and the available resources. `Peer::ask_ordered()` routes requests with the same key through one channel to preserve their order.
- If the service target or protocol compatibility changes, AXON withdraws the mDNS candidate and repeats discovery. Requests already sent stay on the original connection.
- `rdma_pool` reserves a fixed number of receive blocks on the server. RDMA payloads travel in plaintext, so use this transport only on a trusted, isolated network.

## Build

Both default Bulk and lightweight standalone builds install the [CMake SDK](docs/packaging.ko.md). Run `cmake --install build --component sdk --prefix "$PWD/build/sdk"` to install the SDK alone. To build AXON from source in your application, place the repository in its `axon/` directory and replace `find_package` above with these two lines. The [umbrella header](include/axon/axon.hpp) includes the enabled modules.

```cmake
set(AXON_WITH_BULK OFF)
add_subdirectory(axon)
```

| CMake option | Default | Function |
|---|---|---|
| `AXON_CPU_TARGET` | `PORTABLE` | Portable instruction baseline. Use `NATIVE` only when building on the target device |
| `AXON_WITH_RUNTIME_C` | `ON` | C runtime and array bridge. Link `axon::runtime_c` separately |
| `AXON_WITH_PYTHON` | `OFF` | CPython extension for NumPy buffers |
| `AXON_WITH_TBB`, `AXON_WITH_OPENBLAS`, `AXON_WITH_ONEMKL` | `AUTO` | Detect available modules for parallel batch processing and numerical operations |
| `AXON_WITH_ARMV6_TILES` | `OFF` | Tiled kernels for packed square GEMM on ARMv6 (16³, 32³, 64³) |
| `AXON_WITH_AVX512` | `ON` | Include AVX-512F GEMM kernels and tuning candidates on x86-64 |
| `AXON_WITH_CUDA` | `OFF` | Enable the [CUDA driver, cuBLAS and cuFFT](docs/cuda-engine.ko.md) |
| `AXON_WITH_CUDA_OPS` | `OFF` | Compile [18 row and batched matrix operations](include/axon/abi/operators.h) with NVRTC in CUDA builds |
| `AXON_WITH_LOCAL`, `AXON_WITH_SHM_SLOTS` | `OFF` | Enable local workers and shared slots independently. Link `axon::shm_slots` separately for shared slots |
| `AXON_WITH_BULK` | `ON` | Enable gRPC and Protobuf transport and load [runtime settings](runtime.example.yaml) with yaml-cpp |
| `AXON_WITH_MDNS` | Detected | Enabled by default when Bulk finds `avahi-core` |
| `AXON_WITH_RDMA` | `OFF` | Use rdma-core rsockets with Bulk |
| `AXON_WITH_DB` | `OFF` | Common database API for custom drivers |
| `AXON_WITH_POSTGRESQL`, `AXON_WITH_SQLITE` | `OFF` | Enable the PostgreSQL and SQLite drivers independently |
| `AXON_WITH_MYSQL`, `AXON_WITH_DUCKDB`, `AXON_WITH_ODBC`, `AXON_WITH_ADBC` | `OFF` | Enable MySQL/MariaDB, DuckDB, ODBC or Arrow ADBC |

The OpenBLAS module requires the dedicated PIC archive `libaxon_ob_openblas.a`. oneMKL is supported on Linux x86-64. See [provider detection](cmake/NumericProviders.cmake) for the build requirements.

In C, initialize options with `AXON_RUNTIME_OPTIONS_INIT` and use `axon_runtime_create` and `axon_runtime_destroy`. Existing [versioned ABI symbols](include/axon/abi/runtime.h) remain available.

## Tested hardware

| Hardware | Environment | Test coverage |
|---|---|---|
| [Raspberry Pi Zero W Rev 1.1](benchmarks/devices/INDEX.md) | ARMv6 · Raspberry Pi OS 13 | Fixed pools, local workers, GEMM, Python RFFT and temperature readings |
| [Intel Xeon E5-2696 v4](benchmarks/runtime.ko.md) | KVM guest · x86-64 Linux | Frame pools, inter-thread communication and calibration cache reuse |
| [Intel Xeon E5-2696 v4](benchmarks/rt-scaling/INDEX.md) | KVM guest · Debian 13 PREEMPT_RT | Matrix–vector and matrix–matrix products at 1 ms intervals with 1–4 workers |
| [Intel Xeon w3-2423](benchmarks/performance-20261227/xeon/counter-summary.csv) | Linux · x86-64 | AVX2, AVX-512, CPU and L1D counters |
| [NVIDIA DGX Spark · GB10](benchmarks/execution/dgx-spark-gb10/) | Linux · AArch64 · CUDA | NEON, NumPy integration and CUDA graphs |
| [NVIDIA Tesla V100-SXM2-16GB](benchmarks/execution/xeon-e5-2696-v4-kvm-v100/) | Linux · CUDA 12.6 | Pinned host buffers, device arrays, cuBLAS and graph replay |
| [NVIDIA GeForce RTX 2080 Ti](benchmarks/execution/xeon-e5-2696-v4-kvm-2080ti/) | KVM · Linux · CUDA | Python device arrays, transfers and graph execution |
| [NVIDIA RTX A4000 × 2 · RTX PRO 4000 Blackwell](benchmarks/python-fleet-20261227/) | Linux · CUDA | Per-GPU Python bindings, buffer reuse and graph execution |

[QEMU functional tests](benchmarks/runtime.ko.md) covered instruction detection and kernel selection on the Arm Cortex-A7 and Cortex-A53 and the x86 `Nehalem` and `max` CPU models. Performance on physical devices requires separate measurements.

## Profiles

| Type | Purpose | Setting or file location |
|---|---|---|
| Runtime profile | Set the criteria for choosing an implementation | `RuntimeOptions.profile` or [`runtime.profile`](runtime.example.yaml) |
| Calibration cache | Reuse CPU calibration data for the same device and workload | `<cache-dir>/axon-<key-checksum>.profile` |
| [Database calibration cache](docs/database.ko.md) | Select batch sizes for SQLite and PostgreSQL and pipeline settings for PostgreSQL | `<cache-dir>/axon-db-<key>.profile` |
| [Device](docs/device-profiles.ko.md) | Compare direct calls, fixed pools and workers by matrix size | `benchmarks/devices/<target>/<UTC>.json` |
| [Application workload](docs/adaptive-workload.ko.md) | Trace explicit plans and apply a validated choice at the next preparation | `<private-dir>/<workload-key>.json` |
| [Python](docs/python.ko.md#python-프로파일) | Record execution paths by shape and call count | `benchmarks/python/<target>/<UTC>.json` |
| [CPU panels](benchmarks/panels/) | Compare tile sizes, row strides and prefetch distances for constant weights | `benchmarks/panels/<target>/<YYYYMMDD>-<fingerprint>.json` |
| [CUDA graphs](benchmarks/execution/) | Compare staged, chained and replay modes | `benchmarks/execution/<target>/<UTC>.json` |
| Device RT profile | Record how periodic tasks behave as the worker count changes on Linux PREEMPT_RT | `benchmarks/rt-scaling/<target>/<UTC-timestamp>.json` |

Browse the original JSON files in the [profile catalog](benchmarks/PROFILES.md). Measurements leave runtime settings unchanged. Policies validated across independent boots are managed separately for [devices](profiles/devices/), [CPU panels](profiles/panels/), [Python](profiles/python/) and [CUDA graphs](profiles/execution/).

The SDK and wheel exclude measurement files. [Build and verify a separate evidence ZIP](docs/benchmark-archive.ko.md).

```bash
python3 tools/profile_catalog.py
python3 tools/profile_catalog.py --kind panel --json
python3 tools/profile_catalog.py --kind device --target raspberry-pi-zero-w --json
```

### Create a device profile

Set `target` to a name for your board and OS. The `--raw` flag preserves individual request times. For ARMv6 builds you can also pass `-DAXON_WITH_ARMV6_TILES=ON` to CMake.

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

### Select a runtime profile

`Runtime::initialize()` builds an execution plan from the allowed CPUs, supported instructions, memory limits and workload settings. The `--profile` option in [`axon_profile`](tools/profile.cpp) accepts the same names as the C++ enum `axon::Profile`.

| Value | Selection criteria |
|---|---|
| `balanced` | The default. Considers both median and 95th-percentile execution times. |
| `embedded` | Favors a lower median execution time without an increase in the 95th percentile. |
| `latency` | Prioritizes reducing latency for the slowest calls. |
| `throughput` | Prioritizes throughput for repeated work and allows independent jobs to run in parallel. |

### Create a calibration cache

`--inspect` only reports hardware information. These commands tune kernels for a 64×256 matrix–vector product and a 1,024-point real FFT. Use a cache directory accessible only to the current user.

```bash
cache_dir="$HOME/.cache/axon"
mkdir -p -m 700 "$cache_dir"
./build/axon_profile --profile embedded --cache-dir "$cache_dir" \
  --tune-kernels --numeric matmul,f32,auto,64,1,256 --numeric rfft,f32,auto,1024
```

The first successful write reports `cache=written`. Running the same build on the same hardware with matching workload settings reports `cache=hit` when AXON reuses the file. Use `--retune` to refresh the cache or `--cache-only` to skip calibration on a cache miss.

In C++, set `RuntimeOptions.cache_directory` before initialization. Leave it empty to disable file storage.

### Create a database calibration cache

With SQLite 3.37 or later and its development files, use [`axon_db_profile`](tools/db_profile.cpp) to compare batch sizes in a temporary file. The tool prints JSON and removes the temporary database.

```bash
cmake -S . -B build-sqlite -DCMAKE_BUILD_TYPE=Release \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_SQLITE=ON -DBUILD_TESTING=OFF
cmake --build build-sqlite --parallel 2 --target axon_db_profile
cache_dir="$HOME/.cache/axon"
mkdir -p -m 700 "$cache_dir"
./build-sqlite/axon_db_profile --driver sqlite --profile embedded --cache-dir "$cache_dir"
```

At startup, call [`load_batch_profile()` and `configure_batch()`](include/axon/db/profile.hpp) with a matching key. `configure_batch()` sets PostgreSQL pipeline limits. The application groups writes using the recommended `rows` count. `rows=0` means no candidate met the constraints. [PostgreSQL profiling instructions](docs/database.ko.md#db-프로파일-만들기)

### Create an RT profile for a device

[`tools/rt_scaling.py`](tools/rt_scaling.py) varies the number of workers running a matrix–vector product every millisecond. It records latency, missed deadlines and CPU usage in JSON along with the hardware, kernel version and CPU placement. AXON keeps these device records separate from the calibration cache. The runtime does not load them automatically.

The target device needs Python 3, a PREEMPT_RT kernel and permission to use `SCHED_FIFO` and lock memory. Build the periodic worker using the build directory above. Check `allowed_cpus` in the output of `axon_rt_profile` for the logical CPU IDs available to the process.

```bash
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build --parallel 2 --target axon_periodic_bench axon_rt_profile axon_profile
./build/axon_rt_profile
```

Choose a `target` name that identifies the hardware and OS. Use 1–80 lowercase ASCII letters, digits or hyphens, starting with a letter or digit. By default, the tool records every worker count from one through the number of logical CPUs in `--cpus`. Use `--counts 1,2,4` to select specific counts.

```bash
target=pi5-debian-rt
root=benchmarks/rt-scaling
file="$root/$target/$(date -u +%Y%m%dT%H%M%SZ).json"
python3 tools/rt_scaling.py run build "$file" --target "$target" --cpus 0,1,2,3
python3 tools/rt_scaling.py check "$file"
python3 tools/rt_scaling.py index "$root"
python3 tools/profile_catalog.py --write-index
```

The tool creates the device directory automatically. Use a new UTC timestamp for each recording on the same device. Add the JSON file and the updated [`INDEX.md`](benchmarks/rt-scaling/INDEX.md) to Git together.
