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
  <strong>AXON</strong> is a C++23 framework for Linux that provides memory pools, CPU and GPU numerical computing, real-time scheduling and interprocess communication.
</p>

<p align="center">
  <a href="#modules">Modules</a> ·
  <a href="#build">Build</a> ·
  <a href="#profiles">Profiles</a> ·
  <a href="#create-a-calibration-cache">Calibration cache</a> ·
  <a href="#create-an-rt-profile-for-a-device">Device RT profiles</a>
</p>

<p align="center">
  <a href="#preallocate-buffers-and-objects"><img src="docs/assets/readme/memory.svg" width="23%" alt="Memory · Buffer and object pools"></a>
  <a href="docs/arrays.ko.md"><img src="docs/assets/readme/compute.svg" width="23%" alt="Compute · Arrays and computation graphs"></a>
  <a href="docs/rt-slots.ko.md"><img src="docs/assets/readme/realtime.svg" width="23%" alt="Realtime · Fixed slots and CPU isolation"></a>
  <a href="#transport"><img src="docs/assets/readme/transport.svg" width="23%" alt="Transport · Communication paths"></a>
</p>

## Modules

| Module | Main APIs | Features |
|---|---|---|
| [Runtime](include/axon/runtime.hpp) | `Runtime`, `RuntimeResources` | Detect CPU features and resource limits, select kernels, and manage workers and memory budgets |
| [Memory](include/axon/memory.hpp) | `Pool`, `Arena`, `Frame` | Preallocate blocks by size class, reuse objects and frames, and batch returns across threads |
| [Numerical computing](include/axon/numeric.hpp) | `NumericPlan` | Matrix–vector and matrix–matrix products with AXON SIMD kernels, OpenBLAS or oneMKL. Forward and inverse real and complex FFTs with AXON or oneMKL |
| [Arrays and graphs](docs/arrays.ko.md) | `ArrayContext`, `ArrayPlan` | Manage CPU and CUDA arrays, allocate pinned host and GPU memory, and reuse intermediate buffers across operations |
| [Real-time tasks](docs/rt-slots.ko.md) | `PeriodicTimer`, `SlotWorker` | Schedule periodic work, submit jobs and collect results through fixed slots, pin threads to CPUs, and lock memory |
| [Local communication](docs/local-pipeline.ko.md) | `LocalPeer`, `SlotHub` | In-process workers and message queues, shared memory slots between processes |
| [Networking](include/axon/net.hpp) | `Peer`, `Server` | Unix domain sockets, shared memory, gRPC with mutual TLS, mDNS service discovery and optional RDMA |
| [Database](docs/database.ko.md) | `db::Pool`, `db::Statement`, `db::Worker` | Connection pooling, transactions, prepared statements, batch writes, cursors and fixed-slot workers |
| [C interface](include/axon/runtime.h) | `axon_runtime`, `axon_buffer_pool` | C APIs for the runtime, [memory](include/axon/memory.h), [numerical operations](include/axon/numeric.h) and [arrays](include/axon/array.h) |

### Preallocate buffers and objects

Each [`memory::Pool`](include/axon/memory/pool.hpp) size class takes `{block size in bytes, initial count, maximum count}`. Use `{1024, 8, 8}` to preallocate eight 1 KiB blocks or `{1024, 2, 8}` to start with two and grow to eight. When all eight blocks are in use, `pool.try_acquire(1024)` reports `status::busy`.

### Thread-local pools and request storage

With `Pool::local`, only the creating thread can acquire blocks. It collects blocks returned by other threads in batches. Use `pool.release_frames(frames, 32)` to return multiple frames to the same pool.

In the [`Peer` configuration](bulk.example.yaml), `frame_pool` defines frame storage, `queue_slots` sets the queue capacity and `request_slots` reserves storage for requests awaiting a response.

### Transport

- The default mDNS service type is `_axon-bulk._tcp.local.`. To connect to an existing deployment, set `discovery.service` to the same service type on both ends.
- `Runtime::network_config()` sets the channel count based on the number of independent requests and the available resources. `Peer::ask_ordered()` routes requests with the same key through one channel to preserve their order.
- If the service target or protocol compatibility changes, AXON withdraws the mDNS candidate and repeats discovery. Requests already sent stay on the original connection.
- `rdma_pool` reserves a fixed number of receive blocks on the server. RDMA payloads travel in plaintext, so use this transport only on a trusted, isolated network.

## Build

Use Linux, CMake 3.20 or later, and a C++23 compiler. Run these commands from the AXON repository root to build the CPU runtime and profiling tools.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DAXON_WITH_BULK=OFF -DBUILD_TESTING=ON
cmake --build build --parallel 2 --target axon_profile axon_rt_profile
```

To use AXON in an application, place the repository in the application's `axon/` directory and include the [umbrella header](include/axon/axon.hpp) `<axon/axon.hpp>`. Link your service target in the parent project's `CMakeLists.txt`.

```cmake
set(AXON_WITH_BULK OFF)
add_subdirectory(axon)
target_link_libraries(my_service PRIVATE axon::axon)
```

| CMake option | Default | Function |
|---|---|---|
| `AXON_WITH_TBB`, `AXON_WITH_OPENBLAS`, `AXON_WITH_ONEMKL` | `AUTO` | Detect available modules for parallel batch processing and numerical operations |
| `AXON_WITH_CUDA` | `OFF` | Enable the [CUDA driver, cuBLAS and cuFFT](docs/cuda-engine.ko.md) |
| `AXON_WITH_LOCAL`, `AXON_WITH_SHM_SLOTS` | `OFF` | Enable local workers and shared memory slots independently |
| `AXON_WITH_BULK` | `ON` | Enable gRPC and Protobuf transport and load [runtime settings](runtime.example.yaml) with yaml-cpp |
| `AXON_WITH_RDMA` | `OFF` | Use rdma-core rsockets with Bulk |
| `AXON_WITH_DB` | `OFF` | Common database API for custom drivers |
| `AXON_WITH_POSTGRESQL`, `AXON_WITH_SQLITE` | `OFF` | Enable the PostgreSQL and SQLite drivers independently |
| `AXON_WITH_MYSQL`, `AXON_WITH_DUCKDB`, `AXON_WITH_ODBC`, `AXON_WITH_ADBC` | `OFF` | Enable MySQL/MariaDB, DuckDB, ODBC or Arrow ADBC |

## Profiles

| Type | Purpose | Setting or file location |
|---|---|---|
| Runtime profile | Set the criteria for choosing an implementation | `RuntimeOptions.profile` or [`runtime.profile`](runtime.example.yaml) |
| Calibration cache | Reuse CPU calibration data for the same device and workload | `<cache-dir>/axon-<key-checksum>.profile` |
| [Database calibration cache](docs/database.ko.md) | Choose batch sizes and pipeline settings for SQLite and PostgreSQL | `<cache-dir>/axon-db-<key>.profile` |
| Device RT profile | Record how periodic tasks behave as the worker count changes on Linux PREEMPT_RT | `benchmarks/rt-scaling/<target>/<UTC-timestamp>.json` |

### Select a runtime profile

`Runtime::initialize()` builds an execution plan from the allowed CPUs, supported instructions, memory limits and workload settings. The `--profile` option in [`axon_profile`](tools/profile.cpp) accepts the same names as the C++ enum `axon::Profile`.

| Value | Selection criteria |
|---|---|
| `balanced` | The default. Considers both median and 95th-percentile execution times. |
| `embedded` | Favors a lower median execution time without an increase in the 95th percentile. |
| `latency` | Prioritizes reducing latency for the slowest calls. |
| `throughput` | Prioritizes throughput for repeated work and allows independent jobs to run in parallel. |

### Create a calibration cache

`--inspect` prints the allowed CPUs, instruction sets, cache sizes and NUMA topology. To save calibration data, create a private directory and pass its path to `--cache-dir`.

```bash
./build/axon_profile --inspect
cache_dir="$HOME/.cache/axon"
mkdir -p -m 700 "$cache_dir"
./build/axon_profile --profile embedded --cache-dir "$cache_dir"
```

The first successful write reports `cache=written`. Running the same build on the same hardware with matching workload settings reports `cache=hit` when AXON reuses the file. Use `--retune` to refresh the cache or `--cache-only` to skip calibration on a cache miss.

This C++ example takes the cache directory as its first argument and assigns it to `RuntimeOptions.cache_directory`. Leaving the path empty disables file storage.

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

### Create an RT profile for a device

[`tools/rt_scaling.py`](tools/rt_scaling.py) varies the number of workers running a matrix–vector product every millisecond. It records latency, missed deadlines and CPU usage in JSON along with the hardware, kernel version and CPU placement. AXON keeps these device records separate from the calibration cache. The runtime does not load them automatically.

The target device needs Python 3, a PREEMPT_RT kernel and permission to use `SCHED_FIFO` and lock memory. Build the periodic worker using the build directory above. Check `allowed_cpus` in the output of `axon_rt_profile` for the logical CPU IDs available to the process.

```bash
cmake --build build --parallel 2 --target axon_periodic_bench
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
```

The tool creates the device directory automatically. Use a new UTC timestamp for each recording on the same device. Add the JSON file and the updated [`INDEX.md`](benchmarks/rt-scaling/INDEX.md) to Git together.
