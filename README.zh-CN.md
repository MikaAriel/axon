<h1 align="center">
  <img src="docs/assets/readme/axon.jpg" width="100%" alt="AXON · 内存管理、数值计算与数据传输">
</h1>

<p align="center">
  <a href="README.md">한국어</a> · <a href="README.en.md">English</a> · <a href="README.ja.md">日本語</a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="#构建"><img src="docs/assets/readme/cpp.svg" alt="C++23 构建"></a>
  <a href="docs/embedded-runtime.ko.md"><img src="docs/assets/readme/linux.svg" alt="Linux 安装与内存预算"></a>
  <a href="docs/numeric-kernels.ko.md"><img src="docs/assets/readme/cpu.svg" alt="ARM 和 x86 数值计算内核"></a>
  <a href="include/axon/numeric.hpp"><img src="docs/assets/readme/blas.svg" alt="BLAS 和 FFT"></a>
  <a href="docs/cuda-engine.ko.md"><img src="docs/assets/readme/cuda.svg" alt="CUDA 构建"></a>
  <a href="include/axon/net.hpp"><img src="docs/assets/readme/grpc.svg" alt="gRPC 与共享内存"></a>
</p>

<p align="center">
  <strong>AXON</strong> 是面向 Linux 的 C++23 框架，提供内存池、CPU 和 GPU 数值计算、实时任务调度与进程间通信。
</p>

<p align="center">
  <a href="#模块结构">模块结构</a> ·
  <a href="#构建">构建</a> ·
  <a href="#运行配置与性能档案">运行配置与性能档案</a> ·
  <a href="#创建校准缓存">创建校准缓存</a> ·
  <a href="#为设备生成-rt-性能档案">生成 RT 性能档案</a>
</p>

<p align="center">
  <a href="#预分配缓冲区和对象存储空间"><img src="docs/assets/readme/memory.svg" width="23%" alt="内存 · 缓冲区与对象池"></a>
  <a href="docs/arrays.ko.md"><img src="docs/assets/readme/compute.svg" width="23%" alt="计算 · 统一数组接口与计算图"></a>
  <a href="docs/rt-slots.ko.md"><img src="docs/assets/readme/realtime.svg" width="23%" alt="实时任务 · 固定槽位与 CPU 隔离"></a>
  <a href="#传输路径"><img src="docs/assets/readme/transport.svg" width="23%" alt="通信 · 传输路径"></a>
</p>

## 模块结构

| 模块 | 主要 API | 功能 |
|---|---|---|
| [运行时](include/axon/runtime.hpp) | `Runtime`, `RuntimeResources` | 查询 CPU 指令集和资源限制，选择计算内核，管理工作线程和内存预算 |
| [内存](include/axon/memory.hpp) | `Pool`, `Arena`, `Frame` | 按大小预分配内存块，复用对象和帧，跨线程批量归还内存块 |
| [数值计算](include/axon/numeric.hpp) | `NumericPlan` | 矩阵向量乘法和矩阵乘法（内置 SIMD 内核、OpenBLAS、oneMKL），实数和复数 FFT 及逆变换（内置内核、oneMKL） |
| [数组与计算图](docs/arrays.ko.md) | `ArrayContext`, `ArrayPlan` | 管理 CPU 和 CUDA 数组，分配页锁定主机内存和 GPU 显存，在不同算子之间复用中间缓冲区 |
| [实时任务](docs/rt-slots.ko.md) | `PeriodicTimer`, `SlotWorker` | 周期性执行任务，通过固定槽位提交任务并收取结果，绑定 CPU，锁定内存 |
| [本地通信](docs/local-pipeline.ko.md) | `LocalPeer`, `SlotHub` | 进程内工作线程与消息队列，进程间共享内存槽位 |
| [网络](include/axon/net.hpp) | `Peer`, `Server` | Unix 域套接字、共享内存、gRPC 与双向 TLS 认证、mDNS 服务发现、可选的 RDMA 传输 |
| [数据库](docs/database.ko.md) | `db::Pool`, `db::Statement`, `db::Worker` | 连接池、事务、预处理语句、批量写入、游标和固定槽位工作线程 |
| [C 接口](include/axon/runtime.h) | `axon_runtime`, `axon_buffer_pool` | 运行时、[内存](include/axon/memory.h)、[数值计算](include/axon/numeric.h)和[数组](include/axon/array.h)的 C API |

### 预分配缓冲区和对象存储空间

[`memory::Pool`](include/axon/memory/pool.hpp) 用 `{块大小（字节）, 初始块数, 最大块数}` 定义每个内存块规格。`{1024, 8, 8}` 预先分配 8 个 1 KiB 的块，`{1024, 2, 8}` 则从 2 个块开始，按需扩展至 8 个。当 8 个块都在使用时，`pool.try_acquire(1024)` 会返回 `status::busy` 错误。

### 线程本地内存池与请求存储

`Pool::local` 只允许创建内存池的线程申请内存块，并批量回收其他线程归还的块。用 `pool.release_frames(frames, 32)` 可以批量归还来自同一内存池的帧。在 [`Peer` 配置](bulk.example.yaml)中，`frame_pool` 指定帧存储池，`queue_slots` 设置队列容量，`request_slots` 设置等待响应的请求可用的槽位数。

### 传输路径

- mDNS 默认服务类型为 `_axon-bulk._tcp.local.`。如需连接现有部署，请在两端的 `discovery.service` 中指定相同的服务类型。
- `Runtime::network_config()` 根据独立请求数和资源限制确定通道数。`Peer::ask_ordered()` 将键相同的请求分配到同一通道，按顺序发送。
- 当 mDNS 服务的目标地址或协议兼容性发生变化时，AXON 会移除原有候选项并重新发现服务。已发送的请求仍由原连接处理。
- `rdma_pool` 在接收端服务器上预留固定数量的内存块。RDMA 以明文传输有效载荷，请仅在可信的隔离网络中使用。

## 构建

在 Linux 上准备 CMake 3.20 或更高版本以及支持 C++23 的编译器。在 AXON 仓库根目录运行以下命令，构建 CPU 运行时和性能分析工具。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DAXON_WITH_BULK=OFF -DBUILD_TESTING=ON
cmake --build build --parallel 2 --target axon_profile axon_rt_profile
```

将 AXON 放在应用项目的 `axon/` 目录中，在源文件中引入[统一头文件](include/axon/axon.hpp) `<axon/axon.hpp>`。在上层项目的 `CMakeLists.txt` 中将服务目标链接到 AXON。

```cmake
set(AXON_WITH_BULK OFF)
add_subdirectory(axon)
target_link_libraries(my_service PRIVATE axon::axon)
```

| CMake 选项 | 默认值 | 功能 |
|---|---|---|
| `AXON_WITH_TBB`, `AXON_WITH_OPENBLAS`, `AXON_WITH_ONEMKL` | `AUTO` | 自动查找可用的批处理并行计算和数值计算模块 |
| `AXON_WITH_CUDA` | `OFF` | [CUDA 驱动、cuBLAS、cuFFT](docs/cuda-engine.ko.md) |
| `AXON_WITH_LOCAL`, `AXON_WITH_SHM_SLOTS` | `OFF` | 分别启用本地工作线程和共享内存槽位 |
| `AXON_WITH_BULK` | `ON` | 基于 gRPC、Protobuf 和 yaml-cpp 的通信模块及 [YAML 运行时配置](runtime.example.yaml) |
| `AXON_WITH_RDMA` | `OFF` | 在 Bulk 中使用 rdma-core 的 rsockets 接口 |
| `AXON_WITH_DB` | `OFF` | 用于自定义驱动的通用数据库模块 |
| `AXON_WITH_POSTGRESQL`, `AXON_WITH_SQLITE` | `OFF` | 分别启用 PostgreSQL 和 SQLite 驱动 |
| `AXON_WITH_MYSQL`, `AXON_WITH_DUCKDB`, `AXON_WITH_ODBC`, `AXON_WITH_ADBC` | `OFF` | 支持 MySQL、MariaDB、DuckDB、ODBC 和 Arrow ADBC |

## 运行配置与性能档案

| 类型 | 用途 | 配置或存储位置 |
|---|---|---|
| 运行策略 | 指定运行时选择实现的标准 | `RuntimeOptions.profile` 或 [`runtime.profile`](runtime.example.yaml) |
| 校准缓存 | 在相同的设备和工作负载下复用 CPU 校准数据 | `<cache-dir>/axon-<缓存键校验和>.profile` |
| [数据库校准缓存](docs/database.ko.md) | 选择 SQLite 和 PostgreSQL 的批量大小和流水线设置 | `<cache-dir>/axon-db-<key>.profile` |
| 设备 RT 性能档案 | 记录 Linux PREEMPT_RT 下不同工作进程数对应的周期任务执行情况 | `benchmarks/rt-scaling/<target>/<UTC 时间戳>.json` |

### 根据运行环境自动配置

`Runtime::initialize()` 读取允许使用的 CPU、支持的指令集、内存限制和任务配置，生成执行计划。[`axon_profile`](tools/profile.cpp) 的 `--profile` 选项与 C++ 的 `axon::Profile` 使用相同的策略名称。

| 取值 | 选择标准 |
|---|---|
| `balanced` | 默认策略。兼顾执行时间的中位数和第 95 百分位数。 |
| `embedded` | 优先选择执行时间中位数下降且第 95 百分位数不增加的实现。 |
| `latency` | 优先降低尾延迟。 |
| `throughput` | 优先提高重复任务的吞吐量，允许并行执行相互独立的任务。 |

### 创建校准缓存

`--inspect` 将允许使用的 CPU 列表、指令集、缓存大小和 NUMA 拓扑写入标准输出。要保存校准数据，请创建专用目录并用 `--cache-dir` 指定路径。

```bash
./build/axon_profile --inspect
cache_dir="$HOME/.cache/axon"
mkdir -p -m 700 "$cache_dir"
./build/axon_profile --profile embedded --cache-dir "$cache_dir"
```

首次写入时，工具显示 `cache=written`。使用相同的构建版本、设备和任务配置再次运行时，命中缓存后会显示 `cache=hit`。`--retune` 会重新校准，`--cache-only` 则在未命中缓存时跳过校准。

以下 C++ 示例将第一个命令行参数指定的目录赋给 `RuntimeOptions.cache_directory`。如果未指定目录，运行时不会将校准数据写入文件。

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

### 为设备生成 RT 性能档案

[`tools/rt_scaling.py`](tools/rt_scaling.py) 会改变工作进程数，记录各配置下的延迟、错过截止时间的次数和 CPU 使用率。每个工作进程每 1 毫秒执行一次矩阵向量乘法。工具将这些数据与设备信息、内核版本和 CPU 绑定情况一同写入 JSON 文件。该文件用于保存设备的性能档案，运行时不会自动读取。

目标设备需要 Python 3 和 PREEMPT_RT 内核。运行账户需要具备设置 `SCHED_FIFO` 调度策略和锁定内存的权限。在上述构建目录中编译周期任务工具，然后查看 `axon_rt_profile` 输出中的 `allowed_cpus`，确认可用的逻辑 CPU 编号。

```bash
cmake --build build --parallel 2 --target axon_periodic_bench
./build/axon_rt_profile
```

用 `target` 标识设备和操作系统。名称长度为 1 到 80 个字符，只能包含小写英文字母、数字和连字符，首字符必须是字母或数字。默认情况下，工具从 1 个工作进程开始，逐个增加进程数，直到与 `--cpus` 列出的逻辑 CPU 数量相同。要只记录指定的几种配置，可使用 `--counts 1,2,4`。

```bash
target=pi5-debian-rt
root=benchmarks/rt-scaling
file="$root/$target/$(date -u +%Y%m%dT%H%M%SZ).json"
python3 tools/rt_scaling.py run build "$file" --target "$target" --cpus 0,1,2,3
python3 tools/rt_scaling.py check "$file"
python3 tools/rt_scaling.py index "$root"
```

工具会自动为新设备创建目录。再次采集同一设备的数据时，使用新的 UTC 时间戳创建文件。将生成的 JSON 文件和更新后的 [`INDEX.md`](benchmarks/rt-scaling/INDEX.md) 一并提交到 Git。
