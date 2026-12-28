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
  <strong>AXON</strong> 是面向 Linux 开发板和服务器的 C++23 框架。预先分配输入输出缓冲区并创建计算计划，每个周期只需更新输入并执行同一计划。GPU、网络和数据库模块均可按需构建。
  Python 应用可以将 NumPy 数组直接传给 AXON，一次调用处理多行数据。
</p>

<p align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="#python-与-numpy-集成">Python</a> ·
  <a href="#模块结构">模块结构</a> ·
  <a href="#数据库">数据库</a> ·
  <a href="#构建">构建</a> ·
  <a href="#已测试的硬件">已测试的硬件</a> ·
  <a href="#运行配置与性能档案">运行配置与性能档案</a> ·
  <a href="#为设备生成-rt-性能档案">生成 RT 性能档案</a>
</p>

<p align="center">
  <a href="#预分配缓冲区和对象存储空间"><img src="docs/assets/readme/memory.svg" width="23%" alt="内存 · 缓冲区与对象池"></a>
  <a href="docs/arrays.ko.md"><img src="docs/assets/readme/compute.svg" width="23%" alt="计算 · 统一数组接口与计算图"></a>
  <a href="docs/rt-slots.ko.md"><img src="docs/assets/readme/realtime.svg" width="23%" alt="实时任务 · 固定槽位与 CPU 隔离"></a>
  <a href="#传输路径"><img src="docs/assets/readme/transport.svg" width="23%" alt="通信 · 传输路径"></a>
</p>

## 快速开始

在 Linux 上使用 CMake 3.20 或更高版本，以及支持 C++23 的编译器和标准库。在 AXON 仓库根目录运行以下命令，将无需 gRPC 的 CPU 版 SDK 安装到 `build/sdk`，并查看可用的 CPU 和指令集。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DAXON_WITH_BULK=OFF -DBUILD_TESTING=OFF -DCMAKE_INSTALL_LIBDIR=lib
cmake --build build --parallel 2
cmake --install build --prefix "$PWD/build/sdk"
./build/sdk/bin/axon_profile --inspect
mkdir -p build/example
```

在 `build/example/CMakeLists.txt` 中链接已安装的 SDK。

```cmake
cmake_minimum_required(VERSION 3.20)
project(axon_demo LANGUAGES CXX)
find_package(axon CONFIG REQUIRED)
add_executable(axon_demo main.cpp)
target_link_libraries(axon_demo PRIVATE axon::axon)
```

将以下代码保存为 `build/example/main.cpp`，计算 2×3 矩阵与向量的乘积。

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

在仓库根目录构建并运行，程序会输出 `14 32`。

```bash
cmake -S build/example -B build/demo -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/sdk"
cmake --build build/demo --parallel 2
./build/demo/axon_demo
```

矩阵尺寸和内存布局相同时，可以复用 `plan`。`numeric_only` 会跳过整数运算校准和 oneTBB 初始化。如需并行执行批处理，请省略此选项。

## Python 与 NumPy 集成

Python 控制工作流程，AXON 的 CPython 扩展模块处理 NumPy 数组。例如，256 个传感器各提供 3 个读数，需要对每行应用相同的权重。一次传入整个矩阵，AXON 就能直接读取输入，并将结果写入指定的输出数组。

在 Linux 上使用内置 CPU 内核时，请在 AXON 源码根目录安装 [Python 包](docs/install-python.ko.md)。需要 CPython 3.10 或更高版本、对应的开发头文件和 C++23 编译器。安装时会一并安装 NumPy 2.x。

```bash
python3 -m venv .venv
. .venv/bin/activate
CMAKE_BUILD_PARALLEL_LEVEL=2 python -m pip install .
```

如需 CUDA 或外部 BLAS，请在 [CMake 构建](docs/python.ko.md#빌드와-설치)中启用对应模块。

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

单次计算使用 `axon.matmul(a, x, out=out)`。重复计算时，`prepare_matmul` 会选择内核并保留数组引用。原地更新数组内容后调用 `execute()` 即可。通过 `plan.provider` 和 `plan.kernel` 查看实际选择。

可以用三维数组批量处理矩阵。下例直接复用上文的 `out` 作为 FFT 输入。执行图先检查两个计划的缓冲区，随后释放一次 GIL 并按顺序执行。

```python
fft = axon.prepare_fft(out, op="rfft")
graph = axon.graph([plan, fft])
spectrum = graph.execute()
print(spectrum.shape)  # (129,)
```

请使用按 C 顺序连续存储的 `float32` 或 `float64` CPU 数组，输出不得与输入重叠。执行期间请勿修改输入或访问输出。执行计划和所有视图释放引用后，内存块会回到池中。

### 复用固定矩阵

如果需要重复使用同一组权重，可用 `rt.constant(B)` 复制一次当前值。若每次计算都需要读取最新值，请直接传入 `B`。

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

`expected_calls` 表示预计调用次数。每次调用 `execute()` 计算一次矩阵乘积。通过 `rt.last_selection` 查看 AXON 选择的执行路径及原因。

`Runtime` 默认为 `policy="auto"`，还可选择 `"latency"`、`"throughput"` 或 `"realtime"`。`memory_limit="64MiB"` 限制 AXON 管理的主机内存。设置 `deadline_us=1000` 后，AXON 会在执行完毕时检查耗时。若耗时达到或超过时限，AXON 会在写入输出后抛出 `TimeoutError`。

[自动选择执行方式（韩文）](docs/automatic-runtime.ko.md) · [C++ 执行策略（韩文）](docs/runtime-policy.ko.md)

[信号处理示例](docs/python.ko.md#행렬곱에서-실수-fft로-연결하기)从内存池分配中间数组和频谱缓冲区。[传感器示例](docs/sensor.ko.md)根据滑动窗口内的温度读数计算频谱。

小型矩阵乘法和实时任务使用内置内核。对于 M、N、K 均不小于 256 且预计执行至少 20 次的常规稠密矩阵乘法，支持 AVX2 和 FMA 的 CPU 优先使用已安装的 BLAS。若不可用，则使用内置内核。使用 `Runtime(calibrate=True)` 可以比较不同后端。`rt.prepare_chain` 在连续矩阵乘法中复用中间缓冲区。使用 `rt.cuda` 分配[锁页主机内存和 GPU 常驻数组](docs/python-device.ko.md)。

将 `AXON_PYTHON_PROFILE` 设为已审核的 [Python 执行策略](profiles/python/)文件路径。

[用法与缓冲区生命周期（韩文）](docs/python.ko.md) · [与 NumPy 和 ctypes 的性能比较](tools/benchmark_python.py)

### 一次准备多个矩阵乘法

`prepare` 将从左到右计算的二维矩阵乘法绑定为一个执行计划。`constants=(1,)` 在准备时复制第二个参数的值。省略该选项时，每次调用都需要传入两个参数。默认使用 CPU。启用 CUDA 的构建可指定 `device="auto"`，在预计调用次数和准备预算允许时比较 CPU 与 GPU。计划会复用结果数组。如需单独保存结果，请传入 `out=`。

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

## 模块结构

| 模块 | 主要 API | 功能 |
|---|---|---|
| [运行时](include/axon/runtime.hpp) | `Runtime`, `RuntimeResources` | 查询 CPU 指令集和资源限制，选择计算内核，管理工作线程和内存预算 |
| [内存](include/axon/memory.hpp) | `Pool`, `Arena`, `Frame` | 按大小预分配内存块，复用对象和帧，跨线程批量归还内存块 |
| [数值计算](include/axon/numeric.hpp) | `NumericPlan`, `NumericBatchPlan` | 矩阵向量乘法和矩阵乘法（内置 SIMD 内核、OpenBLAS、oneMKL），实数和复数 FFT 及逆变换（内置内核、oneMKL） |
| [数组与计算图](docs/arrays.ko.md) | `ArrayContext`, `ArrayPlan` | 管理 CPU 和 CUDA 数组，分配页锁定主机内存和 GPU 显存，在不同算子之间复用中间缓冲区 |
| [实时任务](docs/rt-slots.ko.md) | `PeriodicTimer`, `SlotWorker` | 周期性执行任务，通过固定槽位提交任务并收取结果，绑定 CPU，锁定内存 |
| [本地通信](docs/local-pipeline.ko.md) | `LocalPeer`, `SlotHub` | 进程内工作线程与消息队列，进程间共享内存槽位 |
| [网络](include/axon/net.hpp) | `Peer`, `Server` | Unix 域套接字、共享内存、gRPC 与双向 TLS 认证、mDNS 服务发现、可选的 RDMA 传输 |
| [数据库](docs/database.ko.md) | `db::Pool`, `db::Statement`, `db::Worker` | 连接池、事务、预处理语句、批量写入、游标和固定槽位工作线程 |
| [C 接口](include/axon/runtime.h) | `axon_runtime`, `axon_buffer_pool` | 运行时、[内存](include/axon/memory.h)、[数值计算](include/axon/numeric.h)和[数组](include/axon/array.h)的 C API |

### 预分配缓冲区和对象存储空间

[`memory::Pool`](include/axon/memory/pool.hpp) 用 `{块大小（字节）, 初始块数, 最大块数}` 定义每个内存块规格。`{1024, 8, 8}` 预先分配 8 个 1 KiB 的块，`{1024, 2, 8}` 则从 2 个块开始，按需扩展至 8 个。当 8 个块都在使用时，`pool.try_acquire(1024)` 会返回 `status::busy` 错误。

`embedded` 指定运行策略。运行时的帧池默认关闭。使用 `./build/axon_profile --memory-budget 8192 --frame-bytes 1024 --simultaneous 8 --pool-policy required` 可固定预分配 8 个 1 KiB 的内存块。

### 线程本地内存池与请求存储

`Pool::local` 只允许创建内存池的线程申请内存块，并批量回收其他线程归还的块。用 `pool.release_frames(frames, 32)` 可以批量归还来自同一内存池的帧。在 [`Peer` 配置](bulk.example.yaml)中，`frame_pool` 指定帧存储池，`queue_slots` 设置队列容量，`request_slots` 设置等待响应的请求可用的槽位数。

使用 `pool.copy_body(body)` 可将完整数据一次复制到池中的内存块。头部与正文分开时可用 `peer.copy_body(prefix, body)` 合并。只写入部分数据时，`pool.try_frame(size, fill)` 会将未写入的字节保持为零。

### 批处理与设备选择

在自动模式下，若 oneTBB 可用，`Runtime::prepare_numeric_batch()` 会根据任务数和预计空闲时间比较串行与并行执行。`run_numeric_batch()` 复用选定的计划，执行时不会加入校准用的等待时间。

使用 `batch_capacity` 和 `batch_slots` 预留[输出重叠检查](docs/execution.ko.md)所需的空间。连续输出块的顺序被打乱时使用位图，间距不规则时对地址索引排序后再检查。

`runtime.arrays()` 默认在输入所在的设备上执行。对于主机输入，`ArrayContext::tune()` 可比较 CPU 与 CUDA 的执行成本，包括数据传输和同步。启用 `copy_never` 后，AXON 会拒绝需要由其复制数据的计划。

通过 [C++ 的 `TuningCosts`](docs/tuning-costs.ko.md) 或 [Python 的 `tuning_costs`](docs/benchmark-python-total.ko.md) 提供成本估计。自动调优仅在预计调用次数足以抵消准备、传输与重新打包的开销时搜索新候选方案。

[Python CUDA 执行计划](docs/gpu-policy.ko.md)可以为固定权重的批处理预留传输缓冲区，并对 GPU 上的输入应用转置权重和逐列偏置。[GPU 配置文件的安装与回滚](docs/gpu-admission.ko.md)按设备和构建版本管理经过验证的执行规则。

### 数据库

启用所需的驱动即可构建 `axon::db`。每个 `db::Pool` 使用一个驱动并连接一个数据库。连接借用、`:name` 参数绑定、事务和批量写入使用统一接口。SQL 语法由所选数据库决定。

- [`db::query_array()`](include/axon/db/array.hpp) 将查询结果写入池中的内存块，直接以只读 FP64 数组的形式提供。内存池耗尽时会在读取下一行前返回 `status::busy`。
- [`db::Worker`](include/axon/db/worker.hpp) 在专用线程中执行写入。周期任务通过 `try_submit()` 将请求提交到固定槽位，再通过 `try_take()` 获取提交结果。

### 传输路径

- mDNS 默认服务类型为 `_axon-bulk._tcp.local.`。如需连接现有部署，请在两端的 `discovery.service` 中指定相同的服务类型。
- `Runtime::network_config()` 根据独立请求数和资源限制确定通道数。`Peer::ask_ordered()` 将键相同的请求分配到同一通道，按顺序发送。
- 当 mDNS 服务的目标地址或协议兼容性发生变化时，AXON 会移除原有候选项并重新发现服务。已发送的请求仍由原连接处理。
- `rdma_pool` 在接收端服务器上预留固定数量的内存块。RDMA 以明文传输有效载荷，请仅在可信的隔离网络中使用。

## 构建

独立构建的默认 Bulk 配置和轻量配置均支持安装 [CMake SDK](docs/packaging.ko.md)。运行 `cmake --install build --component sdk --prefix "$PWD/build/sdk"` 即可单独安装 SDK。如需直接集成源码，请将仓库放在应用的 `axon/` 目录下，并将示例中的 `find_package` 替换为以下两行。[统一头文件](include/axon/axon.hpp)会引入已启用的模块。

```cmake
set(AXON_WITH_BULK OFF)
add_subdirectory(axon)
```

| CMake 选项 | 默认值 | 功能 |
|---|---|---|
| `AXON_CPU_TARGET` | `PORTABLE` | 面向多种设备的基础指令集。仅在目标设备上编译时可选 `NATIVE` |
| `AXON_WITH_RUNTIME_C` | `ON` | C 运行时和数组桥接库。需单独链接 `axon::runtime_c` |
| `AXON_WITH_PYTHON` | `OFF` | 用于 NumPy 缓冲区的 CPython 扩展模块 |
| `AXON_WITH_TBB`, `AXON_WITH_OPENBLAS`, `AXON_WITH_ONEMKL` | `AUTO` | 自动查找可用的批处理并行计算和数值计算模块 |
| `AXON_WITH_ARMV6_TILES` | `OFF` | ARMv6 上连续方阵乘法的分块内核 (16³, 32³, 64³) |
| `AXON_WITH_AVX512` | `ON` | 在 x86-64 上启用 AVX-512F 矩阵乘法内核及调优候选项 |
| `AXON_WITH_CUDA` | `OFF` | [CUDA 驱动、cuBLAS、cuFFT](docs/cuda-engine.ko.md) |
| `AXON_WITH_CUDA_OPS` | `OFF` | 在 CUDA 构建中通过 NVRTC 编译 [18 种行运算和批量矩阵乘法](include/axon/abi/operators.h) |
| `AXON_WITH_LOCAL`, `AXON_WITH_SHM_SLOTS` | `OFF` | 分别启用本地工作线程与共享槽位。使用共享槽位时需单独链接 `axon::shm_slots` |
| `AXON_WITH_BULK` | `ON` | 基于 gRPC、Protobuf 和 yaml-cpp 的通信模块及 [YAML 运行时配置](runtime.example.yaml) |
| `AXON_WITH_MDNS` | 自动检测 | 启用 Bulk 且检测到 `avahi-core` 时默认开启 |
| `AXON_WITH_RDMA` | `OFF` | 在 Bulk 中使用 rdma-core 的 rsockets 接口 |
| `AXON_WITH_DB` | `OFF` | 用于自定义驱动的通用数据库模块 |
| `AXON_WITH_POSTGRESQL`, `AXON_WITH_SQLITE` | `OFF` | 分别启用 PostgreSQL 和 SQLite 驱动 |
| `AXON_WITH_MYSQL`, `AXON_WITH_DUCKDB`, `AXON_WITH_ODBC`, `AXON_WITH_ADBC` | `OFF` | 支持 MySQL、MariaDB、DuckDB、ODBC 和 Arrow ADBC |

OpenBLAS 模块需要专用的 PIC 静态库 `libaxon_ob_openblas.a`。oneMKL 支持 Linux x86-64。具体要求见[数值计算模块的检测逻辑](cmake/NumericProviders.cmake)。

C 接口使用 `AXON_RUNTIME_OPTIONS_INIT` 初始化选项，通过 `axon_runtime_create` 和 `axon_runtime_destroy` 管理运行时。现有的[带版本号的 ABI 符号](include/axon/abi/runtime.h)仍可使用。

## 已测试的硬件

| 硬件 | 运行环境 | 测试范围 |
|---|---|---|
| [Raspberry Pi Zero W Rev 1.1](benchmarks/devices/INDEX.md) | ARMv6 · Raspberry Pi OS 13 | 固定内存池、本地工作线程、矩阵乘法、Python 实数 FFT 和温度传感器 |
| [Intel Xeon E5-2696 v4](benchmarks/runtime.ko.md) | KVM 虚拟机 · x86-64 Linux | 帧池、线程间通信和校准缓存复用 |
| [Intel Xeon E5-2696 v4](benchmarks/rt-scaling/INDEX.md) | KVM 虚拟机 · Debian 13 PREEMPT_RT | 使用 1 至 4 个工作线程，以 1 ms 为周期执行矩阵向量乘法和矩阵乘法 |
| [Intel Xeon w3-2423](benchmarks/performance-20261227/xeon/counter-summary.csv) | Linux · x86-64 | AVX2、AVX-512、CPU 和 L1D 计数器 |
| [NVIDIA DGX Spark · GB10](benchmarks/execution/dgx-spark-gb10/) | Linux · AArch64 · CUDA | NEON、NumPy 集成和 CUDA 图 |
| [NVIDIA Tesla V100-SXM2-16GB](benchmarks/execution/xeon-e5-2696-v4-kvm-v100/) | Linux · CUDA 12.6 | 锁页主机内存、GPU 常驻数组、cuBLAS 和图重放 |
| [NVIDIA GeForce RTX 2080 Ti](benchmarks/execution/xeon-e5-2696-v4-kvm-2080ti/) | KVM · Linux · CUDA | Python 设备数组、传输和图执行 |
| [NVIDIA RTX A4000 × 2 · RTX PRO 4000 Blackwell](benchmarks/python-fleet-20261227/) | Linux · CUDA | 各 GPU 的 Python 绑定、缓冲区复用和图执行 |

[QEMU 功能测试](benchmarks/runtime.ko.md)使用 Arm Cortex-A7、Cortex-A53 以及 x86 的 `Nehalem` 和 `max` 模型，验证了指令集检测和计算内核选择。实体设备的性能需要单独测量。

## 运行配置与性能档案

| 类型 | 用途 | 配置或存储位置 |
|---|---|---|
| 运行策略 | 指定运行时选择实现的标准 | `RuntimeOptions.profile` 或 [`runtime.profile`](runtime.example.yaml) |
| 校准缓存 | 在相同的设备和工作负载下复用 CPU 校准数据 | `<cache-dir>/axon-<缓存键校验和>.profile` |
| [数据库校准缓存](docs/database.ko.md) | 选择 SQLite 和 PostgreSQL 的批量大小以及 PostgreSQL 的流水线设置 | `<cache-dir>/axon-db-<key>.profile` |
| [设备](docs/device-profiles.ko.md) | 按矩阵大小比较直接执行、固定内存池与工作线程 | `benchmarks/devices/<target>/<UTC>.json` |
| [应用负载](docs/adaptive-workload.ko.md) | 跟踪指定的执行计划，通过独立验证后在下次准备时应用 | `<private-dir>/<workload-key>.json` |
| [Python](docs/python.ko.md#python-프로파일) | 按数组形状和调用次数记录执行路径 | `benchmarks/python/<target>/<UTC>.json` |
| [CPU 分块](benchmarks/panels/) | 比较固定矩阵的分块大小、行跨度和预取距离 | `benchmarks/panels/<target>/<YYYYMMDD>-<fingerprint>.json` |
| [CUDA 图](benchmarks/execution/) | 比较分步执行、串联执行与图重放 | `benchmarks/execution/<target>/<UTC>.json` |
| 设备 RT 性能档案 | 记录 Linux PREEMPT_RT 下不同工作进程数对应的周期任务执行情况 | `benchmarks/rt-scaling/<target>/<UTC 时间戳>.json` |

可在[性能档案目录](benchmarks/PROFILES.md)中查看原始 JSON。添加测量文件不会更改运行设置。经过多次独立启动验证的策略分别存放在[设备](profiles/devices/)、[CPU 分块](profiles/panels/)、[Python](profiles/python/) 和 [CUDA 图](profiles/execution/)目录。

SDK 和 wheel 不包含测量数据。参见[单独打包和验证测量数据 ZIP](docs/benchmark-archive.ko.md)。

```bash
python3 tools/profile_catalog.py
python3 tools/profile_catalog.py --kind panel --json
python3 tools/profile_catalog.py --kind device --target raspberry-pi-zero-w --json
```

### 创建设备性能档案

将 `target` 改为能标识开发板和操作系统的名称。`--raw` 保留每次请求耗时。针对 ARMv6 构建时还可添加 `-DAXON_WITH_ARMV6_TILES=ON`。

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

### 根据运行环境自动配置

`Runtime::initialize()` 读取允许使用的 CPU、支持的指令集、内存限制和任务配置，生成执行计划。[`axon_profile`](tools/profile.cpp) 的 `--profile` 选项与 C++ 的 `axon::Profile` 使用相同的策略名称。

| 取值 | 选择标准 |
|---|---|
| `balanced` | 默认策略。兼顾执行时间的中位数和第 95 百分位数。 |
| `embedded` | 优先选择执行时间中位数下降且第 95 百分位数不增加的实现。 |
| `latency` | 优先降低尾延迟。 |
| `throughput` | 优先提高重复任务的吞吐量，允许并行执行相互独立的任务。 |

### 创建校准缓存

`--inspect` 仅显示硬件信息。以下命令为 64×256 矩阵向量乘法和 1,024 点实数 FFT 校准计算内核。缓存目录只应允许当前用户访问。

```bash
cache_dir="$HOME/.cache/axon"
mkdir -p -m 700 "$cache_dir"
./build/axon_profile --profile embedded --cache-dir "$cache_dir" \
  --tune-kernels --numeric matmul,f32,auto,64,1,256 --numeric rfft,f32,auto,1024
```

首次写入时，工具显示 `cache=written`。使用相同的构建版本、设备和任务配置再次运行时，命中缓存后会显示 `cache=hit`。`--retune` 会重新校准，`--cache-only` 则在未命中缓存时跳过校准。

在 C++ 中，初始化前设置 `RuntimeOptions.cache_directory`。留空时不会保存文件。

### 创建数据库校准缓存

安装 SQLite 3.37 或更高版本的开发文件后，使用 [`axon_db_profile`](tools/db_profile.cpp) 在临时文件上比较批量大小。工具以 JSON 格式输出结果并删除临时数据库。

```bash
cmake -S . -B build-sqlite -DCMAKE_BUILD_TYPE=Release \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_SQLITE=ON -DBUILD_TESTING=OFF
cmake --build build-sqlite --parallel 2 --target axon_db_profile
cache_dir="$HOME/.cache/axon"
mkdir -p -m 700 "$cache_dir"
./build-sqlite/axon_db_profile --driver sqlite --profile embedded --cache-dir "$cache_dir"
```

应用初始化时，使用与运行条件匹配的键调用 [`load_batch_profile()` 和 `configure_batch()`](include/axon/db/profile.hpp)。`configure_batch()` 设置 PostgreSQL 的流水线上限。应用根据建议行数 `rows` 组织批量写入。`rows=0` 表示没有符合条件的候选方案。[PostgreSQL 配置生成步骤](docs/database.ko.md#db-프로파일-만들기)

### 为设备生成 RT 性能档案

[`tools/rt_scaling.py`](tools/rt_scaling.py) 会改变工作进程数，记录各配置下的延迟、错过截止时间的次数和 CPU 使用率。每个工作进程每 1 毫秒执行一次矩阵向量乘法。工具将这些数据与设备信息、内核版本和 CPU 绑定情况一同写入 JSON 文件。该文件用于保存设备的性能档案，运行时不会自动读取。

目标设备需要 Python 3 和 PREEMPT_RT 内核。运行账户需要具备设置 `SCHED_FIFO` 调度策略和锁定内存的权限。在上述构建目录中编译周期任务工具，然后查看 `axon_rt_profile` 输出中的 `allowed_cpus`，确认可用的逻辑 CPU 编号。

```bash
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build --parallel 2 --target axon_periodic_bench axon_rt_profile axon_profile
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
python3 tools/profile_catalog.py --write-index
```

工具会自动为新设备创建目录。再次采集同一设备的数据时，使用新的 UTC 时间戳创建文件。将生成的 JSON 文件和更新后的 [`INDEX.md`](benchmarks/rt-scaling/INDEX.md) 一并提交到 Git。
