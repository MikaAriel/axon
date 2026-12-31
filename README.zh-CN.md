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
  <strong>用 AXON 加速你的 Python 项目吧！</strong><br>
  AXON 是面向重复计算、AI 推理和低延迟数据处理的开源 C++23 运行时。<br>
  保留熟悉的 NumPy 数组接口，同时复用预先准备的执行计划和工作区。从嵌入式 Linux 开发板到 CPU/GPU 服务器，一起探索适合你的执行路径。
</p>

<p align="center">
  <a href="#ai-应用领域">AI 应用领域</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#python-与-numpy-集成">Python</a> ·
  <a href="#模块结构">模块结构</a> ·
  <a href="#内存结构与指令执行顺序">内存与执行顺序</a> ·
  <a href="#模型推理与内存复用">模型推理</a> ·
  <a href="#cuda-数据传输">CUDA</a> ·
  <a href="#协同计算与分布式执行">协同计算与分布式执行</a> ·
  <a href="#数据库">数据库</a> ·
  <a href="#构建">构建</a> ·
  <a href="#已测试的硬件">硬件</a> ·
  <a href="#运行配置与性能档案">性能档案</a>
</p>

<p align="center">
  <a href="#预分配缓冲区和对象存储空间"><img src="docs/assets/readme/memory.svg" width="23%" alt="内存 · 缓冲区与对象池"></a>
  <a href="docs/arrays.ko.md"><img src="docs/assets/readme/compute.svg" width="23%" alt="计算 · 统一数组接口与计算图"></a>
  <a href="docs/rt-slots.ko.md"><img src="docs/assets/readme/realtime.svg" width="23%" alt="实时任务 · 固定槽位与 CPU 隔离"></a>
  <a href="#传输路径"><img src="docs/assets/readme/transport.svg" width="23%" alt="通信 · 传输路径"></a>
</p>

## 欢迎使用 AXON

你的 Python 项目是否需要反复执行相同的计算？无论是传感器数据处理还是 AI 模型推理，内存分配和数据传输也会消耗时间。AXON 希望帮助你同时优化计算与数据流。

- **让 Python 工作负载更高效：** 使用熟悉的 NumPy 数组，体验准备好的矩阵运算和 FFT。[从 Python 示例开始](#python-与-numpy-集成)
- **轻量运行 AI 模型：** 对支持的静态 FP32 模型，可尝试 C++ 原生推理及可选的 CUDA 路径。[探索模型推理](#模型推理与内存复用)
- **在自己的设备上了解性能：** 借助内存池、固定槽位、执行路径与性能档案进行比较。[探索性能档案](#运行配置与性能档案)
- **随应用灵活扩展：** 根据项目需要选择嵌入式 Linux、服务器、共享内存、网络与数据库相关模块。[了解模块结构](#模块结构)

不必先了解所有配置才能开始。从一个小示例入手，再逐步探索适合自己项目的功能。AXON 采用 MIT 开源许可证，欢迎分享实际应用和反馈。

## AI 应用领域

AXON 可作为 **Physical AI（物理 AI）、机器人、边缘 AI、AI 推理服务及国防与航空航天软件开发**的重复计算与数据传输基础库。欢迎这些领域的开发者使用 AXON，并分享实际工作负载及测量结果。

| 领域 | 应用示例 | AXON 相关功能 |
|---|---|---|
| Physical AI 与机器人 | 传感器输入预处理、机器人状态估计与策略模型推理 | [周期执行槽](docs/rt-slots.ko.md)、[数值计算内核](docs/numeric-kernels.ko.md)、[模型推理](docs/inference.md) |
| 边缘 AI 与嵌入式 AI | 嵌入式 Linux 设备上的本地推理、重复传感器处理 | [轻量运行时](docs/embedded-runtime.ko.md)、内存池、[自动性能分析](docs/automatic-profiling.ko.md) |
| 工业 AI 与智能工厂 | 设备监测、异常检测、机器视觉模型的输入输出处理 | [帧传输](docs/cpu-frames.ko.md)、[数组与计算图](docs/arrays.ko.md)、[CUDA](docs/cuda-engine.ko.md) |
| 国防与航空航天软件开发 | 开发与测试环境中的重复计算、设备健康监测、维护数据分析 | [运行时资源](docs/embedded-runtime.ko.md)、[数值计算内核](docs/numeric-kernels.ko.md)、[本地数据传输](docs/local-pipeline.ko.md) |
| AI 推理基础设施 | CPU/GPU 推理、多请求延迟测量、异构设备数据传输 | [推理会话](docs/inference-session.ko.md)、[延迟约束](docs/inference-latency.ko.md)、[数据库与推理流水线](docs/database-inference.ko.md) |

这些是现有运行时的潜在应用领域，并不表示提供完整机器人控制或视觉技术栈、支持所有模型、保证硬实时性或获得安全认证。实际部署时，需要在目标设备和工作负载下验证正确性、延迟和截止期限超时情况。欢迎参考[测量记录](benchmarks/)及[贡献指南](CONTRIBUTING.md)，分享新的应用案例。

## 快速开始

从你最熟悉的语言或任务开始吧，先体验一个小示例，再将它接入自己的项目。

| 应用场景 | 推荐 API | 复用的资源 |
|---|---|---|
| 将相同权重应用于每次传入的 NumPy 数组 | [`rt.prepare_product(x, w)`](#python-与-numpy-集成) | 权重副本、工作区、输出数组 |
| 在固定数组中仅更新输入值 | [`rt.prepare_matmul`](#固定缓冲区与-fft)、`rt.prepare_chain` | 输入输出绑定、中间缓冲区 |
| 用 C++ 执行静态 FP32 模型 | [推理 SDK 用法](#模型推理与内存复用) · [转换为 AXIR](docs/inference.md) | 常驻权重、最后一次读取后可复用的工作区 |
| 按延迟目标选择执行路径 | [`Session` 的准备与验证](docs/inference-session.ko.md) · [资源与截止时间管理](docs/inference-latency.ko.md) | 设备性能档案、固定槽位 |
| 运行 TensorRT 引擎 | [`TensorRTSlot` 与传输对比](docs/inference-tensorrt.ko.md) | 固定的 GPU 地址和页锁定输入输出缓冲区 |
| 在 C++ 中按周期处理帧 | [`Runtime::prepare_gemv`](#cpp-sdk)、[`SlotWorker`](docs/rt-slots.ko.md) | 数值计算计划、固定槽位、内存池 |
| 让权重常驻 GPU，每次更换输入 | [`rt.prepare_cuda_slots`](#cuda-数据传输) | GPU 数组、传输缓冲区、执行流 |
| 在进程或服务器之间传递请求 | [`Peer`、`Server`](#传输路径) | 请求槽位和通信通道 |
| 读取单个值或批量写入 | [`db::Pool`](#数据库) 的 `execute()` 和 `execute_batch()` | 连接池 |
| 从数据库读取输入并确认推理结果已被消费 | [`db::InferencePipeline`](docs/database-inference.ko.md) | 预处理语句、FP32 输入缓冲区和推理会话 |
| 将周期任务中的数据库写入交给专用线程 | [`db::Worker`](#数据库) | 固定槽位和数据库连接 |

### 安装 Python 包

如果想快速在 Python 中体验 AXON，CPU 版软件包是一个简单的起点。

在 Linux 上准备好 CPython 3.10 或更高版本、对应的开发头文件和 C++23 编译器，然后在仓库根目录执行安装。发行包名为 `axon-runtime`，在代码中用 `import axon` 导入。

```bash
python3 -m venv .venv
. .venv/bin/activate
CMAKE_BUILD_PARALLEL_LEVEL=2 python -m pip install .
python -m pip check
```

[CPU wheel](docs/install-python.ko.md) 使用 NumPy 2.x、内置 CPU 内核和本地工作线程。如果需要 CUDA、外部 BLAS、oneTBB 或 gRPC，也可以选择 [CMake 构建](#构建)。

<a id="cpp-sdk"></a>

### C++ SDK

如果更喜欢原生应用，也可以直接使用 C++ SDK，从一个矩阵向量乘法示例开始。

<details>
<summary>从安装 CPU SDK 到运行矩阵向量乘法</summary>

在 Linux 上准备 CMake 3.20 或更高版本、Make，以及支持 C++23 的编译器和标准库。在仓库根目录运行以下命令，将 CPU 版 SDK 安装到 `build/cpu/sdk`，并查看可用的 CPU 和指令集。`cpu` 预设使用 Unix Makefiles，无需 gRPC。

```bash
cmake --preset cpu
cmake --build --preset cpu
cmake --install build/cpu --component sdk
./build/cpu/sdk/bin/axon_profile --inspect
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

以下 `build/example/main.cpp` 示例计算 2×3 矩阵与向量的乘积。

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

在仓库根目录构建并运行，程序会输出 `14 32`。

```bash
cmake -S build/example -B build/demo -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/cpu/sdk"
cmake --build build/demo --parallel 2
./build/demo/axon_demo
```

`Runtime::start` 返回已初始化的运行时。`math::matrix(a, 3)` 将连续存储的元素按 3 列排列，自动推算行数。矩阵尺寸和内存布局相同时，可以复用 `plan`。`numeric_only` 会跳过整数运算校准和 oneTBB 初始化。如需并行执行批处理，可以省略此选项。

使用数组 API 时，先调用 `auto ctx = runtime.arrays();`。通过 `ctx.borrow_host(a, 3)` 可直接引用现有数组，无需复制。`ctx.empty_host<float>(2)` 则分配一个含两个元素的列向量。在所有切片使用完毕之前，须保持原数组有效且地址不变。

</details>

## Python 与 NumPy 集成

单次计算可直接调用 `axon.matmul(x, w, out=out)`。如果每帧都执行相同计算，可以尝试**在循环外准备计划**，从而复用工作区。下面的代码对 256 个传感器各自的三个读数应用相同的权重。即使每帧的数组地址不同，一次调用也能处理全部行。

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

- `prepare_product` 在准备时复制权重 `w`，之后修改原数组不会影响计算结果。`expected_calls` 指定预计调用次数，供选择执行路径时参考。
- `plan(frame)` 会复用默认输出数组。若要保留结果，可以用 `out = np.empty((256, 1), dtype=x.dtype)` 分配独立数组，再调用 `plan(frame, out=out)`。
- 使用表达式时，也可通过 `rt.prepare(lambda frame, weights: frame @ weights, x, w, constants="weights")` 固定权重。`constants=(1,)` 同样指定第二个参数。如果每次都要更换权重，准备计划时省略 `constants`，执行时调用 `plan(frame, w)`。
- `prepare` 支持从左到右求值的二维矩阵乘法表达式。在 CPU 上，C++ 先检查形状、数据类型、内存对齐和输出写权限，然后释放 GIL 执行计算。此接口不编译任意 Python 函数。
- 支持按照要求对齐、采用本机字节序且按 C 顺序连续存储的 `float32` 或 `float64` 数组。表达式接口仅将与输出重叠的可变输入复制到工作区。可通过 `plan.transfer_stats["last_snapshot_bytes"]` 查看复制的字节数。
- 执行期间数组必须保持有效且不被修改；并发调用需要独立的计划和输出。

[输入输出约定](docs/python-boundary.ko.md) · [自动选择设备](docs/automatic-runtime.ko.md) · [直接写入帧](docs/cpu-frames.ko.md)

### 固定缓冲区与 FFT

如果数组地址也固定，只需绑定一次输入和输出。`execute()` 每次都使用相同的数组。下面的示例从内存池借出一个数组，同时用作矩阵乘法的输出和实数 FFT 的输入。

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

两次执行的前两个结果分别为 `[14.0, 32.0]` 和 `[10.0, 28.0]`，频谱形状为 `(129,)`。固定矩阵乘法的输入与输出不能重叠。计划和所有视图都释放引用后，内存块才会归还到池中。 通过 `product.kernel` 和 `product.provider` 查看实际使用的内核和计算库，通过 `rt.last_selection` 查看选择原因。

| 需求 | 使用方法 |
|---|---|
| 固定权重的原始数组发生变化后，仍使用准备时的值 | 将同一 Runtime 的 `rt.constant(B)` 传给 `rt.prepare_matmul` |
| 连乘多个矩阵时复用中间数组 | 用 `rt.prepare_chain([A, B, C], out=out)` 准备计划，然后调用 `execute()` |
| 限制 `(X @ W) @ V` 的中间数组大小 | 在 CPU 表达式接口中指定每块的行数，例如 [`tile_rows=4096`](docs/cpu-tiles.ko.md)。当 FP32 中间结果有 32 列时，每块占 512 KiB |
| 将帧传给其他进程 | 用 [`axon_frames.FrameWriter`](docs/cpu-frames.ko.md) 直接写入 Linux memfd，封存后以只读方式映射 |

[Python API](docs/python.ko.md) · [传感器与 FFT 示例](docs/sensor.ko.md) · [数值内核与 SIMD](docs/numeric-kernels.ko.md)

## 模块结构

不必一次引入整个框架，可以按应用需求挑选相应的模块。

| 模块 | 主要 API | 功能 |
|---|---|---|
| [运行时](include/axon/runtime.hpp) | `Runtime`, `RuntimeResources` | 查询 CPU 指令集和资源限制，选择计算内核，管理工作线程和内存预算 |
| [内存](include/axon/memory.hpp) | `Pool`, `Arena`, `Frame` | 按大小预分配内存块，复用对象和帧，跨线程批量归还内存块 |
| [数值计算](include/axon/numeric.hpp) | `NumericPlan`, `NumericBatchPlan` | 矩阵向量乘法和矩阵乘法（内置 SIMD 内核、OpenBLAS、oneMKL），实数和复数 FFT 及逆变换（内置内核、oneMKL） |
| [数组与计算图](docs/arrays.ko.md) | `ArrayContext`, `ArrayPlan` | 管理 CPU 和 CUDA 数组，分配页锁定主机内存和 GPU 显存，在不同算子之间复用中间缓冲区 |
| [模型推理](docs/inference.md) | [`Engine`](include/axon/inference.hpp), [`Session`](include/axon/inference_session.hpp) | 校验 AXIR，实测并选择 CPU 或 CUDA 执行路径，控制请求准入 |
| [实时任务](docs/rt-slots.ko.md) | `PeriodicTimer`, `SlotWorker` | 周期性执行任务，通过固定槽位提交任务并收取结果，绑定 CPU，锁定内存 |
| [本地通信](docs/local-pipeline.ko.md) | `LocalPeer`, `SlotHub` | 进程内工作线程与消息队列，进程间共享内存槽位 |
| [网络](include/axon/net.hpp) | `Peer`, `Server` | Unix 域套接字、共享内存、gRPC 与双向 TLS 认证、mDNS 服务发现、可选的 RDMA 传输 |
| [数据库](docs/database.ko.md) | `db::Pool`, `db::Statement`, `db::Worker` | 连接池、事务、预处理语句、批量写入、游标和固定槽位工作线程 |
| [C 接口](include/axon/runtime.h) | `axon_runtime`, `axon_buffer_pool` | 运行时、[内存](include/axon/memory.h)、[数值计算](include/axon/numeric.h)和[数组](include/axon/array.h)的 C API |

## 内存结构与指令执行顺序

内存分配和复制也会影响计算耗时。接下来的图示和示例帮助你了解 AXON 如何复用资源。

重复执行同一计算时，先明确**谁拥有缓冲区**，以及**哪条指令最后读取其中的数据**。以下各图展示 C++ 内存池、前文的 Python 示例和 CUDA 槽位的执行流程。箭头表示所有权转移或计算依赖，实际的数据复制用 `memcpy`、`H2D` 和 `D2H` 标出。

### 内存块的生命周期

C++ 的 [`memory::Pool`](include/axon/memory/pool.hpp) 按大小管理内存块，每个块的起始地址按 64 字节对齐。`try_acquire(n)` 成功时会将请求的区域清零，并返回独占写入权的 `Buffer`。之后可以选择以下三种用法之一。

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

- **直接使用** — 销毁 `Buffer` 时，内存块会归还给池。归还或调用 `freeze()` 后，之前的可写视图不再有效。
- **共享只读数据** — `std::move(buf).freeze()` 将同一内存块交给只读的 [`Frame`](include/axon/memory/frame.hpp)。最后一个引用释放时，内存块才会归还给池。跨进程传递数据还需单独对 memfd 加封。
- **在一次请求中多次分配** — [`Arena`](include/axon/memory/arena.hpp) 在接管的内存块内顺序分配空间。销毁所有对象后，调用 `reset()` 即可从头复用这块空间。剩余空间不足时分配失败。只有销毁 Arena 才会将内存块归还给池。

### 预分配缓冲区和对象存储空间

想减少重复内存分配时，可以尝试使用预先准备的内存池。

[`memory::Pool`](include/axon/memory/pool.hpp) 用 `{块大小（字节）, 初始块数, 最大块数}` 定义每个内存块规格。`{1024, 8, 8}` 预先分配 8 个 1 KiB 的块，`{1024, 2, 8}` 则从 2 个块开始，按需扩展至 8 个。当 8 个块都在使用时，`pool.try_acquire(1024)` 会返回 `status::busy` 错误。此时不会改用更大的内存块，也不会从堆上分配。

`PoolStats` 按整块统计数据区大小。指定 [`MemoryBudget`](include/axon/memory/budget.hpp) 后，内存池的管理信息也会占用预算。

`embedded` 指定运行策略。运行时的帧池默认关闭。使用 `./build/axon_profile --memory-budget 8192 --frame-bytes 1024 --simultaneous 8 --pool-policy required` 可固定预分配 8 个 1 KiB 的内存块。

### 线程本地内存池与请求存储

对于多线程工作负载，还可以管理内存块的归还和请求存储。

[`Pool::local`](src/pool.cpp) 只允许创建内存池的线程申请内存块。如果其他线程释放了最后一个引用，内存块会进入 `pending` 队列。创建线程在下次申请内存块或调用 `stats()` 时批量回收这些块。用 `pool.release_frames(frames, 32)` 可以批量归还来自同一内存池的帧。在 [`Peer` 配置](bulk.example.yaml)中，`frame_pool` 指定帧存储池，`queue_slots` 设置队列容量，`request_slots` 设置等待响应的请求可用的槽位数。

使用 `pool.copy_body(body)` 可将完整数据一次复制到池中的内存块。头部与正文分开时可用 `peer.copy_body(prefix, body)` 合并。只写入部分数据时，`pool.try_frame(size, fill)` 会将未写入的字节保持为零。

### 执行计划与内存上限

不同任务可能适合不同的执行策略。可以比较计划所需的资源，找到适合应用的设置。

在 Python 中，调用方传入的 NumPy 数组、计划持有的工作区和设备内存各有自己的生命周期。

| 存储区域 | 分配方式 | 何时可以复用 |
|---|---|---|
| 输入帧与 `out` | 调用方用 NumPy 准备 | 同步调用返回后。如需保留结果，下次调用时请传入另一个 `out` |
| [`BufferPool`](src/python_pool.cpp) 内存块 | 借用固定槽位，将其作为 NumPy 数组提供给调用方 | 数组及持有该数组的视图和计划都释放最后一个引用后 |
| [`HostArena`](python/_axon_planner.py) | 准备计划时使用指定的池，或查找大小合适的空闲块，必要时在预算内增配 | 归还后可在下次准备计划时复用。未配置池和 Arena 时，AXON 用 `np.empty` 分配[部分临时数组](python/_axon_policy.py) |
| C++ [`GraphPlan`](src/graph.cpp) | 准备计划时为每个执行槽位分配工作块 | 图中最后一个使用者读完某个中间值后，其空间即可分配给其他中间值。执行结束后归还槽位，计划继续持有工作块 |
| CUDA 槽位 | 准备计划时分配设备端输入、中间值、输出及可选的页锁定主机缓冲区 | 同步执行结束或设备端结果归还后 |

Python 的默认设置为 `device="cpu"` 和 `policy="auto"`。还可以将[执行策略](docs/automatic-runtime.ko.md#실행-정책)设为 `latency`、`throughput` 或 `realtime`。通过 `rt.hardware_profile` 查看可用 CPU 和内存上限。

- **CPU** — [数值内核](docs/numeric-kernels.ko.md)根据形状和支持的指令集选择标量、NEON、AVX2 与 FMA 或 AVX-512 路径。输出为 2～7 列的 FP32 矩阵乘法还可使用专用 AVX2 路径。启用外部计算库的构建可比较 OpenBLAS 与 oneMKL。
- **批处理** — [`Runtime::prepare_numeric_batch()`](docs/execution.ko.md) 可比较独立任务的串行执行和 oneTBB 并行执行。通过 `batch_capacity` 和 `batch_slots` 预留检查输出是否重叠所需的空间。
- **计算图** — C++ [`GraphPlan`](docs/graph-lifetime.ko.md) 在最后一个使用者读完数据后复用临时空间。可选的 `GraphLayout::compact` 让生命周期不重叠的 CPU 临时缓冲区占用更少空间。如果无法紧凑布局，则保留默认内存区域。
- **内存** — Python `Runtime(memory_limit="64MiB")` 限制 AXON 管理的主机内存。可用 `rt.memory_stats()` 查看预留量和峰值。外部 NumPy 数组、进程整体 RSS 和 GPU 显存需分别统计。
- **周期执行** — 使用[固定槽位与 PREEMPT_RT](docs/rt-slots.ko.md) 时，应在执行前准备好内存池和工作线程。Python 固定计划的 `deadline_us` 在计算完成后检查截止时间，因此即使抛出 `TimeoutError`，结果也可能已写入输出。AXON 不提供硬实时保证。

[执行策略](docs/runtime-policy.ko.md) · [准备成本与盈亏平衡点](docs/tuning-costs.ko.md) · [嵌入式配置](docs/embedded-runtime.ko.md) · [比较 Python 准备与传输开销](docs/benchmark-python-total.ko.md)

### 每次接收新数组的 CPU 调用

第一个示例中的 `rt.prepare_product(x, w, expected_calls=1000)` 按参数顺序执行矩阵乘法，无需解析表达式。`rt.prepare(fn, …)` 使用的[运行时表达式缓存](python/_axon_runtime.py)只记录操作数顺序。这两种方式都由计划持有权重副本、默认输出和输入暂存区。准备时还会将示例输入 `x` 复制到预留的槽位。下图中的条件复制适用于之后的每次调用。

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

上图展示调用成功时的流程。[C++ 入口](src/python_expression.inc)在计算前会拒绝不可写的输出或形状不匹配的数组。只要输入 `frame` 与输出有部分重叠，AXON 就会先保存整份输入。在 FP32 `256 × 3` 示例中，无重叠时 `last_snapshot_bytes` 为 0，有重叠时为 3,072。该计数不包括准备计划时复制的权重。

### 通过固定缓冲区连接矩阵乘法与 FFT

第二个示例用**同一个 `out` 数组**作为 `product` 的输出和 `fft` 的输入。[`graph.execute()`](src/python.cpp) 先检查所有步骤的缓冲区绑定，再一次性释放 GIL，按注册顺序执行各步骤。如果某一步失败，则跳过后续步骤。

```mermaid
flowchart LR
    A["a · FP32<br/>256 × 3"] --> M["GEMV"]
    X["x · FP32<br/>3"] --> M
    M --> B[("out · FP32<br/>1,024 B")]
    B --> F["RFFT"]
    F --> Y["complex64<br/>129 bins"]
```

内存池提供的 1,024 字节用于存放 256 个中间值。129 个频点的复数结果存储在独立数组中，占用 1,032 字节。输入和内核工作区的内存需另计。在 CPU 上，`prepare_chain` 从左到右执行乘法，交替使用至多两个中间缓冲区。例如，`A @ B @ C @ D @ E` 的写入顺序为 `scratch[0] → scratch[1] → scratch[0] → out`。

<details>
<summary>CPU 指令顺序示例 · 使用 AVX2 和 FMA 处理 8 行传感器数据</summary>

假设[内核选择器](src/matmul.cpp)为本例选中了 `gemv_short_avx2_fma`。[`short_gemv<3>`](src/matmul_simd.inc) 将三个权重分别广播到各自向量的 8 个通道中，每次处理 8 行，共执行 32 次。每个通道计算一个传感器的结果。

```text
a[8 × 3]  →  3 × loadu  →  permute + shuffle  →  c0, c1, c2
s0         =  c0 × x[0]
s1         =  fmadd(c1, x[1], s0)
s2         =  fmadd(c2, x[2], s1)
out[8]    ←  storeu(s2)
```

`c0`、`c1` 和 `c2` 分别是从这 8 行中取出同一列组成的向量。如果 CPU 不支持 FMA，乘法和加法就分开执行。NEON 路径每次处理 4 行。剩余行数不足以填满向量时，使用标量计算。图中顺序表示源码中的数据依赖关系，CPU 实际发射指令的顺序可能不同。

</details>

### 模型推理与内存复用

希望推理主机不再依赖 Python？可以通过 AXON 的原生运行时尝试运行支持的模型。

**[第二轮内核测试](benchmarks/inference/kernel-followup.ko.md)**使用相同的 FP32 输入，计时到主机读完整个输出。各列为 10 个进程分别测得的 p50 / p99 的中位数，单位为 µs。单头 Attention 有 32 个查询，宽度为 64，K/V 固定，共 64 个词元。

| 模型与设备 | PyTorch | AXON 原路径 | AXON 新候选路径 |
|---|---:|---:|---:|
| Attention · Xeon w3-2423 单线程 | eager 33.34 / 39.09 | AVX2 23.05 / 25.35 | AVX-512 6.82 / 6.91 |
| Attention · RTX PRO 4000 | Graph 35.87 / 39.48 | 融合计算图 17.42 / 23.17 | warp 计算图 19.66 / 28.23 |
| Attention · RTX A4000 | Graph 40.04 / 49.06 | 融合计算图 29.75 / 38.43 | warp 计算图 29.93 / 38.61 |
| MNIST 批量 128 · Xeon 4 线程 | eager 187.30 / 229.06 | 32 列 102.42 / 114.04 | 64 列 102.60 / 114.95 |

- CPU Attention 中，eager 与 AVX-512 的 p50 配对比值中位数为 4.89。GPU 的 warp 内核和 CPU 的 64 列分块均未带来稳定提升。单线程处理批量为 128 的 MNIST 时，ONNX Runtime 快于两种分块方案。
- 在单独的[周期 1 ms、时限 500 µs 测试](benchmarks/inference/kernel-results/arrivals.csv)中，AVX-512 有一次耗时 723.76 µs，未通过验证。Session 选用 AVX2 的 `blocked` 路径，最终验证的 128 次请求全部按时完成。这些测量无法保证硬实时性。
- 启用推理功能的 [Python 扩展](docs/inference.md#python-api)支持用 `axon.prepare` 实测候选路径。也可用 `axon.load_cpu("demo.axir")` 跳过测量，直接加载固定的 CPU 引擎。

[准备时间、吞吐量与内存](benchmarks/inference/kernel-results/inference.csv) · [配对比较与置信区间](benchmarks/inference/kernel-results/pairs.csv) · [原始测量记录](benchmarks/inference/kernel-results/measurements.json.gz)

[第一轮优化后的复测](benchmarks/inference/optimized.ko.md) · [测量表](benchmarks/inference/optimized-results/inference.csv)。RTX PRO 4000 上的 8×64 MLP 包括主机消费输出的 p50 从原 AXON 的 51.13 µs 降至单次等待的 19.43 µs，PyTorch CUDA Graph 为 35.19 µs。

**优化前的测量**

[与 PyTorch 的裸机对比](benchmarks/inference/metal.ko.md) · [推理数据](benchmarks/inference/metal-results/inference.csv) · [训练数据输入](benchmarks/inference/metal-results/training.csv)。在预先转换的 8×64 MLP 上，AXON 从启动到处理完 1,024 次请求的耗时更短。两张 GPU 上预热后的 PyTorch CUDA Graph 延迟更低。所有训练权重更新均由 PyTorch 完成。

[`axon::prepare`](docs/automatic-profiling.ko.md) 启用自动校准和用户专用缓存。指定周期和截止时间时，先使用相同的可执行文件和负载运行 `--profiling qualify` 离线验证，再用 `--profiling auto` 启动。记录缺失或过期时会拒绝启动。CLI 和 `Session::prepare` 仍默认使用 `standard`。另见[延迟监测](docs/performance-guard.ko.md)和[数据库路径选择](docs/database-inference.ko.md)。使用 CUDA 需要明确授权使用空闲 GPU。

将可信的 `torch.export` 模型[转换为 AXIR](docs/inference.md#run-a-synthetic-model) 后，运行时无需 Python 或 PyTorch。推理模块支持固定形状的 FP32 模型，不支持训练和动态形状，遇到不支持的算子会拒绝加载。

安装 OpenSSL 开发头文件后，在仓库根目录构建 CPU 版推理工具。转换合成模型需要 PyTorch 和 NumPy。`export_model` 需要已调用 `.eval()` 的可信 CPU 模型和一个在 CPU 上连续存储的二维 FP32 输入矩阵。[转换含高维中间张量的模型](docs/inference.md#packed-tensor-graphs)时可指定 `packed=True`。请使用尚不存在的输出文件。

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

C++ 应用链接 `axon::inference` 后，可通过 `Engine::load` 加载模型并反复调用 `run`。如需自动选择路径，使用 `Session::prepare`。`latency` 优先考虑延迟，`throughput` 优先考虑吞吐量，`strict` 根据截止前的剩余时间限制请求准入。`Session::explain()` 以 JSON 返回选中和排除各条路径的原因。

使用 [`axon::inference` 的 Session API](include/axon/inference_session.hpp) 时，声明 `using namespace std::chrono_literals;` 后，可用 `auto session = axon::prepare("demo.axir", {.latency = 1ms});` 指定目标延迟。在循环外用 `auto y = session.make_output();` 分配输出缓冲区，再反复调用 `session.run(x, y)`。

`--expected-calls` 指每次准备后的预计调用次数，`--samples` 指每个测量窗口的样本数，两者默认为 128。[独立进程的总耗时比较](benchmarks/inference/total.md)包括准备和消费所有输出的时间。使用 `Session::try_consume` 可测量到应用回调结束，通过 `delivery_late` 检查是否超过截止时间。

**CPU 与 CUDA**　[CPU 版](docs/inference-cpu.ko.md)根据形状比较按行分块方案和线程数。[合成注意力测试](benchmarks/inference/grouped.md)使用单个 AVX2/FMA 线程，直接读取从输入生成的 K，省去转置复制。计时包含对全部输出进行 FP64 求和。对于 6 组 × 5 个词元 × 宽度 64，p50 从 25.04～25.06 µs 降至 13.64～13.66 µs。对于 2 × 64 × 64，虽然节省了 16,384 字节临时空间，p50 却从 199.27～199.34 µs 升至 240.04～241.66 µs。

在 CUDA 版 `Session` 中，将 `CUDA_VISIBLE_DEVICES` 设为一张获准使用的空闲 GPU 的完整 UUID，并指定 `--device auto --cuda-idle`。系统会实测适用的算子融合与 CUDA Graph 重放方案。重放不能与队列工作线程、分块传输或 Green Context 同时使用。即使划分了 SM，L2、HBM 和 PCIe 仍是共享资源。

**TensorRT**　[可选的执行器](docs/inference-tensorrt.ko.md)使用独立获取的 SHA-256 校验可信引擎，要求输入和输出各为一个静态二维 FP32 数组。`run_pinned` 在同一条流上提交输入传输、推理和输出传输，最后同步一次。[合成 FP32 MLP 测试](benchmarks/inference/tensorrt-synthetic.csv)保持传输量相同，与逐阶段同步进行比较。计入全部输出求和后，RTX A4000 的 p50 从 31.03～36.85 µs 降至 20.23～22.00 µs，RTX PRO 4000 Blackwell 从 31.06～31.44 µs 降至 15.07～15.13 µs。TensorRT 已在 SM86 和 SM120 上实测，尚未在 SM70 和 SM75 上实测。

**周期请求验证**　以上闭环测试无法验证周期请求是否按时完成。同时指定截止时间和周期后，`standard` 和 `qualify` 会[按预定到达时刻回放请求](benchmarks/inference/arrivals.md)。只有 `qualify` 会保存通过验证的记录。`auto` 检查记录并执行短时测试。单独编译的 C++ 应用需要自行验证。

在 [10 组 CPU 重启测试](benchmarks/inference/automatic.md)中，完整回放和复用验证记录的准备时间中位数分别为 227.68 ms 和 16.70 ms。准备完成后，单次推理和结果求和的时间中位数分别为 85.82 µs 和 78.72 µs。

验证从计划到达时刻计时至结果消费完毕。分母包括所有计划请求，队列已满和拒绝接收的请求也计入。调优后会按同一时间表独立复测。若没有合格路径，CLI 返回 `qualified=false` 和退出码 2。[CPU 与 GPU 合成矩阵乘法测试](benchmarks/inference/arrivals-gpu.md)中，向两个槽位同时提交三个请求时，每 128 个计划请求中有 42 个因槽位已满而无法接收。通过验证只说明满足实测条件，无法证明最坏执行时间，也不保证硬实时。

### CUDA 数据传输

使用 GPU 时，除了计算时间，也可以全面比较主机和设备之间的数据传输开销。

在启用 CUDA 的构建中，指定 `device="auto"` 可自动选择 CPU 或 GPU。[`ArrayContext::tune()`](docs/arrays.ko.md) 在比较时计入主机输入的传输和同步开销。`copy_never` 会拒绝需要 AXON 复制数据的计划。

先将 `W` 和 `V` 上传到 GPU，再用 `rt.prepare_cuda_slots([x, W, V], stage_host=True, mode="chained", transfer="whole")` 准备一个槽位。[`slot.execute(x, out=out)`](src/python_exchange.inc) 检查输入和输出后，按下图所示顺序处理一帧。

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

AXON 将[传输与计算](src/array.cpp)依次提交到同一条流，最后只等待一次。该路径每帧包含两次主机内存复制和两次主机与设备间的传输。如果能用 `stage_host=False` 直接绑定同一上下文中创建的两个独立页锁定缓冲区，就可省去两次主机内存复制。[`borrow()`](python/_axon_runtime.py) 可省去 D2H 传输。归还槽位之前需要完成 GPU 上所有使用该结果的操作。

| 数据位置与使用方式 | 推荐路径 |
|---|---|
| 权重固定，NumPy 输入每次变化 | 用 [`rt.cuda.upload`](docs/python-device.ko.md) 一次性上传权重，再用 `rt.prepare_cuda_slots(..., stage_host=True)` 复用页锁定主机缓冲区 |
| 数据生产者可以直接填充输入缓冲区 | 用 `rt.cuda.pinned` 创建页锁定数组，将其传给[槽位](docs/host-transfer.ko.md) |
| 下一步运算也在同一 GPU 上执行 | 在 `with slot.borrow(x) as y:` 作用域内使用设备端结果，并在归还槽位前完成运算 |
| 独立的 FP32 批次与固定权重 | [`axon_duplex.prepare`](docs/adaptive-duplex.ko.md) 默认申请一个槽位。仅在 `mode="apply"` 下通过验证后才使用两个槽位。请在 `ticket.wait()` 返回后使用输出 |

常规 `rt.prepare_gemm_pipeline` 的 `update_weights` 在空闲时检查版本，只传输发生变化的区间。`axon_duplex` 专用于固定权重，权重变化后需重新准备计划。

[CUDA 引擎](docs/cuda-engine.ko.md) · [计算图执行与重放](docs/gpu-policy.ko.md) · [主机传输](docs/host-transfer.ko.md) · [GPU 跟踪](docs/gpu-tracing.ko.md)

### 协同计算与分布式执行

如果有多台计算设备，不妨探索如何分配任务及传输数据。

以下实验性模块需在从源码构建时显式启用。默认 CPU wheel 和安装版 C++ SDK 均不包含这些 C++ 构建目标。

| 模块 | 工作方式与适用范围 |
|---|---|
| [PCIe 传输](docs/pcie-copy.ko.md) | 检查设备支持情况和内存上限，比较页锁定内存 DMA、映射主机内存以及可选的 GDRCopy 路径。 |
| [`RowPlan`](docs/heterogeneous.ko.md) | 将 FP32 或 FP64 的 `W @ X` 按输出行分给 CPU 和 GPU 计算。[常驻权重](docs/residency.ko.md)通过版本检查，仅更新发生变化的区间。 |
| [`SplitAttention`](docs/split-attention.ko.md) | 按 token 拆分固定的 K 和 V，合并两个设备分别计算的最大分数、指数之和及加权和，再做归一化。 |
| [AXON Fabric](docs/fabric.ko.md) | 保留[各工作节点的数据](docs/fabric-resident.ko.md)，在[执行计划](docs/fabric-planner.ko.md)中比较准备、排队、通信、计算与合并成本。如果没有通过验证的远程方案，则使用可用的本地路径。 |

<details>
<summary>CPU 和 GPU 如何分担同一次矩阵乘法的输出行</summary>

[`RowPlan` 的 `Schedule::overlap` 模式](src/heterogeneous.cpp)先提交 GPU 端的传输和计算任务，再由 CPU 计算其余各行。`g` 是分配给 GPU 的行数。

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

两条路径读取相同的 `X`，写入不同的输出行，无需将部分结果相加。两条路径均执行完毕后才可以使用 `Y`。两条路径实际并行的时长取决于设备和内存带宽。

</details>

[Fabric 传输](docs/fabric-transport.ko.md)在无法确认请求是否已提交时，会按请求 ID 查询结果，避免向其他设备重复提交。[UCX、NCCL 与 NIXL 集成](docs/fabric-vendor.ko.md)需在各环境中单独配置。各设备的显存分别管理。

### 数据库

读取数据库输入和存储模型结果的应用也可以使用 AXON，从一个内存中的 SQLite 示例开始。

启用所需的驱动即可构建 `axon::db`。每个 `db::Pool` 使用一个驱动并连接一个数据库。连接借用、`:name` 参数绑定、事务和批量写入使用统一接口。SQL 语法由所选数据库决定。

开启 `AXON_WITH_SQLITE=ON` 并链接 `axon::db`，即可在内存中运行以下示例。使用 PostgreSQL 时可调用 `Pool::postgresql(dsn)`。重复执行同一条 SQL 时，可以复用连接和预处理语句。[推理流水线](docs/database-inference.ko.md) 支持通过 `run()` 和 `run_at()` 等待执行完成。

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

- [`db::query_array()`](include/axon/db/array.hpp) 将查询结果写入池中的内存块，直接以只读 FP64 数组的形式提供。内存池耗尽时会在读取下一行前返回 `status::busy`。
- [`db::Worker`](include/axon/db/worker.hpp) 在专用线程中执行写入。周期任务通过 `try_submit()` 将请求提交到固定槽位，再通过 `try_take()` 获取提交结果。

同时启用数据库和推理功能并链接 `axon::db_inference`。`auto result = app.run(cycle, std::chrono::milliseconds{50});` 提交成功后，即使超过截止时间也会等待最终状态。仅当新结果在期限内完成提交和消费确认时，`result && result->on_time()` 才为真。若投递状态不明，请先用 `ReceiptStore` 核对再决定是否重试。

[合成数据 CPU 测试](benchmarks/db/20261230/README.md) 的输入为 256 行 × 4 列，每秒提供 50 个请求和 100 次后台写入。表中按预处理语句全量读取 → 增量读取排列。总延迟从计划到达时刻算起，涵盖推理、保存结果和记录消费确认，单位为 ms。

| 数据库 | 读取 p50 | 总延迟 p50 | 总延迟 p99 |
|---|---:|---:|---:|
| PostgreSQL | 0.634 → 0.239 | 2.441 → 1.923 | 3.254 → 2.585 |
| SQLite | 0.368 → 0.056 | 3.295 → 2.959 | 4.025 → 3.468 |

两个数据库每次验证仅有 64 个请求，低于自动选择所需的 10,000 个，判定均为 `not_qualified`。另一次 PostgreSQL 1,024 行测试中，增量读取使总延迟 p50 上升。

### 传输路径

对于跨进程或服务器的应用，可以根据环境选择合适的数据传输路径。

- mDNS 默认服务类型为 `_axon-bulk._tcp.local.`。如需连接现有部署，两端的 `discovery.service` 需要使用相同的服务类型。
- `Runtime::network_config()` 根据独立请求数和资源限制确定通道数。`Peer::ask_ordered()` 将键相同的请求分配到同一通道，按顺序发送。
- 当 mDNS 服务的目标地址或协议兼容性发生变化时，AXON 会移除原有候选项并重新发现服务。已发送的请求仍由原连接处理。
- `rdma_pool` 在接收端服务器上预留固定数量的内存块。RDMA 以明文传输有效载荷，因此只能用于可信的隔离网络。

## 构建

不需要安装所有功能，只需选择适合自己项目的构建配置。

独立构建的默认 Bulk 配置和轻量配置均支持安装 [CMake SDK](docs/packaging.ko.md)。使用 `inference` 预设构建后，运行 `cmake --install build/inference --component sdk` 即可将 SDK 安装到 `build/inference/sdk`。如需直接集成源码，请将仓库放在应用的 `axon/` 目录下，并将示例中的 `find_package` 替换为以下两行。[统一头文件](include/axon/axon.hpp)会引入已启用的模块。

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
| `AXON_WITH_CUDA_OPS` | `OFF` | 在 CUDA 构建中通过 NVRTC 编译[行运算、批量矩阵乘法及张量变换](include/axon/abi/operators.h) |
| `AXON_WITH_INFERENCE` | `OFF` | [静态 FP32 推理 SDK 与 CLI](docs/inference.md)。CUDA 版还需启用 `AXON_WITH_CUDA` 和 `AXON_WITH_CUDA_OPS` |
| `AXON_WITH_TENSORRT` | `OFF` | [TensorRT 10.4 及以上的 10.x 版本](docs/inference-tensorrt.ko.md)。需要 CUDA 版推理 SDK，SM70 仅允许 10.4 |
| `AXON_WITH_PCIE` | `OFF` | 适用于 64 位 Linux 的实验性 CUDA 传输槽位。`AXON_WITH_GDRCOPY` 和 `AXON_WITH_CUDA_BATCH_COPY` 需另行启用 |
| `AXON_WITH_HETEROGENEOUS` | `OFF` | `axon::heterogeneous` 行拆分与常驻内存。GPU 分块注意力计算需要 CUDA 和 CUDA_OPS |
| `AXON_WITH_ADAPTIVE` | `OFF` | C++ [工作负载事件](docs/adaptive-events.ko.md)。[CUPTI](docs/adaptive-activity.ko.md) 需通过 `AXON_ADAPTIVE_WITH_CUPTI` 另行启用 |
| `AXON_WITH_FABRIC` | `OFF` | `axon::fabric` 分布式计划。Peer/Server 传输需要 Bulk。可选 `AXON_FABRIC_WITH_UCX` 和 `AXON_FABRIC_WITH_NCCL` |
| `AXON_WITH_LOCAL`, `AXON_WITH_SHM_SLOTS` | `OFF` | 分别启用本地工作线程与共享槽位。使用共享槽位时需单独链接 `axon::shm_slots` |
| `AXON_WITH_BULK` | `ON` | 基于 gRPC、Protobuf 和 yaml-cpp 的通信模块及 [YAML 运行时配置](runtime.example.yaml) |
| `AXON_WITH_MDNS` | 自动检测 | 启用 Bulk 且检测到 `avahi-core` 时默认开启 |
| `AXON_WITH_RDMA` | `OFF` | 在 Bulk 中使用 rdma-core 的 rsockets 接口 |
| `AXON_WITH_DB` | `OFF` | 用于自定义驱动的通用数据库模块 |
| `AXON_WITH_POSTGRESQL`, `AXON_WITH_SQLITE` | `OFF` | 分别启用 PostgreSQL 和 SQLite 驱动 |
| `AXON_WITH_MYSQL`, `AXON_WITH_DUCKDB`, `AXON_WITH_ODBC`, `AXON_WITH_ADBC` | `OFF` | 支持 MySQL、MariaDB、DuckDB、ODBC 和 Arrow ADBC |

启用 `AXON_WITH_ADAPTIVE` 或 `AXON_WITH_FABRIC` 时会同时启用 `AXON_WITH_HETEROGENEOUS`。wheel 中的 Python CPU 观测工具无需这些 C++ 选项。构建支持 CUDA 的 Python 扩展时，请[在 CMake 中同时启用 Python 和 CUDA](docs/python.ko.md#빌드와-설치)。

OpenBLAS 模块需要专用的 PIC 静态库 `libaxon_ob_openblas.a`。oneMKL 支持 Linux x86-64。具体要求见[数值计算模块的检测逻辑](cmake/NumericProviders.cmake)。

C 接口使用 `AXON_RUNTIME_OPTIONS_INIT` 初始化选项，通过 `axon_runtime_create` 和 `axon_runtime_destroy` 管理运行时。现有的[带版本号的 ABI 符号](include/axon/abi/runtime.h)仍可使用。

## 已测试的硬件

我们公开了实际测试的设备及功能，方便你查看与自己环境相近的测量结果。

每行列出对应记录涵盖的设备和功能。构建配置或驱动程序变化后，需要在目标环境中重新验证。

| 硬件 | 运行环境 | 测试范围 |
|---|---|---|
| [Raspberry Pi Zero W Rev 1.1](benchmarks/devices/INDEX.md) | ARMv6 · Raspberry Pi OS 13 | 固定内存池、本地工作线程、矩阵乘法、Python 实数 FFT 和温度传感器 |
| [Intel Xeon E5-2696 v4](benchmarks/runtime.ko.md) | KVM 虚拟机 · x86-64 Linux | 帧池、校准缓存、[Python 执行计划与 CPU 计算图](benchmarks/adaptive-execution-20261228/README.ko.md) |
| [Intel Xeon E5-2696 v4](benchmarks/rt-scaling/INDEX.md) | KVM 虚拟机 · Debian 13 PREEMPT_RT | 使用 1 至 4 个工作线程，以 1 ms 为周期执行矩阵向量乘法和矩阵乘法 |
| [Intel Xeon w3-2423](benchmarks/performance-20261227/xeon/counter-summary.csv) | Linux · x86-64 | AVX2、AVX-512、CPU 和 L1D 计数器 |
| [NVIDIA DGX Spark · GB10](benchmarks/execution/dgx-spark-gb10/) | Linux · AArch64 · CUDA | NEON、CUDA 计算图、[统一内存传输](benchmarks/pcie-20261228/README.md)、[协同计算](benchmarks/heterogeneous-20261228/README.md) |
| [NVIDIA Tesla V100-SXM2-16GB](benchmarks/execution/xeon-e5-2696-v4-kvm-v100/) | Linux · CUDA 12.6 | 锁页主机内存、GPU 常驻数组、cuBLAS 和图重放 |
| [NVIDIA GeForce RTX 2080 Ti](benchmarks/execution/xeon-e5-2696-v4-kvm-2080ti/) | KVM · Linux · CUDA | 设备数组、页锁定和映射内存、计算图执行与行拆分 |
| [NVIDIA RTX A4000 × 2 · RTX PRO 4000 Blackwell](benchmarks/python-fleet-20261227/) | Linux · CUDA | 各 GPU 的 Python 集成、[部分设备上的 GDRCopy](benchmarks/pcie-20261228/README.md)、[Fabric 与 NCCL](benchmarks/fabric-20261228/README.md) |

[QEMU 功能测试](benchmarks/runtime.ko.md)使用 Arm Cortex-A7、Cortex-A53 以及 x86 的 `Nehalem` 和 `max` 模型，验证了指令集检测和计算内核选择。实体设备的性能需要单独测量。

## 运行配置与性能档案

你可以在自己的设备和工作负载上测量执行路径，并复用通过验证的配置。

**测量和应用策略分两个阶段进行。** `benchmarks/` 保存各设备的测量记录，`profiles/` 说明审核流程。当前仓库未附带默认分发的策略 JSON 文件。无需选择文件即可使用默认执行路径。

| 类型 | 用途 | 配置或存储位置 |
|---|---|---|
| 运行策略 | 指定运行时选择实现的标准 | `RuntimeOptions.profile` 或 [`runtime.profile`](runtime.example.yaml) |
| 校准缓存 | 在相同的设备和工作负载下复用 CPU 校准数据 | `<cache-dir>/axon-<缓存键校验和>.profile` |
| [数据库校准缓存](docs/database.ko.md) | 选择 SQLite 和 PostgreSQL 的批量大小以及 PostgreSQL 的流水线设置 | `<cache-dir>/axon-db-<key>.profile` |
| [设备](docs/device-profiles.ko.md) | 按矩阵大小比较直接执行、固定内存池与工作线程 | `benchmarks/devices/<target>/<UTC>.json` |
| [CPU 应用策略](docs/adaptive-execution.ko.md) | 根据调用次数和启动状态验证的固定矩阵乘法路径 | `<private-dir>/<storage-key>.json` · `adaptive.Profiles` |
| [GPU 运算策略](docs/gpu-admission.ko.md) | 选择与设备和构建配置匹配的运算 | `AXON_GPU_PROFILE` 或 `AXON_GPU_PROFILE_DIR/<device_key>.json` |
| [主机传输策略](docs/host-transfer.ko.md) | 选择 CUDA 槽位的传输方式 | `~/.local/share/axon/gpu/transfers/installed/<device_key>.json` 或 `AXON_TRANSFER_PROFILE_DIR` |
| [Python](docs/python.ko.md#python-프로파일) | 按数组形状和调用次数记录执行路径 | `benchmarks/python/<target>/<UTC>.json` |
| [CPU 分块](benchmarks/panels/) | 比较固定矩阵的分块大小、行跨度和预取距离 | `benchmarks/panels/<target>/<YYYYMMDD>-<fingerprint>.json` |
| [CUDA 图](benchmarks/execution/) | 比较分步执行、串联执行与图重放 | `benchmarks/execution/<target>/<UTC>.json` |
| 设备 RT 性能档案 | 记录 Linux PREEMPT_RT 下不同工作进程数对应的周期任务执行情况 | `benchmarks/rt-scaling/<target>/<UTC 时间戳>.json` |

可从[设备性能档案索引](benchmarks/PROFILES.md)查看原始 JSON。测量文件不会更改运行配置。经过多次独立启动验证的配置，其登记步骤见[设备](profiles/devices/)、[CPU 分块](profiles/panels/)、[Python](profiles/python/) 和 [CUDA 计算图](profiles/execution/)。

SDK 和 wheel 不包含测量数据。参见[单独打包和验证测量数据 ZIP](docs/benchmark-archive.ko.md)。

```bash
python3 tools/profile_catalog.py
python3 tools/profile_catalog.py --kind panel --json
python3 tools/profile_catalog.py --kind device --target raspberry-pi-zero-w --json
```

### 在应用中使用性能档案

从观察平时运行的任务开始，仅在测量达到接受条件时应用新的候选方案。

现有的 [Python 执行策略](profiles/python/)通过 `AXON_PYTHON_PROFILE` 指定。下面的示例使用独立的[应用策略](docs/adaptive-execution.ko.md)准备固定缓冲区的 CPU 矩阵乘法计划。目录为空时使用默认路径。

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

1. **观测** — [`adaptive.observe_plan`](docs/adaptive-workload.ko.md) 只观测指定的计划。示例每 32 次调用采样一次，512 次调用共记录 16 个事件，丢弃 0 个。调用 `finish()` 后，继续使用原来的 `plan.execute()`。
2. **验证与保存** — [`assess_total` 和 `publish_total`](docs/adaptive-total.ko.md) 使用从准备开始到最后一次使用结果为止的实测数据。独立验证至少需要 6 组配对样本，每组的总时间都要缩短，p99 不能恶化，且各组总时间比值的中位数不得超过 0.9。还会检查正确性、样本数量和内存上限。
3. **应用与恢复** — 创建 Runtime 时，从用户专用目录中最多读取 128 个条目。修改文件或执行 `rollback_total` 后，可以调用 `rt.reload_adaptive()` 并重新准备计划。正在运行的计划不受影响。策略过期、损坏或不匹配时使用默认路径。

### 创建设备性能档案

在新设备上保留性能记录，有助于比较可用的计算路径。

`target` 可以使用能标识开发板和操作系统的名称。`--raw` 保留每次请求耗时。针对 ARMv6 构建时还可添加 `-DAXON_WITH_ARMV6_TILES=ON`。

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

重复启动相同应用时，可以复用通过验证的校准结果。

`--inspect` 仅显示硬件信息。以下命令为 64×256 矩阵向量乘法和 1,024 点实数 FFT 校准计算内核。缓存目录只应允许当前用户访问。

```bash
cache_dir="$HOME/.cache/axon"
mkdir -p -m 700 "$cache_dir"
./build/axon_profile --profile embedded --cache-dir "$cache_dir" \
  --tune-kernels --numeric matmul,f32,auto,64,1,256 --numeric rfft,f32,auto,1024
```

使用 `--cache-only` 时会沿用已有的验证结果。只有在可能选中需要临时空间的候选方案时，才会预留相应空间。

首次写入时，工具显示 `cache=written`。使用相同的构建版本、设备和任务配置再次运行时，命中缓存后会显示 `cache=hit`。`--retune` 会重新校准，`--cache-only` 则在未命中缓存时跳过校准。

在 C++ 中，初始化前设置 `RuntimeOptions.cache_directory`。留空时不会保存文件。

### 创建数据库校准缓存

可以先用临时数据库比较不同批量设置，再考虑应用验证过的结果。

<details>
<summary>在 SQLite 中选择批量写入大小</summary>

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

</details>

### 为设备生成 RT 性能档案

对于周期任务，除了平均速度，也能观察延迟、错过截止期限的次数和 CPU 使用率。

<details>
<summary>在 PREEMPT_RT 上记录工作线程数量和 CPU 分配</summary>

[`tools/rt_scaling.py`](tools/rt_scaling.py) 会改变工作进程数，记录各配置下的延迟、错过截止时间的次数和 CPU 使用率。每个工作进程每 1 毫秒执行一次矩阵向量乘法。工具将这些数据与设备信息、内核版本和 CPU 绑定情况一同写入 JSON 文件。该文件用于保存设备的性能档案，运行时不会自动读取。

目标设备需要 Python 3 和 PREEMPT_RT 内核。运行账户需要具备设置 `SCHED_FIFO` 调度策略和锁定内存的权限。在上述构建目录中编译周期任务工具，然后查看 `axon_rt_profile` 输出中的 `allowed_cpus`，确认可用的逻辑 CPU 编号。

```bash
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build --parallel 2 --target axon_periodic_bench axon_rt_profile axon_profile
./build/axon_rt_profile
```

用 `target` 标识设备和操作系统。名称长度为 1 到 80 个字符，只能包含小写英文字母、数字和连字符，首字符必须是字母或数字。默认情况下，工具从 1 个工作进程开始，逐个增加进程数，直到与 `--cpus` 列出的逻辑 CPU 数量相同。要只记录指定的几种配置，可使用 `--counts 1,2,4`。

```bash
target=board-a-debian-rt
root=benchmarks/rt-scaling
file="$root/$target/$(date -u +%Y%m%dT%H%M%SZ).json"
python3 tools/rt_scaling.py run build "$file" --target "$target" --cpus 0,1,2,3
python3 tools/rt_scaling.py check "$file"
python3 tools/rt_scaling.py index "$root"
python3 tools/profile_catalog.py --write-index
```

工具会自动为新设备创建目录。再次采集同一设备的数据时，使用新的 UTC 时间戳创建文件。将生成的 JSON 文件和更新后的 [`INDEX.md`](benchmarks/rt-scaling/INDEX.md) 一并提交到 Git。

</details>

## 了解更多

期待看到你用 AXON 构建的项目！欢迎分享问题反馈、改进建议、可复现的测量结果和贡献。

请参阅[CPU 和 CUDA 内核选择](docs/isa-qualification.ko.md)及[数据库基准测试](benchmarks/db/isa/README.md)，两份文档均为韩文。

[贡献指南](CONTRIBUTING.md) · [许可证](LICENSE) · [Python 输入与输出](docs/python.ko.md) · [性能档案索引](benchmarks/PROFILES.md) · [原始数据与复现步骤](benchmarks/adaptive-execution-20261228/README.ko.md)
