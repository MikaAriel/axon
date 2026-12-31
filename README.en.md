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
  <strong>Accelerate your Python projects with AXON!</strong><br>
  AXON is an open-source C++23 runtime for repeated computation, AI inference, and latency-sensitive data processing.<br>
  Keep working with familiar NumPy arrays while AXON reuses prepared execution plans and workspace. From embedded Linux boards to CPU/GPU servers, explore the execution paths that fit your workload.
</p>

<p align="center">
  <a href="#ai-application-areas">AI application areas</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#python-and-numpy">Python</a> ·
  <a href="#modules">Modules</a> ·
  <a href="#memory-layout-and-execution-order">Memory and execution order</a> ·
  <a href="#model-inference-and-memory-reuse">Inference</a> ·
  <a href="#cuda-data-transfers">CUDA</a> ·
  <a href="#heterogeneous-and-distributed-execution">Heterogeneous and distributed execution</a> ·
  <a href="#databases">Databases</a> ·
  <a href="#build">Build</a> ·
  <a href="#tested-hardware">Hardware</a> ·
  <a href="#profiles">Profiles</a>
</p>

<p align="center">
  <a href="#preallocate-buffers-and-objects"><img src="docs/assets/readme/memory.svg" width="23%" alt="Memory · Buffer and object pools"></a>
  <a href="docs/arrays.ko.md"><img src="docs/assets/readme/compute.svg" width="23%" alt="Compute · Arrays and computation graphs"></a>
  <a href="docs/rt-slots.ko.md"><img src="docs/assets/readme/realtime.svg" width="23%" alt="Realtime · Fixed slots and CPU isolation"></a>
  <a href="#transport"><img src="docs/assets/readme/transport.svg" width="23%" alt="Transport · Communication paths"></a>
</p>

## Welcome to AXON

Do you repeat the same computations in your Python project? Whether you process sensor data or run AI models, time is spent not only on computation, but also on allocating memory and moving data. AXON helps you address both.

- **Make Python workloads more efficient:** try prepared matrix operations and FFTs with familiar NumPy arrays. [Start with Python](#python-and-numpy)
- **Run AI models with a lightweight runtime:** explore native C++ inference for supported static FP32 models, with optional CUDA execution. [Explore model inference](#model-inference-and-memory-reuse)
- **Understand latency on your own hardware:** compare execution paths and reuse memory pools, fixed slots, and measured profiles. [Explore profiling](#profiles)
- **Grow with your application:** choose the modules you need for embedded Linux, servers, shared memory, networks and databases. [Explore the modules](#modules)

You don't have to understand every option before getting started. Try a small example, then explore the features that make sense for your own project. AXON is open source under the MIT license, and we would love to see how you use it.

## AI application areas

AXON can serve as a compute and data-movement foundation for **Physical AI, robotics, edge AI, AI inference services, and defense and aerospace software engineering**. We welcome developers in these fields to explore the library and share their real workloads and measurements.

| Area | Example use cases | Relevant AXON capabilities |
|---|---|---|
| Physical AI & robotics | Sensor preprocessing, robot state estimation and policy inference | [Periodic execution slots](docs/rt-slots.ko.md), [numerical kernels](docs/numeric-kernels.ko.md), [model inference](docs/inference.md) |
| Edge & embedded AI | Local inference on embedded Linux devices, recurring sensor processing | [Lightweight runtime](docs/embedded-runtime.ko.md), memory pools, [automatic profiling](docs/automatic-profiling.ko.md) |
| Industrial AI & smart factories | Equipment monitoring, anomaly detection, machine-vision model input/output processing | [Frame transport](docs/cpu-frames.ko.md), [arrays and graphs](docs/arrays.ko.md), [CUDA](docs/cuda-engine.ko.md) |
| Defense & aerospace software engineering | Development and test workloads, equipment health monitoring, maintenance data analysis | [Runtime resources](docs/embedded-runtime.ko.md), [numerical kernels](docs/numeric-kernels.ko.md), [local data transport](docs/local-pipeline.ko.md) |
| AI inference infrastructure | CPU/GPU inference, multi-request latency measurement and heterogeneous data movement | [Inference sessions](docs/inference-session.ko.md), [latency contracts](docs/inference-latency.ko.md), [database-inference pipelines](docs/database-inference.ko.md) |

These are application areas for the existing runtime, not claims of a complete robotics or vision stack, universal model support, hard real-time guarantees or safety certification. Real deployments require validation of correctness, latency and missed deadlines on the intended device and workload. Explore the [examples and measurements](benchmarks/) and share new use cases through the [contribution guide](CONTRIBUTING.md).

## Quick start

Find a starting point that matches your project, whether you already work with Python, build native C++ applications, or want to explore AI inference.

| What you want to do | Start with | What AXON reuses |
|---|---|---|
| Apply the same weights to new NumPy arrays | [`rt.prepare_product(x, w)`](#python-and-numpy) | Weight snapshots, workspace and a reusable output |
| Update values in fixed arrays | [`rt.prepare_matmul`](#fixed-buffers-and-fft), `rt.prepare_chain` | Input and output bindings, intermediate buffers |
| Run a static FP32 model in C++ | [Build and run](#model-inference-and-memory-reuse) · [`inference::Engine` and AXIR export](docs/inference.md) · [Packed graphs and CUDA checks](docs/inference.md#packed-tensor-graphs) · [Benchmarks](benchmarks/inference/) | Resident weights and buffers shared across disjoint lifetimes |
| Bound model resources and request queues | [Deadline service](docs/inference.md#resource-contracts-and-request-deadlines) · [Mixed-load measurements](benchmarks/inference/latency.md) | Checked SM partitions, bounded bulk copies and leased results |
| Select an inference plan for a latency goal | [Session API](docs/inference.md#prepare-a-session) · [CPU measurements](benchmarks/inference/session.md) | Probe capabilities, compare two windows, revalidate profiles and limit admission |
| Process frames at regular intervals in C++ | [`Runtime::prepare_gemv`](#cpp-sdk), [`SlotWorker`](docs/rt-slots.ko.md) | Numerical plans, fixed slots and memory pools |
| Keep weights on the GPU while changing inputs | [`rt.prepare_cuda_slots`](#cuda-data-transfers) | GPU arrays, transfer buffers and execution streams |
| Send requests between processes or servers | [`Peer`, `Server`](#transport) | Request slots and channels |
| Read a value or write a batch | [`db::Pool`](#databases) with `execute()` or `execute_batch()` | Connection pool |
| Run inference on database input and confirm consumption | [`db::InferencePipeline`](docs/database-inference.ko.md) | Prepared statements, FP32 input buffers and inference session |
| Move database writes off a periodic task’s thread | [`db::Worker`](#databases) | Fixed slots and database connections |

### Install the Python package

The CPU package is a simple way to try AXON in a familiar Python environment.

You'll need Linux, CPython 3.10 or later, the matching development headers and a C++23 compiler. The commands below work from the repository root. The distribution is called `axon-runtime`, and you can access it with `import axon`.

```bash
python3 -m venv .venv
. .venv/bin/activate
CMAKE_BUILD_PARALLEL_LEVEL=2 python -m pip install .
python -m pip check
```

The [CPU wheel](docs/install-python.ko.md) uses NumPy 2.x, built-in CPU kernels and local workers. If you need CUDA, external BLAS libraries, oneTBB or gRPC, a [CMake build](#build) is available.

<a id="cpp-sdk"></a>

### C++ SDK

Prefer a native application? You can start with a small matrix–vector product and link the SDK directly.

<details>
<summary>Install the CPU SDK and run a matrix–vector product</summary>

You'll need Linux, CMake 3.20 or later, Make and a C++23 compiler and standard library. The [CPU preset](CMakePresets.json) uses Unix Makefiles and AXON’s built-in kernels. The following steps install the SDK in `build/cpu/sdk` from the repository root and show the available CPUs and instruction sets.

```bash
cmake --preset cpu
cmake --build --preset cpu
cmake --install build/cpu --component sdk
./build/cpu/sdk/bin/axon_profile --inspect
mkdir -p build/example
```

Here's how `build/example/CMakeLists.txt` can link the installed SDK.

```cmake
cmake_minimum_required(VERSION 3.20)
project(axon_demo LANGUAGES CXX)
find_package(axon CONFIG REQUIRED)
add_executable(axon_demo main.cpp)
target_link_libraries(axon_demo PRIVATE axon::axon)
```

This small `build/example/main.cpp` example multiplies a 2×3 matrix by a vector.

```cpp
#include <axon/axon.hpp>
#include <cstdio>

int main() {
    auto runtime = axon::Runtime::start({
        .profile = axon::Profile::embedded, .numeric_only = true
    });

    const float a[]{1, 2, 3, 4, 5, 6}, x[]{1, 2, 3};
    float y[2]{};
    const auto matrix = axon::math::matrix(a, 3);
    auto plan = runtime.prepare_gemv(matrix, x, y);
    if (plan.execute(matrix, x, y) != AXON_OK) return 1;
    std::printf("%g %g\n", y[0], y[1]);
}
```

When built and run from the repository root, the program prints `14 32`.

```bash
cmake -S build/example -B build/demo -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/cpu/sdk"
cmake --build build/demo --parallel 2
./build/demo/axon_demo
```

`Runtime::start` initializes the runtime before returning it. `numeric_only` skips integer calibration and oneTBB initialization. For parallel batches, you can omit it. `math::matrix(a, 3)` infers the row count from three columns and borrows the data. You can reuse `plan` for the same matrix dimensions and layout.

For the [array API](include/axon/array.hpp), get a context with `auto arrays = runtime.arrays();`. Use `arrays.borrow_host(a, 3)` to wrap the same storage and `arrays.empty_host<float>(2)` to allocate a two-row output. Borrowed storage must remain alive at a stable address through its last use.

</details>

## Python and NumPy

For a single product, `axon.matmul(x, w)` offers a quick starting point. If you repeat the computation for each frame, you can **prepare the plan outside the loop** to reuse its resources. This example applies the same weights to three readings from each of 256 sensors. One call processes all rows, even when the input array changes address between frames.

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

- `prepare_product` takes a snapshot of each weight at preparation. Later changes to `w` leave the plan unchanged. For `(frame @ w) @ v`, use `rt.prepare_product(x, w, v)`. `expected_calls` helps guide plan selection.
- `plan(frame)` reuses one output. To retain a result, allocate `out = np.empty((256, 1), dtype=x.dtype)` and call `plan(frame, out=out)`. Arrays need to remain alive and unchanged during execution, and concurrent calls require separate plans and outputs.
- For changing weights, use `plan = rt.prepare(lambda x, weights: x @ weights, x, w)` and call `plan(frame, w)`. To take a snapshot instead, add `constants="weights"` or `constants=(1,)` to `rt.prepare` and call `plan(frame)`.
- Both APIs support left-to-right products of aligned, C-contiguous 2D NumPy arrays with matching native-endian `float32` or `float64` elements. `prepare` cannot compile arbitrary Python functions. On the CPU, C++ checks shapes, data types, alignment and output writability, then releases the GIL. It copies a variable input only if it overlaps the output. `plan.transfer_stats["last_snapshot_bytes"]` shows the number of bytes copied.

[Input and output requirements](docs/python-boundary.ko.md) · [Automatic device selection](docs/automatic-runtime.ko.md) · [Write directly into a frame](docs/cpu-frames.ko.md)

### Fixed buffers and FFT

When array addresses stay fixed, bind the inputs and outputs once. Each `execute()` call uses the same arrays. Here a single array borrowed from a pool serves as both the matrix product output and the real FFT input.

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

The first two values are `[14.0, 32.0]` on the first pass and `[10.0, 28.0]` on the second. The spectrum has shape `(129,)`. Fixed matrix product plans require disjoint input and output buffers. A block returns to the pool once the plans and all views release their references. You can see what ran in `product.kernel` and `product.provider`, and why in `rt.last_selection`.

| Goal | How to do it |
|---|---|
| Keep prepared weights even if the source array changes | Pass `rt.constant(B)` to `rt.prepare_matmul` on the same runtime |
| Reuse intermediate arrays in a series of matrix products | Prepare `rt.prepare_chain([A, B, C], out=out)` and call `execute()` |
| Limit the intermediate storage for `(X @ W) @ V` | Set the row count on the CPU expression plan. For example, [`tile_rows=4096`](docs/cpu-tiles.ko.md) uses 512 KiB for a 32-column FP32 intermediate |
| Pass a frame to another process | Use [`axon_frames.FrameWriter`](docs/cpu-frames.ko.md) to write directly to a Linux memfd, seal it and map it read-only |

[Python API](docs/python.ko.md) · [Sensor and FFT example](docs/sensor.ko.md) · [Numerical kernels and SIMD](docs/numeric-kernels.ko.md)

## Modules

You don't need to adopt the entire framework at once. Explore the modules below and choose the resources that suit your existing application.

| Module | Main APIs | Features |
|---|---|---|
| [Runtime](include/axon/runtime.hpp) | `Runtime`, `RuntimeResources` | Detect CPU features and resource limits, select kernels, and manage workers and memory budgets |
| [Memory](include/axon/memory.hpp) | `Pool`, `Arena`, `Frame` | Preallocate blocks by size class, reuse objects and frames, and batch returns across threads |
| [Numerical computing](include/axon/numeric.hpp) | `NumericPlan`, `NumericBatchPlan` | Matrix–vector and matrix–matrix products with AXON SIMD kernels, OpenBLAS or oneMKL. Forward and inverse real and complex FFTs with AXON or oneMKL |
| [Arrays and graphs](docs/arrays.ko.md) | `ArrayContext`, `ArrayPlan` | Manage CPU and CUDA arrays, allocate pinned host and GPU memory, and reuse intermediate buffers across operations |
| [Inference](#model-inference-and-memory-reuse) | `inference::Engine`, `inference::Session` | Prepare static FP32 graphs, select measured CPU or CUDA plans and apply resource limits |
| [Real-time tasks](docs/rt-slots.ko.md) | `PeriodicTimer`, `SlotWorker` | Schedule periodic work, submit jobs and collect results through fixed slots, pin threads to CPUs, and lock memory |
| [Local communication](docs/local-pipeline.ko.md) | `LocalPeer`, `SlotHub` | In-process workers and message queues, shared memory slots between processes |
| [Networking](include/axon/net.hpp) | `Peer`, `Server` | Unix domain sockets, shared memory, gRPC with mutual TLS, mDNS service discovery and optional RDMA |
| [Database](docs/database.ko.md) | `db::Pool`, `db::Statement`, `db::Worker` | Connection pooling, transactions, prepared statements, batch writes, cursors and fixed-slot workers |
| [C interface](include/axon/runtime.h) | `axon_runtime`, `axon_buffer_pool` | C APIs for the runtime, [memory](include/axon/memory.h), [numerical operations](include/axon/numeric.h) and [arrays](include/axon/array.h) |

## Memory layout and execution order

Memory allocation and data copies can be as important as computation. The examples and diagrams here help you understand where AXON can reuse resources.

For repeated computations, first identify **who owns each buffer** and **which operation reads it last**. The diagrams below follow the Python examples above, the C++ pool and CUDA slots. Arrows show ownership transfers or dependencies between operations. Labels such as `memcpy`, `H2D` and `D2H` mark data copies.

### Lifetime of a pool block

The C++ [`memory::Pool`](include/axon/memory/pool.hpp) groups 64-byte-aligned blocks by size. A successful `try_acquire(n)` zeroes the requested region and returns a `Buffer` with a single writer. You can use the block in three ways.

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

- **Use it directly** — Destroying the `Buffer` returns the block. Writable views are no longer valid after the block is returned or `freeze()` is called.
- **Share it for reading** — `std::move(buf).freeze()` transfers the same block to a read-only [`Frame`](include/axon/memory/frame.hpp). The last reference releases the block. Sealing a memfd for another process is a separate step.
- **Allocate several objects per request** — An [`Arena`](include/axon/memory/arena.hpp) allocates sequentially within the block it receives. Destroy all objects before calling `reset()` to reuse the space from the beginning. Allocation fails if the block runs out of space. Destroying the arena returns the block to the pool.

### Preallocate buffers and objects

If you want to avoid repetitive allocation, a memory pool is a natural place to begin.

Each [`memory::Pool`](include/axon/memory/pool.hpp) size class takes `{block size in bytes, initial count, maximum count}`. For example, `{1024, 8, 8}` preallocates eight 1 KiB blocks, while `{1024, 2, 8}` starts with two and can grow to eight. When all eight blocks are in use, `pool.try_acquire(1024)` reports `status::busy`. The pool does not fall back to a larger size class or the heap.

`PoolStats` counts whole payload blocks. When the pool uses a [`MemoryBudget`](include/axon/memory/budget.hpp), its bookkeeping also consumes part of that budget.

`embedded` selects a runtime policy. The runtime frame pool is disabled by default. Reserve eight fixed 1 KiB blocks with `./build/axon_profile --memory-budget 8192 --frame-bytes 1024 --simultaneous 8 --pool-policy required`.

### Thread-local pools and request storage

For multithreaded workloads, AXON also provides ways to manage block returns and request storage.

With [`Pool::local`](src/pool.cpp), only the thread that created the pool can acquire blocks. When another thread drops the last reference, the block enters `pending`. The owner collects these blocks in a batch on its next acquisition or call to `stats()`. Use `pool.release_frames(frames, 32)` to return multiple frames to the same pool. In the [`Peer` configuration](bulk.example.yaml), `frame_pool` defines frame storage, `queue_slots` sets the queue capacity and `request_slots` reserves storage for requests awaiting a response.

You can use `pool.copy_body(body)` to copy a complete payload into a pool block once. You can use `peer.copy_body(prefix, body)` for a separate header and payload. For partial writes, `pool.try_frame(size, fill)` keeps unwritten bytes at zero.

### Execution plans and memory limits

Different workloads benefit from different execution policies. You can explore the available settings and see which resources each plan uses.

In Python, caller-supplied NumPy arrays, plan workspaces and device buffers have different lifetimes.

| Storage | How AXON obtains it | When it can be reused |
|---|---|---|
| Input frame and `out` | The caller supplies NumPy arrays | After the synchronous call returns. To keep a result, pass a different `out` on the next call |
| [`BufferPool`](src/python_pool.cpp) block | The pool lends a fixed slot and exposes it as a NumPy array | Once the array and all views and plans holding it have released their references |
| [`HostArena`](python/_axon_planner.py) | During preparation, the arena uses the configured pool or finds a free block of the right size. It can add blocks within the budget | A later plan can reuse a block after its lease ends. Without a pool or arena, AXON uses `np.empty` for [some temporary arrays](python/_axon_policy.py) |
| C++ [`GraphPlan`](src/graph.cpp) | The plan reserves a work block per execution slot during preparation | Within the graph, another intermediate can use the space after the last reader finishes. Execution releases the slot on completion. The plan retains the block |
| CUDA slot | Preparation reserves device buffers for inputs, intermediate values and outputs, plus optional pinned host buffers | After synchronous execution finishes or the caller releases the borrowed device result |

Python defaults to `device="cpu"` and `policy="auto"`. Other [execution policies](docs/automatic-runtime.ko.md#실행-정책) are `latency`, `throughput` and `realtime`. You can look at `rt.hardware_profile` for available CPUs and memory limits.

- **CPU** — AXON selects [numerical kernels](docs/numeric-kernels.ko.md) based on the shape and available instructions. Options include scalar, NEON, AVX2 with FMA and AVX-512. A dedicated AVX2 kernel handles FP32 matrix products with 2–7 output columns. Builds with external providers can also compare OpenBLAS and oneMKL.
- **Batches** — [`Runtime::prepare_numeric_batch()`](docs/execution.ko.md) can compare serial execution with oneTBB parallel execution for independent jobs. You can configure `batch_capacity` and `batch_slots` to reserve space for output overlap checks.
- **Graphs** — The C++ [`GraphPlan`](docs/graph-lifetime.ko.md) reuses temporary storage after the last consumer finishes. The optional `GraphLayout::compact` packs CPU buffers with disjoint lifetimes more tightly. If packing fails, AXON keeps the default layout.
- **Memory** — In Python, `Runtime(memory_limit="64MiB")` limits the host memory that AXON manages. Reservations and peak usage are visible through `rt.memory_stats()`. External NumPy arrays, total process RSS and GPU memory need to be tracked separately.
- **Periodic tasks** — Prepare pools and workers before starting a loop with [fixed slots and PREEMPT_RT](docs/rt-slots.ko.md). Fixed Python plans check `deadline_us` after execution. The output may already contain results when `TimeoutError` is raised. AXON offers no hard real-time guarantee.

[Runtime policies](docs/runtime-policy.ko.md) · [Setup costs and break-even points](docs/tuning-costs.ko.md) · [Embedded configuration](docs/embedded-runtime.ko.md) · [Compare Python setup and transfer costs](docs/benchmark-python-total.ko.md)

### CPU calls with new input arrays

In the [NumPy example](#python-and-numpy), `rt.prepare_product(x, w)` binds the matrices in the order supplied. The more general `rt.prepare(fn, …)` reads that order from the function and [caches only the operand order](python/_axon_runtime.py). The plan owns a snapshot of the weights, a default output and space to preserve inputs. Preparation also copies the example input `x` into its slot. The conditional copy below applies to subsequent calls.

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

The diagram shows a successful call using the default output. Passing `out=` selects the caller’s buffer for that call. The [C++ entry point](src/python_expression.inc) rejects read-only outputs and invalid shapes before computation. If any part of `frame` overlaps the output, AXON first saves the entire input. For the `256 × 3` FP32 example, `last_snapshot_bytes` is 0 for disjoint buffers and 3,072 for overlapping buffers. This count excludes the weights copied during preparation.

### Connect a matrix product to an FFT with fixed buffers

The second example uses **the same `out` array** for the output of `product` and the input of `fft`. [`graph.execute()`](src/python.cpp) checks every binding first, releases the GIL once and runs the steps in declaration order. If a step fails, the graph skips the remaining steps.

```mermaid
flowchart LR
    A["a · FP32<br/>256 × 3"] --> M["GEMV"]
    X["x · FP32<br/>3"] --> M
    M --> B[("out · FP32<br/>1,024 B")]
    B --> F["RFFT"]
    F --> Y["complex64<br/>129 bins"]
```

The pool provides 1,024 bytes for the 256 intermediate values. The 129 frequency bins occupy 1,032 bytes in a separate array. Account for inputs and kernel workspace separately. On the CPU, `prepare_chain` multiplies from left to right and alternates between at most two intermediate buffers. For example, `A @ B @ C @ D @ E` writes to `scratch[0] → scratch[1] → scratch[0] → out`.

<details>
<summary>CPU instruction sequence · Eight sensor rows with AVX2 and FMA</summary>

This example assumes the [kernel selector](src/matmul.cpp) chose `gemv_short_avx2_fma`. [`short_gemv<3>`](src/matmul_simd.inc) broadcasts each of the three weights across eight lanes and processes 32 groups of eight rows. Each lane computes one sensor’s result.

```text
a[8 × 3]  →  3 × loadu  →  permute + shuffle  →  c0, c1, c2
s0         =  c0 × x[0]
s1         =  fmadd(c1, x[1], s0)
s2         =  fmadd(c2, x[2], s1)
out[8]    ←  storeu(s2)
```

Each vector from `c0` to `c2` holds one column from all eight rows. Without FMA, the kernel uses separate multiply and add instructions. The NEON path handles four rows at a time. Both paths use scalar operations for any remaining rows. The sequence shows data dependencies in the source. The CPU may issue instructions in a different order.

</details>

### Model inference and memory reuse

Interested in running a model without keeping Python in the inference host? AXON's native inference tools let you try supported models and compare execution paths.

[AXON Inference](docs/inference.md) is an opt-in C++23 SDK for static FP32 graphs. Convert a supported `torch.export` program or [build AXIR directly](docs/inference.md#build-the-same-graph-directly). The native engine runs without Python or PyTorch. It keeps weights resident and lets intermediate tensors reuse the same memory when their lifetimes do not overlap.

**Bare-metal inference results · 2026-12-31**

On a Xeon w3-2423, short attention ran fastest on a single CPU thread when the host supplied the input and consumed the full output. Its AVX-512 path reduced median latency by a factor of 4.89 against PyTorch eager across ten paired runs (95% bootstrap interval 4.31–4.98). For a service with scheduled requests, [check deadline misses separately](benchmarks/inference/kernel-results/arrivals.csv).

The table shows **warm p50 / p99 in µs**. Each entry is the median of ten process-level percentiles. Attention uses one head, 32 queries, width 64 and 64 fixed K/V tokens. The classifier uses MNIST. The second reference is ONNX Runtime on CPU and PyTorch CUDA Graph on GPU.

| FP32 workload | PyTorch eager | Second reference | AXON established path | AXON new candidate |
|---|---:|---:|---:|---:|
| Attention · CPU, 1 thread | 33.34 / 39.09 | 12.79 / 15.93 | AVX2 23.05 / 25.35 | AVX-512 6.82 / 6.91 |
| Attention · RTX PRO 4000 Blackwell | 109.25 / 143.91 | 35.87 / 39.48 | Fused replay 17.42 / 23.17 | Warp replay 19.66 / 28.23 |
| Attention · RTX A4000 | 112.86 / 137.01 | 40.04 / 49.06 | Fused replay 29.75 / 38.43 | Warp replay 29.93 / 38.61 |
| MNIST · batch 32, 1 thread | 138.19 / 165.14 | 92.33 / 109.78 | 32 columns 83.47 / 96.49 | 64 columns 83.76 / 98.06 |
| MNIST · batch 128, 1 thread | 409.33 / 483.04 | 334.93 / 389.51 | 32 columns 340.17 / 403.64 | 64 columns 348.04 / 402.82 |
| MNIST · batch 32, 4 threads | 77.00 / 100.28 | 49.83 / 62.28 | 32 columns 27.06 / 47.37 | 64 columns 35.62 / 43.48 |
| MNIST · batch 128, 4 threads | 187.30 / 229.06 | 150.61 / 181.84 | 32 columns 102.42 / 114.04 | 64 columns 102.60 / 114.95 |
| 8×64 MLP · Python, 1 thread | 27.81 / 32.45 | 11.49 / 13.62 | `prepare` 7.89 / 8.49 | `load_cpu` 7.38 / 7.92 |

The 32-column panel led AXON on median latency for all four MNIST cases. ONNX Runtime led at batch 128 with one thread. Both GPUs favored the existing fused graph over the new single-warp graph. Choose from measurements on your device.

**Deadlines changed the CPU choice.** At a 1 ms period and 500 µs deadline, the vectorized attention path took 723.76 µs for one request in an independent check. The session rejected it and selected AVX2 with two slots. All 128 scheduled requests in the final window met the deadline, with a maximum of 171.88 µs. A 1 µs deadline rejected every route. These results apply to this load only.

[Kernel experiments and reproduction](benchmarks/inference/kernel-followup.ko.md) · [Startup, throughput, RSS and VRAM](benchmarks/inference/kernel-results/inference.csv) · [Paired intervals](benchmarks/inference/kernel-results/pairs.csv) · [Process records](benchmarks/inference/kernel-results/measurements.json.gz)

<details>
<summary>Accuracy, earlier benchmarks, TensorRT, training inputs and reproduction</summary>

The latest comparison rotated 32 inputs, reversed run order on alternating rounds and measured 2,000 warm calls per process across 370 processes. Some CPU and GPU tests overlapped on separate host cores. All output elements passed the combined absolute and relative tolerances of `2e-5` and `1e-4`. MNIST top-1 labels matched across paths. The reference classifier got 9,709 of 10,000 test images right. Separate order checks recorded a reduction for each call. A cancellation regression on CPU and CUDA now checks that eight partial sums preserve the unit term in a specific high-magnitude dot product. The new warp kernel assembled for SM70 and SM75. Physical testing covered SM86 and SM120.

Each comparison below uses its own controls. Conversion to AXIR preceded the launch timer.

* **[Original 24 conditions](benchmarks/inference/metal.ko.md).** AXON completed 1,024 calls from launch sooner than eager in all 24 conditions. Its warm p50 beat eager in 7 of 12 CPU cases and 10 of 12 GPU cases. PyTorch CUDA Graph won all 12 GPU cases on warm p50. See [timings](benchmarks/inference/metal-results/inference.csv), [counts](benchmarks/inference/metal-results/contrasts.csv), [Python calls](benchmarks/inference/metal-results/python.csv), [fixed arrivals](benchmarks/inference/metal-results/arrivals.csv) and [CUPTI activity](benchmarks/inference/metal-results/activity.csv).
* **[Compiled CPU controls](benchmarks/inference/metal-results/compiled.csv).** On the one-thread 8×64 MLP, warm p50 was 47.91 µs for `torch.compile`, 25.51 µs for AOTInductor, 11.35 µs for AXON via the Python bridge and 5.03 µs for AXON C++. Cache behavior remains a source of uncertainty.
* **[First optimization pass](benchmarks/inference/optimized.ko.md).** For the same MLP, submitting transfers and graph execution on one stream with one wait reduced p50 from 51.13 to 19.43 µs on RTX PRO 4000 and from 85.56 to 24.56 µs on RTX A4000. PyTorch CUDA Graph measured 35.19 and 29.72 µs respectively. See [all paths](benchmarks/inference/optimized-results/inference.csv) and [paired comparisons](benchmarks/inference/optimized-results/pairs.csv).
* **[TensorRT](benchmarks/inference/metal-results/tensorrt.csv).** Wrapping the same engine produced no consistent speedup. [Keeping intermediate buffers on the GPU](benchmarks/inference/optimized-results/tensorrt.csv) reduced ResNet-18 batch-32 pipeline p50 from 8.56 to 7.09 ms on RTX PRO 4000 and from 13.82 to 10.74 ms on RTX A4000.
* **[Training inputs](benchmarks/inference/metal-results/training.csv).** PyTorch performed backpropagation and updates. [Seven-seed confirmation runs](benchmarks/inference/optimized-results/training.csv) measured AXON direct-input throughput at 0.993–1.029× the PyTorch CPU-input baseline, with no consistent gain.

To check the archived result tables locally, run these commands from the repository root with Python and NumPy. The linked experiment reports include the separate hardware runs.

```sh
python3 -B benchmarks/inference/metal_report.py --html comparison.html
python3 -B benchmarks/inference/optimized_report.py
python3 -B benchmarks/inference/optimized_report.py --kernels
```

</details>

[`axon::prepare`](docs/automatic-profiling.ko.md) enables automatic calibration and a private cache. With a period and deadline, use `--profiling qualify` offline and `--profiling auto` at startup with the same executable and workload. Automatic startup refuses missing or expired evidence. The CLI and `Session::prepare` keep their original `standard` default. [Monitor latency](docs/performance-guard.ko.md) and [select measured database paths](docs/database-inference.ko.md) separately. CUDA requires explicit permission to use an idle device.

**Try the CPU build.** From the repository root, use CMake 3.20+, a C++23 compiler and OpenSSL development headers. The synthetic fixture and output check use Python with NumPy.

```sh
cmake --preset inference
cmake --build --preset inference

work=$(mktemp -d)
PYTHONPATH=python python3 -B benchmarks/inference/packed.py "$work/data"
build/inference/axon_infer_session "$work/data/demo.axir" "$work/data/input.f32" "$work/output.f32" \
  --device cpu --profiles "$work" --profiling auto --samples 8 --warmup 2
python3 -B benchmarks/inference/packed.py "$work/data" --check "$work/output.f32"
```

**Export a PyTorch model.** Conversion executes model code. Conversion requires a trusted CPU model in `.eval()` mode and one contiguous 2D CPU FP32 input. The following example uses PyTorch and NumPy in a scratch directory. Choose `export_model(model, x, "demo.axir", packed=True)` for [packed operators](docs/inference.md#packed-tensor-graphs).

```sh
root=$PWD
(
  cd "$(mktemp -d)" || exit 1
  PYTHONPATH="$root/python" python3 - <<'PY'
import torch
from axon_export import export_model

model = torch.nn.Linear(3, 2).eval()
x = torch.ones(4, 3, dtype=torch.float32)
export_model(model, x, "demo.axir")
x.numpy().astype("<f4").tofile("input.f32")
PY
  "$root/build/inference/axon_infer" demo.axir input.f32 output.f32 --device cpu --warmup 5 --repeats 100
)
```

**Reuse an AXIR model in Python.** Install the [optional inference extension](docs/inference.md#python-api) with `python -m pip install . -Ccmake.define.AXON_WITH_INFERENCE=ON`. With the exported model in your working directory, choose `axon.load_cpu` for a fixed single-thread CPU engine or `axon.prepare` for measured selection. The fixed engine skips profile lookup and timing. Use `fuse=True` for eligible CPU rewrites with two correctness probes.

```python
import axon
import numpy as np

engine = axon.load_cpu("demo.axir", fuse=True)
x = engine.input_buffer()
x.fill(1.0)
result = engine.run().copy()  # The next call reuses the output buffer.
print(result.sum(dtype=np.float64))
```

In the 8×64 MLP test above, process launch to first consumed result took 323.22 ms with `load_cpu`, 367.53 ms with `prepare` and 277.63 ms with ONNX Runtime. The paired warm p50 interval for `prepare` versus `load_cpu` included 1, so the repeat-call advantage remains uncertain.

**Choose a plan.** [`Session::prepare`](docs/inference.md#prepare-a-session) compares candidates over two measurement windows and validates the selected engine. The CLI prints the settings, measurements and reasons for exclusions as JSON. `--profiles` takes a private directory with mode `0700`. It saves decisions under the adaptive workload key and rejects expired or mismatched profiles. The CPU session example uses short runs for a smoke test.

In C++, include [`<axon/inference_session.hpp>`](include/axon/inference_session.hpp). With `using namespace std::chrono_literals;`, use `auto session = axon::prepare("demo.axir", {.latency = 1ms});` for a 1 ms target. Pass a `Goal` to `Session::prepare` to specify additional constraints. Allocate `auto output = session.make_output();` once and reuse it with `session.run(input, output)`.

`Goal::expected_calls` or `--expected-calls` controls calls per preparation, and `--samples` controls calibration window size. Both default to 128. [Fresh-process comparisons](benchmarks/inference/total.md) include preparation and consumption of all outputs. For scheduled requests, `Session::try_consume` times the application callback and reports `delivery_late` separately from worker completion. These checks provide empirical evidence under the tested load.

On one AVX2/FMA CPU thread, reading K directly avoided a transpose in [synthetic grouped attention](benchmarks/inference/grouped.md). The benefit depended on the shape. Each range covers the p50s of two rounds, including the sum of all output values.

| Groups × tokens × width | Default p50 | Direct read p50 | Scratch saved |
|---|---|---|---|
| 6 × 5 × 64 | 25.04–25.06 µs | 13.64–13.66 µs | 1,280 B |
| 2 × 64 × 64 | 199.27–199.34 µs | 240.04–241.66 µs | 16,384 B |

**CUDA and deadlines.** Use the `cuda-inference` preset or enable `AXON_WITH_CUDA` and `AXON_WITH_CUDA_OPS` for [CUDA inference](docs/inference.md#cuda-and-tests). Sessions default to CPU. GPU selection requires explicit permission, a full UUID and an idle-device check. For a standalone `X @ W`, the [resource contract](docs/inference.md#resource-contracts-and-request-deadlines) supports verified Green Context SM partitions and bounded background transfers. Preparation fails if a required split is unavailable. These lanes exclude graph replay and share memory bandwidth and copy engines.

With both `--period-us` and `--deadline-us`, `standard` and `qualify` run the [fixed-arrival test](benchmarks/inference/arrivals.md). Only `qualify` saves approval. The `auto` mode checks that record and runs short probes. A separate C++ executable must produce its own record.

In [10 paired CPU restarts](benchmarks/inference/automatic.md), median preparation took 227.68 ms with a full replay and 16.70 ms with a saved approval. The median time to run one request and consume its output was 85.82 µs and 78.72 µs respectively.

Each deadline runs from scheduled arrival to result consumption. Refused requests count as misses. In the [CPU and GPU tests](benchmarks/inference/arrivals-gpu.md), the two-slot queue rejected 42 of 128 arrivals in bursts of three. All 12 such cases failed qualification. Strict admission uses measured latency under the tested load and provides no hard real-time guarantee.

**Separate TensorRT runner.** [`TensorRTSlot`](docs/inference-tensorrt.ko.md) binds AXON device arrays to a trusted TensorRT 10 engine with one fixed 2D FP32 input and output. It runs independently of AXIR plan selection.

In the [synthetic FP32 MLP benchmark](benchmarks/inference/tensorrt-synthetic.csv), `run_pinned` queued both transfers and inference on one stream. Both paths moved the same bytes and summed the full output. The ranges cover two independent processes per GPU.

| GPU | Synchronize after each step, p50 | Synchronize once at the end, p50 |
|---|---|---|
| RTX A4000 (SM86) | 31.03–36.85 µs | 20.23–22.00 µs |
| RTX PRO 4000 Blackwell (SM120) | 31.06–31.44 µs | 15.07–15.13 µs |

These closed-loop measurements used TensorRT 10.13.3. SM70 and SM75 hardware remain unverified for this runner.

### CUDA data transfers

When a GPU is available, the cost of getting data onto and off the device is part of the story. Compare the full path rather than assuming GPU execution is always faster.

In a CUDA build, set `device="auto"` to let AXON choose between CPU and GPU. For host inputs, [`ArrayContext::tune()`](docs/arrays.ko.md) includes transfer and synchronization costs in the comparison. Use `copy_never` to reject plans that require AXON to copy data.

Upload `W` and `V` to the GPU, then prepare a slot with `rt.prepare_cuda_slots([x, W, V], stage_host=True, mode="chained", transfer="whole")`. [`slot.execute(x, out=out)`](src/python_exchange.inc) checks the input and output and processes one frame as shown below.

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

AXON queues [transfers and computation](src/array.cpp) in order on the same stream and waits once at the end. Each frame requires two host-side copies and two transfers between host and device. If the slot can bind separate pinned buffers from the same context directly with `stage_host=False`, it skips both host-side copies. [`borrow()`](python/_axon_runtime.py) skips the device-to-host transfer. Finish consuming the result on the GPU before releasing the slot.

| Where the data lives and how you use it | Recommended approach |
|---|---|
| Fixed weights and changing NumPy inputs | Upload weights once with [`rt.cuda.upload`](docs/python-device.ko.md) and reuse pinned host buffers with `rt.prepare_cuda_slots(..., stage_host=True)` |
| The producer can fill the input buffer directly | Allocate a page-locked array with `rt.cuda.pinned` and pass it to a [slot](docs/host-transfer.ko.md) |
| The next operation runs on the same GPU | Consume the device result inside `with slot.borrow(x) as y:` and finish before releasing the slot |
| Independent FP32 batches with fixed weights | [`axon_duplex.prepare`](docs/adaptive-duplex.ko.md) requests one slot by default. It uses two slots only for a validated configuration in `mode="apply"`. Wait for `ticket.wait()` to return before reading the output |

For plans created with `rt.prepare_gemm_pipeline`, call `update_weights` while the pipeline is idle. It checks the version and transfers only the changed ranges. The `axon_duplex` wrapper requires fixed weights. Prepare a new plan if the weights change.

[CUDA engine](docs/cuda-engine.ko.md) · [Graph execution and replay](docs/gpu-policy.ko.md) · [Host transfers](docs/host-transfer.ko.md) · [GPU tracing](docs/gpu-tracing.ko.md)

### Heterogeneous and distributed execution

If you have more than one compute device, explore how a workload might be divided and how data can move between devices.

These experimental C++ targets are available when explicitly enabled in a source build. The default CPU wheel and installed C++ SDK omit them.

| Module | What it does |
|---|---|
| [PCIe transfers](docs/pcie-copy.ko.md) | Checks device support and memory limits before comparing pinned DMA, mapped host memory and optional GDRCopy. |
| [`RowPlan`](docs/heterogeneous.ko.md) | Splits FP32 or FP64 `W @ X` by output row across CPU and GPU. [Resident weights](docs/residency.ko.md) support version checks and updates to changed ranges only. |
| [`SplitAttention`](docs/split-attention.ko.md) | Partitions fixed keys and values by token. It combines the maximum scores, sums of exponentials and weighted sums from both devices before normalizing. |
| [AXON Fabric](docs/fabric.ko.md) | Keeps [data resident on each worker](docs/fabric-resident.ko.md). The [planner](docs/fabric-planner.ko.md) compares setup, queueing, communication, computation and merge costs. It uses a valid local path when no remote option passes validation. |

<details>
<summary>How the CPU and GPU split the output rows of a matrix product</summary>

With [`Schedule::overlap` in `RowPlan`](src/heterogeneous.cpp), AXON submits GPU transfers and computation first. The CPU then computes the remaining rows. The GPU handles the first `g` rows.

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

Both paths read the same `X` and write to disjoint rows. No addition of partial results is needed. Wait for both paths to finish before using `Y`. The amount of overlap depends on the devices and available memory bandwidth.

</details>

If submission is uncertain, [Fabric transport](docs/fabric-transport.ko.md) looks up the result by request ID and avoids submitting the work twice. Configure [UCX, NCCL and NIXL](docs/fabric-vendor.ko.md) separately for each environment. AXON manages each device’s VRAM separately.

### Databases

If your application reads data from a database and stores model results, you can try the same runtime with a small in-memory SQLite example.

`axon::db` is available when a database driver is enabled. Each `db::Pool` uses one driver and one database. Connection leasing, `:name` parameter binding, transactions and batch writes share an API. SQL syntax follows the selected database.

With `AXON_WITH_SQLITE=ON`, link `axon::db` to run this in-memory example. With the PostgreSQL driver, you can use `Pool::postgresql(dsn)`. For repeated queries, a connection and a prepared statement can be reused. The [inference pipeline](docs/database-inference.ko.md) also offers blocking `run()` and `run_at()` calls.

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

- [`db::query_array()`](include/axon/db/array.hpp) fills a pool block and exposes it as a read-only FP64 array. If the pool is exhausted, it reports `status::busy` before reading a row.
- [`db::Worker`](include/axon/db/worker.hpp) runs writes on a dedicated thread. In a periodic task, submit to a fixed slot with `try_submit()` and collect the commit outcome with `try_take()`.

With both database and inference support enabled, you can link `axon::db_inference`. Once submitted, `auto result = app.run(cycle, std::chrono::milliseconds{50});` waits for completion even after the deadline. Check `result && result->on_time()` for a new result committed and acknowledged on time. Reconcile uncertain delivery with `ReceiptStore` before retrying.

The [synthetic CPU benchmark](benchmarks/db/20261230/README.md) compares a full prepared query → incremental reads for 256 × 4 inputs at 50 requests/s with 100 background writes/s. Total latency runs from scheduled arrival through inference and storage to recording the consumer acknowledgement. All times are in ms.

| Database | Read p50 | Total p50 | Total p99 |
|---|---:|---:|---:|
| PostgreSQL | 0.634 → 0.239 | 2.441 → 1.923 | 3.254 → 2.585 |
| SQLite | 0.368 → 0.056 | 3.295 → 2.959 | 4.025 → 3.468 |

Automatic selection returned `not_qualified` for both databases. Each validation run had 64 requests against a minimum of 10,000. Incremental reads increased total p50 in the separate 1,024-row PostgreSQL test.

### Transport

For applications with multiple processes or hosts, the transport options let you fit data movement to your environment.

- The default mDNS service type is `_axon-bulk._tcp.local.`. To connect to an existing deployment, set `discovery.service` to the same service type on both ends.
- `Runtime::network_config()` sets the channel count based on the number of independent requests and the available resources. `Peer::ask_ordered()` routes requests with the same key through one channel to preserve their order.
- If the service target or protocol compatibility changes, AXON withdraws the mDNS candidate and repeats discovery. Requests already sent stay on the original connection.
- `rdma_pool` reserves a fixed number of receive blocks on the server. RDMA payloads travel in plaintext, so use this transport only on a trusted, isolated network.

## Build

Choose only the capabilities you need. The presets below provide convenient starting points for CPU, inference and CUDA builds.

Both default Bulk and lightweight standalone builds install the [CMake SDK](docs/packaging.ko.md). The [presets](CMakePresets.json) set the install prefix to `build/<preset>/sdk`. For a custom build directory named `build`, run `cmake --install build --component sdk --prefix "$PWD/build/sdk"` to install the SDK alone. To build AXON from source in your application, place the repository in its `axon/` directory and replace `find_package` above with these two lines. The [umbrella header](include/axon/axon.hpp) includes the enabled modules.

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
| `AXON_WITH_CUDA_OPS` | `OFF` | Compile [row, batched matrix and packed tensor operations](include/axon/abi/operators.h) with NVRTC in CUDA builds |
| `AXON_WITH_INFERENCE` | `OFF` | Build the [AXIR SDK and runners](#model-inference-and-memory-reuse) with OpenSSL Crypto |
| `AXON_WITH_TENSORRT` | `OFF` | Add the [TensorRT 10 slot and runner](docs/inference-tensorrt.ko.md) to a CUDA inference build with CUDA_OPS |
| `AXON_WITH_PCIE` | `OFF` | Experimental CUDA transfer slots on 64-bit Linux. Enable `AXON_WITH_GDRCOPY` and `AXON_WITH_CUDA_BATCH_COPY` separately |
| `AXON_WITH_HETEROGENEOUS` | `OFF` | Row partitioning and resident memory in `axon::heterogeneous`. GPU split attention requires CUDA and CUDA_OPS |
| `AXON_WITH_ADAPTIVE` | `OFF` | C++ [workload events](docs/adaptive-events.ko.md). Enable [CUPTI](docs/adaptive-activity.ko.md) separately with `AXON_ADAPTIVE_WITH_CUPTI` |
| `AXON_WITH_FABRIC` | `OFF` | Distributed planning in `axon::fabric`. Peer/Server transport requires Bulk. Optional backends include `AXON_FABRIC_WITH_UCX` and `AXON_FABRIC_WITH_NCCL` |
| `AXON_WITH_LOCAL`, `AXON_WITH_SHM_SLOTS` | `OFF` | Enable local workers and shared slots independently. Link `axon::shm_slots` separately for shared slots |
| `AXON_WITH_BULK` | `ON` | Enable gRPC and Protobuf transport and load [runtime settings](runtime.example.yaml) with yaml-cpp |
| `AXON_WITH_MDNS` | Detected | Enabled by default when Bulk finds `avahi-core` |
| `AXON_WITH_RDMA` | `OFF` | Use rdma-core rsockets with Bulk |
| `AXON_WITH_DB` | `OFF` | Common database API for custom drivers |
| `AXON_WITH_POSTGRESQL`, `AXON_WITH_SQLITE` | `OFF` | Enable the PostgreSQL and SQLite drivers independently |
| `AXON_WITH_MYSQL`, `AXON_WITH_DUCKDB`, `AXON_WITH_ODBC`, `AXON_WITH_ADBC` | `OFF` | Enable MySQL/MariaDB, DuckDB, ODBC or Arrow ADBC |

Enabling `AXON_WITH_ADAPTIVE` or `AXON_WITH_FABRIC` also enables `AXON_WITH_HETEROGENEOUS`. The wheel includes the Python CPU observer without these C++ options. For the CUDA Python extension, [enable both Python and CUDA in CMake](docs/python.ko.md#빌드와-설치).

The OpenBLAS module requires the dedicated PIC archive `libaxon_ob_openblas.a`. oneMKL is supported on Linux x86-64. See [provider detection](cmake/NumericProviders.cmake) for the build requirements.

In C, initialize options with `AXON_RUNTIME_OPTIONS_INIT` and use `axon_runtime_create` and `axon_runtime_destroy`. Existing [versioned ABI symbols](include/axon/abi/runtime.h) remain available.

## Tested hardware

Explore the measurements on hardware similar to yours to get a sense of what has actually been tested.

Each row covers the device and features in the linked records. A changed build or driver requires validation in the target environment.

| Hardware | Environment | Test coverage |
|---|---|---|
| [Raspberry Pi Zero W Rev 1.1](benchmarks/devices/INDEX.md) | ARMv6 · Raspberry Pi OS 13 | Fixed pools, local workers, GEMM, Python RFFT and temperature readings |
| [Intel Xeon E5-2696 v4](benchmarks/runtime.ko.md) | KVM guest · x86-64 Linux | Frame pools, calibration cache, [Python execution plans and CPU graphs](benchmarks/adaptive-execution-20261228/README.ko.md) |
| [Intel Xeon E5-2696 v4](benchmarks/rt-scaling/INDEX.md) | KVM guest · Debian 13 PREEMPT_RT | Matrix–vector and matrix–matrix products at 1 ms intervals with 1–4 workers |
| [Intel Xeon w3-2423](benchmarks/performance-20261227/xeon/counter-summary.csv) | Linux · x86-64 | AVX2, AVX-512, CPU and L1D counters |
| [NVIDIA DGX Spark · GB10](benchmarks/execution/dgx-spark-gb10/) | Linux · AArch64 · CUDA | NEON, CUDA graphs, [unified memory transfers](benchmarks/pcie-20261228/README.md), [joint CPU and GPU execution](benchmarks/heterogeneous-20261228/README.md) |
| [NVIDIA Tesla V100-SXM2-16GB](benchmarks/execution/xeon-e5-2696-v4-kvm-v100/) | Linux · CUDA 12.6 | Pinned host buffers, device arrays, cuBLAS and graph replay |
| [NVIDIA GeForce RTX 2080 Ti](benchmarks/execution/xeon-e5-2696-v4-kvm-2080ti/) | KVM · Linux · CUDA | Device arrays, pinned and mapped memory, graph execution and row partitioning |
| [NVIDIA RTX A4000 × 2 · RTX PRO 4000 Blackwell](benchmarks/python-fleet-20261227/) | Linux · CUDA | Per-GPU Python integration, [GDRCopy on selected devices](benchmarks/pcie-20261228/README.md), [Fabric and NCCL](benchmarks/fabric-20261228/README.md) |

[QEMU functional tests](benchmarks/runtime.ko.md) covered instruction detection and kernel selection on the Arm Cortex-A7 and Cortex-A53 and the x86 `Nehalem` and `max` CPU models. Performance on physical devices requires separate measurements.

## Profiles

Find out which execution path works for your workload and reuse the settings that pass validation on your device.

**Measurement and policy activation are separate steps.** The `benchmarks/` directory contains device measurements. The `profiles/` directory describes the review process. The repository currently ships no default policy JSON files. You can use the default execution path without selecting a file.

| Type | Purpose | Setting or file location |
|---|---|---|
| Runtime profile | Set the criteria for choosing an implementation | `RuntimeOptions.profile` or [`runtime.profile`](runtime.example.yaml) |
| Calibration cache | Reuse CPU calibration data for the same device and workload | `<cache-dir>/axon-<key-checksum>.profile` |
| [Database calibration cache](docs/database.ko.md) | Select batch sizes for SQLite and PostgreSQL and pipeline settings for PostgreSQL | `<cache-dir>/axon-db-<key>.profile` |
| [Device](docs/device-profiles.ko.md) | Compare direct calls, fixed pools and workers by matrix size | `benchmarks/devices/<target>/<UTC>.json` |
| [CPU application policy](docs/adaptive-execution.ko.md) | Choose a validated fixed-buffer matrix product plan by call count and startup state | `<private-dir>/<storage-key>.json` · `adaptive.Profiles` |
| [GPU operation policy](docs/gpu-admission.ko.md) | Select operations for a specific device and build | `AXON_GPU_PROFILE` or `AXON_GPU_PROFILE_DIR/<device_key>.json` |
| [Host transfer policy](docs/host-transfer.ko.md) | Select a transfer method for CUDA slots | `~/.local/share/axon/gpu/transfers/installed/<device_key>.json` or `AXON_TRANSFER_PROFILE_DIR` |
| [Python](docs/python.ko.md#python-프로파일) | Record execution paths by shape and call count | `benchmarks/python/<target>/<UTC>.json` |
| [CPU panels](benchmarks/panels/) | Compare tile sizes, row strides and prefetch distances for constant weights | `benchmarks/panels/<target>/<YYYYMMDD>-<fingerprint>.json` |
| [CUDA graphs](benchmarks/execution/) | Compare staged, chained and replay modes | `benchmarks/execution/<target>/<UTC>.json` |
| Device RT profile | Record how periodic tasks behave as the worker count changes on Linux PREEMPT_RT | `benchmarks/rt-scaling/<target>/<UTC-timestamp>.json` |

You'll find the original JSON files in the [profile catalog](benchmarks/PROFILES.md). Measurements leave runtime settings unchanged. For instructions on registering policies validated across independent boots, see [devices](profiles/devices/), [CPU panels](profiles/panels/), [Python](profiles/python/) and [CUDA graphs](profiles/execution/).

The SDK and wheel exclude measurement files. [Build and verify a separate evidence ZIP](docs/benchmark-archive.ko.md).

```bash
python3 tools/profile_catalog.py
python3 tools/profile_catalog.py --kind panel --json
python3 tools/profile_catalog.py --kind device --target raspberry-pi-zero-w --json
```

### Use profiles in an application

You can begin by observing a workload you already run, then apply a candidate policy only when measurements show it meets the acceptance criteria.

You can set `AXON_PYTHON_PROFILE` to select an existing [Python execution policy](profiles/python/). This example uses a separate [application policy](docs/adaptive-execution.ko.md) to prepare a fixed-buffer CPU matrix product. An empty directory selects the default path.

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

1. **Observe** — [`adaptive.observe_plan`](docs/adaptive-workload.ko.md) tracks only the wrapped plan. Sampling every 32nd call records 16 events over 512 calls with zero drops. After `finish()`, resume calling `plan.execute()`.
2. **Validate and save** — [`assess_total` and `publish_total`](docs/adaptive-total.ko.md) use measured time from preparation through consumption of the last result. The acceptance criteria require at least six paired measurements from a separate validation set. Every pair must show a lower total time with no increase in p99. The median of the paired total-time ratios must be at most 0.9. AXON also checks correctness, sample counts and memory limits.
3. **Apply and roll back** — At creation, the runtime reads up to 128 entries from a directory private to the user. After a file change or `rollback_total`, call `rt.reload_adaptive()` and prepare the plan again. Running plans stay unchanged. Expired, corrupt or mismatched entries fall back to the default path.

### Create a device profile

If you're using a new board or server, collecting a device profile makes comparing the available paths easier.

`target` can be a name for your board and OS. The `--raw` flag preserves individual request times. For ARMv6 builds you can also pass `-DAXON_WITH_ARMV6_TILES=ON` to CMake.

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

For programs you run repeatedly, a reusable calibration cache can reduce repeated preparation.

`--inspect` only reports hardware information. These commands tune kernels for a 64×256 matrix–vector product and a 1,024-point real FFT. The cache directory needs to be accessible only to the current user.

```bash
cache_dir="$HOME/.cache/axon"
mkdir -p -m 700 "$cache_dir"
./build/axon_profile --profile embedded --cache-dir "$cache_dir" \
  --tune-kernels --numeric matmul,f32,auto,64,1,256 --numeric rfft,f32,auto,1024
```

With `--cache-only`, AXON reuses validated settings and reserves temporary storage only when it could select a candidate that needs it.

The first successful write reports `cache=written`. Running the same build on the same hardware with matching workload settings reports `cache=hit` when AXON reuses the file. You can refresh the cache with `--retune` or skip calibration on a cache miss with `--cache-only`.

In C++, you can set `RuntimeOptions.cache_directory` before initialization, or leave it empty to disable file storage.

### Create a database calibration cache

Batch sizes and pipeline settings can make a difference in database workloads. Compare candidates with a temporary database before using a validated setting.

<details>
<summary>Choose a batch size with SQLite</summary>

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

</details>

### Create an RT profile for a device

For periodic workloads, it helps to see missed deadlines and latency as well as throughput.

<details>
<summary>Record worker counts and CPU placement on PREEMPT_RT</summary>

[`tools/rt_scaling.py`](tools/rt_scaling.py) varies the number of workers running a matrix–vector product every millisecond. It records latency, missed deadlines and CPU usage in JSON along with the hardware, kernel version and CPU placement. AXON keeps these device records separate from the calibration cache. The runtime does not load them automatically.

The target device needs Python 3, a PREEMPT_RT kernel and permission to use `SCHED_FIFO` and lock memory. The periodic worker can be built using the build directory above. The `allowed_cpus` field in the output of `axon_rt_profile` shows the logical CPU IDs available to the process.

```bash
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build --parallel 2 --target axon_periodic_bench axon_rt_profile axon_profile
./build/axon_rt_profile
```

`target` is a name identifying the hardware and OS. It accepts 1–80 lowercase ASCII letters, digits or hyphens, starting with a letter or digit. By default, the tool records every worker count from one through the number of logical CPUs in `--cpus`. You can select specific counts with `--counts 1,2,4`.

```bash
target=board-a-debian-rt
root=benchmarks/rt-scaling
file="$root/$target/$(date -u +%Y%m%dT%H%M%SZ).json"
python3 tools/rt_scaling.py run build "$file" --target "$target" --cpus 0,1,2,3
python3 tools/rt_scaling.py check "$file"
python3 tools/rt_scaling.py index "$root"
python3 tools/profile_catalog.py --write-index
```

The tool creates the device directory automatically. Each recording on the same device gets a new UTC timestamp. The JSON file and the updated [`INDEX.md`](benchmarks/rt-scaling/INDEX.md) belong together in Git.

</details>

## Further reading

We'd love to hear about the projects you build with AXON. Bug reports, reproducible experiments, examples and contributions are welcome.

[CPU and CUDA kernel selection](docs/isa-qualification.ko.md) covers the optional AVX2 GEMV and seven CUDA row kernels. See the [database benchmark](benchmarks/db/isa/README.md) for snapshot and PostgreSQL results. Both guides are in Korean.

[Contributing](CONTRIBUTING.md) · [License](LICENSE) · [Python inputs and outputs](docs/python.ko.md) · [Profile catalog](benchmarks/PROFILES.md) · [Raw data and reproduction steps](benchmarks/adaptive-execution-20261228/README.ko.md)
