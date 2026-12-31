# AXON: high-performance real-time computing and communication

AXON is a C++23 runtime framework for performance-sensitive, deadline-aware systems. It brings together bounded memory management, numerical computing, task execution and data transport under a common runtime. The implementation targets standard Linux and real-time Linux (PREEMPT_RT); it supports the architectural requirements of RT systems without implying a universal hard real-time guarantee.

## AI and Physical AI applications

AXON provides reusable compute, memory and data-transport primitives for **Physical AI, robotics, edge AI, industrial AI, low-latency AI inference, and defense and aerospace software engineering**. Its prepared numerical kernels, fixed buffers, periodic execution, profiling and CPU/GPU execution plans can be used within sensor-processing and model-inference pipelines on Linux boards and servers. General engineering uses in defense and aerospace include development and testing workloads, equipment health monitoring, and maintenance data analysis. These are application areas, not claims of a complete robotics stack, universal model compatibility or safety certification.

We welcome researchers and developers to try AXON in their own workloads and contribute reproducible examples and measurements. See the [AI application areas](../README.en.md#ai-application-areas), [inference SDK](inference.md) and [automatic inference profiling](automatic-profiling.ko.md).

## Core capabilities

| Domain | AXON |
| --- | --- |
| Real-time execution | Periodic execution, deadline-aware requests, fixed-slot workers, CPU affinity, configurable scheduling and memory prefaulting/locking |
| Compute | Prepared CPU numerical kernels and execution plans, optional BLAS providers, CPU parallel execution and optional CUDA arrays/graphs |
| Memory management | Fixed-capacity pools, explicit memory budgets, reusable operation storage, immutable sealed frames |
| Data movement | In-process worker channels; optional Unix-domain sockets, shared memory, gRPC transport and RDMA |

The framework is designed for both high-performance multi-core systems and constrained processors. Physical tests of the CPU-only build on the original single-core ARMv6 Raspberry Pi Zero W at [the corresponding source revision](https://github.com/MikaAriel/axon/commit/5f79a2c1c9785d1cb8866843c094ba82789572c0) demonstrate portability; the board is an example, not AXON's primary deployment target. Available capabilities and measured performance depend on the selected build, device, scheduler and workload.

## Start here

- [Repository and quick start](../README.md)
- [Execution policies and CPU resources (Korean)](execution.ko.md)
- [Periodic execution, fixed slots and isolation diagnostics (Korean)](rt-slots.ko.md)
- [Numeric kernels (Korean)](numeric-kernels.ko.md)
- [Arrays and computation graphs (Korean)](arrays.ko.md)
- [CUDA engine (Korean)](cuda-engine.ko.md)
- [Local pipeline and transport (Korean)](local-pipeline.ko.md)
- [Embedded runtime (Korean)](embedded-runtime.ko.md)
- [Contribution and reproducibility guide](../CONTRIBUTING.md)

For deadline-sensitive deployment, verify worst observed latency, deadline misses, resource usage, and failure handling on the actual target system. A prepared benchmark on standard Linux or an emulator is not a hard-real-time certification. The project's license is [MIT](../LICENSE).
