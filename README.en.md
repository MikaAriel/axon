<h1 align="center">
  <img src="docs/assets/readme/axon.jpg" width="100%" alt="AXON · Memory management, numerical computing and data transfer">
</h1>

<p align="center">
  <a href="README.md">한국어</a> · <strong>English</strong> · <a href="README.ja.md">日本語</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

**AXON is a C++23 runtime for repeated computation and AI inference on Linux.** Prepare a plan once for NumPy arrays or a static FP32 model. Reuse the weights and workspace as inputs change. AXON runs on CPU and optionally supports CUDA. Applications include AI inference services, physical AI, robotics, industrial monitoring and test software for defense and aerospace.

[AI application areas](#ai-application-areas) · [Quick start](#python-and-numpy) · [C++ SDK](docs/guide.en.md#cpp-sdk) · [Model inference](docs/inference.md) · [User guide](docs/guide.en.md)

## Inference performance vs. PyTorch

For FP32 **Attention**, median latency fell from 33.34 to 6.82 µs on one CPU thread and from 35.87 to 17.42 µs on the RTX PRO 4000. Each bar shows PyTorch latency divided by AXON latency. Longer bars favor AXON.

![AXON speedup over PyTorch across eight cases, 1.20–4.89× at p50 and 1.20–5.66× at p99](docs/assets/readme/pytorch.svg)

**Latency per request (µs)** · p50 is the median. At p99, 99% of requests finished within the reported time. Timing starts after warmup and includes reading the entire output on the host.

| Model | Hardware | PyTorch p50 / p99 | AXON p50 / p99 | p50 speedup |
| --- | --- | ---: | ---: | ---: |
| MLP 8×64 · Python | CPU 1 thread | 27.81 / 32.45 | 7.38 / 7.92 | **3.77×** |
| Attention 32×64 | CPU 1 thread | 33.34 / 39.09 | 6.82 / 6.91 | **4.89×** |
| MNIST B32 | CPU 1 thread | 138.19 / 165.14 | 83.47 / 96.49 | **1.66×** |
| MNIST B32 | CPU 4 threads | 77.00 / 100.28 | 27.06 / 47.37 | **2.85×** |
| MNIST B128 | CPU 1 thread | 409.33 / 483.04 | 340.17 / 403.64 | **1.20×** |
| MNIST B128 | CPU 4 threads | 187.30 / 229.06 | 102.42 / 114.04 | **1.83×** |
| Attention 32×64 | RTX PRO 4000 | 35.87 / 39.48 | 17.42 / 23.17 | **2.06×** |
| Attention 32×64 | RTX A4000 | 40.04 / 49.06 | 29.75 / 38.43 | **1.35×** |

PyTorch 2.10.0 used eager execution on the Xeon w3-2423 and CUDA Graph on the GPUs. AXON used its Python API for the MLP and C++ for the other models. GPU Attention kept fixed K/V on the GPU and transferred the query and result on every request.

**Maximum latency** was higher for AXON in both four-thread MNIST tests. At batch 128, the longest request took 373.47 µs with PyTorch and 1,852.48 µs with AXON.

<details>
<summary>Time to first result, throughput, maximum latency and memory</summary>

Each cell shows **PyTorch → AXON**. Time to first result covers process launch through consumption of the first output. Models were converted in advance. One batch counts as one request.

| Model | Hardware | First result (ms) | Requests/s | Max (µs) |
| --- | --- | ---: | ---: | ---: |
| MLP 8×64 · Python | CPU 1 thread | 2,161.51 → 323.22 | 35,404 → 135,141 | 106.99 → 49.08 |
| Attention 32×64 | CPU 1 thread | 2,222.06 → 45.48 | 29,264 → 146,297 | 62.89 → 26.37 |
| MNIST B32 | CPU 1 thread | 2,169.22 → 49.49 | 7,082 → 11,703 | 244.94 → 138.92 |
| MNIST B32 | CPU 4 threads | 2,107.02 → 53.14 | 12,791 → 38,051 | 158.85 → 1,022.29 |
| MNIST B128 | CPU 1 thread | 2,145.81 → 57.94 | 2,364 → 2,960 | 824.19 → 575.57 |
| MNIST B128 | CPU 4 threads | 2,107.35 → 62.14 | 5,289 → 9,542 | 373.47 → 1,852.48 |
| Attention 32×64 | RTX PRO 4000 | 3,038.13 → 225.36 | 27,138 → 52,571 | 637.43 → 598.13 |
| Attention 32×64 | RTX A4000 | 2,632.69 → 210.01 | 20,630 → 31,819 | 694.16 → 670.70 |

Peak process RSS and sampled GPU memory are in MiB. NVML samples taken roughly every 50 ms can miss brief peaks.

| Model | Hardware | Peak RSS | Sampled peak VRAM |
| --- | --- | ---: | ---: |
| MLP 8×64 · Python | CPU 1 thread | 739.9 → 227.9 | — |
| Attention 32×64 | CPU 1 thread | 742.9 → 188.2 | — |
| MNIST B32 | CPU 1 thread | 741.7 → 194.5 | — |
| MNIST B32 | CPU 4 threads | 737.9 → 195.0 | — |
| MNIST B128 | CPU 1 thread | 751.0 → 204.3 | — |
| MNIST B128 | CPU 4 threads | 752.0 → 204.8 | — |
| Attention 32×64 | RTX PRO 4000 | 1,275.2 → 360.9 | 416 → 228 |
| Attention 32×64 | RTX A4000 | 1,165.9 → 367.2 | 278 → 164 |

Each path ran in 10 fresh processes with 2,000 timed requests each. We report the median of the per-process percentiles. Throughput was measured separately between requests 1,024 and 4,096. Timings exclude conversion and training.

</details>

[Method and correctness checks (Korean)](benchmarks/inference/pytorch.ko.md) · [Raw measurements](benchmarks/inference/kernel-results/measurements.json.gz)

## AI application areas

| Area | Example workloads | AXON feature |
|---|---|---|
| AI inference services | Run models on CPU or GPU and measure per-request latency | [Inference sessions](docs/inference-session.ko.md) |
| Physical AI and robotics | Preprocess sensor inputs, estimate robot state and run policy models | [Periodic execution slots](docs/rt-slots.ko.md) |
| Edge and embedded AI | Reuse memory for repeated inference on Linux devices | [Lightweight runtime](docs/embedded-runtime.ko.md) |
| Industrial AI and smart factories | Detect equipment anomalies and feed images to inspection models | [Frame transport](docs/cpu-frames.ko.md) |
| Defense and aerospace | Process test data, monitor equipment health and analyze maintenance records | [Numerical kernels](docs/numeric-kernels.ko.md) |

Verify correctness, latency and missed deadlines on the intended hardware under representative load. AXON offers no hard real-time guarantee or safety certification.

## Python and NumPy

On Linux, install Python 3.10 or newer, the matching development headers and a C++23 compiler. Run these commands from the repository root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
```

```python
import axon
import numpy as np

rt = axon.Runtime(device="cpu")
x = np.ones((256, 3), dtype=np.float32)
w = np.array([[1], [2], [3]], dtype=np.float32)
plan = rt.prepare_product(x, w)

print(plan(x)[0, 0])      # 6.0
print(plan(2 * x)[0, 0])  # 12.0
```

The plan copies the weights and reuses its output array. Call `.copy()` before the next run to keep a result.

## Models and documentation

Export a supported PyTorch model to AXIR and run it in C++ without Python. [Run your first model](docs/inference.md#run-a-synthetic-model)

[Device selection](docs/guide.en.md#model-inference-and-memory-reuse) · [CUDA transfers](docs/guide.en.md#cuda-data-transfers) · [Databases](docs/guide.en.md#databases) · [Build options](docs/guide.en.md#build) · [Contributing](CONTRIBUTING.md) · [MIT license](LICENSE)
