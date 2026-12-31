<h1 align="center">
  <img src="docs/assets/readme/axon.jpg" width="100%" alt="AXON · Memory management, numerical computing and data transfer">
</h1>

<p align="center">
  <a href="README.md">한국어</a> · <strong>English</strong> · <a href="README.ja.md">日本語</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

**AXON is a C++23 runtime for repeated computation and AI inference on Linux.** Prepare a plan once for NumPy arrays or a static FP32 model. Reuse the weights and workspace as inputs change. AXON runs on CPU and optionally supports CUDA.

[Quick start](#python-and-numpy) · [C++ SDK](docs/guide.en.md#cpp-sdk) · [Model inference](docs/inference.md) · [User guide](docs/guide.en.md)

## Inference performance vs. PyTorch

We measured **median latency per warm request** with the same FP32 models and inputs. Timing includes reading the full output on the host. Lower times are better.

| Model | Hardware | PyTorch | AXON | Speedup |
|---|---|---:|---:|---:|
| MLP 8×64 · Python | CPU, 1 thread | 27.81 µs | 7.38 µs | **3.77×** |
| Attention 32×64 | CPU, 1 thread | 33.34 µs | 6.82 µs | **4.89×** |
| MNIST · batch 128 | CPU, 4 threads | 187.30 µs | 102.42 µs | **1.83×** |
| Attention 32×64 | RTX PRO 4000 | 35.87 µs | 17.42 µs | **2.06×** |
| Attention 32×64 | RTX A4000 | 40.04 µs | 29.75 µs | **1.35×** |

PyTorch used eager execution on the Xeon w3-2423 and CUDA Graph on the GPUs. AXON used its Python API for the MLP and C++ for the other models. The timings exclude model preparation and training.

[All eight comparisons, p99 and methodology](benchmarks/inference/pytorch.ko.md)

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
