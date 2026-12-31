<h1 align="center">
  <img src="docs/assets/readme/axon.jpg" width="100%" alt="AXON · 内存管理、数值计算与数据传输">
</h1>

<p align="center">
  <a href="README.md">한국어</a> · <a href="README.en.md">English</a> · <a href="README.ja.md">日本語</a> · <strong>简体中文</strong>
</p>

**AXON 是一个面向 Linux 的 C++23 运行时，用于重复计算和 AI 推理。** 为 NumPy 数组或静态 FP32 模型准备一次执行计划，后续输入即可复用权重和工作内存。AXON 可单独使用 CPU，也支持 CUDA。

[快速开始](#python-与-numpy-集成) · [C++ SDK](docs/guide.zh-CN.md#cpp-sdk) · [模型推理](docs/guide.zh-CN.md#模型推理与内存复用) · [使用指南](docs/guide.zh-CN.md)

## 与 PyTorch 的推理性能对比

使用相同的 FP32 模型和输入，比较预热后**单次请求的延迟中位数**。计时包含主机读取全部输出的时间，数值越低越好。

| 模型 | 运行环境 | PyTorch | AXON | 加速比 |
|---|---|---:|---:|---:|
| MLP 8×64 · Python | CPU 1 线程 | 27.81 µs | 7.38 µs | **3.77×** |
| Attention 32×64 | CPU 1 线程 | 33.34 µs | 6.82 µs | **4.89×** |
| MNIST · 批量 128 | CPU 4 线程 | 187.30 µs | 102.42 µs | **1.83×** |
| Attention 32×64 | RTX PRO 4000 | 35.87 µs | 17.42 µs | **2.06×** |
| Attention 32×64 | RTX A4000 | 40.04 µs | 29.75 µs | **1.35×** |

PyTorch 在 Xeon w3-2423 上使用 eager 模式，在 GPU 上使用 CUDA Graph。AXON 对 MLP 使用 Python API，其余模型使用 C++。计时不含模型准备和训练。

[全部 8 组结果、p99 和测量方法](benchmarks/inference/pytorch.ko.md)

## Python 与 NumPy 集成

在 Linux 上准备 Python 3.10 或更高版本、对应的开发头文件和 C++23 编译器，然后在仓库根目录运行以下命令。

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

执行计划会复制权重并复用输出数组。若要保留结果，请在下次调用前使用 `.copy()`。

## 模型运行与开发文档

将支持的 PyTorch 模型转换为 AXIR 后，即可在无需 Python 的环境中通过 C++ 运行。[模型运行步骤](docs/guide.zh-CN.md#模型推理与内存复用)

[CUDA 数据传输](docs/guide.zh-CN.md#cuda-数据传输) · [数据库](docs/guide.zh-CN.md#数据库) · [构建选项](docs/guide.zh-CN.md#构建) · [参与贡献](CONTRIBUTING.md) · [MIT 许可证](LICENSE)
