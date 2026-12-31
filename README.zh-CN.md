<h1 align="center">
  <img src="docs/assets/readme/axon.jpg" width="100%" alt="AXON · 内存管理、数值计算与数据传输">
</h1>

<p align="center">
  <a href="README.md">한국어</a> · <a href="README.en.md">English</a> · <a href="README.ja.md">日本語</a> · <strong>简体中文</strong>
</p>

**AXON 是一个面向 Linux 的 C++23 运行时，用于重复计算和 AI 推理。** 为 NumPy 数组或静态 FP32 模型准备一次执行计划，后续输入即可复用权重和工作内存。AXON 可单独使用 CPU，也支持 CUDA。可用于 AI 推理服务、机器人传感器数据处理，以及工业、国防与航空航天领域的测试软件开发。

[AI 应用领域](#ai-应用领域) · [快速开始](#python-与-numpy-集成) · [C++ SDK](docs/guide.zh-CN.md#cpp-sdk) · [模型推理](docs/guide.zh-CN.md#模型推理与内存复用) · [使用指南](docs/guide.zh-CN.md)

## 与 PyTorch 的推理性能对比

在相同的 FP32 输入下，**Attention** 的延迟中位数在单线程 CPU 上从 33.34 降至 6.82 µs，在 RTX PRO 4000 上从 35.87 降至 17.42 µs。图中条形长度表示 PyTorch 延迟除以 AXON 延迟，越长表示 AXON 越快。

![AXON 相对 PyTorch 的加速比。8 组测试的 p50 为 1.20～4.89 倍，p99 为 1.20～5.66 倍](docs/assets/readme/pytorch.svg)

**单次请求延迟（µs）** · p50 是中位数，p99 表示 99% 的请求在该时间内完成。预热后计时，直到主机读完全部输出。

| 模型 | 运行环境 | PyTorch p50 / p99 | AXON p50 / p99 | p50 加速比 |
| --- | --- | ---: | ---: | ---: |
| MLP 8×64 · Python | CPU 1 线程 | 27.81 / 32.45 | 7.38 / 7.92 | **3.77×** |
| Attention 32×64 | CPU 1 线程 | 33.34 / 39.09 | 6.82 / 6.91 | **4.89×** |
| MNIST B32 | CPU 1 线程 | 138.19 / 165.14 | 83.47 / 96.49 | **1.66×** |
| MNIST B32 | CPU 4 线程 | 77.00 / 100.28 | 27.06 / 47.37 | **2.85×** |
| MNIST B128 | CPU 1 线程 | 409.33 / 483.04 | 340.17 / 403.64 | **1.20×** |
| MNIST B128 | CPU 4 线程 | 187.30 / 229.06 | 102.42 / 114.04 | **1.83×** |
| Attention 32×64 | RTX PRO 4000 | 35.87 / 39.48 | 17.42 / 23.17 | **2.06×** |
| Attention 32×64 | RTX A4000 | 40.04 / 49.06 | 29.75 / 38.43 | **1.35×** |

PyTorch 2.10.0 在 Xeon w3-2423 上使用 eager 模式，在 GPU 上使用 CUDA Graph。AXON 对 MLP 使用 Python API，其余模型使用 C++。GPU Attention 将固定的 K/V 保留在 GPU 上，每次请求都传输查询和结果。

在 MNIST 的两组四线程测试中，AXON 的**最大延迟**都更长。批量为 128 时，PyTorch 的最大延迟为 373.47 µs，AXON 为 1,852.48 µs。

<details>
<summary>首次结果耗时、吞吐量、最大延迟与内存占用</summary>

各列按 **PyTorch → AXON** 排列。首次结果耗时从进程启动算到读完首次输出。模型提前转换，每个批次算一次请求。

| 模型 | 运行环境 | 首次结果 (ms) | 请求/秒 | 最大延迟 (µs) |
| --- | --- | ---: | ---: | ---: |
| MLP 8×64 · Python | CPU 1 线程 | 2,161.51 → 323.22 | 35,404 → 135,141 | 106.99 → 49.08 |
| Attention 32×64 | CPU 1 线程 | 2,222.06 → 45.48 | 29,264 → 146,297 | 62.89 → 26.37 |
| MNIST B32 | CPU 1 线程 | 2,169.22 → 49.49 | 7,082 → 11,703 | 244.94 → 138.92 |
| MNIST B32 | CPU 4 线程 | 2,107.02 → 53.14 | 12,791 → 38,051 | 158.85 → 1,022.29 |
| MNIST B128 | CPU 1 线程 | 2,145.81 → 57.94 | 2,364 → 2,960 | 824.19 → 575.57 |
| MNIST B128 | CPU 4 线程 | 2,107.35 → 62.14 | 5,289 → 9,542 | 373.47 → 1,852.48 |
| Attention 32×64 | RTX PRO 4000 | 3,038.13 → 225.36 | 27,138 → 52,571 | 637.43 → 598.13 |
| Attention 32×64 | RTX A4000 | 2,632.69 → 210.01 | 20,630 → 31,819 | 694.16 → 670.70 |

进程峰值 RSS 和显存占用的单位为 MiB。NVML 约每 50 ms 采样一次，可能遗漏短暂的显存峰值。

| 模型 | 运行环境 | 峰值 RSS | 显存采样峰值 |
| --- | --- | ---: | ---: |
| MLP 8×64 · Python | CPU 1 线程 | 739.9 → 227.9 | — |
| Attention 32×64 | CPU 1 线程 | 742.9 → 188.2 | — |
| MNIST B32 | CPU 1 线程 | 741.7 → 194.5 | — |
| MNIST B32 | CPU 4 线程 | 737.9 → 195.0 | — |
| MNIST B128 | CPU 1 线程 | 751.0 → 204.3 | — |
| MNIST B128 | CPU 4 线程 | 752.0 → 204.8 | — |
| Attention 32×64 | RTX PRO 4000 | 1,275.2 → 360.9 | 416 → 228 |
| Attention 32×64 | RTX A4000 | 1,165.9 → 367.2 | 278 → 164 |

每条执行路径启动 10 个新进程，每个进程计时 2,000 次。p50 和 p99 取各进程对应百分位数的中位数。吞吐量单独在累计 1,024 到 4,096 次请求之间测量。计时不含模型转换和训练。

</details>

[测试条件与精度验证（韩语）](benchmarks/inference/pytorch.ko.md) · [原始测量数据](benchmarks/inference/kernel-results/measurements.json.gz)

## AI 应用领域

| 领域 | 应用示例 | AXON 功能 |
|---|---|---|
| AI 推理服务 | 在 CPU 和 GPU 上运行推理，测量每个请求的延迟 | [推理会话](docs/inference-session.ko.md) |
| 物理 AI（Physical AI）与机器人 | 预处理传感器输入，估计机器人状态并运行策略模型 | [周期执行槽](docs/rt-slots.ko.md) |
| 边缘 AI 与嵌入式设备 | 在 Linux 终端上复用内存，反复执行本地推理 | [嵌入式运行时](docs/embedded-runtime.ko.md) |
| 工业 AI 与智能工厂 | 检测设备异常，向视觉质检模型传输图像 | [帧传输](docs/cpu-frames.ko.md) |
| 国防与航空航天软件 | 重复处理测试数据，诊断设备状态并分析维护记录 | [数值计算内核](docs/numeric-kernels.ko.md) |

请在目标设备和预期负载下验证计算结果、延迟和超时情况。AXON 不提供硬实时保证或安全认证。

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
