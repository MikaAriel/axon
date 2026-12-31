<h1 align="center">
  <img src="docs/assets/readme/axon.jpg" width="100%" alt="AXON · 메모리 관리, 수치 연산과 데이터 전송">
</h1>

<p align="center">
  <strong>한국어</strong> · <a href="README.en.md">English</a> · <a href="README.ja.md">日本語</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

**AXON은 반복 계산과 AI 추론을 위한 Linux용 C++23 런타임입니다.** NumPy 배열이나 정적 FP32 모델의 실행 계획을 한 번 준비하고, 입력이 바뀔 때마다 가중치와 작업 메모리를 재사용합니다. CPU만으로 시작할 수 있고 CUDA도 지원합니다.

[빠른 시작](#python과-numpy-연동) · [C++ SDK](docs/guide.ko.md#cpp-sdk) · [모델 추론](docs/guide.ko.md#axon-inference) · [사용 가이드](docs/guide.ko.md)

## PyTorch와 추론 성능 비교

같은 FP32 모델과 입력으로 예열 후 **요청 한 건을 처리하는 시간의 중앙값**을 비교했습니다. 호스트가 출력 전체를 읽는 시간까지 포함하며, 짧을수록 빠릅니다.

| 모델 | 실행 환경 | PyTorch | AXON | 속도비 |
|---|---|---:|---:|---:|
| MLP 8×64 · Python | CPU 1스레드 | 27.81 µs | 7.38 µs | **3.77×** |
| Attention 32×64 | CPU 1스레드 | 33.34 µs | 6.82 µs | **4.89×** |
| MNIST · 배치 128 | CPU 4스레드 | 187.30 µs | 102.42 µs | **1.83×** |
| Attention 32×64 | RTX PRO 4000 | 35.87 µs | 17.42 µs | **2.06×** |
| Attention 32×64 | RTX A4000 | 40.04 µs | 29.75 µs | **1.35×** |

Xeon w3-2423에서는 PyTorch eager, GPU에서는 PyTorch CUDA Graph를 사용했습니다. AXON은 MLP에서 Python API를, 나머지에서 C++을 사용했습니다. 모델 준비와 학습은 제외했습니다.

[8개 조건 전체 결과와 p99, 측정 방법](benchmarks/inference/pytorch.ko.md)

## Python과 NumPy 연동

Linux에서 Python 3.10 이상과 개발 헤더, C++23 컴파일러를 준비하고 저장소 루트에서 설치합니다.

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

`plan`은 가중치를 복사하고 출력 배열을 재사용합니다. 결과를 보관하려면 다음 호출 전에 `.copy()`로 복사하세요.

## 모델 실행과 개발 문서

지원하는 PyTorch 모델을 AXIR로 변환하면 Python 없이 C++에서 실행할 수 있습니다. [첫 모델 실행하기](docs/guide.ko.md#cpu에서-첫-모델-실행하기)

[CPU·GPU 자동 선택](docs/automatic-profiling.ko.md) · [CUDA 메모리](docs/cuda-engine.ko.md) · [데이터베이스](docs/database.ko.md) · [빌드 옵션](docs/guide.ko.md#빌드) · [기여하기](CONTRIBUTING.md) · [MIT 라이선스](LICENSE)
