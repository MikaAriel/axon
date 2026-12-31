<h1 align="center">
  <img src="docs/assets/readme/axon.jpg" width="100%" alt="AXON · 메모리 관리, 수치 연산과 데이터 전송">
</h1>

<p align="center">
  <strong>한국어</strong> · <a href="README.en.md">English</a> · <a href="README.ja.md">日本語</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

**AXON은 반복 계산과 AI 추론을 위한 Linux용 C++23 런타임입니다.** NumPy 배열이나 정적 FP32 모델의 실행 계획을 한 번 준비하고, 입력이 바뀔 때마다 가중치와 작업 메모리를 재사용합니다. CPU만으로 시작할 수 있고 CUDA도 지원합니다. AI 추론 서비스, 피지컬 AI와 로봇, 산업 장비, 국방·항공우주 분야의 시험 소프트웨어에 활용할 수 있습니다.

[AI 적용 분야](#ai-적용-분야) · [빠른 시작](#python과-numpy-연동) · [C++ SDK](docs/guide.ko.md#cpp-sdk) · [모델 추론](docs/guide.ko.md#axon-inference) · [사용 가이드](docs/guide.ko.md)

## PyTorch와 추론 성능 비교

같은 FP32 입력으로 **Attention**을 실행했을 때 CPU 1스레드의 지연 시간 중앙값은 PyTorch 33.34 µs, AXON 6.82 µs였습니다. RTX PRO 4000에서는 각각 35.87 µs, 17.42 µs였습니다.

차트는 PyTorch 지연 시간을 AXON 지연 시간으로 나눈 값입니다. 점선은 두 시간이 같은 지점(1배)이고, 막대가 길수록 AXON이 빠릅니다.

![8개 조건의 PyTorch 대비 AXON 속도비. p50은 1.20–4.89배, p99는 1.20–5.66배](docs/assets/readme/pytorch.svg)

**요청 한 건의 지연 시간(µs)** · p50은 중앙값이고 p99는 요청의 99%가 그 시간 안에 끝났다는 뜻입니다. 예열 후 호스트가 출력 전체를 읽을 때까지 측정했습니다.

| 모델 | 실행 환경 | PyTorch p50 / p99 | AXON p50 / p99 | p50 속도비 |
| --- | --- | ---: | ---: | ---: |
| MLP 8×64 · Python | CPU 1스레드 | 27.81 / 32.45 | 7.38 / 7.92 | **3.77×** |
| Attention 32×64 | CPU 1스레드 | 33.34 / 39.09 | 6.82 / 6.91 | **4.89×** |
| MNIST 배치 32 | CPU 1스레드 | 138.19 / 165.14 | 83.47 / 96.49 | **1.66×** |
| MNIST 배치 32 | CPU 4스레드 | 77.00 / 100.28 | 27.06 / 47.37 | **2.85×** |
| MNIST 배치 128 | CPU 1스레드 | 409.33 / 483.04 | 340.17 / 403.64 | **1.20×** |
| MNIST 배치 128 | CPU 4스레드 | 187.30 / 229.06 | 102.42 / 114.04 | **1.83×** |
| Attention 32×64 | RTX PRO 4000 | 35.87 / 39.48 | 17.42 / 23.17 | **2.06×** |
| Attention 32×64 | RTX A4000 | 40.04 / 49.06 | 29.75 / 38.43 | **1.35×** |

PyTorch 2.10.0은 Xeon w3-2423에서 eager, GPU에서 CUDA Graph로 실행했습니다. AXON은 MLP에서 Python API를, 나머지에서 C++을 사용했습니다. GPU Attention은 고정 K/V를 GPU에 두고 요청마다 질의와 결과를 전송했습니다.

MNIST 4스레드에서는 두 배치 모두 **AXON의 최대 지연이 더 길었습니다.** 배치 128에서 PyTorch는 373.47 µs, AXON은 1,852.48 µs였습니다.

<details>
<summary>첫 결과까지 걸린 시간 · 처리량 · 최대 지연 · 메모리</summary>

각 칸은 **PyTorch → AXON** 순서입니다. 첫 결과는 새 프로세스 시작부터 첫 출력 소비까지의 시간입니다. 모델은 미리 변환했고, 배치 하나를 요청 한 건으로 셌습니다.

| 모델 | 실행 환경 | 첫 결과(ms) | 처리량(요청/초) | 최대 지연(µs) |
| --- | --- | ---: | ---: | ---: |
| MLP 8×64 · Python | CPU 1스레드 | 2,161.51 → 323.22 | 35,404 → 135,141 | 106.99 → 49.08 |
| Attention 32×64 | CPU 1스레드 | 2,222.06 → 45.48 | 29,264 → 146,297 | 62.89 → 26.37 |
| MNIST 배치 32 | CPU 1스레드 | 2,169.22 → 49.49 | 7,082 → 11,703 | 244.94 → 138.92 |
| MNIST 배치 32 | CPU 4스레드 | 2,107.02 → 53.14 | 12,791 → 38,051 | 158.85 → 1,022.29 |
| MNIST 배치 128 | CPU 1스레드 | 2,145.81 → 57.94 | 2,364 → 2,960 | 824.19 → 575.57 |
| MNIST 배치 128 | CPU 4스레드 | 2,107.35 → 62.14 | 5,289 → 9,542 | 373.47 → 1,852.48 |
| Attention 32×64 | RTX PRO 4000 | 3,038.13 → 225.36 | 27,138 → 52,571 | 637.43 → 598.13 |
| Attention 32×64 | RTX A4000 | 2,632.69 → 210.01 | 20,630 → 31,819 | 694.16 → 670.70 |

프로세스의 최대 RSS와 GPU 메모리 사용량은 MiB 단위입니다. GPU 메모리는 NVML로 약 50 ms마다 관측해 짧은 피크를 놓칠 수 있습니다.

| 모델 | 실행 환경 | 최대 RSS | 관측한 최대 VRAM |
| --- | --- | ---: | ---: |
| MLP 8×64 · Python | CPU 1스레드 | 739.9 → 227.9 | — |
| Attention 32×64 | CPU 1스레드 | 742.9 → 188.2 | — |
| MNIST 배치 32 | CPU 1스레드 | 741.7 → 194.5 | — |
| MNIST 배치 32 | CPU 4스레드 | 737.9 → 195.0 | — |
| MNIST 배치 128 | CPU 1스레드 | 751.0 → 204.3 | — |
| MNIST 배치 128 | CPU 4스레드 | 752.0 → 204.8 | — |
| Attention 32×64 | RTX PRO 4000 | 1,275.2 → 360.9 | 416 → 228 |
| Attention 32×64 | RTX A4000 | 1,165.9 → 367.2 | 278 → 164 |

실행 경로마다 새 프로세스 10개에서 각각 2,000건을 계측했습니다. p50과 p99는 프로세스별 백분위수의 중앙값입니다. 처리량은 누적 1,024건에서 4,096건까지 별도로 측정했습니다. 모델 변환과 학습 시간은 제외했습니다.

</details>

[시험 조건과 정확도 검증](benchmarks/inference/pytorch.ko.md) · [측정 원자료](benchmarks/inference/kernel-results/measurements.json.gz)

## AI 적용 분야

| 분야 | 적용 예시 | 관련 기능 |
|---|---|---|
| AI 추론 서비스 | CPU와 GPU에서 모델을 실행하고 요청별 지연 측정 | [추론 세션](docs/inference-session.ko.md) |
| 피지컬 AI(Physical AI) · 로보틱스 | 센서 입력 전처리, 로봇 상태 추정과 정책 모델 추론 | [주기 실행 슬롯](docs/rt-slots.ko.md) |
| 엣지 AI · 임베디드 | Linux 장치에서 메모리를 재사용하며 로컬 추론 반복 | [경량 런타임](docs/embedded-runtime.ko.md) |
| 산업 AI · 스마트 팩토리 | 설비 이상 탐지, 외관 검사 모델에 영상 전달 | [프레임 전송](docs/cpu-frames.ko.md) |
| 국방·방산 및 항공우주 | 시험 데이터 반복 처리, 장비 상태 진단과 정비 기록 분석 | [수치 연산 커널](docs/numeric-kernels.ko.md) |

실제 적용 전에는 대상 장치와 부하에서 정확도, 지연, 마감 누락을 검증하세요. AXON은 하드 실시간 동작을 보장하지 않으며 안전 인증을 제공하지 않습니다.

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
