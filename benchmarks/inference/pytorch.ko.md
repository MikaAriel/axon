# AXON과 PyTorch의 FP32 추론 비교

2026-12-31 · [모델과 입력 생성](metal_fixture.py) · [측정 프로그램](metal.py) · [측정 원자료](kernel-results/measurements.json.gz) · [SHA-256](kernel-results/measurements.sha256)

## 반복 실행

같은 모델과 입력으로 요청 한 건을 처리한 시간입니다. 단위는 **µs**이며 호스트가 결과 전체를 읽는 시간까지 포함합니다. 배치 한 개를 요청 한 건으로 셉니다. 차트의 각 막대는 같은 백분위수에서 반올림 전 PyTorch 지연 시간을 AXON 지연 시간으로 나눈 값입니다. 표의 속도비는 p50 기준입니다.

![FP32 추론 8개 조건의 p50과 p99 속도비](../../docs/assets/readme/pytorch.svg)

| Model | Device | PyTorch p50 | AXON p50 | Speedup | PyTorch p99 | AXON p99 |
|---|---|---:|---:|---:|---:|---:|
| MLP 8×64 · Python | CPU 1T | 27.81 | 7.38 | 3.77× | 32.45 | 7.92 |
| Attention 32×64 | CPU 1T | 33.34 | 6.82 | 4.89× | 39.09 | 6.91 |
| MNIST B32 | CPU 1T | 138.19 | 83.47 | 1.66× | 165.14 | 96.49 |
| MNIST B32 | CPU 4T | 77.00 | 27.06 | 2.85× | 100.28 | 47.37 |
| MNIST B128 | CPU 1T | 409.33 | 340.17 | 1.20× | 483.04 | 403.64 |
| MNIST B128 | CPU 4T | 187.30 | 102.42 | 1.83× | 229.06 | 114.04 |
| Attention 32×64 | RTX PRO 4000 | 35.87 | 17.42 | 2.06× | 39.48 | 23.17 |
| Attention 32×64 | RTX A4000 | 40.04 | 29.75 | 1.35× | 49.06 | 38.43 |

CPU는 Xeon w3-2423에서 1스레드 또는 4스레드를 사용했습니다. PyTorch는 CPU에서 eager, GPU에서 CUDA Graph를 사용했습니다. 두 GPU는 RTX PRO 4000 Blackwell과 RTX A4000입니다. PyTorch 2.10.0+cu128, Python 3.12.16, NumPy 2.2.6, AXON CUDA 12.6 빌드, 드라이버 620.73.04 환경에서 TF32를 껐습니다.

- **MLP**는 양쪽 모두 Python에서 8×64 입력을 받았습니다. AXON은 `axon.load_cpu(..., fuse=True)`로 준비한 엔진의 `run`을 호출했습니다.
- **Attention**은 단일 헤드로 질의 32개, 고정 K/V 64토큰, 폭 64를 처리했습니다. PyTorch는 `scaled_dot_product_attention`을 호출했습니다. AXON은 C++에서 CPU AVX-512 벡터화 경로 또는 GPU 융합 커널의 그래프 재생을 사용했습니다. GPU에서는 질의와 결과를 매번 전송했습니다.
- **MNIST**는 784→256→128→10 분류기를 배치 32와 128로 실행했습니다. AXON은 네 조건 모두 C++에서 32열 패널을 사용했습니다. 실행 경로 간 top-1 차이는 없었습니다.

## 시작 비용과 최대 지연

첫 결과는 새 프로세스 시작부터 첫 출력 소비까지의 **ms**입니다. 모델은 미리 변환했습니다. 최대 지연은 예열 후 기록한 모든 요청 중 가장 긴 시간이며 단위는 **µs**입니다.

| Model | Device | PyTorch first (ms) | AXON first (ms) | PyTorch max (µs) | AXON max (µs) |
|---|---|---:|---:|---:|---:|
| MLP 8×64 · Python | CPU 1T | 2161.51 | 323.22 | 106.99 | 49.08 |
| Attention 32×64 | CPU 1T | 2222.06 | 45.48 | 62.89 | 26.37 |
| MNIST B32 | CPU 1T | 2169.22 | 49.49 | 244.94 | 138.92 |
| MNIST B32 | CPU 4T | 2107.02 | 53.14 | 158.85 | 1022.29 |
| MNIST B128 | CPU 1T | 2145.81 | 57.94 | 824.19 | 575.57 |
| MNIST B128 | CPU 4T | 2107.35 | 62.14 | 373.47 | 1852.48 |
| Attention 32×64 | RTX PRO 4000 | 3038.13 | 225.36 | 637.43 | 598.13 |
| Attention 32×64 | RTX A4000 | 2632.69 | 210.01 | 694.16 | 670.70 |

예를 들어 MNIST 배치 128·4스레드에서 AXON의 p99는 114.04µs였지만 한 요청은 1,852.48µs가 걸렸습니다. 같은 조건의 PyTorch 최댓값은 373.47µs였습니다. 반복 호출의 중앙값만으로 마감 준수 여부를 판단할 수 없습니다.

## 측정과 검증

1. 각 조건에서 실행 경로별로 새 프로세스를 10회 띄우고 라운드마다 순서를 뒤집었습니다. 프로세스마다 32개 입력을 순환해 4,096건을 처리하고, 100회 추가 예열 후 2,000건을 계측했습니다. 표는 각 프로세스에서 구한 p50과 p99의 중앙값입니다.
2. 입력은 호스트 메모리에서 제공했고 출력 전체를 같은 [C++ 함수](metal_consume.cpp)로 FP64 합산했습니다. 32개 출력과 첫 입력 재실행 결과를 `atol=2e-5`, `rtol=1e-4`로 대조했습니다. Python 호출과 C++ 직접 호출에는 각각 해당 인터페이스의 비용이 포함됩니다.
3. CPU 시험과 GPU 제어 스레드는 서로 다른 논리 CPU에 배치했고 일부 실행 시간이 겹쳤습니다. GPU 두 장은 순차로 사용했습니다. 이 수치는 위 형상과 고정 실행 경로의 추론 결과입니다. 모델 변환, 학습, 동시 요청이나 다른 장치에 그대로 적용할 수 없습니다.

[경로별 지연·처리량·메모리 CSV](kernel-results/inference.csv)에서 `eager` 또는 `graph`를 `fixed-python`, `vectorized`, `panel32`, `dense-replay`와 대조할 수 있습니다. 원자료로 측정표를 검증하고 CSV와 README 차트가 일치하는지 확인하려면 저장소 루트에서 Python과 NumPy로 실행합니다.

```sh
python3 -B benchmarks/inference/optimized_report.py --kernels
python3 -B benchmarks/inference/readme_chart.py --check
```
