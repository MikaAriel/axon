# 베어메탈에서 모델을 시작하고 반복 실행한 시간

2026-12-31 · [AXON 런타임 3143848](https://github.com/MikaAriel/axon/commit/3143848deeda38a30ee300b010532de18e596590) · Linux x86-64 · FP32

**사용 방식부터 고르세요.** 짧게 실행하고 종료하는 프로그램에는 시작부터 마지막 결과까지의 시간이 중요합니다. 이미 올라간 서비스는 요청마다 드는 지연과 마감 미달률을 봐야 합니다. Python 애플리케이션 안에서 실행하려면 바인딩을 포함한 별도 표를 사용하세요.

| 질문 | 결과와 단위 |
|---|---|
| AXIR로 미리 변환한 모델을 C++로 배포하면 얼마나 기다리는가 | [시작부터 1·16·128·1,024·4,096번째 결과까지 ms, 반복 µs, 요청/s, RSS와 VRAM](metal-results/inference.csv) · [쌍별 비교](metal-results/pairs.csv) |
| Python을 계속 쓰면 얼마나 걸리는가 | [세 경로를 모두 Python으로 호출](metal-results/python.csv) · [쌍별 비교](metal-results/python-pairs.csv) |
| 자동 배치, torch.compile, AOTInductor, ORT CUDA는 어떤가 | [별도 진단](metal-results/controls.csv) |
| 같은 TensorRT 엔진에서 버퍼 관리를 바꾸면 차이가 있는가 | [직접 실행과 AXON](metal-results/tensorrt.csv) · [Python 및 전송 구간 대조](metal-results/tensorrt-controls.csv) |
| 고정 전처리를 바꾸면 PyTorch의 학습 처리량이 달라지는가 | [시드별 비교를 합친 학습 표](metal-results/training.csv) |
| 주기 요청을 모두 제때 처리하는가 | [만석·만료·늦은 완료와 배경 처리량](metal-results/arrivals.csv) |
| GPU로 몇 바이트가 오가는가 | [별도 CUPTI 기록](metal-results/activity.csv) |

## 24개 고정 경로 비교

| 대조군 | 조건 수 | AXON의 1,024건 총시간이 짧음 | AXON의 반복 p50이 낮음 | 10쌍 모두 AXON p99 악화 없음 |
|---|---:|---:|---:|---:|
| CPU PyTorch eager | 12 | 12 | 7 | 7 |
| CPU ONNX Runtime | 12 | 11 | 6 | 5 |
| GPU PyTorch eager | 12 | 12 | 10 | 10 |
| GPU PyTorch CUDA Graph | 12 | 12 | 0 | 0 |

[집계 표](metal-results/contrasts.csv)의 앞 두 지표는 쌍별 시간비의 중앙값이 1을 넘는 조건 수입니다. 같은 입력 형상과 장치의 대조군 두 개를 서로 다른 모델로 세지 않습니다. 마감 시험은 독립된 짧은 서비스 진단이라 이 표와 합쳐 가속 자격을 부여하지 않습니다.

## 이 결과로 선택할 수 있는 것

- 8×64 잔차 MLP의 CPU 1스레드에서 새 프로세스 시작부터 1,024건까지 PyTorch eager 2,269.64ms, ONNX Runtime 296.38ms, AXON C++ 49.83ms였습니다. **첫 결과만** 각각 2,241.04ms, 284.58ms, 44.26ms입니다. Python·공유 라이브러리 로딩 비용이 큽니다. 이 비율을 커널 가속률로 해석하면 안 됩니다.
- 미리 준비한 파일로 시작했습니다. 최초 AXIR 변환은 이 모델에서 3.78초, ONNX 변환은 0.71초였습니다. 각 1회 순차 변환으로 초기화 비용도 섞여 있습니다. 한 번만 사용한다면 준비 비용까지 포함해 비교하세요.
- 반복 호출에서 AXON은 소형 CPU MLP에 유리했습니다. CPU 1스레드 단일 헤드 attention에서는 PyTorch eager 35.52µs, ONNX Runtime 14.40µs, AXON 48.79µs였습니다. 분류기 배치 32·128에서도 AXON이 뒤졌습니다. 스레드 4개를 허용하면 배치 32에서 76.9·49.3·55.2µs로 순위가 바뀌었습니다.
- CPU 1스레드 MLP 8×64의 최대 RSS는 ONNX Runtime 75MiB, AXON 189MiB, PyTorch 740MiB였습니다. 처리 시간과 메모리 절감 효과가 함께 나타난다고 가정하지 마세요.
- GPU에서는 호스트 전송을 포함해도 PyTorch CUDA Graph가 이 MLP의 두 장치 모두에서 AXON 재생보다 반복 p50과 p99가 낮았습니다. 두 장치 모두 AXON의 p99가 그래프 대조군보다 길었던 쌍이 10개 중 10개였습니다. 먼저 초기화해 두는 서비스에서 고려해야 할 차이입니다.

### Python 호출 경계

시험용 [Bridge](metal_bridge.py)는 모델과 출력 배열을 한 번 준비하고 호출마다 ctypes로 C++ 엔진을 실행합니다. 다음 호출이 같은 출력 배열을 덮어씁니다. [호출자·버퍼 검사](test_metal_bridge.py)를 포함한 비교이며 배포 SDK의 Python API로 제공하지 않습니다.

| Xeon 1스레드, 반복 p50 µs | eager | ORT | AXON Python |
|---|---:|---:|---:|
| MLP 8×64 | 27.74 | 10.87 | 11.39 |
| MLP 1×256 | 39.09 | 18.65 | 22.33 |
| attention 32×64 | 33.02 | 12.87 | 49.14 |
| MNIST 1 | 36.74 | 16.56 | 18.53 |
| MNIST 32 | 137.16 | 92.12 | 179.64 |
| MNIST 128 | 418.13 | 338.96 | 714.55 |

| GPU, 8×64 MLP의 반복 p50 µs | eager | PyTorch CUDA Graph | AXON Python |
|---|---:|---:|---:|
| RTX PRO 4000 | 140.325 | 32.757 | 53.807 |
| RTX A4000 | 140.269 | 30.554 | 90.782 |

C++ 실행 표와 별도로 10회씩 실행했습니다. 바인딩 비용을 추정할 때 두 표의 중앙값을 직접 차감하면 프로세스 간 변동이 포함됩니다.

CPU 1스레드 8×64 MLP의 [추가 컴파일 비교](metal-results/compiled.csv)에서 반복 p50은 torch.compile 47.91µs, AOTInductor 25.51µs, AXON Python 11.35µs, AXON C++ 5.03µs였습니다. 하나의 AOTInductor 패키지를 공유했습니다. PyTorch 진단은 같은 컴파일 캐시 경로를 사용했으며 모든 실행에 최상의 캐시가 적용됐는지는 확인하지 못했습니다.

### 같은 TensorRT 엔진

[재현 절차와 검증 기준](trt_pair.md)에 따라 각 GPU에서 고정된 plan 바이트를 양쪽 실행기에 공급했습니다. 사전학습 ResNet-18은 TorchVision ImageNet-1K V1 가중치와 공개 이미지 2장의 32개 크롭을 사용했습니다. 1,000개 logits와 top-1을 검사했습니다. 이 표로 ImageNet 정확도를 평가할 수 없습니다. AXIR의 범용 CNN 실행 성능에도 적용할 수 없습니다.

| 장치와 배치 | 직접 C++ p50 ms | AXON p50 ms | 쌍별 시간비 | 95% 구간 |
|---|---:|---:|---:|---:|
| PRO 4000 · 1 | 0.6623 | 0.6579 | 1.0009 | 0.9998~1.0030 |
| PRO 4000 · 32 | 7.4005 | 7.4036 | 0.9997 | 0.9990~1.0029 |
| A4000 · 1 | 0.8265 | 0.8268 | 0.9993 | 0.9971~1.0024 |
| A4000 · 32 | 12.1682 | 12.1653 | 1.0002 | 0.9973~1.0008 |

- 배치별 10쌍에서 구한 95% 구간이 모두 1을 포함합니다. p50은 각 경로별 중앙값이고 시간비는 쌍별 비율의 중앙값입니다.
- 고정 호스트 버퍼부터 전체 호스트 합산까지 측정했습니다. 프로세스 시작, pinned 버퍼에 입력 채우기, 매회 검증은 제외했습니다. 양쪽에 동일한 전송과 동기화가 있는 조건입니다.
- Python 바인딩은 두 쌍의 예비 비교에만 포함했습니다. 상주 버퍼 경로는 별도 소형 MLP에서 실행과 동기화만 쟀습니다. 1,024건 누적 시간과 서비스 마감은 이 실험에서 측정하지 않았습니다.

### 학습 입력과 서비스

[학습 입력 실험](train-input.md)은 같은 합성 데이터 4,099개와 검증용 512개, 다섯 시드, 4 epoch에서 64→32 고정 투영 방식만 바꿨습니다. CUDA에서 PyTorch가 분류기 순전파·역전파·SGD를 실행했습니다. 첫 epoch를 분리하고 나머지 세 epoch의 처리량을 계산했습니다. 표본 순서 및 짧은 마지막 배치, 첫 10회 업데이트 검사, 최종 가중치 해시, 손실·검증 정확도가 같은 시드에서 맞았습니다. 모든 주 시험 경로가 목표 정확도 80%에 도달했습니다. 배치별 최종 검증 정확도 중앙값은 각각 98.83%, 97.27%입니다.

| 장치와 배치 | torch CPU 전처리 | AXON CPU 전처리 | torch GPU 전처리 | AXON ÷ torch CPU 쌍별 배수 | AXON ÷ torch GPU 쌍별 배수 |
|---|---:|---:|---:|---:|---:|
| PRO 4000 · 32 | 59,868 | 62,127 | 62,781 | 1.026 | 0.990 |
| PRO 4000 · 128 | 133,404 | 131,603 | 135,956 | 0.987 | 0.968 |
| A4000 · 32 | 52,259 | 52,496 | 55,408 | 0.997 | 0.961 |
| A4000 · 128 | 134,861 | 133,126 | 134,781 | 0.987 | 0.960 |

처리량 단위는 표본/s입니다. 배수는 시드별 비율의 중앙값입니다. 처리량 중앙값끼리 나누면 A4000 배치 32처럼 우세 방향도 달라질 수 있습니다. 주 시험의 DataLoader 작업자는 0명입니다. [작업자 2·4명](metal-results/loader-controls.csv)은 배치 128에서 1,283개 표본, 한 시드의 짧은 연동 시험입니다. 이때 네 조건 모두 AXON이 PyTorch CPU와 GPU 전처리보다 높은 처리량을 기록했습니다. 주 시험과 데이터 크기와 시드 수가 달라서 작업자 증가의 효과를 분리할 수 없습니다. 학습 전체에 대한 일반적인 가속 근거는 얻지 못했습니다.

[동일 도착 일정](offer_pair.md)을 Python에서 PyTorch eager와 AXON Engine에 각각 재생했습니다. 단일 동기 슬롯에서 1·10ms 주기, 주기와 같은 마감, 1·2·4건 동시 도착, 단독·혼합 조건별로 48개 도착군씩 세 번 반복했습니다. 각 요청은 예정 시각부터 결과 소비까지 셉니다. 배경 전송은 1ms마다 256KiB H2D, 목표는 초당 800건 이상입니다.

| 장치 | 단건 eager 정시 | 단건 AXON 정시 | AXON 동시 2건 | AXON 동시 4건 |
|---|---:|---:|---:|---:|
| PRO 4000 | 568/576 | 576/576 | 576/1,152 | 576/2,304 |
| A4000 | 566/576 | 576/576 | 576/1,152 | 576/2,304 |

두 장치 모두 AXON에서 4,032건 중 2,304건은 슬롯 만석으로 거절됐습니다. 단건 혼합 부하에서 배경 전달률 최솟값은 두 엔진 모두 1,000건/s였습니다. 전체 동시 도착을 처리하는 조건은 충족하지 못했습니다. 이 비교의 AXON은 그래프 재생을 끈 Engine입니다. 자동 Session 자격 확인, 다중 슬롯 처리량, 과부하 복구, WCET와 하드 실시간 보장은 검증 범위에 없습니다. 창별 완료 수가 작아 p99는 최댓값과 같으며 p99.9를 제시하지 않습니다. 오류 또는 실행 상태 불확실 시 해당 실행을 중단합니다.

### GPU 작업량

[별도 CUPTI 진단](metal-results/activity.csv)은 MLP 8×64에서 경로별 한 호출을 추적했습니다. 두 GPU에서 기본 경로와 재생 경로 모두 커널 7개, H2D 2,048B, D2H 2,048B, D2D 0B였습니다. 재생 경로의 커널 시간 합계는 PRO 4000에서 11.65µs, A4000에서 17.54µs였습니다. 호스트 제출, 대기, 복사, 소비를 포함하는 요청 지연과 구별하세요. CUDA Graph로 입력과 출력 전송량이 사라지지 않았습니다. 이 진단에서는 PMU·Nsight 내부 명령 카운터를 수집하지 않았습니다.

## 조건과 측정 경계

- Xeon w3-2423 6코어 12스레드, 단일 NUMA, 메모리 약 30GiB. CPU 1·4개 물리 코어에 각각 고정하고 BLAS·OpenMP 스레드 상한을 맞췄습니다. AXON의 4스레드 허용 시험 중 행이 4개 미만이거나 attention인 경우에는 1스레드입니다. CUDA 추론의 호스트 코어는 1개입니다. CPU와 GPU의 일부 구간을 서로 다른 코어에서 동시에 측정했습니다. 호스트 자원과 전력은 공유했습니다.
- RTX PRO 4000 Blackwell 24GB(SM120), RTX A4000 16GB(SM86), 드라이버 620.73.04. 디스플레이 GPU는 제외하고 두 GPU를 한 번에 한 대씩 사용했습니다. GPU 사용 전 예약 확인이 별도로 필요합니다. NVML은 예약을 설정하거나 작업 중 무경합을 보장하지 않습니다. OS 설정·클록을 고정하거나 페이지 캐시를 비우지 않았습니다.
- Linux Release, GCC 13, 자체 CPU 커널, AXON CUDA 12.6 빌드, PyTorch 2.10.0+cu128, Python 3.12.16, NumPy 2.2.6, TorchVision 0.25.0, ONNX 1.24.0, CPU ORT 1.32.0, GPU ORT 1.24.4, TensorRT 10.13.3.9. TensorRT 전용 ONNX 내보내기는 1.20.1입니다. FP32로 실행하고 TF32를 끕니다. 빌드·입력 파일 해시는 [측정 기록](metal-results/measurements.json.gz)에 있습니다.
- 잔차 MLP는 폭을 두 배로 확장한 뒤 ReLU, 선형 변환, 잔차 덧셈과 학습 가능한 계수를 가진 LayerNorm을 실행합니다. attention은 단일 헤드의 Q와 고정 K·V입니다. MNIST는 CUDA에서 SGD로 2 epoch 학습한 784→256→128→10 분류기입니다. 전체 시험 데이터에서 PyTorch 참조 모델은 10,000개 중 9,709개를 맞혔습니다. 시간 측정용 입력 은행은 배치별로 시험 데이터 앞부분에서 만든 서로 다른 32개 요청입니다.
- 네이티브 AXON과 Python 대조군 모두 같은 가중치와 FP32 입력을 사용합니다. CPU는 PyTorch eager, ORT, AXON 융합을 비교하고 GPU는 PyTorch eager, PyTorch CUDA Graph, AXON 재생을 비교합니다. attention은 AXON의 CPU 융합 및 그래프 재생을 지원하지 않아 일반 실행을 명시했습니다. 마감 시험은 이와 별도입니다.
- [부모 프로세스](metal.py)는 자식 프로세스를 생성하기 직전부터 자식이 마지막 출력을 소비한 시각까지 Linux 단조 시계로 잽니다. Python 초기화, 입력 읽기, 모델 로드, CUDA 준비와 그래프 캡처는 누적 시간에 포함됩니다. 검증 파일 생성·입력 무결성 사전 검사·자식 종료는 제외합니다. 모든 호출에서 호스트 출력의 전 원소를 [같은 C++ FP64 누산 함수](metal_consume.cpp)로 합산합니다. Python은 ctypes 호출을 포함합니다.
- 누적 4,096건 처리 뒤 같은 프로세스에서 추가 예열 100회, 개별 지연 2,000회를 측정합니다. 그래서 시작 지연과 반복 지연은 독립 표본이 아닙니다. 호출당 동시성은 1입니다. 처리량은 1,024번째 결과부터 4,096번째 결과까지의 연속 구간에서 계산한 요청/s이며 배치 전체가 한 요청입니다. 측정 구간 뒤 32개 출력과 첫 입력 재실행의 전 원소를 검사합니다. 허용 오차는 `atol=2e-5`, `rtol=1e-4`입니다. MNIST에서 top-1 차이는 허용하지 않습니다. 시간 구간에서는 누산 합계로도 대조합니다.
- 주 비교에서는 새 프로세스 세 경로를 순방향 5회, 역방향 5회 실행했습니다. 중간 대조군은 항상 두 번째입니다. 세 경로의 모든 순열을 균등하게 섞지는 않았습니다. 쌍별 배수는 **대조군 시간 ÷ AXON 시간**이고, 95% 구간은 쌍 10개를 10,000번 복원 추출한 중앙값 분포의 2.5·97.5 백분위입니다. 호출 2,000개를 독립 시행으로 취급하지 않습니다. p99 악화는 AXON의 p99가 더 길었던 쌍의 수입니다. 서로 다른 호스트나 실행 날짜까지 포함하는 신뢰구간은 아닙니다.
- 각 프로세스가 보고한 VmHWM의 최댓값과 50ms 간격의 NVML 프로세스 VRAM 최대 관찰값을 사용합니다. 짧은 할당과 자식 프로세스 메모리를 놓칠 수 있습니다. 프로세스 트리 PSS는 미측정입니다. 학습 표의 peak는 PyTorch 할당기 기준입니다.

## 재현 절차

저장소 루트에서 시작합니다. 원본 모델과 입력 파일, CUDA plan은 배포하지 않습니다. 아래 절차는 신뢰할 수 있는 로컬 모델 파일을 전제로 합니다.

### 저장된 결과 검산

Python 3.11 이상과 NumPy 2만 있으면 됩니다. 검증기는 두 압축 파일의 해시, 실행 수, 비교 순서와 형상, 출력 검사 기록, plan 일치, 도착 일정, 학습 대조를 검사하고 표를 다시 계산합니다.

```sh
python3 -B benchmarks/inference/metal_report.py --html comparison.html
```

- [측정 기록](metal-results/measurements.json.gz)에는 프로세스별 누적 시각·분위수·최대 지연, 학습 기록, 서비스 창별 집계와 해시가 있습니다. [진단 기록](metal-results/diagnostics.json.gz)은 예비 실행과 작업자 수 점검입니다. `--write`는 검산한 측정 기록으로 CSV를 다시 씁니다.
- 요청별 원시 파형과 가중치를 포함하지 않으므로 모든 개별 분위수나 출력 벡터를 다시 계산할 수 없습니다. 다시 실행하면 새 측정이 됩니다. 해시는 변경 탐지에 사용합니다.
- 측정 기록에는 시험 중 사용한 실행 파일의 지문이 있습니다. 소스 정리와 거절 검사 보강 후 다시 빌드한 파일은 지문이 달라질 수 있습니다.

### CPU 기본 비교

CMake 3.20 이상, C++23 컴파일러와 [SDK 의존성](../../docs/guide.ko.md#빌드), PyTorch와 NumPy, ONNX와 ONNX Runtime이 필요합니다. 모델 생성은 torch.export, ONNX 레거시 내보내기 및 opset 17을 사용합니다. AXON C++ 배포는 Python이나 PyTorch를 로드하지 않습니다.

```bash
set -eu
b=benchmarks/inference
out=$(mktemp -d)
export PYTHONPATH="$PWD/python:$PWD/build:$PWD/tests"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
cmake --preset inference -B build -DAXON_BENCH_METAL=ON -DBUILD_TESTING=ON \
  -DAXON_WITH_PYTHON=ON -DAXON_WITH_LOCAL=ON -DAXON_WITH_ADAPTIVE=ON \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build build --parallel 2
ctest --test-dir build -L benchmark --output-on-failure
python3 -B "$b/metal_fixture.py" "$out/fixtures"
f="$out/fixtures/mlp-8-64"
python3 -B "$b/metal.py" "$f" --bin build --modes eager ort fused > "$out/cpu.jsonl"
python3 -B "$b/metal_verify.py" "$out/cpu.jsonl"
python3 -B "$b/metal.py" "$f" --bin build --modes eager ort bridge > "$out/python.jsonl"
python3 -B "$b/metal_verify.py" "$out/python.jsonl"
```

- 같은 명령으로 `mlp-1-256`, `attention-32-64`, `mnist-1`, `mnist-32`, `mnist-128`을 비교합니다. attention에서는 `fused` 대신 `axon`을 지정합니다. CPU 4스레드는 `--threads 4`를 추가합니다. 장비별로 허용된 코어를 확인하고 `taskset -c`로 동일한 물리 코어를 양쪽에 부여하세요.
- [컴파일 경로](metal-results/compiled.csv)는 같은 소형 CPU MLP에서 `--prebuild-aoti --modes compile aoti bridge fused`로 측정합니다. 이 추가 비교는 네 경로를 순방향·역방향으로 다섯 번씩 실행합니다. AOTInductor 패키지를 한 번 만들고 모든 프로세스에서 해시를 대조합니다. 패키지 생성 시간은 별도로 기록합니다. [쌍별 결과](metal-results/compiled-pairs.csv)에서 마지막 경로가 분모입니다. AOTInductor는 Python의 패키지 로더로 실행합니다. 전용 C++ AOTInductor 서버는 측정하지 않았습니다.
- [진단 표](metal-results/controls.csv)는 `--rounds 1`과 `--modes build aoti`, `--modes compile compile`을 별도로 사용합니다. 컴파일 캐시 디렉터리는 공유했습니다. 두 프로세스의 캐시 적중을 단정하지 않습니다. 조사 시 `TORCHINDUCTOR_COMPILE_THREADS=1`을 사용했습니다. 각 실행 경로의 최적 설정을 모두 탐색한 결과로 볼 수 없습니다.
- 자동 배치는 CPU에서 `--rounds 1 --modes bridge session axon`, CUDA 허용 시 `--rounds 1 --modes bridge session ort`로 확인했습니다. `session`은 `Session::prepare_family`에 예시 2개, 측정 16회와 예상 호출 1,024회를 지정했습니다. 세 환경에서 모두 `cpu-fused`가 선택됐습니다. GPU 시험 표에는 고정 GPU 경로만 포함했습니다. 새 프로파일과 저장된 프로파일의 재사용 차이는 미측정입니다.

### GPU 비교

화면 출력, 외부 작업과 예약이 없는 승인된 GPU 한 대에서만 실행합니다. [CUDA 빌드 방법](../../docs/cuda-engine.ko.md)에 따라 경로를 준비하고 CPU에서 만든 입력을 재사용합니다. 아래 MNIST 생성은 공개 데이터를 내려받고 한 번 CUDA 학습을 수행합니다. 기존 TorchVision 데이터가 있으면 `--download`를 빼세요.

```bash
cmake --preset cuda-inference -B build-gpu -DAXON_BENCH_METAL=ON \
  -DAXON_WITH_PYTHON=ON -DAXON_WITH_LOCAL=ON -DAXON_WITH_ADAPTIVE=ON \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build build-gpu --parallel 2
export PYTHONPATH="$PWD/python:$PWD/build-gpu:$PWD/tests"
export AXON_TEST_CUDA=1 CUDA_VISIBLE_DEVICES="${IDLE_GPU_UUID:?set a full idle GPU UUID}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TORCHINDUCTOR_COMPILE_THREADS=1
python3 -B "$b/metal_fixture.py" "$out/fixtures" --mnist "$out/mnist" --download
python3 -B "$b/metal.py" "$f" --bin build-gpu --device cuda \
  --modes eager graph replay > "$out/gpu.jsonl"
python3 -B "$b/metal_verify.py" "$out/gpu.jsonl"
python3 -B "$b/metal.py" "$f" --bin build-gpu --device cuda \
  --modes eager graph bridge > "$out/gpu-python.jsonl"
python3 -B "$b/metal_verify.py" "$out/gpu-python.jsonl"
```

- attention에서는 `replay` 대신 `axon`을 지정합니다. ORT CUDA 진단은 GPU 패키지가 설치된 별도 환경에서 수행합니다. CPU 실행 공급자로의 자동 전환을 허용하지 않습니다.
- [TensorRT](trt_pair.md)는 AXON_WITH_TENSORRT를 켜고 `--cases mlp resnet18-b1 resnet18-b32`를 사용합니다. 학습 입력은 [train_input.py](train-input.md)에서 `--workers 0 --seeds 5 --batches 32 128 --samples 4099 --epochs 4`입니다. 도착 비교는 [offer_pair.py](offer_pair.md)의 기본값과 `--device cuda`를 사용합니다.
- CUDA 진단은 별도 CUDA 12.8.90·CUPTI API 26 빌드의 `axon_infer`에 입력 은행의 첫 2,048바이트를 한 요청으로 제공합니다. 옵션은 `--device cuda:0 --warmup 8 --repeats 100 --activity`이고 재생 측정에만 `--replay`를 더합니다. 하드웨어 카운터를 켜기 위해 시스템 설정을 바꾸지 않았습니다.

### 검증을 추가한 별도 실행

- 시간 측정 구간의 합계가 같아도 요청 순서를 바꾼 결과가 섞일 수 있습니다. [순서 진단](metal-results/order.csv)은 `--rounds 1 --audit-order`로 각 호출의 FP64 합계를 저장하고 해당 입력의 반복 검증 결과와 대조합니다. 4,096회와 예열 100회, 반복 2,000회를 별도로 순환합니다. 이 검사는 합계가 같은 서로 다른 벡터 모두를 식별하지 못하므로, 33회 전체 출력 검사도 유지합니다. 진단 시간은 성능 표에서 제외합니다.
- CPU 1스레드와 두 GPU에서 같은 입력으로 `eager`, CPU의 `ort` 또는 GPU의 `graph`, AXON 고정 경로, `bridge`를 실행합니다. 주 비교 당시의 장치 구분은 실행 전 UUID에 매핑한 수집 파일 기준입니다. 원래 추론 행에는 CPU 또는 CUDA만 기록됩니다. 추가 진단부터는 GPU 제품명을 함께 확인하고 네이티브 입력·출력의 행과 열을 호출 전에 검사합니다.
- [GPU 상태 표본](metal-results/telemetry.csv)은 시험 중간부터 약 5초마다 수집했습니다. 유휴 구간도 포함하며 호출별 클록이나 에너지를 계산할 수 없습니다. 장치마다 470개를 기록했고 PRO 4000은 최대 84.83°C와 전력 제한 82회, A4000은 최대 89.38°C와 전력 제한 121회를 관찰했습니다. 온도 제한이 활성인 표본은 두 GPU 모두 없었습니다. 표본 사이의 상태는 알 수 없습니다.

### 실패 기록과 공개 판단

처음에 두 GPU의 attention 그래프 재생은 거절됐고 일반 CUDA를 명시해 다시 실행했습니다. 두 GPU의 AOTInductor는 CUDA_HOME이 없어 실패한 뒤 해당 시험 전용 툴킷 경로를 지정했습니다. TensorRT 소형 MLP 예비 시험 한 건은 직전 프로세스 종료 뒤 유휴 확인이 실패했습니다. 불완전한 쌍은 집계하지 않고 전체 비교를 새로 실행했습니다. 마지막 MNIST 배치 128 시험에서 로컬 제어 연결이 끊겼습니다. 원격 결과 30행과 실행 종료를 확인한 뒤 아직 시작하지 않은 TensorRT 배치 32부터 이어서 실행했습니다.

사전에 정한 56개 조건은 CPU·GPU 고정 실행 24개, ResNet-18 TensorRT 4개, 학습 4개, 도착 일정 24개입니다. 소형 TensorRT MLP와 Python 바인딩 등의 추가 비교는 분리했습니다. 일부 조건은 측정 경계가 달라졌습니다. 시작부터 1,024건까지의 지표는 AXIR과 대조군 추론 표에서만 비교하세요. p99 악화, 버스트 거절, 학습 전처리의 혼합 결과가 있어 포괄적인 가속 문구를 사용하지 않습니다.
