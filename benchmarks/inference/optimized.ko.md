# FP32 추론에서 전송 대기, Attention, CPU GEMM을 바꾼 결과

2026-12-31 · AXON `e3580a9` · [사용법](../../docs/inference-optimized.ko.md) · [이전 24개 조건](metal.ko.md)

**이번에는 이전 측정에서 느렸던 경로를 골라 같은 실행 안에서 다시 비교했다.** 이전 측정의 PRO 4000 MLP 51.37 대 33.61µs나 Attention 297.82µs를 이번 시간비의 기준으로 쓰지 않았다. 아래는 실행 순서를 반전하며 새 프로세스에서 다시 측정한 값이다. 10개 비교 조건에 40개 경로, 총 400개 프로세스가 포함된다.

[경로별 준비·시작·지연·처리량·메모리](optimized-results/inference.csv) · [대응 표본 비교](optimized-results/pairs.csv) · [TensorRT](optimized-results/tensorrt.csv) · [학습 입력](optimized-results/training.csv) · [프로세스별 기록](optimized-results/measurements.json.gz) · [SHA-256](optimized-results/measurements.sha256)

## GPU에서 호스트가 결과 전체를 읽을 때

각 칸은 요청당 p50 / p99이며 단위는 µs다. MLP의 기존 경로는 AXON 계산 그래프 재생, 변경 경로는 같은 계산 그래프와 전송을 한 번에 제출하는 `single-replay`다. Attention의 기존 경로는 상주 K/V를 사용하는 표준 구현이고 변경 경로는 폭 64의 융합 커널과 계산 그래프를 사용하는 `dense-replay`다.

| 장치 · 입력 | PyTorch CUDA Graph | 기존 AXON | 변경 AXON | 기존 / 변경 p50의 95% 구간 |
|---|---:|---:|---:|---:|
| RTX PRO 4000 Blackwell · MLP 8×64 | 35.19 / 40.09 | 51.13 / 56.69 | **19.43 / 20.97** | 2.58~2.66배 |
| RTX PRO 4000 Blackwell · Attention 32×64 | 35.88 / 39.45 | 293.21 / 369.56 | **17.47 / 23.73** | 16.61~16.82배 |
| RTX A4000 · MLP 8×64 | 29.72 / 37.89 | 85.56 / 92.58 | **24.56 / 25.70** | 2.81~3.67배 |
| RTX A4000 · Attention 32×64 | 47.90 / 50.06 | 346.24 / 373.49 | **30.74 / 39.29** | 11.21~11.31배 |

- 위 네 경로의 p50과 p99는 각각 AXON 기존 경로와 PyTorch Graph 대비 10쌍 모두 개선됐다. PRO 4000의 MLP에서 변경 경로의 준비 시간 중앙값은 497.37ms, 프로세스 시작부터 첫 결과까지는 553.39ms다. 관측 최대 지연은 659.82µs였다.
- **대기 횟수가 핵심이었던 MLP**에서 동일한 계산을 유지하고 단계별 대기만 합쳤다. 입력과 출력 2,048바이트씩은 여전히 전송한다. 여기에 bias/ReLU와 잔차/LayerNorm을 결합한 `mlp-replay`는 각각 19.43µs와 24.56µs였다. cuBLASLt epilogue까지 사용한 `lt-replay`는 19.44µs와 16.37µs였다. 같은 변경에도 추가 이득은 장치별로 달랐다.
- **Attention**은 그래프 없이도 융합만으로 각각 23.54µs와 30.32µs였다. A4000에서 그래프 추가 후 p50이 개선된 쌍은 3/10이었다. 표준 경로와 융합 경로의 차이에는 중간 버퍼와 제출 방식 변경이 함께 들어 있다.
- **자동 선택**은 별도로 합성 입력을 넣어 확인했다. `axon_infer_session --device auto --cuda-idle --samples 128 --expected-calls 100000 --device-bytes 268435456 --pinned-bytes 16777216`에서 두 장치 모두 작은 MLP에 `cpu-fused`를 골랐다. Attention은 PRO 4000에서 `cuda-attention-fused`, A4000에서 `cpu-attention-blocked`를 선택했다. 각 1회 진단이며 위 표의 고정 경로와 구분한다.

별도 `axon_infer --device cuda:0 --replay --profile-cuda --warmup 16 --repeats 512` 진단에서 8×64 MLP의 기본·단일 대기·MLP 결합 경로 모두 계산 그래프를 1회 캡처하고 530회 재생했다. 초기 가중치 업로드와 검사용 실행까지 포함한 H2D 1,154,304바이트, D2H 1,087,488바이트, D2D 0바이트가 같았다. 실행 계획의 연산 항목은 각각 7개, 7개, 5개였다. 실제 CUDA 커널 수는 이 목록에서 알 수 없다. 진단용 이벤트를 켠 지연은 표에 섞지 않았다.

두 GPU의 독립적인 Green Context 시험에서 전경 SM 2개를 요청했다. PRO 4000에서는 전경 8개와 배경 62개, A4000에서는 전경 2개와 배경 46개로 분할됐다. 위 그래프 실행과 다른 시험이다. 전송 우선순위, L2·메모리 대역폭이나 다른 프로세스에 대한 독점은 확인하지 않았다.

## CPU와 Python

Xeon w3-2423, FP32. 기존 AXON 열은 MNIST의 CPU 융합과 표준 Attention이다. 변경 열은 폭 32 패널 또는 네 질의를 함께 처리하는 AVX2 Attention이다. 단위는 µs다.

| 모델 · CPU 스레드 | ORT p50 | 기존 AXON p50 | 변경 AXON p50 | 변경 AXON p99 |
|---|---:|---:|---:|---:|
| MNIST 배치 32 · 1 | 92.24 | 232.27 | 83.30 | 95.21 |
| MNIST 배치 32 · 4 | 49.90 | 71.54 | 25.16 | 33.88 |
| MNIST 배치 128 · 1 | 342.74 | 946.48 | 349.56 | 407.41 |
| MNIST 배치 128 · 4 | 152.18 | 279.78 | 103.85 | 128.79 |
| Attention 32×64 · 1 | 12.82 | 45.18 | 23.32 | 25.70 |

배치 128의 1스레드 경로는 ORT에 p50 기준 2/10만 앞섰다. 4스레드에서는 기존 AXON보다 p50은 10/10, p99는 9/10 개선됐지만 관측 최댓값이 8.93ms였다. 4스레드 배치 32의 AVX2 패널은 78.78µs로 기존 융합보다 느렸다. CPU Attention은 ORT보다 10쌍 모두 느렸다.

Python에서 8×64 MLP를 호출한 p50은 ONNX Runtime 10.94µs, 시험용 AXON 브리지 11.27µs, 새 `axon.prepare` 바인딩 7.50µs였다. 새 바인딩은 매번 비어 있는 전용 캐시로 시작해 모두 `cpu-fused`를 골랐다. ORT와 새 바인딩의 시작부터 1,024건까지 시간은 각각 284.62ms와 377.48ms였다. 짧은 작업에서는 조사와 준비 비용을 고려해야 한다.

## TensorRT와 학습 입력

[TensorRT 전후 처리](trt_resident.md)는 GPU별로 직접 빌드한 동일 plan과 슬롯을 두 경로가 공유한다. 합성 입력에 ReLU, 추론, tanh, 호스트 전 원소 합산을 수행한다. 8회 예열 후 128쌍을 교대 실행하고 매 결과를 비교했다. 아래는 p50이며 단위는 ms다.

| 장치 | ResNet-18 배치 1 경유 → 직접 | 배치 32 경유 → 직접 |
|---|---:|---:|
| PRO 4000 | 0.701 → 0.672 | 8.565 → 7.093 |
| A4000 | 1.031 → 0.925 | 13.825 → 10.742 |

배치 32에서 논리 전송량은 58,186,752→19,395,584바이트다. 양쪽 모두 완료 대기는 3회다. 이 비교는 중간 결과의 호스트 왕복을 줄인 효과를 포함한다. 바인딩 크기로 계산한 전송량과 실제 PCIe 카운터는 다르다. [동일 TensorRT 엔진 단독 비교](metal-results/tensorrt.csv)에서 일관된 이득을 찾지 못한 결론은 유지한다.

[학습 입력](train-input.md)은 GPU별 2배치 × 7시드 × 7경로, 4,099개 합성 표본과 4에폭, DataLoader 워커 0개다. PyTorch가 역전파와 SGD를 수행했다. 1차 시험에서 시드별 반복 처리량 비율의 중앙값은 `axon-direct / torch_cpu` 0.986~1.040배, `axon-resident / resident` 0.987~1.056배였다. 상주 경로는 고정 입력을 미리 투영할 수 있을 때만 사용할 수 있다. 첫 에폭, 준비와 유효성 검사는 반복 처리량에서 제외했다. 1차 시험은 추론 오류 처리 보강 전의 확장 빌드로 실행했다. CPU 벤치마크가 끝난 뒤 최종 확장 빌드로 모든 시드와 경로를 다시 실행했다. 두 시험 모두 학습 입력 준비에는 AXIR을 사용하지 않았다.

최종 재시험의 `axon-direct / torch_cpu`는 0.993~1.029배, `axon-resident / resident`는 1.000~1.026배였다. 두 장치 모두 배치 128에서 직접 입력의 처리량 우위가 반복되지 않았다. 일관된 학습 가속은 확인하지 못했다. CSV의 `phase`는 1차와 재시험을 구분하고, `route_over_base`는 해당 행의 경로와 `comparison_base`를 시드별로 대응시킨 시간당 표본 수 비율이다.

## 근거와 한계

- 드라이버 620.73.04, AXON NVRTC 12.6, PyTorch 2.10.0+cu128, NumPy 2.2.6, ONNX Runtime 1.32.0, TensorRT 10.13.3. FP32, TF32 비활성. 기존 합성 MLP와 Attention, 공개 MNIST 입력·모델·출력 해시를 재사용했다. CPU 시험과 GPU 제어 스레드에 서로 다른 코어를 배정했다. 일부 CPU 시험과 별도 GPU 준비·학습 입력 시험은 같은 호스트에서 시간이 겹쳤다. 무경합 상한을 추정할 수 없다.
- 32개 입력을 순환한다. 각 경로마다 10개 새 프로세스에서 순서를 번갈아 바꿨다. 시작부터 4,096건까지 누적 시간을 측정한 뒤 별도 반복 2,000건으로 지연 분포를 구했다. 표의 p50·p95·p99는 프로세스별 분위수의 중앙값이다. 처리량은 누적 1,024→4,096건 구간이다. VRAM은 NVML 표본 최댓값이며 RSS는 프로세스의 최고 수치다. 모든 입력의 출력과 첫 입력 재사용 결과를 절대 오차 2e-5 및 상대 오차 1e-4의 결합 기준으로 대조했다. MNIST의 top-1 불일치는 0건이다.
- 시간비는 매 쌍의 기준/변경 시간비를 구한 뒤 중앙값을 취한다. [구간 추정](metal_compare.md)은 프로세스 쌍 10개를 10,000회 복원 추출했다. 장치와 날짜를 바꿨을 때의 오차나 개별 요청의 한계를 나타내지 않는다. 요청 완료 후 다음 요청을 제공하므로 주기 도착과 마감은 [별도 시험](arrivals.md)이 필요하다. 처리시간 상한과 하드 실시간을 보장하지 않는다.
- 실행 파일의 `linear_panels16`과 `linear_panels32`에서 각각 YMM과 ZMM의 `vbroadcastss`와 `vfmadd231ps`를 확인했다. NVRTC 12.6의 동일 PTX를 ptxas 12.8로 조립했을 때 SM70/75/86/120 순서로 `attention_dense64`는 32/45/37/40개, `attention_softmax32`는 28/26/27/28개 레지스터를 썼다. `bias_relu`는 12개, `residual_norm64`는 24개였다. 네 커널 모두 정적 spill은 0바이트다. 실제 드라이버의 JIT 결과나 PMU·Nsight 카운터는 수집하지 않았다. SM70·75 물리 실행은 미확인이다.
- 이번 후속 표에는 기존 24개 조건 전체, torch.compile, AOTInductor, ORT CUDA의 재측정이 포함되지 않는다. 총시간과 고정 경로의 지연을 구분하고, 모델 형상과 동시성에 따라 다시 측정한다.

## 재현

먼저 [빌드와 입력 생성](metal.ko.md) 절차로 같은 빌드와 입력 묶음을 준비한다. GPU 비교는 사용 권한과 예약을 확인한 유휴 GPU 한 장만 노출한다. 아래 환경 변수는 해당 시험 프로세스에서만 설정한다. 경로 이름과 순서는 [집계기](optimized_report.py)의 `CASES`에 있다.

```sh
b=benchmarks/inference
python -B "$b/optimized_report.py"
python -B "$b/test_metal_compare.py"
python -B "$b/metal.py" "$fixtures/mnist-128" --bin "$build" --threads 4 \
  --modes ort fused panel16 panel32 --rounds 10 --samples 2000 > cpu.jsonl
python -B "$b/metal_compare.py" cpu.jsonl --base fused --target panel32

export CUDA_VISIBLE_DEVICES="${IDLE_GPU_UUID:?}" AXON_TEST_CUDA=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -B "$b/metal.py" "$fixtures/mlp-8-64" --device cuda --bin "$build" \
  --modes graph replay single-replay mlp-replay lt-replay --rounds 10 --samples 2000 > mlp.jsonl
python -B "$b/metal_compare.py" mlp.jsonl --base graph --target single-replay
python -B "$b/metal.py" "$fixtures/attention-32-64" --device cuda --bin "$build" \
  --modes graph axon dense dense-replay --rounds 10 --samples 2000 > attention.jsonl
python -B "$b/train_input.py" --additional-routes > training.json
python -B "$b/train_input_verify.py" training.json
```

검증한 추론 실행 파일의 SHA-256은 `f6e653b96376a273e2262fcd363f36e2e40b18f6cbb0cb355fec8f90a4c72d9d`다. 별도 `--audit-order --samples 128 --rounds 1`에서 두 GPU의 MLP 네 경로와 Attention 다섯 경로가 모든 호출의 소비 순서 검사를 통과했다. 로컬 CPU 전용 CTest 153개가 통과했고, 확장 구성은 204개 중 194개 통과와 10개 건너뜀을 기록했다. 건너뛴 CUDA 9개는 두 GPU에서 개별 실행해 통과했다. RDMA 장비 시험은 실행하지 않았다.

집계기는 압축 기록의 SHA-256과 시험 조합을 확인하고 4개 CSV를 다시 계산한다. 입력별 원시 텐서, 가중치, TensorRT plan, 장비 UUID와 로컬 경로는 배포하지 않는다. 해시와 집계 일치만으로 실행 환경의 동일성을 증명할 수 없다.
