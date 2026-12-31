# AVX-512, CUDA warp와 고정 CPU 엔진을 비교한 결과

2026-12-31 · AXON `4284741` · [사용법과 지원 조건](../../docs/inference-optimized.ko.md) · [1차 최적화](optimized.ko.md)

**짧은 CPU Attention에서 가장 큰 개선을 확인했다.** 이 입력에서는 GPU에 보내는 시간까지 고려하면 CPU가 가장 빨랐다. CUDA의 스레드 수를 줄이거나 GEMM의 패널을 넓힌 효과는 장비와 배치에 따라 달랐다. 아래 표의 각 칸은 프로세스별 p50 / p99의 중앙값이며 단위는 µs다. 이전 실험의 시간을 분모로 사용하지 않았다.

[준비·시작·지연·처리량·메모리 CSV](kernel-results/inference.csv) · [대응 표본 비교와 95% 구간](kernel-results/pairs.csv) · [370개 프로세스 기록](kernel-results/measurements.json.gz) · [SHA-256](kernel-results/measurements.sha256)

## 단일 헤드 Attention

32개 질의, 64개 토큰, 폭 64인 FP32 모델이다. 마스크가 없고 K와 V는 상수다. PyTorch는 `scaled_dot_product_attention`을 호출한다. 모든 경로에서 8,192바이트 입력을 호스트에서 받아 8,192바이트 출력을 호스트에서 끝까지 읽었다. GPU에서는 K와 V 합계 32,768바이트를 준비할 때 올린다.

| 장치 | PyTorch eager | ORT 또는 PyTorch CUDA Graph | AXON 기존 | AXON 신규 |
|---|---:|---:|---:|---:|
| Xeon w3-2423 한 스레드 | 33.34 / 39.09 | ORT 12.79 / 15.93 | blocked 23.05 / 25.35 | **vectorized 6.82 / 6.91** |
| RTX PRO 4000 Blackwell | 109.25 / 143.91 | Graph 35.87 / 39.48 | **dense-replay 17.42 / 23.17** | warp-replay 19.66 / 28.23 |
| RTX A4000 | 112.86 / 137.01 | Graph 40.04 / 49.06 | **dense-replay 29.75 / 38.43** | warp-replay 29.93 / 38.61 |

- **CPU**는 K를 16토큰씩 재배열한다. 8개 부분합으로 내적을 구하고, 지수함수의 범위를 줄여 다항식으로 근사한 뒤 네 질의에서 V를 공유한다. 실행 파일의 `vector_block`에서 ZMM 곱셈·덧셈, FMA와 `vscalefps`를 확인했다. p50의 대응 시간비 중앙값은 기존 대비 3.38배(95% 구간 3.17~3.62), ORT 대비 1.88배(1.64~2.15), eager 대비 4.89배(4.31~4.98)다. 세 비교 모두 p50과 p99가 10쌍 모두 줄었다. 관측 최대 지연은 26.37µs였다.
- **GPU**는 256스레드가 처리하던 질의 한 행을 32스레드에 배정하고 인접 스레드가 인접 토큰의 `float4`를 읽도록 K를 패킹했다. 그래프 없이 `dense → warp`의 p50은 PRO 4000에서 23.51→23.48µs, A4000에서 29.76→29.93µs였다. 그래프 재생 시 PRO 4000에서 새 후보가 기존 후보보다 p50·p99 모두 10쌍 전부 느렸다. A4000의 p50 시간비 구간은 0.99~1.02배였다. 두 장치 모두 기존 경로를 유지한다. `Session`에서 각 후보를 탐색할 수 있다.
- **수치 검증** 중 4개 부분합을 쓰던 초기 구현에서 점곱의 세 항이 `+2^26, -2^26, 1`이면 단위 항이 사라졌다. 2토큰 예제의 출력이 0.5312094에서 0.5로 변했다. CPU와 GPU에서 기준 구현의 8개 부분합과 곱셈·덧셈 순서를 적용하고 [회귀 시험](../../tests/split_attention_test.cpp)에 추가했다. 수정 후 세 장치에서 0.5312094를 확인했다. 초기 시험은 집계에서 제외했다. 지수함수와 정규화는 여전히 반올림 차이가 생길 수 있다.
- **명령어 검토**에서 NVRTC 12.6으로 생성한 PTX의 `attention_warp64`를 `ptxas` 12.8로 별도 조립했다. SM70·75·86·120의 레지스터 수는 각각 48·68·46·46개, 스필 저장·읽기는 모두 0바이트였다. 실제 드라이버 JIT의 레지스터 사용량, 명령별 실행 비율이나 메모리 병목은 이 수치로 판정할 수 없다. SM70·75 장비에서는 실행하지 않았다.

## CPU 분류기와 Python 진입점

MNIST 분류기는 784→256→128→10의 두 은닉층과 ReLU를 사용한다. AXON은 64열 패널에 맞는 두 층을 6행×64열씩 계산하고 마지막 10열은 일반 경로에서 처리한다. 폭 64의 타일 한 개는 ZMM 누산기 24개를 사용한다. 1·2·4행 꼬리와 K 분할, bias·ReLU는 [구현](../../src/inference_linear.hpp)과 [시험](../../tests/inference_linear_test.cpp)에서 확인할 수 있다.

| 배치 · 스레드 | PyTorch eager | ORT | AXON panel32 | AXON panel64 |
|---|---:|---:|---:|---:|
| 32 · 1 | 138.19 / 165.14 | 92.33 / 109.78 | 83.47 / 96.49 | 83.76 / 98.06 |
| 128 · 1 | 409.33 / 483.04 | 334.93 / 389.51 | 340.17 / 403.64 | 348.04 / 402.82 |
| 32 · 4 | 77.00 / 100.28 | 49.83 / 62.28 | 27.06 / 47.37 | 35.62 / 43.48 |
| 128 · 4 | 187.30 / 229.06 | 150.61 / 181.84 | 102.42 / 114.04 | 102.60 / 114.95 |

64열이 32열보다 p50에서 앞선 횟수는 위에서부터 각각 4·3·0·3쌍이다. 배치 32와 4스레드에서 64열의 p99 중앙값은 낮지만 대응 10쌍 중 단 4쌍만 개선됐다. 배치 128의 한 스레드에서는 ORT가 두 패널보다 빨랐다. 4스레드의 32열 패널은 같은 배치에서 9,542회/초를 처리했지만 최대 지연은 1.85ms였다. 패널 폭은 자동으로 고정하지 않는다.

합성 8×64 MLP를 Python에서 실행할 때 `axon.load_cpu(model, fuse=True)`는 CPU 경로를 고정하고 후보 측정을 생략한다. `axon.prepare`는 새 캐시로 시작했고 10회 모두 `cpu-fused`를 선택했다.

| Python 경로 | 준비 ms | 프로세스 시작부터 첫 소비 ms | p50 / p99 µs |
|---|---:|---:|---:|
| PyTorch eager | 7.21 | 2161.51 | 27.81 / 32.45 |
| ONNX Runtime | 46.11 | 277.63 | 11.49 / 13.62 |
| AXON ctypes | 50.05 | 288.58 | 11.12 / 12.59 |
| AXON prepare | 136.50 | 367.53 | 7.89 / 8.49 |
| AXON load_cpu | 94.56 | 323.22 | 7.38 / 7.92 |

`prepare` 대비 고정 엔진의 p50 시간비는 1.01배(0.98~1.15)로 반복 호출의 우위는 불확실하다. 첫 소비는 고정 엔진에서도 ORT보다 늦다. 준비 시간은 각 작업자가 모델 준비 함수를 호출한 구간이다. PyTorch 모듈 import가 이 구간보다 앞서므로 애플리케이션 시작 비교에는 첫 소비 열을 사용한다.

## 빠른 후보가 주기 시험에서 탈락한 사례

`axon_infer_session`으로 Attention의 첫 입력을 넣고 100,000회 사용을 가정했다. CPU 단독과 두 GPU를 각각 허용한 `--device auto --cuda-idle`에서 모두 `cpu-attention-vectorized`를 선택했다. Python `axon.prepare`도 GPU를 하나씩 허용한 두 실행에서 같은 후보를 선택했고 입력 32개를 각각 대조했다.

별도 [고정 도착 시험 33개 측정 구간](kernel-results/arrivals.csv)에서는 CPU에 두 입력을 교대로 제출했다. 1ms 주기, 최대 동시 요청 2건, 배경 작업 없음, 구간당 128건이다. 지연은 예정 시각에서 출력을 전부 소비할 때까지 센다. 네 후보를 두 번씩 탐색하고 별도 검증 두 번과 선택 경로 최종 확인을 구분했다.

| 마감 | 경로와 단계 | 정시 / 예정 | p99 | 최대 | 결과 |
|---|---|---:|---:|---:|---|
| 500µs | vectorized 2슬롯 · 독립 검증 1 | 128 / 128 | 113.93µs | 116.19µs | 통과 |
| 500µs | vectorized 2슬롯 · 독립 검증 2 | 127 / 128 | 124.20µs | 723.76µs | 늦은 결과 1건으로 탈락 |
| 500µs | blocked 2슬롯 · 최종 확인 | 128 / 128 | 170.53µs | 171.88µs | 채택 |
| 1µs | 전 후보 · 독립 검증 8구간 합계 | 0 / 1,024 | 측정 불가 | 측정 불가 | 전부 제출 전에 기한 경과 |

500µs 마감의 최종 확인에서 생산자가 예정 시각을 넘겨 깨어난 횟수는 128회, 최대 지각은 56.37µs였다. 1µs 마감에서는 선택한 경로와 결과 파일이 없었다. 미제출 요청도 분모에 남기고 소비된 결과가 없으면 분위수는 비웠다. 단일 조건의 관측값이며 지연 상한을 보장하지 않는다.

## 측정 범위와 재현

- Xeon w3-2423, 드라이버 620.73.04, Python 3.12.16, PyTorch 2.10.0+cu128, NumPy 2.2.6, ORT 1.32.0. FP32, TF32 비활성. 커널 라이브러리 자체와 Python 호출 비용, 전송과 동기화, 출력 전체의 FP64 합산이 최종 지연에 함께 반영된다. C++ 직접 실행과 Python 경로를 구분했다. CPU 시험과 GPU 제어 스레드는 서로 다른 논리 CPU에 고정했고 두 시험의 일부가 겹쳤다. 두 GPU는 순차 사용했다. 프로세스가 새로 시작해도 OS 페이지 캐시와 드라이버 캐시는 남을 수 있다.
- 8개 조건, 37개 경로에서 순서를 매 라운드 반전해 10쌍을 측정했다. 각 프로세스에서 32개 입력을 순환하며 시작 후 4,096건까지 누적 시간을 잰 뒤 100회 예열하고 2,000건을 별도로 측정했다. 합계 740,000건의 지연 표본이다. 처리량은 1,024→4,096건 구간이다. RSS는 프로세스 최고치, VRAM은 NVML 50ms 간격의 관측 최고치다. 95% 구간은 라운드별 대응 시간비의 중앙값을 라운드 단위로 10,000회 재표집했다. 비율이 1보다 크면 새 경로가 빠르다.
- 32개 출력과 첫 입력 재사용 결과를 전 원소 `atol=2e-5, rtol=1e-4`로 검사했다. 측정 구간의 전체 소비 합과 MNIST top-1 일치도 검사했다. 공개 MNIST의 정답률은 9,709/10,000이며 같은 분류기에 대한 실행 경로 간 top-1 불일치는 0건이었다. 이전 시험의 6개 입력 묶음에서 모델·가중치·입력·출력·ONNX 파일 30개의 해시를 대조했다. 공개 집계기는 이번 8개 조건의 AXIR과 입력 해시를 1차 기록에 다시 대조한다.
- 단일 요청을 마친 뒤 다음 요청을 내는 지연 시험이다. 하드 실시간 보장이나 전체 거래 경로의 결과로 해석할 수 없다. 이번에는 torch.compile, AOTInductor, TensorRT와 학습 입력을 재측정하지 않았다. [이전 TensorRT와 학습 입력 결과](optimized.ko.md)는 별도 실험이다. 비공개 모델·가중치·입력·장치 식별자는 포함하지 않는다.

[기존 빌드와 입력 생성 절차](metal.ko.md)에 따라 `build`와 `fixtures`를 지정한다. 추론·Python·AVX-512·CUDA 연산과 `AXON_BENCH_METAL`을 켠 빌드를 사용했다. 다음은 해당 실행 권한과 유휴 상태를 확인한 환경에서의 예시다.

```sh
b=benchmarks/inference
python -B "$b/optimized_report.py" --kernels
python -B "$b/metal.py" "$fixtures/attention-32-64" --bin "$build" \
  --modes eager ort blocked vectorized --rounds 10 --samples 2000 >cpu.jsonl
python -B "$b/metal_compare.py" cpu.jsonl --base blocked --target vectorized
python -B "$b/metal.py" "$fixtures/mlp-8-64" --bin "$build" \
  --modes eager ort bridge native-python fixed-python --rounds 10 --samples 2000 >python.jsonl
for batch in 32 128; do
  for t in 1 4; do
    python -B "$b/metal.py" "$fixtures/mnist-$batch" --bin "$build" --threads "$t" \
      --modes eager ort panel32 panel64 --rounds 10 --samples 2000 >"mnist-$batch-$t.jsonl"
  done
done
AXON_TEST_CUDA=1 CUDA_VISIBLE_DEVICES="${IDLE_GPU_UUID:?}" \
  python -B "$b/metal.py" "$fixtures/attention-32-64" --bin "$build" --device cuda \
  --modes eager graph dense dense-replay warp warp-replay --rounds 10 --samples 2000 >gpu.jsonl
python -B "$b/metal_compare.py" gpu.jsonl --base dense-replay --target warp-replay

# 별도 CPU 주기 시험에서 입력 두 개를 번갈아 사용한다.
d=$(mktemp -d)
head -c 8192 "$fixtures/attention-32-64/x.bin" > "$d/first"
head -c 16384 "$fixtures/attention-32-64/x.bin" > "$d/pair"
"$build/axon_infer_session" "$fixtures/attention-32-64/model.axir" "$d/first" "$d/result" \
  --device cpu --expected-calls 100000 --samples 128 --warmup 12 --canaries "$d/pair" \
  --mode strict --deadline-us 500 --period-us 1000 --concurrency 2 --repeats 2 --trace "$d/trace"
```

`--deadline-us 1`로 바꿔 재실행할 때는 새 출력과 trace 경로를 사용한다. 적격 후보가 없으면 CLI는 종료 코드 2를 반환한다. 별도 `--audit-order --rounds 2 --samples 128`로 CPU Attention 두 경로, Python 두 경로, 배치 32의 4스레드 패널 두 경로와 두 GPU의 Attention 네 경로씩에서 호출별 소비 순서를 확인했다. 주 측정에는 순서 기록 비용이 없다.

[집계기](optimized_report.py)는 압축 파일의 SHA-256을 검증하고 각 CSV를 재계산한다. 측정한 `axon_metal_native`의 SHA-256은 `150d643936071c33e3b29618cc46c20a55eb561454b0911326916b91bc60530f`다.
