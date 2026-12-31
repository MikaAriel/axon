# TensorRT 앞뒤의 GPU 버퍼 연결

[`axon_infer_trt_resident`](trt_resident.cpp)는 같은 TensorRT 슬롯으로 합성 입력을 처리한다. GPU에서 ReLU를 적용한 뒤 모델을 실행하고 GPU에서 tanh를 적용한다. 출력 전체를 호스트에서 FP64로 합산한다. 기존 [TensorRT 단독 비교](trt_pair.md)와는 처리 범위가 다르다.

| 경로 | 매 요청의 장치 간 전송 | 완료 대기 |
|---|---|---|
| staged | 입력 크기를 X, 출력 크기를 Y라 할 때 3 × (X + Y) 바이트 | 3회 |
| resident | X + Y 바이트 | 3회 |

두 경로가 쓰는 [전처리와 후처리 코드](trt_resident.hpp)는 같다. `OperatorChain::run_from_pinned`가 계산 결과를 곧바로 `TensorRTSlot::input()`에 기록하고, 모델 실행 뒤 `run_to_pinned`가 `TensorRTSlot::output()`을 읽는다. 남아 있는 전송은 최초 H2D와 최종 D2H다. 세 단계는 모두 동기식이다. 같은 슬롯을 여러 요청에서 동시에 사용하지 않는다.

## 실행

[기존 준비 절차](trt_pair.md#재현-순서)대로 이 장치에서 만든 신뢰할 수 있는 정적 FP32 2차원 입출력 plan과 독립적으로 보관한 SHA-256을 준비한다. `AXON_WITH_TENSORRT=ON`과 `AXON_BENCH_METAL=ON`이 필요하다. 외부 예약과 디스플레이 사용 상태를 확인한 뒤 승인된 유휴 GPU 한 장만 노출한다.

```bash
cmake --build build --target axon_infer_trt_resident --parallel 2
AXON_TEST_CUDA=1 CUDA_VISIBLE_DEVICES="${IDLE_GPU_UUID:?}" \
  build/axon_infer_trt_resident "${PLAN:?}" "${TRUSTED_PLAN_SHA256:?}" --cuda-idle
```

각 경로를 8회 예열한 후 128쌍을 한 프로세스 안에서 교대로 실행한다. 입력 생성은 측정 밖에서 진행한다. 두 경로의 최종 출력을 매번 전 원소 비교하고 절대 오차 2e-5와 상대 오차 1e-4의 결합 기준을 벗어나면 중단한다. `payload_bytes`는 바인딩 크기에서 계산한 요청당 논리 전송량이다. 실제 PCIe 사용량과 최종 지연은 장치와 부하에 따라 달라진다. 시간은 128쌍에서 각 경로의 p50, p95, p99와 최댓값을 ns로 출력한다. [후속 실측](optimized-results/tensorrt.csv)은 두 GPU에서 각각 새로 빌드한 엔진을 사용했다. 이 예제만으로 모델 정확도, 처리량 우위나 실시간 자격을 판정하지 않는다.

CUDA 모의 시험 `inference_cuda_mock`은 같은 연결 코드에 sigmoid 연산을 대입해 요청별 출력과 전송량을 검사한다. TensorRT 실행은 실제 장치 시험이 필요하다.
