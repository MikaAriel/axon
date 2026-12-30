# GPU 없이 AXIR 실행하기

[CPU SDK 빌드와 모델 변환](inference.md#run-a-synthetic-model) · [Session과 고정 도착 검증](inference-session.ko.md)

한 번 내보낸 정적 FP32 AXIR을 CPU 전용 빌드에서 실행할 수 있다. 실행 호스트에는 CUDA, Python, torch가 필요 없다. 가중치는 모델에 들어 있다. 모델 입력은 행 우선 FP32 연속 배열이다. TensorRT 엔진 파일은 AXIR 로더에서 읽을 수 없다. CPU 실행이 필요하면 원본 모델에서 별도의 AXIR을 내보낸다. 지원하지 않는 연산과 동적 형상은 변환 또는 로드 단계에서 거절한다.

## 사용 방법

```sh
profiles=$(mktemp -d)
sdk/bin/axon_infer_session model.axir input.f32 result.f32 \
  --device cpu --cpu-threads 2 --mode latency --profiles "$profiles"
sdk/bin/axon_infer_session model.axir input.f32 periodic.f32 \
  --device cpu --cpu-threads 2 --mode strict --deadline-us 20000 \
  --period-us 10000 --concurrency 2 --samples 128 --repeats 2
```

경로와 시간은 예시다. 출력 경로는 새 파일이어야 한다. 첫 명령은 준비 비용과 두 측정 구간의 p50, p99를 비교한다. 두 번째 명령은 예정된 도착을 기준으로 결과 소비까지 측정하고 별도 검증을 반복한다. 조건을 통과한 후보가 없으면 두 번째 명령은 종료 코드 2와 함께 거절한다. 측정된 최댓값으로 최악 실행 시간이나 하드 실시간성을 보장하지 않는다.

```cpp
#include <axon/inference_session.hpp>
#include <iostream>
#include <vector>

std::vector<float> predict(const std::filesystem::path& model, std::span<const float> x) {
    using namespace axon::inference;
    Goal g;
    g.cpu_threads = 2;
    auto session = Session::prepare(model, x, g);
    std::cout << session.explain() << '\n';
    std::vector<float> y(session.output().size());
    session.run(x, y);
    return y;
}
```

반복 서비스에서는 세션과 출력을 미리 준비하고 `run`만 반복한다. 실행 도중 오류가 나면 출력을 폐기한다. 큐 동시성은 요청 티켓 상한이다. `cpu_threads`는 호출자를 포함한 한 요청의 연산 스레드 상한이며 기본값 1, 허용 범위 1~16이다. 큐 작업자와 제출자도 프로세스의 CPU 자원을 사용한다.

| 요청 | 준비 시 동작 |
| --- | --- |
| 기본 설정, `--device cpu` | CPU만 사용한다. 명시한 CPU와 `--cuda-idle`을 함께 쓰면 거절한다. |
| `--device auto` | CPU만 검증한다. GPU 조사 권한은 별도로 준다. |
| `--device auto --cuda-idle` | 권한이 있는 유휴 GPU 한 장을 검증할 수 있으면 기존 CPU·CUDA 후보를 비교한다. GPU 조사에 실패하면 CPU를 검증하고 `machine.cuda_reason`과 `excluded`에 이유를 남긴다. CLI는 비어 있지 않은 잘못된 UUID를 거절한다. |
| `--cuda-idle` 단독 | GPU 조사가 실패하면 기존대로 거절한다. 조사 성공 후 CPU도 비교한다. |
| `--require-split`, `Session::prepare_cuda_checked` | 필수 SM 분할을 얻지 못하면 거절한다. 외부 CUDA 참조 경로는 `auto_device`와 함께 사용할 수 없다. |
| `Engine::load` | 장치 -1은 CPU, 0 이상은 지정 CUDA 장치다. 장치 간 자동 재실행은 없다. |

CPU 실행을 금지하는 배포처는 CPU 후보를 허용하는 API를 호출하지 않는다. CUDA 전용 참조 검증 또는 명시적인 CUDA 엔진을 사용한다. 장치별 정책과 원본 모델의 신원은 배포 애플리케이션이 보관한다.

## CPU 경로의 선택 기준

1. [기존 수치 커널](numeric-kernels.ko.md)의 직렬 `NumericPlan`과 여러 일반 행렬곱에 대한 `task::GraphPlan`이 기준이다. [혼합 그래프](../src/inference_cpu.cpp)는 마지막 사용 시점까지 값을 유지한다. 결합 후보는 내부 reshape의 저장공간을 공유하고, 매 요청 입력 주소만 다시 연결한다. 최종 출력은 호출자 소유다.
2. [AVX2와 FMA 경로](../src/inference_linear.hpp)는 단일 사용 행렬곱에 바로 이어지는 bias와 선택적 ReLU를 처리한다. 단일 행의 전치 RHS 곱에서 K가 8의 배수이면 원본 [N,K]를 따라 내적해 전치 복사본을 아낀다. 합산 순서가 달라지므로 독립 기준과 비교한다. N이 8의 배수인 일반 경로는 4×16 본체, 잔여 1~3행과 8열을 처리한다. 지원하지 않는 ISA에서는 기존 커널을 사용한다.
3. [기존 행 분할 실험](cpu-tiles.ko.md)을 바탕으로 [CPU 실행기](../src/inference_tiles.cpp)가 독립된 입력 행에 대해서만 그래프를 분할한다. 한 묶음의 상수 RHS 행렬곱, 상수 bias, 활성화, 동적 입력끼리의 add와 mul, 열 슬라이스, 행별 축약·softmax·LayerNorm이 대상이다. 전치, 행 재배열, reshape, 그룹별 곱, 전체 행 크기의 상수 덧셈과 attention은 행 분할에서 제외한다. 지원되는 전체 그래프 실행은 유지한다.
4. CPU 후보 탐색은 128행 이상에서 [장비 프로파일](../src/inference_candidates.cpp)의 L2 절반과 가장 넓은 중간 행을 기준으로 세 버퍼의 크기를 추정한다. 타일 높이는 16~512행 안에서 8행 단위로 자른다. `worker_limit()`, 행 수와 요청 상한 안에서 1, 2, 4, 8, 16개 스레드를 비교한다. `--affinity`에서는 1개로 제한한다. 일반 CPU·GPU 비교에서는 같은 타일 후보를 유지한다. 배경 실행 계약, 필수 SM 분할, 외부 CUDA 참조 검증 또는 `--no-cpu-tiles`가 있으면 CPU 행 분할을 제외한다.
5. 각 작업자는 준비된 실행 계획과 전용 arena를 갖고 전치한 상수는 공유한다. 잔여 행은 별도 계획으로 한 번만 실행한다. 호출이 끝나기 전에 오류가 난 작업자까지 모두 회수한다. arena 한도는 모든 작업자와 잔여 계획의 합에 적용한다. 기본적으로 준비 중 비교용 전체 그래프에도 같은 한도가 별도로 적용된다. `--prepare-arena-bytes`를 지정하면 검증 중 동시에 쓰는 기준과 후보 arena의 합을 제한하고, 실행 후보에는 `--arena-bytes` 한도도 유지한다. 두 계획, 원본 가중치, 전치 캐시, 입력과 출력, 스레드 스택을 포함한 RSS는 이 한도보다 클 수 있다.
6. 후보마다 준비 중 두 입력으로 비결합 기준과 대조한다. 허용 오차는 `1e-5 + 1e-4 * abs(reference)`다. [선택기](../src/inference_planner.cpp)는 기존 프로파일의 모델, 입력, 바이너리, 장비, 부하 정보에 장치 정책과 CPU 상한, 실제 후보 설정을 반영한다. 캐시 적중 시에도 재검증한다. `cpu_threads`, `cpu_tile_rows`, `engine.backend`에서 실제 경로를 확인한다. 별도의 두 경로 전용 Python 승인 도구에서는 타일을 제외한다.

전문가가 특정 계획을 시험하려면 `axon_infer model.axir input.f32 out.f32 50 1000 -1 --fuse-cpu --cpu-tile-rows=128 --cpu-threads=2`처럼 지정한다. 작업자마다 완전한 타일이 한 개 이상 필요하다. 명시적인 후보는 정확도 확인 후 사용한다. 속도 비교까지 요구하면 `--tune`을 추가한다.

## 합성 재현 시험

[재현 명령과 스크립트](../benchmarks/inference/README.md#cpu-row-blocks)는 515×48 입력, 64열 은닉층, 48열 출력, 잔차 합과 LayerNorm을 사용한다. 공유 x86-64 AVX2/FMA CPU 두 개에 실행 범위를 제한하고 Release 빌드에서 각 경로를 별도 프로세스로 실행했다. 50회 예열 뒤 1,000회 측정했고 두 번째 구간은 순서를 뒤집었다. 단위는 µs이고 준비만 ms다. 각 쌍은 1차와 2차다.

| 계획 | 준비 ms | p50 | p95 | p99 | p99.9 | 최대 | arena 바이트 | 최대 RSS KiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 기본 | 5.93 / 5.71 | 538 / 538 | 630 / 570 | 833 / 631 | 908 / 727 | 933 / 767 | 263680 | 9164 / 9168 |
| 결합 | 9.29 / 9.25 | 391 / 392 | 457 / 418 | 492 / 461 | 549 / 529 | 902 / 1320 | 230720 | 9216 / 9216 |
| 결합, 128행 | 10.18 / 9.56 | 391 / 394 | 427 / 461 | 484 / 501 | 544 / 593 | 556 / 601 | 58688 | 8960 / 9008 |
| 결합, 128행, 2스레드 | 12.11 / 13.31 | 400 / 398 | 465 / 459 | 599 / 643 | 637 / 1007 | 677 / 1250 | 116032 | 9240 / 9216 |

입력 파일을 읽은 뒤 실행부터 전체 결과의 FP64 합산까지 측정한다. 파일 저장은 제외한다. 별도 NumPy 기준과의 최대 절대 오차는 4.77e-7이었다. 이 구간에서 행 분할은 중간 버퍼를 줄였고, 두 스레드는 단일 스레드 결합보다 느렸다. 8개 표본의 별도 Session 설치 시험에서는 기본 경로가 선택됐다. 이 수치로 다른 모델의 속도나 주기 요청의 마감 준수 여부를 예측할 수 없다.

## 작은 그룹 행렬곱

입력에서 유도한 동적 RHS를 사용하는 전치 행렬곱은 `direct_grouped` 후보를 지원한다. AVX2와 FMA가 있고, 그룹 수가 2 이상, 그룹별 M과 N이 1~64, K가 8~128 범위의 8의 배수일 때 원본 K축을 따라 직접 내적한다. 전체 그래프의 행 분할과 독립적으로 적용한다. [12가지 형상 실측과 재현](../benchmarks/inference/grouped.md)을 참고한다.

## CPU와 TensorRT를 함께 쓰기 위한 개발 순서

| 단계 | 구현 및 확인할 항목 | 완료 기준 |
| --- | --- | --- |
| CPU 실행과 선택 | 이번 변경의 `Engine`, `Session`, CLI, 설치 SDK | 합성 참조, 꼬리 행, 가중치 공유, 별칭 거절, 실행 중 C++ 할당, 오래된 키, 필수 분할 실패 검사 |
| 원본 모델별 비교 | 같은 원본에서 AXIR과 TensorRT용 모델 생성, 전처리와 입력 순서 고정 | 원본과 산출물 해시, 형상·stride·dtype·출력 오차를 대조하고 미지원 연산을 기록 |
| GPU 메모리 연동 실험 | 선택적 [TensorRTSlot](inference-tensorrt.ko.md)이 `Array::try_read`, `Array::try_write`와 `ArrayContext::stream`을 사용한다. 슬롯별 컨텍스트와 고정 주소를 `setTensorAddress`로 연결한 뒤 `enqueueV3` 호출 | 장치·정렬·바이트 범위·포맷 검증, 입력 소비 확인 전 재사용 거절, 출력 완료 전 공개 금지, 오류 시 격리와 회수 검증 |
| 통합 평가 | 같은 TensorRT 엔진과 출력 소비 조건에서 일반 복사, 고정 버퍼, 호환 장치 버퍼 공유를 대조 | 준비 비용, 전송량, RSS·VRAM, p50~p99.9·최대, 고정 도착의 누락·거절과 배경 처리량을 독립 구간에서 재검증 |

TensorRT 슬롯은 별도 C++ 모듈이다. Session의 자동 선택과 oneDNN 백엔드는 이 모듈에서 제공하지 않는다. 장치 버퍼 공유의 효과는 전후 단계가 같은 장치와 메모리 형식을 유지하는지에 달려 있다. 호스트가 결과를 읽어야 하면 해당 전송과 소비를 계속 계측한다.

[oneDNN MatMul](https://uxlfoundation.github.io/oneDNN/v3.15/dev_guide_matmul.html)의 정적 가중치 재배치 재사용과 후처리, [ONNX Runtime 스레드 설정](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)의 NUMA별 비교 권고를 실험 설계에 반영했다. GPU 연동의 기준은 [TensorRT C++ 버퍼 등록](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/c-api-docs.html)과 [비동기 입력·출력 수명](https://docs.nvidia.com/deeplearning/tensorrt/latest/_static/python-api/infer/Core/ExecutionContext.html)이다. 대상 장치의 설치 버전에서 다시 검증해야 한다.
