# 모델별 실행 자원과 요청 마감

[추론 SDK](inference.md) · [CUDA 엔진](cuda-engine.ko.md) · [단독·혼합 시험](../benchmarks/inference/latency.md) · [CPU 측정 기록](../benchmarks/inference/latency-results/)

이 API는 모델이 쓸 수 있는 AXON 자원과 대기 요청 수를 제한한다. 마감 전에 결과를 소비했는지는 호출자가 별도로 확인한다. 특정 장비와 부하에서 관측한 지연만 보고할 수 있으며 하드 실시간이나 무제한 경쟁 상황의 진행을 보장하지 않는다.

## 준비 단계

아래 예시는 가중치가 고정된 단일 `X @ W` 모델에 적용한다. 용량과 시간은 설정 방법을 보여주는 예시다. 실제 장치의 유휴 상태와 예약을 먼저 확인해야 한다.

```cpp
#include <axon/inference_rt.hpp>

using namespace axon::inference;

DeadlineService prepare(const std::filesystem::path& model, std::string expected,
                        std::shared_ptr<ResourcePool> pool) {
    Options o;
    o.device = 0;
    o.expected_payload_sha256 = std::move(expected);
    o.pool = std::move(pool);
    o.device_bytes = 64u << 20;
    o.pinned_bytes = 4u << 20;
    o.latency_sms = 8;
    o.background = true;
    o.chunk_bytes = 16u << 10;
    o.chunks_per_wait = 2;
    o.latency_polls = 64;
    o.bulk_polls = 0;
    DeadlineOptions q;
    q.slots.slots = 2;
    q.slot_bytes = 2u << 20;
    q.admission_ns = 40000;
    return DeadlineService(Engine::load(model, o), q);
}
```

- 같은 장치의 복제본에는 같은 `std::make_shared<ResourcePool>(0, 2, 128u<<20, 8u<<20)` 객체를 넘긴다. 장치 번호, 인스턴스 수, 장치 바이트, 고정 호스트 바이트 순서다. 모델별 한도를 먼저 전액 차감하고 실제 계획에 필요한 상수, 입력·출력, 중간 버퍼와 작업 공간을 준비한다. 준비 예외 시 차감을 되돌린다. 엔진이 살아 있는 동안 다른 참여자가 해당 몫을 쓸 수 없다. SM 분할 요청은 풀의 모든 인스턴스 권한을 점유하므로 같은 풀에서 분할을 중복 예약하지 않는다.
- 풀은 프로세스 내부에서 명시적으로 공유한다. 풀에 참여하지 않은 엔진, 다른 프로세스, 드라이버와 라이브러리 내부 할당까지 제한하지 않는다. 예약한 상한 전체를 물리적으로 할당하지 않는다. 실제 AXON 할당량은 `backend.context`의 `device_reserved_bytes`, `pinned_reserved_bytes`와 각 최고치로 확인한다. 별도 여유를 남긴다. 외부 모델 파일과 준비 중 호스트 사본, 검증 버퍼, 호출자 메모리, 스택은 독립적이다.
- CPU의 `arena_limit`, 서비스의 페이지 단위 `slot_bytes`, CUDA의 두 종류 메모리 예산을 각각 적용한다. 서비스 저장소에는 제어 정보와 입출력도 포함한다. 기존 `SlotOptions::budget`을 공유할 수 있다. `lock_queue`와 `lock_pools`는 요청한 경우에만 해당 매핑에 적용한다. 프로세스 전체 설정을 바꾸지 않는다.
- 동일 모델의 두 경로는 가중치만 공유한다. 각 스트림은 별도의 입출력, 커널 계획 및 cuBLAS 핸들과 4 MiB 작업 공간을 쓴다. 두 실행 경로마다 동시에 한 번만 제출한다. 입력과 출력을 다른 진행 중 호출과 겹치지 않게 유지한다. 배경 호출은 별도 일반 스레드에서 `background(x,y)`로 제출한다. 두 경로 모두 준비 때 CPU 결과와 대조한다. CPU 대조군은 독립된 두 NumericPlan을 쓴다.

## 실행 경로 선택

| 요청 | 허용 조건과 실패 동작 |
| --- | --- |
| 일반 CUDA 연산 체인 | 기본은 연결 실행이다. `replay=true`이면 첫 검증 호출로 예열하고 두 번째에 캡처 및 실행을 요구한다. 캡처 실패 후 일반 호출로 재제출하지 않는다. |
| `lanes`, `background`, `latency_sms>0` | 단일 고정 가중치 행렬곱만 ArrayPlan으로 준비한다. 일반 체인의 Green Context 제한을 유지한다. replay, duplex, 체인 최적화 및 스트림 시간 계측과 함께 요청하면 거부한다. |
| `chunk_bytes>0` | 배경 경로가 있어야 한다. `chunks_per_wait`는 1~64다. 분할을 끄면 1만 허용한다. 마지막 일부 묶음도 완료를 기다린다. |
| `latency_polls`, `bulk_polls` | −1은 빌드 설정, 0은 즉시 대기, 1~256은 이벤트 조회 횟수다. 배경 조회 설정에는 배경 계획이 필요하다. |
| `blas_lt` | 독립된 여러 열의 상주 행렬곱만 지원한다. 지정한 알고리즘을 준비할 수 없으면 실패한다. `lt_slot`은 0이면 유효 후보 탐색, 1~8이면 지정된 후보만 검사한다. `lt_workspace_mib`는 −1이면 기존 4 MiB 예약, 나머지는 0·1·4·16·32 중 선택한다. 실제 알고리즘, 타일, 단계, 정렬과 사용량을 진단에서 확인한다. |
| 전용 요청 슬롯 | replay 엔진을 받지 않는다. 일반 체인은 비실시간 작업자가 연결 실행할 수 있다. CUDA 런타임 자체에 RT 모드를 켜지 않는다. |

[CUDA 12.6 Green Contexts](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html)의 SM 수는 하한이다. 7.x에서는 통상 최소 2개와 2개 단위 정렬을 적용한다. 같은 분할에서 나온 첫 그룹과 나머지 그룹의 합계, 두 그룹의 실제 SM 수, 서로 다른 Green Context와 각 스트림의 소속 및 우선순위를 확인한다. 분할이 불가능하거나 조회 결과가 다르면 준비를 중단한다. 전용 SM 요청이 다른 프로세스, 작업 큐, L2, HBM, PCIe, 복사 엔진을 독점하지 않는다. 동시 실행과 지속적인 진행도 보장되지 않는다.

[CUDA 스트림 우선순위](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-driver-api/group__CUDA__STREAM.html)는 계산 커널의 스케줄링 힌트다. 이미 실행 중인 작업을 선점하지 않으며 H2D와 D2H 전송에는 적용되지 않는다. 분할 전송을 켜면 AXON은 배경 DMA 조각을 제출할 때마다 지연 경로의 제출 대기 여부를 보고 선행 전송 완료 이벤트를 기다리게 한다. 이미 큐에 넣은 복사는 중단할 수 없다. `chunk_bytes × chunks_per_wait`는 이 경로의 한 복사에서 묶음으로 제출할 수 있는 바이트 상한이다. 실제 PCIe 트래픽과 대역폭은 별도 측정이 필요하다. [cuBLAS의 동시 스트림 지침](https://docs.nvidia.com/cuda/archive/12.6.3/cublas/index.html#results-reproducibility)도 참고한다.

## 마감과 소유권

서비스를 만든 스레드가 유일한 제출·회수·취소 주체다. `try_submit`은 입력을 복사하고 기존 `task::SlotWorker`에 인덱스를 넘긴다. 남은 시간이 `(아직 회수하지 않은 요청 수 + 1) × admission_ns`보다 커야 한다. 복사 전과 후에 검사한다. 0은 예상 시간 검사를 끈다. 실행 시간 추정치는 애플리케이션이 검증한 부하에 맞춰 지정한다. 일반 우선순위 작업자 한 명이 순서대로 실행한다. 호출자는 CUDA를 기다리지 않고 필요할 때 `try_take`를 호출한다.

| 관측 | 처리 방법 |
| --- | --- |
| `denied`, `busy` | 예상 시간 부족 또는 빈 슬롯 부족으로 제출을 거절할 수 있다. 회수에서 busy는 아직 완료되지 않았다는 뜻이다. |
| `expired`, `cancelled` | 제출 전 또는 작업 시작 전 중단됐다. 이미 티켓을 받았다면 반드시 회수한다. |
| `late` | 작업자가 실행 도중 마감을 넘겼다. 계산이 성공했다면 결과가 남는다. 결과를 사용할 시점의 마감도 다시 확인한다. |
| `uncertain` | 취소가 실행과 경합했거나 실행 중 오류가 났다. 중복 요청을 자동 제출하지 않는다. 실제 성공·실패는 `outcome`에서 확인한다. |
| 성공한 `ResultLease` | 보관 중에는 해당 출력 슬롯을 재사용하지 않는다. 마지막 소유자가 해제하면 뷰가 만료된다. 서비스 파기 후에도 보관할 수 있다. |

`close()` 후 남은 완료를 회수한다. 백그라운드 스레드 종료, 진단, 서비스 파기, 마지막 저장소 반환은 마감 구간 밖에서 수행한다. CUDA 실행 오류가 난 엔진은 교체한다. 준비 실패, 무제한 경쟁, 오류와 불확실한 완료에는 지연 보장을 부여하지 않는다.

## 두 가지 Triton의 적용 범위

- [Triton 언어](https://github.com/triton-lang/triton#compatibility)는 커널 생성 도구다. 현재 공식 NVIDIA 지원 목록은 Compute Capability 8.0 이상이다. [오프라인 시험](../tools/check_inference_triton.py)으로 별도 대상과 캐시를 지정해 3.6.0에서 FP32 bias+ReLU의 1·2 warp 변형을 SM70과 SM75로 각각 컴파일했다. [기록](../benchmarks/inference/latency-results/triton.json)에는 이미지 크기와 해시만 남겼다. 실기 적재·정확도·성능은 확인하지 못했다. 엔진에는 등록하지 않았다.
- [NVIDIA Triton Inference Server의 instance group](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html#instance-groups)은 모델 복제본 개수와 배치를 지정한다. [Rate limiter](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/rate_limiter.html)는 인스턴스 실행에 필요한 논리 자원과 우선순위를 조정한다. 선택적으로 서버 백엔드를 만들 때 모델 인스턴스당 한 엔진을 만들고 장치별 자원 한도에 맞춰 복제본 수를 줄일 수 있다. 서버 대기 시간과 요청 취소 수명까지 검증해야 한다. 서버 어댑터는 이번 SDK에 포함하지 않았으며 서버 실행이나 설정 변경도 하지 않았다.
