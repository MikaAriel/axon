# 목표 지연으로 AXON 추론 준비하기

[설치와 AXIR 변환](inference.md) · [모델별 실행 계약](inference-latency.ko.md) · [CPU 측정 방법](../benchmarks/inference/session.md)

`axon::inference::Session`은 정적 FP32 AXIR 한 개의 실행 경로를 준비한다. 기본값은 CPU와 지연 중심 선택이다. 호출자는 모델과 예시 입력 또는 형상, 목표, 동시성 상한을 제공한다. CPU와 CUDA 모두 실행에는 Python과 torch가 필요 없다. 학습과 동적 형상은 지원하지 않는다.

[자동 시작과 검증 분리](automatic-profiling.ko.md)를 사용하면 앱에서 `axon::prepare` 한 번으로 일반 보정과 캐시를 설정할 수 있다. 아래는 기존 명시적 API의 기본 동작이다.

## 첫 실행

[설치 예제](inference.md#run-a-synthetic-model)의 4 × 16 입력과 4 × 8 출력 모델을 사용한다. 실행 파일은 새 출력 파일만 만든다. 입출력 파일을 둘 다 생략하면 AXIR 입력 형상에 맞춰 결정적인 합성 입력을 생성한다. `--shape`는 형상 일치 검사다.

```sh
profiles=$(mktemp -d)
sdk/bin/axon_infer_session demo.axir input.f32 y.f32 \
  --mode latency --latency-us 1000 --profiles "$profiles"
sdk/bin/axon_infer_session demo.axir --shape 4x16 --mode throughput
sdk/bin/axon_infer_session demo.axir input.f32 strict.f32 \
  --mode strict --deadline-us 100000 --period-us 10000 \
  --concurrency 2 --async --trace delivery.jsonl
```

위 시간은 사용 예시다. 엄격 모드는 준비 과정에서 목표를 만족하지 못하면 실행을 거절한다. `prepare_ns`는 전체 계획, 워밍업과 검증을 포함한다. `request_ns`는 준비 후 요청 한 건의 제출부터 출력 전체를 FP64로 더할 때까지다. 파일 읽기와 저장은 포함하지 않는다. `rss_kib`는 Linux VmHWM이며 읽을 수 없으면 0이다.

```cpp
#include <axon/inference_session.hpp>
#include <iostream>
#include <vector>

void infer(std::span<const float> x) {
    using namespace axon::inference;
    using namespace std::chrono_literals;
    auto g = Goal::for_latency(1ms);
    g.input = {4,16};
    g.expected_calls = 1024;
    auto session = Session::prepare("demo.axir", x, g);
    std::cout << session.explain() << '\n';
    auto y = session.make_output();
    session.run(x, y);
}
```

C++에서는 `axon::inference`를 링크하고 `Session::prepare(path, g)`로 형상만 전달할 수도 있다. `g.input`을 생략하면 AXIR 형상을 사용한다. `run`은 동기 호출이다. 호출자의 두 버퍼는 크기가 정확하고 서로 겹치지 않아야 한다. `make_output()`은 준비할 때 한 번만 호출하고 출력 버퍼를 재사용한다. 성공하면 호출자가 출력을 계속 소유한다. 예외가 나면 출력을 버린다.

주기와 마감에 맞춰 접수를 제한하려면 `auto g = Goal::strict_periodic({.period=10ms, .deadline=5ms, .concurrency=2});`로 설정한다. 주기와 마감은 모두 양수여야 한다. `.burst=2`를 추가하면 매 주기 같은 시각에 두 요청이 도착하는 조건으로 검증한다. 기존 `Goal`의 나노초 단위 필드로 같은 설정을 지정할 수 있다.

## GPU 없는 환경

`--device cpu`는 CUDA 사용 권한과 함께 지정할 수 없다. `--cpu-threads 2`는 행을 독립 처리할 수 있을 때 1개와 2개 연산 스레드를 비교한다. 큐 동시성은 그대로다. `--device auto`만 지정해도 CUDA 권한은 생기지 않는다. `--device auto --cuda-idle`은 장치 조사에서 GPU를 사용할 수 없는 경우 CPU 후보만 검증하고 `machine.cuda_reason`과 `excluded`에 이유를 기록한다. 필수 분할과 외부 CUDA 검증은 CPU로 전환할 수 없다. [CPU 예제와 실제 적용 범위](inference-cpu.ko.md)를 참고한다.

## 준비 과정과 기존 코드의 연결

| 순서 | 실제 구현과 선택 기준 |
| --- | --- |
| 1. 입력 검증 | [`detail::plan`](../src/inference_planner.cpp)이 [AXIR 파서](../src/inference_ir.cpp)를 호출한다. 버전, FP32, 조밀한 행 간격, 형상, 가중치를 포함하는 페이로드 SHA-256, 입력 길이와 유한성을 확인한다. |
| 2. 장치 조사 | [`detect_machine`](../src/inference_candidates.cpp)은 `task::inspect_isolation`, `hardware::detect`, `device::hardware_key`, `device::runtime_build_id`를 사용한다. 기존 `device::recommend`의 대상인 단일 행렬곱에 대해 출력이 64 KiB 이하면 로컬 권고를 조회한다. 검토된 깊이가 사용자 상한 안에 있으면 큐 후보에 추가한다. |
| 3. 후보 생성 | `enumerate`가 연산 패턴과 [`validate_options`](../src/inference_options.cpp)를 대조한다. 독립 CPU 기준, 적용 가능한 결합, 큐 깊이, CPU 배치, CUDA 계획을 검사한다. `Engine::from_bytes`가 상주 가중치, 마지막 사용 시점에 맞춘 arena, 작업 공간과 슬롯을 실제로 준비한다. |
| 4. 실측 | [`Prepared`와 `measure`](../src/inference_measure.cpp)는 기본 측정에서 첫 입력과 다른 합성 입력으로 후보 순서를 바꿔 두 번 측정한다. 각각 새 엔진에서 기본 8회 예열과 128회 측정을 한다. 결과 전체를 합산하고 모든 원소를 독립적인 비결합 CPU 실행과 대조한다. 허용 오차는 절대 1e-5, 상대 1e-4다. `workload::Recorder`에 누락된 표본이 있으면 후보를 거절한다. |
| 5. 선택과 재검증 | `prefer`는 두 구간의 목표 충족을 우선한다. 지연 모드는 p50과 p99가 나빠지지 않고 [`hetero::ranking::cost`](../include/axon/adaptive_select.hpp)로 준비 비용을 나눈 p50도 유지되며 p99가 낮아야 교체한다. 기본 처리량 비교는 두 구간의 검증 포함 총시간을 사용한다. 고정 도착에서는 구간 안에 전달한 건수와 p99를 비교한다. 최종 엔진과 입장 조건으로 다시 측정한다. |
| 6. 사용 | [`Session::explain`](../src/inference_session.cpp)은 선택 근거, 제외 사유, 후보별 두 구간, 최종 구간, 메모리, 엔진 진단과 목표 충족 여부를 JSON으로 반환한다. 후보가 없으면 예외에 제외 사유를 포함한다. `try_submit`, `try_take`, `cancel`은 [`DeadlineService`](../include/axon/inference_rt.hpp)를 사용한다. |

형상과 경로별로 탐색 범위를 제한한다. 모든 CPU, 모든 SM 조합, 모든 타일을 전수 조사하지 않는다. 동일한 요청에서 일관된 우위가 없으면 기존 후보를 유지한다. 고정 도착을 사용하지 않는 지연과 처리량 모드의 목표는 선택 기준이며 `target_met=false`일 수 있다. `strict`는 양수의 마감이 필수이고 p99 목표 초과나 마감 위반이 관측되면 그 후보를 거절한다. 표본 수는 2~4096이다. 작은 표본의 꼬리 분위수는 최댓값에 수렴한다.

### 실행 횟수와 표본 수

`Goal.expected_calls`와 `--expected-calls`는 준비한 엔진을 사용할 예상 횟수 N이다. 1부터 `INT64_MAX`까지 받는다. `samples`는 각 측정 구간의 요청 수다. 기본값은 각각 128이다. 두 값은 프로파일 키에 별도로 들어간다. `binding.calls`는 N이다. 이전 키와 재사용하지 않는다.

지연 모드와 엄격 모드의 순위 계산에서만 `p99 + 후보 준비 시간 / N`을 쓴다. p50도 같은 방식으로 대조한다. 목표와 마감 판정에는 해당 요청의 관측 시간을 그대로 쓴다. 처리량 모드는 기존 구간 처리량을 비교한다. N을 늘려도 준비 단계에서 N번 실행하지 않는다. `total_measured=false`이면 탈락한 후보까지 준비하고 마지막 결과를 소비하는 비용은 [별도 비교 도구](../benchmarks/inference/total.md)에서 측정한다.

전체 비교 도구 `axon_session_total --cuda-idle`은 각 새 프로세스가 CPU와 CUDA 후보를 실제로 측정했는지 확인한다. 두 측정 구간과 최종 확인 구간의 표본 수, 시각 순서, 미달 여부를 검증하고 프로세스마다 측정에 성공한 후보 목록이 다르면 비교를 중단한다. 이전 실행의 사용률이 남을 수 있어 양쪽 프로세스 사이에 1.25초 간격을 둔다. 이 간격은 총시간 밖에 있으며 비교 키에 기록한다. NVML 검사에서 유휴 상태를 확인하지 못하면 재시도 없이 종료한다. [실측과 제한](../benchmarks/inference/total.md#device-search-on-2026-12-29)을 참조한다.

## 고정 도착과 버스트 검증

`deadline_ns`와 `period_ns`를 함께 지정하면 모든 실행 모드에서 [고정 도착 검증](../src/inference_replay.cpp)을 수행한다. 모드만 지정하거나 두 시간 중 하나만 지정하면 기존 측정을 사용하고 `qualified`는 `null`이다. 단일 행렬곱에서 아래와 같이 동일 시각에 2건을 제출하고 배경 처리량 하한을 설정할 수 있다. 수치는 계약 작성 예시다.

```sh
sdk/bin/axon_infer_session model.axir input.f32 result.f32 \
  --mode strict --deadline-us 1000 --period-us 2000 --concurrency 2 \
  --burst 2 --samples 128 --repeats 2 --async \
  --background-period-us 1000 --min-background-per-second 500
```

| C++의 `Goal` 필드 | 의미 |
| --- | --- |
| `deadline_ns`, `period_ns` | 예정 시각부터 출력 소비까지의 시한과 버스트 시작 간격. 마감이 주기보다 길면 이전 요청이 다음 주기에 걸칠 수 있다. |
| `concurrency`, `burst` | 허용 슬롯 수 상한과 같은 시각의 요청 수. 각각 1~256이다. 버스트가 더 커도 초과분을 집계한다. |
| `samples`, `repeats` | 창당 전체 전경 요청 수 2~4096건과 독립 검증 횟수 2~16회. 기본은 128건과 2회다. 마지막 묶음은 작을 수 있다. |
| `background_period_ns`, `min_background_per_second` | 배경 요청 간격과 최소 초당 소비 건수. 둘 중 하나를 지정하면 별도 배경 경로를 사용한다. 간격을 생략하면 전경 주기를 쓰며 하한을 생략하면 구간 안에 예정된 배경 결과를 모두 소비해야 한다. 배경은 창당 최대 65,536건이다. |

[계획기](../src/inference_planner.cpp)는 시작 시점에 두 도착표를 한 번 만들고 후보마다 같은 상대 시각과 입력을 재생한다. 각 구간에서 새 기준 시각을 정하고 두 제출자가 이를 공유한다. 전경 요청 i의 도착은 `시작 + floor(i/burst) × period`로 고정된다. 빈 슬롯을 기다려 다음 도착을 늦추지 않는다. 동일 시각의 묶음을 먼저 제출하고 이전 결과를 포함해 승인된 티켓을 모두 회수한다. 제출 시점이 늦으면 남은 마감이 줄어든다. 출력 복사와 전체 FP64 합산을 끝낸 시점에 마감을 확인하고 원소별 동등성도 검증한다.

1. `rounds` 두 구간에서 후보 순서를 바꿔 측정한다. 엄격 모드는 각 구간의 단계별 예약량 중 더 큰 값을 접수 추정치로 고정한다.
2. 각 후보의 `checks`에는 새 엔진으로 재생한 반복 검증 결과가 남는다. 하나라도 실패하면 채택하지 않는다. 이 값으로 추정치를 조정하거나 실패한 구간을 재시도하지 않는다. 같은 입력과 도착표를 다른 시점에 반복한 결과이며 다른 장비나 입력 분포에 대한 검증은 포함하지 않는다.
3. 모든 구간에서 전경의 전체 예정 요청이 기한 안에 성공하고, 지정한 p99 목표와 배경 하한을 만족한 후보 중 튜닝 결과로 선택한다. 선택한 엔진에서도 `confirmation`을 실행한다. 성공한 엔진을 그대로 반환하며 이 결과가 `validation`이다. 실패하면 이미 독립 검증을 통과한 나머지 후보만 검토한다.
4. 조건을 만족하는 경로가 없으면 C++은 `NotQualified`를 던진다. 예외의 `explain()`에 탈락 사유와 집계가 있다. CLI는 종료 코드 2와 `qualified=false`, `selected=null`을 반환한다. 출력과 실행 추적 파일, 새 프로파일을 만들지 않는다. 잘못된 입력은 종료 코드 1이다.

`qualified=true`는 준비 시 측정한 구간의 판정이다. 이후 개별 호출의 성공을 보장하지 않는다. 주기 실행에서 `session.try_submit_at(arrival, x)`에 원래의 `axon::clock::time_point`를 넘기면 지연된 호출도 예정 시각을 기준으로 검사한다. 일반 `try_submit(x)`는 현재 시각부터 계산한다. 비동기 결과는 작업자의 `late`와 소비 시각을 모두 확인한다. CLI의 단일 후속 요청은 `deadline_miss`와 `worker_late`로 따로 보고한다. [카운터 정의와 재현 시험](../benchmarks/inference/arrivals.md)을 참고한다.

엄격 모드는 접수 전에 이미 지난 생산자 지각 시간을 남은 마감에서 반영한다. 각 튜닝 구간에서 제출, 대기, 작업자 실행, 회수와 소비를 분리한다. `max_queue_ns`와 `max_collect_ns`는 원래 대기와 회수 구간이다. 앞선 요청과 겹친 시간이 타임스탬프로 확인되는 만큼만 차감하고 아래 다섯 최댓값을 더한 `reservation_ns`를 사용한다.

```text
max_submit_ns + max_dispatch_ns + max_service_ns
              + max_unshared_collect_ns + max_consume_ns
```

작업자 내부 제출 시점은 제출 전후 시각 사이로 제한한다. 정확히 분리할 수 없는 제출 비용은 회수 구간에 남긴다. 동시 요청마다 같은 예약량을 적용하므로 여전히 과대 예약하거나 관측 밖 지연을 놓칠 수 있다. 각 구간의 `maximum`에 해당하는 JSON `max_ns`는 예정 시각부터 소비까지의 원래 지연이다.

### 앱의 소비 시간

비동기 호출에서 `try_take()`는 회수까지, `try_consume()`는 추가로 콜백이 반환할 때까지 기록한다. 두 함수 중 하나로 티켓을 한 번만 회수한다. 아래는 티켓 하나가 처리되기를 기다리는 폴링 루프의 한 단계다.

```cpp
double value{};
auto done = session.try_consume([&](std::span<const float> output) noexcept {
    value = std::accumulate(output.begin(), output.end(), 0.0);
    return std::isfinite(value);
});
if (done && done->ticket == ticket && done->outcome && !done->uncertain &&
    !done->late && !done->delivery_late) {
    // Use value here.
}
```

`ticket`은 접수한 티켓의 값이다. `<numeric>`과 `<cmath>`를 포함한다. 반환 상태가 `busy`이면 나중에 다시 회수한다. 콜백은 확정된 성공 결과에만 호출된다. 늦은 결과에도 호출될 수 있으므로 외부 반영은 상태 검사 뒤에 한다. 콜백은 재진입과 예외 없이 처리하고 값이 유효하지 않으면 `false`를 반환한다. 결과를 보관하려면 소유 버퍼로 복사한다. 반환된 lease를 해제해야 슬롯을 다시 사용할 수 있다.

`elapsed_ns`와 `delivery_late`는 제출 또는 원래 예정 시각부터의 관측값이다. 작업자의 `late`, 오류와 `uncertain`은 구분한다. 추적의 `offered`에는 유효 제출의 거절까지 포함하며 애플리케이션이 제출 자체를 건너뛴 도착은 알 수 없다. `run`의 내부 기록은 반환 후 처리를 포함하지 않는다. CLI의 `--async`는 복사와 FP64 합산을 콜백에서 수행하고, 엄격 모드의 후속 요청이 늦으면 출력 없이 오류로 종료한다.

## 자원과 마감

- 동시성은 한 제출자가 회수하지 않은 요청 수의 상한이다. 고정 도착, `--async`, 엄격 모드, 동시성 2 이상 또는 `--affinity`는 일반 우선순위 작업자 한 명을 둔다. 요청 깊이와 한 슬롯을 비교한다. 실제 선택은 `slots`에 나온다. `--affinity`를 지정할 때만 허용 마스크의 마지막 CPU에 새 작업자를 배치한다. CPU 기준 후보는 가능하면 다른 물리 코어도 비교한다. 호출자, 시스템 설정과 다른 프로세스는 변경하지 않는다.
- `--require-rt-kernel`은 PREEMPT_RT를 확인할 수 없으면 거절한다. `machine`은 커널의 [SCHED_DEADLINE](https://docs.kernel.org/scheduler/sched-deadline.html) API 노출 여부와 [CAP_SYS_NICE](https://man7.org/linux/man-pages/man7/sched.7.html) 관측값을 분리한다. 실제 스케줄링 권한이나 예약 성공을 의미하지 않는다. 이 버전은 SCHED_DEADLINE을 설정하지 않는다.
- `--arena-bytes`, `--device-bytes`, `--pinned-bytes`, `--slot-bytes`는 각각 중간 버퍼, 장치, 고정 호스트, 큐 및 요청 저장소의 한도다. 기본적으로 기준 엔진도 독립적으로 같은 arena 한도를 지킨다. 선택 사항인 `--prepare-arena-bytes`는 준비 중 동시에 필요한 백엔드 arena 합을 제한한다. `reference_arena_bytes`는 기준값 생성용, `prepare_arena_bytes`는 준비에 성공한 엔진들의 동시 사용량 중 최대, `arena_bytes`는 선택한 전경 경로의 실행 공간이다. 가중치 사본, 입력·출력, 검증 배열, 계측 및 드라이버 내부 메모리는 이 수치에 포함되지 않는다. CUDA 체인의 중간 공간은 생성 후 검사하며 실제 할당에는 장치 한도도 적용한다. C++에서 같은 장치의 여러 세션은 `Goal.cpu_pool` 또는 `Goal.cuda_pool`에 같은 `std::shared_ptr<ResourcePool>`을 넣어 준비된 엔진 수와 예약량을 제한할 수 있다.
- `--max-work`는 단일 IR 연산의 논리량 상한이다. 행렬곱은 M×N×K, attention은 2×Q×K×폭, 나머지는 첫 입력과 출력 중 큰 원소 수를 센다. `--max-dma-bytes`는 초기 가중치 업로드도 포함해 모델이 요청하는 전송 크기를 보수적으로 제한한다. 배경 조각이 작더라도 큰 전경 복사를 허용하지 않는다. 벤더 커널의 실제 명령 수, 실행 시간이나 전체 PCIe 점유 시간은 여기서 계산할 수 없다.
- 엄격 모드는 남은 시간이 `admission_ns × (미회수 건수 + 1)`보다 클 때만 접수한다. 입력 복사 전후에 검사한다. 기본 측정에서는 최종 검증의 최대 지연까지 추정치에 반영한다. 고정 도착에서는 튜닝 이후 같은 추정치를 유지한다. 각 버스트의 첫 접수 시각부터 한 주기 동안 `burst`건까지만 승인하며 남은 한도를 이월하지 않는다. 외부 시한이 더 짧으면 `try_submit(ctx,x)`가 더 이른 시한을 적용한다.
- 승인된 티켓은 취소했더라도 회수한다. `busy`는 폴링 시 아직 회수할 것이 없다는 뜻이다. `denied`, `expired`, `late`, `uncertain`과 계산 결과는 [각각 구분](inference-latency.ko.md#마감과-소유권)한다. `ResultLease`를 보관하는 동안 해당 슬롯을 재사용하지 않는다. 동기 `run`은 늦은 작업도 완료를 기다리고 엄격 모드에서 복사 완료가 늦으면 예외를 던진다. 비동기 호출자는 작업자의 `late`와 별도로 실제 소비 시각을 검사한다.
- `--background`는 단일 `X @ W`의 두 번째 실행 경로를 예약하고 준비 구간에서 같은 모델로 경쟁 부하를 만든다. 실제 실행 시에는 별도 스레드에서 `Session::background`로 제출한다. 검증이 끝나면 시험용 부하는 중지된다. `--contention`은 외부 부하를 구분하는 사용자 라벨이다. 외부 예약, 전력 정책과 경합 상태의 변경을 자동으로 감지하지 않는다.

## CUDA의 선택 범위

기본 실행은 CUDA를 열지 않는다. 사용이 허가된 유휴 GPU를 확인한 뒤 한 장의 완전한 GPU UUID를 `CUDA_VISIBLE_DEVICES`로 지정하고 `--cuda-idle`을 요청해야 한다. NVML로 계산·그래픽 프로세스 부재, 사용률, 장치 한도 외 256 MiB 이상의 여유를 확인한 뒤 드라이버, 실제 UUID와 SM 수를 확인한다. 기존 `--cuda-idle` 단독 요청은 확인 불가 시 준비를 거절한다. 이 순간의 조회가 외부 예약을 대신하지 않는다. 허용된 장치에서도 CPU와 비교한다. `--require-split`을 지정하면 검증된 SM 분할 이외의 후보는 모두 제외한다.

- [추가 실행 후보와 Python API](inference-optimized.ko.md)를 참고한다. `Goal::optimize`는 기본으로 켜져 있다. 후보는 장치별 최대 16개이며 제외 사유를 보고한다. CPU 패널, 상주 K/V 처리, 융합 또는 한 번만 기다리는 CUDA 체인을 조사한다. `--no-optimize`로 추가 후보를 제외할 수 있다. `ReplicaService`는 별도로 생성한다.
- 일반 체인은 `OperatorChain`, 단독 동기 요청은 CUDA Graph replay도 후보로 둔다. 큐 작업자와 분할 전송, Green Context에는 replay를 적용하지 않는다. 결합 가능한 모델에는 `fuse_add_norm` 또는 `fuse_linear_bias`를 시험한다. 필수 bias 결합에서 `OperatorChain::fused_biases()`가 0이면 거절한다. 다열 단독 곱은 cuBLASLt 작업 공간 0 또는 4 MiB, 고정 K/V attention은 전체 상주 또는 절반 CPU 분할을 비교한다.
- 단일 `X @ W`에서는 ArrayPlan의 일반 경로와 장치 SM 수 약 절반, 후보 여유가 있으면 약 1/4을 요청한다. 실제 분할과 소속 스트림 검증이 필수다. 혼합 부하에서는 기본 전송과 배경 DMA 묶음 1개 또는 4개를 비교한다. 조각 크기는 각각 최대 64 KiB 또는 256 KiB로 모델 크기와 설정 한도에 따라 줄인다. 선택된 실측 설정은 `candidates`와 `engine`에 표시한다.
- [CUDA 12.6 Green Contexts](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html)는 L2, HBM, 복사 엔진, PCIe 또는 다른 프로세스를 독점하지 않는다. [스트림 우선순위](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-driver-api/group__CUDA__STREAM.html)는 DMA 우선순위나 이미 실행 중인 작업의 선점을 제공하지 않는다. [Triton 언어와 서버의 쓰임](inference-latency.ko.md#두-가지-triton의-적용-범위)은 구분한다. 서버와 Triton AOT 커널은 자동 후보에 등록하지 않았다.

## 프로파일과 계측

기본 `prepare(model, example, goal)`은 예시 값 전체에 묶인다. 예시가 요청마다 달라지면 `Session::prepare_family(model, canaries, goal)` 또는 `--canaries pair.f32`로 대표 입력 두 개를 명시할 수 있다. 서로 다른 유한한 두 FP32 입력을 파일 또는 연속 버퍼에 고정 순서로 붙인다. 두 입력의 순서와 내용이 키에 포함되며 둘 모두 기준 엔진과 대조한다. 후속 `run`의 요청이나 CLI의 위치 인자 `INPUT.f32`는 키에 포함하지 않는다. 두 대표값이 임의 입력의 동등성이나 지연을 보장하지 않는다. 입력 분포가 바뀌면 대표값과 경합 라벨을 갱신한다. 외부 CUDA 참조 쌍과 동시에 사용할 수 없다.

`evidence`는 전체 탐색 `measured_survey`, 저장 후보 재측정 `remeasured_shortlist`, 예약 부하 검증 `fixed_arrivals`를 구분한다. 일반 캐시 재검사에서 두 구간 모두 이전에 저장한 p50 또는 p99보다 25% 넘게 느리면 `cache_drift=true`와 `cache=stale`을 기록하고 남은 후보를 다시 비교한다. 이 수치는 일시적인 변동에 대응하기 위한 재탐색 기준이다. 통계적 신뢰구간이나 서비스 보장은 아니다.

`--profiles DIR`는 현재 사용자가 소유한 기존 0700 디렉터리를 사용한다. [네이티브 키](../src/inference_profile.cpp)는 기존 `axon_adaptive.workload_key(**explain["binding"])`와 동일하다. 모델·가중치, 예시 입력, 형상, 모드, 표본 수, 부하, 장치와 드라이버, CPU 토폴로지, 부팅 식별자, 실행 파일·수학 라이브러리와 후보 설정을 반영한다. 파일은 0600으로 원자적으로 교체한다. `.inference`는 준비 후보를 줄이는 용도다. 기본 TTL은 3600초다. 만료, 손상, 키 변경 시 기존 결정을 재사용하지 않는다. 기본 측정에서는 적중해도 기준과 선택 경로를 다시 검증한다. 고정 도착 키에는 주기, 버스트 크기, 반복 횟수, 배경 주기와 하한이 들어간다. 기본 `standard` 모드는 캐시 적중과 관계없이 전체 후보를 다시 검증한다. `--profiling qualify`는 독립 검증과 최종 확인을 모두 통과한 별도 `.qualified` 기록을 작성한다. `--profiling auto`는 기록을 확인하고 해당 실행 경로를 짧게 재검사한다. 이때 `evidence=cached_qualification`으로 구분한다.

기존 adaptive 승인은 별도 선택 기능이다. 두 경로 전용 승인 도구는 `--no-cpu-tiles`로 CPU 기준과 결합 경로만 비교한다. 행 분할과 스레드 선택은 네이티브 프로파일을 사용한다. [`axon_session_profile.py`](../python/axon_session_profile.py)는 설치된 실행 파일을 새 프로세스에서 실행하고 `choose`, `publish`, `resolve`를 호출한다. CPU 직접 지연 모드에서 100개 이상 표본과 두 구간의 결합 우위가 있어야 `axon.adaptive.1`의 `.json`을 저장한다. 두 구간은 한 프로세스의 다른 입력과 순서를 쓴다. 독립 프로세스의 전체 실행 비용 검증은 포함하지 않는다.

```sh
export PYTHONPATH="$PWD/sdk/share/axon"
python3 -B -m axon_session_profile demo.axir --input input.f32 \
  --binary sdk/bin/axon_infer_session --profiles "$profiles"
```

`status=approved`일 때만 같은 명령에 `--apply "$KEY" --output reviewed.f32`를 추가한다. `KEY`는 해당 응답의 `key`다. 적용 시 만료 여부, 현재 조건과 새 측정의 우위를 다시 검사한다. C++의 `Goal.require_key`와 `Goal.require_route` 또는 CLI의 `--require-key`와 `--require-route`는 일치 여부를 확인하며 경로를 강제 선택하지 않는다. 키만으로 승인 여부를 판단할 수 없다.

요청 경로는 4096건 고정 저장소를 쓰며 초과 건수는 `trace.dropped`로 보고한다. 성공한 CPU 요청에서 C++ 동적 할당을 검사한다. 오류 처리, 드라이버 내부 할당, 페이지 폴트까지 검증하지 않았다. 측정과 커널 준비는 `prepare`에서 마친다. CUPTI, 튜닝, 디스크 기록은 요청 경로에서 수행하지 않는다. 티켓 회수 후 유휴 상태에서 `write_trace`로 내보낸 `workload::Kind::Inference` 이벤트는 기존 `axon_adaptive.analyze(events, seen=..., dropped=...)`로 분석할 수 있다. 실패·누락된 기록은 거절하며 불투명한 모델 내부 버퍼에 별칭을 제안하지 않는다.

## 검증 기준과 한계

1. `inference_candidates`가 가상 장치의 부적합한 SM, 전송, 메모리, replay 후보를 차단해야 한다. `inference_profile`과 `inference_profile_key`가 키 교차 검증과 손상·만료 거절을 통과해야 한다.
2. `inference_session`과 설치 SDK 소비자가 실제 AXIR 실행, 입력·출력 겹침, 공유 예산, 이른 제출 거절, 결과 수명, 성공 경로의 할당 및 계측 한도를 검증한다.
3. `inference_session_cli`, `inference_session_profile`과 [재현 시험](../benchmarks/inference/session.py)이 실제 변환과 실행, eager 동등성, 변경된 키 거절과 단독·혼합 부하를 확인한다.
4. GPU의 실제 분할, 커널, 전송, 메모리 및 부하별 목표는 해당 유휴 장치에서 물리 시험을 통과한 조합에만 보고할 수 있다. 호스트 모의 시험과 오프라인 컴파일만으로 하드웨어 결과를 부여하지 않는다.

`hard_rt=false`, `wcet_proven=false`다. 관측 최댓값과 분위수는 해당 빌드와 부하 구간에 한정된다. 무제한 경쟁, 운영체제 지연, 장치 오류나 정상 우선순위 작업자의 기아가 있을 때 진행이나 마감 준수를 보장할 수 없다. [RTGPU](https://arxiv.org/abs/2101.10463)의 연산·복사 구간 분석과 [GCAPS](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ECRTS.2024.14)의 컨텍스트 선점 연구는 향후 비교 대상이다. 드라이버 패치나 실행 시간 증명은 이번 범위에 없다.
