# AXON 실행 정책과 CPU 자원 관리

일반 Linux와 PREEMPT_RT에서 같은 C++23 API를 사용한다. CPU와 메모리 한도는 초기화 시 확인하고, 요청 기한은 각 호출의 `context`에서 지정한다. `Profile::latency`는 연산 후보의 지연을 비교한다. 스케줄러나 스레드 우선순위는 명시적으로 설정한 로컬 작업자에만 적용한다.

## 로컬 작업자로 계산과 응답을 함께 넘기기

`AXON_WITH_LOCAL=ON`으로 빌드하고 `axon::runtime`과 `axon::local`을 링크한다. 같은 스레드에서 작업자를 만들고 입력을 제출하는 예다. 예제에서는 일반 스케줄러를 사용한다.

```cpp
#include <axon/axon.hpp>
#include <array>
#include <chrono>

int main() {
    using namespace axon;
    using namespace std::chrono_literals;
    auto budget = std::make_shared<memory::MemoryBudget>(256 * 1024);
    auto resources = std::make_shared<RuntimeResources>(budget);

    RuntimeOptions o;
    o.profile = Profile::latency;
    o.workload = Workload::thread;
    o.worker_cpu = task::allowed_cpus().front();
    o.resources = resources;
    o.numeric_only = true;
    o.pool_policy = PoolPolicy::required;
    o.frame_bytes = 64;
    o.simultaneous = 2;
    o.memory_budget = 128;
    o.realtime = task::RealtimeOptions{.stack_prefault_bytes = 16384, .spsc = true};
    Runtime rt(o);
    rt.initialize();

    auto spec = numeric_options(AXON_NUMERIC_MATMUL, 32, 1);
    spec.m = spec.k = spec.lda = 2;
    spec.ldb = 1;
    task::NumericWorker<float> worker(rt.prepare_numeric(spec), rt.thread_config("sensor"),
        [](context, std::span<const float> y) -> std::uint64_t {
            return y[0] == 8 && y[1] == 18;
        });
    std::array<float, 4> a{1, 2, 3, 4};
    std::array<float, 2> x{2, 3};
    auto input = worker.try_prepare(a, x);
    if (!input) return 1;
    auto ctx = context::for_timeout(1s);
    auto job = worker.submit(ctx, std::move(*input));
    if (!job) return 2;
    auto response = job->wait(ctx);
    if (!response && job->valid()) {
        // The worker may still own the input. Resolve at shutdown, outside the deadline.
        auto final = job->get();
        return final ? 3 : 4;
    }
    return response && response->reply == 1 ? 0 : 5;
}
```

- [NumericWorker](../include/axon/task/numeric_worker.hpp)는 한 개의 출력 분리형 계획을 실행한다. 입력은 A, B 순서의 연속 바이트이며 행 패딩도 포함한다. 작업자는 매 요청마다 정렬된 고정 작업 공간에 입력을 한 번 복사한다. 콜백은 호출 중에만 출력 뷰를 사용할 수 있다. 외부 FFT 회전 인자 표는 모든 작업이 끝날 때까지 유지한다.
- [NumericPipeline](../include/axon/task/pipeline.hpp)의 `submit`은 호출자가 계산 후 결과 프레임을 보낸다. `execute`는 기존처럼 응답 완료까지 기다린다. 계산 중 호출자를 빨리 복귀시켜야 하는 경우에는 위의 전용 작업자를 사용한다.
- 두 비동기 경로 모두 제출이 성공하면 이동 전용 완료 핸들을 돌려준다. `try_get()`은 즉시 확인하며 `wait_until(deadline)`과 `wait(ctx)`는 대기 기한을 지정한다. 대기를 중단한 경우 `valid()`가 참이면 같은 핸들로 결과를 다시 확인한다. `get()`과 작업자 소멸은 실행 중인 처리기를 기다릴 수 있다.
- `not_sent`는 미전달 확정, `uncertain`은 전달 여부 미확인, `replied`는 응답 확인이다. 시간 초과가 실행 취소를 보장하지 않는다. 완료 전 입력을 다시 보내지 않는다. 작업이 실제 종료될 때까지 필요한 자원을 유지하며, 소비하지 않은 future도 요청 저장소를 점유할 수 있다.

## Linux 실시간 작업자 설정

[RealtimeOptions](../include/axon/task/realtime.hpp)를 지정하면 고정 프레임 풀과 요청 풀이 필요하다. `Runtime`은 대기 수에 1을 더한 요청 슬롯을 만든다. 직접 설정한 `LocalPeer`도 같은 수명 규칙을 따른다.

| 설정 | 동작 |
|---|---|
| `worker_cpu` | 허용 CPU 안에서 작업자를 고정하고 적용 결과를 확인한다. |
| `require_rt_kernel` | Linux의 실시간 커널 표시를 확인할 수 없으면 시작을 거부한다. |
| `scheduler`, `priority` | `normal` 기본 우선순위는 0이다. `fifo`, `rr`는 Linux가 허용하는 범위와 실행 권한이 필요하다. |
| `stack_prefault_bytes`, `lock_stack` | 작업자 스택의 지정 영역을 사전 접근하고 선택적으로 잠근다. |
| `lock_pools`, `lock_queue` | 풀 데이터 매핑과 SPSC 큐 매핑에 각각 적용한다. 별도 매핑이 필요하므로 풀을 잠그는 동안 원래 데이터 용량만큼 임시 예산이 더 필요하다. |
| `spsc` | 생성 스레드 하나가 제출하고 전용 작업자가 소비한다. 다른 생산자는 거절한다. 여러 생산자는 기존 채널을 쓴다. |

강제 설정이 실패하면 초기화 또는 작업자 생성에서 오류가 발생한다. `realtime_stats()`에서 제출, 완료, 큐 포화, 요청 소진, 기한 초과, 늦은 응답 및 최대 큐·처리 시간을 확인한다. 카운터를 정확히 대조하려면 작업이 모두 끝난 뒤 읽는다. SPSC는 큐에만 적용된다. 다른 풀의 잠금, 사용자 처리기, 인터럽트, 페이지 폴트 등의 영향이 남으므로 실제 대상의 최대 지연과 기한 초과율을 검증한다.

## CPU, NUMA와 메모리

`axon_profile --inspect`는 허용 CPU, NUMA 노드별 CPU, RT 커널 표시 여부와 명령어를 출력한다. `--cpu ID`는 반복할 수 있고 `--numa-node ID`와 함께 쓰면 해당 노드의 허용 CPU 안에서만 지정한다.

- `RuntimeOptions::resources`에 같은 `RuntimeResources`를 제공한 런타임은 관리 메모리를 공유하고 명시한 CPU 집합의 충돌을 거부한다. 예약은 관련 계획과 작업자 설정, 작업자가 모두 해제될 때 끝난다. 다른 프로세스의 CPU 사용은 운영체제에서 관리한다.
- `cpus`나 `numa_node`로 배치 작업과 런타임 자체 프레임 풀의 초기 접근 위치를 제한한다. 일시적인 스레드 배치 후 기존 CPU 마스크를 복구한다. NUMA 메모리 정책과 실제 물리 페이지 배치는 Linux 설정에도 의존한다. 직접 호출하는 단일 연산은 호출자의 CPU에서 실행한다.
- 프레임 전용 `Runtime`의 `lock_frame_pool`과 [Pool::lock_pages](../include/axon/memory/pool.hpp)는 고정 풀에서만 쓸 수 있다. 대여한 버퍼가 없는 초기화 시점에 호출한다. 매핑은 마지막 참조가 소멸할 때 해제된다. 관리 메모리, 잠금 한도, 실제 RSS 및 외부 라이브러리 할당량을 별도로 확인한다.

## CPU 병렬 연산 선택

[Runtime::run_numeric_batch](../include/axon/runtime.hpp)는 같은 런타임의 출력 분리형 계획과 `std::span<const NumericJob>`을 받는다. 실행 전에 모든 버퍼와 작업 간 출력 중첩을 검사한다. 입력은 공유할 수 있다. 반환값 `threads`는 요청한 외부 분할 수다. 오류가 발생한 배치의 부분 출력은 사용하지 않는다.

- `AXON_WITH_TBB=ON` 빌드에서 `Parallel::tbb`나 처리량 우선 자동 모드를 사용한다. `max_threads`와 현재 CPU 한도에 따라 분할한다. `numeric_only`는 기존대로 oneTBB 초기화를 생략한다. 정수 배치의 처리량 우선 자동 비교는 명시한 한도 내에서 2·4·8·16분할 후보를 평가한다.
- `AXON_ONEMKL_THREADED=ON`은 별도 빌드 선택이다. 명시적인 oneMKL 행렬곱에만 `vendor_threads > 1`을 허용한다. 이때 외부 분할은 하나로 유지한다. 고정 CPU 집합을 지정하거나 필수 풀 정책을 선택한 경우에는 외부 다중 스레드 연산을 거부한다.
- 대형 행렬은 충분한 초기 보정 예산으로 전체 검증을 마친 후 동일한 환경의 기존 캐시를 더 작은 보정 예산에서 다시 사용할 수 있다. 파일 식별과 모듈 준비 비용은 남는다. [공급자 설정과 판정 기준](../benchmarks/providers.ko.md)을 참고한다.
