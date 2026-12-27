# C++ 실행 정책과 하드웨어 정보

[RuntimePolicy](../include/axon/runtime_policy.hpp)는 준비 단계에서 기존 `RuntimeOptions`와 [장치 설정](device-profiles.ko.md)을 만든다. 기존 옵션을 직접 지정하는 코드도 계속 사용할 수 있다. CMake 대상은 `axon::runtime`이다.

## CPU 계산

```cpp
#include <axon/axon.hpp>
#include <array>

int main() {
    axon::RuntimePolicy policy{
        .policy = axon::ExecutionPolicy::latency,
        .memory_limit = 64u << 20
    };
    axon::Runtime rt(policy.options());
    rt.initialize();

    auto op = axon::numeric_options(AXON_NUMERIC_MATMUL, 32, 8);
    op.m = op.k = 8;
    auto plan = rt.prepare_numeric(op);
    std::array<float, 64> a{}, b{}, c{};
    a[0] = 2;
    b[0] = 3;
    auto status = plan.try_execute(a.data(), a.size(), b.data(), b.size(), c.data(), c.size());
    return status == AXON_OK && c[0] == 6 ? 0 : 1;
}
```

| `ExecutionPolicy` | 준비 동작 |
|---|---|
| `automatic` | 일반 수치 연산은 `balanced`, 장치 추천은 요청의 기존 프로파일을 사용한다. |
| `latency` | `latency` 기준으로 비교하고 정수 작업과 병렬 실행기 보정을 생략한다. |
| `throughput` | `throughput` 기준으로 비교한다. `options()`는 빌드와 자원 조건에 따라 병렬 배치 실행기를 사용할 수 있다. |
| `realtime` | `latency` 기준, 로컬 스레드, 고정 풀, 런타임 보정 비활성화를 선택한다. `AXON_WITH_LOCAL=ON` 빌드가 필요하다. |

`memory_limit`의 단위는 바이트다. 사용자 한도, 운영체제에서 확인한 cgroup v2 메모리 상한, 물리 메모리, `size_t` 최대값 중 가장 작은 값을 관리 예산의 상한으로 적용한다. 생략한 값과 확인하지 못한 값은 계산에서 제외한다. C++의 명시적 0은 양수 예약을 모두 거부한다. 관리 예산에는 AXON이 추적하는 예약이 포함된다. 입력 배열, 운영체제 및 외부 라이브러리가 별도로 확보하는 메모리는 따로 산정한다. `rt.budget_stats()`로 관리 범위의 현재 예약량, 최고치와 실패 횟수를 확인할 수 있다.

## 실시간 요청

```cpp
#include <axon/axon.hpp>

int main() {
    axon::RuntimePolicy policy{
        .policy = axon::ExecutionPolicy::realtime,
        .memory_limit = 64u << 20,
        .deadline_us = 1000
    };
    auto op = axon::numeric_options(AXON_NUMERIC_MATMUL, 32, 16);
    op.m = op.k = 16;
    op.provider = AXON_NUMERIC_AXON;
    auto recommendation = policy.recommend(axon::device::Request{op});
    axon::Runtime rt(recommendation.options);
    rt.initialize();
    auto config = rt.thread_config("matmul");
    axon::bulk::LocalPeer worker(config, [](axon::context, axon::bulk::Bytes input) {
        return input.size();
    });
    return worker.realtime_stats().enabled ? 0 : 1;
}
```

이 예제는 출력 크기에 맞춰 프레임 풀과 로컬 작업자를 준비한다. 핸들러는 입력 길이를 반환한다. 작업자 안에서 연산하려면 `device::Request::compute_on_worker`를 설정하고 [NumericWorker](../include/axon/task/numeric_worker.hpp)를 사용한다. 실제 작업자 저장소는 작업자 생성 시 확보하므로 그때 예산을 다시 확인한다.

`policy.request_context()`를 매 요청의 시작 지점에서 호출하고 결과를 `worker.ask(ctx, std::move(frame))` 또는 [슬롯 제출](rt-slots.ko.md)에 전달한다. `deadline_us`는 새 컨텍스트의 상대 기한이며 0이면 무기한이다. 직접 호출한 동기 수치 커널은 이 컨텍스트를 자동으로 전달받지 않는다. 기한이 지나도 이미 실행 중인 커널을 강제 중단하지 않는다. 스케줄러, 메모리 잠금 및 CPU 고정은 자동 변경하지 않는다. PREEMPT_RT 및 마감 준수 여부는 대상 장치에서 별도로 검증해야 한다.

## 하드웨어 확인

```cpp
axon::hardware::CacheGeometry cache;
auto hw = axon::hardware::detect(cache);
auto groups = axon::hardware::core_groups(hw);
```

- `cache.l1d_sets`, `cache.l1d_ways`, `cache.l1d_line_bytes`는 첫 허용 CPU의 L1 데이터 캐시 정보다. 크기와 맞는 sysfs 값을 우선하고, sysfs L1 항목이 없으면 같은 sysconf 출처의 크기·라인 크기·연관도로 세트 수를 계산한다. 확인할 수 없는 수치는 C++에서 0, `axon_profile --inspect --json`에서 `null`이다.
- `cache.l2_line_bytes`와 `cache.l3_line_bytes`는 해당 수준의 데이터 또는 통합 캐시 라인 크기다. `hw.line_bytes`는 기존 L1 라인 크기 필드다.
- `groups`는 현재 허용된 논리 CPU를 운영체제가 보고한 패키지·다이·코어별로 묶는다. 정보가 불완전하면 비어 있다. 가상머신에서 게스트가 보고한 코어 수만으로 호스트의 물리 코어 배치나 격리를 확인할 수 없다.
- CPU 허용 목록이나 cgroup 한도가 바뀌면 준비 시 다시 감지한다. 하드웨어 조회와 연산 계획 준비는 기한이 있는 실행 구간 밖에서 수행한다.
