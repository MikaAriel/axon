# C++ 연산 계획의 탐색 비용 판정

같은 연산을 몇 번 사용할지 알고 있다면 `TuningCosts`를 준비 호출에 전달해 새 후보를 측정할 가치가 있는지 먼저 계산할 수 있다. 값은 해당 호출에만 적용된다. 비용을 생략하면 기존 선택 방식을 사용한다.

```cpp
#include <axon/array.hpp>

axon::Runtime rt({.expected_calls = 100, .prepare_budget_us = 2000,
                  .tune_kernels = true, .numeric_only = true});
rt.initialize();
auto op = axon::numeric_options(AXON_NUMERIC_MATMUL, 32, 64);
op.m = op.k = 64;

// 설명용 가정값. 실제 장치의 같은 자료형·크기·배치에서 측정한 값으로 교체한다.
axon::TuningCosts cpu{.baseline_ns = 30000, .candidate_ns = 20000, .fixed_ns = 500000};
auto plan = rt.prepare_numeric(op, {}, 100, cpu);

auto ctx = rt.arrays();
auto matrix = [&] { return ctx.empty({nullptr, 0, 64, 64, 64, 32, 0, -1, 1}); };
auto a = matrix(), b = matrix(), out = matrix();
axon::TuningCosts device{.baseline_ns = 30000, .candidate_ns = 8000,
                         .fixed_ns = 500000, .transfer_ns = 18000};
auto automatic = ctx.prepare_tuned(op, a, b, out, device);
```

## 입력과 단위

- `baseline_ns`는 기존 경로의 1회 시간, `candidate_ns`는 후보의 1회 시간이다. 두 값은 양수다.
- `fixed_ns`는 탐색과 추가 초기화를 합친 일회성 비용이다. `transfer_ns`와 `repack_ns`는 후보 시간에 포함되지 않은 호출당 전송·재배치 시간이다. 장치 비교 시 전송 비용이 없거나 이미 후보 시간에 포함됐다면 `transfer_ns = 0`을 명시한다.
- 시간 단위는 ns다. 기존 `RuntimeOptions::prepare_budget_us`만 µs이며 0은 제한이 없다는 뜻이다.
- CPU는 `prepare_numeric`의 세 번째 인수, 장치 비교는 `RuntimeOptions::expected_calls`를 사용한다. 비용과 호출 수는 실제 반복 구간에 맞춰 제공한다. C++ 호출자가 같은 장치·빌드·정렬·스레드 조건인지 확인한다.

호출당 절감 시간 `S = baseline_ns - candidate_ns - transfer_ns - repack_ns`가 양수라면 손익분기점을 넘는 최소 횟수는 `floor(fixed_ns / S) + 1`이다. 위 예시의 CPU는 51회부터, 장치 비교는 126회부터 이득을 예상한다. 100회라면 CPU 탐색만 비용 조건을 통과한다.

## 진단과 우선순위

비용을 판정한 계획의 `diagnostics()`에는 다음 `tuning_decision` 값과 예상 순절감 시간 `estimated_net_ns`, 최소 횟수 `break_even_calls`가 들어간다. 계산에 필요한 값이 없거나 표시 범위(절댓값 INT64_MAX ns, 횟수 UINT64_MAX)를 넘는 항목, 유한한 손익분기점이 없는 경우는 해당 항목을 `null`로 기록한다.

| 판정 | 의미 |
| --- | --- |
| `cost_unknown` | 호출 수가 0이거나 필수 비용 항목이 누락됨 |
| `cost_unprofitable` | 호출 수 × S가 고정비 이하임 |
| `cost_budget` | 이득은 예상되지만 고정비가 준비 시간 예산을 초과함 |
| `eligible` | 비용 조건 통과. 기존 호출 수·시간·메모리 한도와 실제 측정 기준이 계속 적용됨 |

탐색을 생략해도 이미 검증한 CPU 캐시와 같은 장치 컨텍스트의 유효한 비교 결과는 재사용할 수 있다. 장치 비교 결과를 재사용하면 `calibration_action`은 `reused`이며 이전 비용 추정값은 남기지 않는다. 재사용할 수 없는 장치 비교는 CUDA 초기화 없이 AXON CPU 계획으로 돌아간다.

명시한 CPU 제공자·커널, 수동 설정 및 캐시 전용 정책은 기존 우선순위를 유지한다. 장치 자동 비교는 호스트 배열에만 적용되며 RT, 고정 풀 필수 정책, 복사 금지, 명시적 장치·제공자 선택과 함께 쓸 수 없다. 비용 판정은 준비 시에만 수행하며 `execute()`에서는 재탐색하지 않는다. Python 사용법은 [Python 연동](python.ko.md)을 참고한다.
