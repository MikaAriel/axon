# CPU 그래프 중간 버퍼 배치

[GraphPlan](../include/axon/task/graph.hpp)은 준비된 NumericPlan을 순서대로 실행한다. 기본 `GraphLayout::whole_regions`는 마지막 소비가 끝난 영역 중 크기가 맞는 최소 영역을 통째로 재사용한다. 중간 행렬이 계속 커지는 경우 사용하지 않는 공간이 남을 수 있다.

## 사용법

```cpp
#include <axon/task/graph.hpp>

using namespace axon::task;
// nodes는 검증할 GraphNode 목록이다. 입력과 최종 출력은 호출자가 소유한다.
auto budget = std::make_shared<axon::memory::MemoryBudget>(4u << 20);
GraphPlan plan(nodes, 2, budget, GraphLayout::compact);
const auto layout = plan.workspace_layout();
auto result = plan.execute<float>(ctx, inputs, output);
```

`compact`는 고정된 위상 순서에서 모든 중간값의 크기를 64바이트로 올림하고, 동시에 필요한 크기의 최대 합을 구한다. 생산하는 단계부터 마지막 소비 단계까지 양끝을 포함한다. 한 연산의 출력은 그 연산이 읽는 입력과 겹칠 수 없다.

준비 중 이 크기의 공간에 한 번만 배치를 시도한다. 살아 있는 구간을 주소 순으로 두고 들어갈 수 있는 가장 작은 빈 구간을 고른다. 짝수 단계는 앞쪽, 홀수 단계는 뒤쪽에 배치한다. 일부 단계라도 배치할 수 없으면 기존 오프셋 전체를 유지한다. 기존 정렬 테이블과 영역 목록의 용량을 재사용한다. 추가 탐색은 최악의 경우 노드 수의 제곱에 비례한다. 실행 중에는 배치 계산이나 메모리 확장이 없다.

- `layout.whole_region_bytes`는 기본 배치 크기, `live_peak_bytes`는 정렬된 동시 사용량의 최댓값, `reserved_bytes`는 최종 예약 크기다. 세 값 모두 슬롯 한 개 기준이다.
- 실제 그래프 예산에는 슬롯 개수만큼의 예약과 계획·풀 메타데이터, 준비용 임시 저장소가 포함된다. 전용 예산의 `budget->stats().peak_bytes`로 확인한다. 예산을 넘으면 생성 시 `std::bad_alloc`이 발생한다.
- AXON이 소유한 CPU 작업 영역에만 적용한다. 외부 입력·출력, FFT 계수, NumPy 뷰, ArrayGraphPlan, GPU·DMA의 수명은 변경하지 않는다. 모든 노드는 같은 실수 정밀도를 사용하고 각 입력의 모양·행 간격·복소 형식은 기존 검사에 통과해야 한다.
- 기존 호출과 복사본은 같은 실행 슬롯을 공유한다. 실패하면 결과를 폐기한다. 기존 생성자 또는 `GraphLayout::whole_regions`로 새 계획을 준비하면 기본 배치로 돌아간다.

## 수명 추적

`plan.lifetime(i)`는 실행 순서 i에 대해 원래 노드 번호 `node`, 마지막 소비의 실행 순서 `last_use`, 논리 바이트 `bytes`, 슬롯 기준 바이트 위치 `offset`을 반환한다. 중간값의 `buffer_id()`는 원래 노드 번호에 1을 더한 값이다. 최종 출력은 ID가 0이고 위치가 없다. 같은 위치를 재사용해도 논리 ID는 유지된다.

`AXON_WITH_ADAPTIVE=ON` 소스 빌드에서 `axon_heterogeneous`에 연결하면 기존 [Recorder](../include/axon/workload_trace.hpp)를 사용해 실제 중간값의 생성과 반환을 기록할 수 있다.

```cpp
#include <axon/workload_trace.hpp>

axon::workload::Recorder recorder({.capacity=256, .async=false});
{
    axon::workload::Scope scope(recorder);
    // 같은 기록 안에서 그래프별 세대와 호출별 버전을 고유한 양수로 지정한다.
    auto observed = plan.execute_observed<float>(ctx, inputs, output, scope, 9, 11);
    if (!observed) throw std::runtime_error("graph execution failed");
}
const auto& summary = recorder.finish();
```

`Acquire`와 `Release`의 `output`에 ID·버전·세대가 들어간다. `Acquire.bytes`는 정렬 전 크기다. 실패 시 남은 중간값도 반환한다. 기록이 누락되거나 집계 한도가 초과되면 관찰 기록으로 수명을 확정할 수 없다. 실행 시 공간 공유는 준비 시 검증한 전체 의존성만 사용한다. 일반 `execute`는 추적 콜백을 호출하지 않는다.

## 검증과 재현

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DAXON_WITH_ADAPTIVE=ON -DAXON_WITH_BULK=OFF -DAXON_WITH_LOCAL=ON
cmake --build build --target axon_graph_test axon_graph_lifetime_test
ctest --test-dir build -R '^graph(_lifetime)?$' --output-on-failure
# 사용 가능한 CPU 번호를 선택하고 새 결과 경로를 지정한다.
python3 tools/benchmark_graph_lifetime.py results/graph --binary build/axon_graph_lifetime_test --cpu 2
python3 tools/benchmark_graph_lifetime.py results/graph --verify
```

[회귀 시험](../tests/graph_lifetime_test.cpp)은 FP32·FP64 체인, 분기 후 합류, 중간값 한 개, 단편화로 인한 기존 배치 유지, 홀수 행, 같은 피연산자의 중복 사용을 다룬다. 정렬·수명 교차 검사, 예산 경계와 실패 후 반환, 외부 입력과 출력 중첩 거부, 중도 취소, 두 슬롯 동시 호출, 실행 스레드의 C++ 할당 횟수도 확인한다. C++ 할당 계측에는 직접적인 `malloc`과 운영체제 할당이 포함되지 않는다.

[계측 도구](../tools/benchmark_graph_lifetime.py)는 CPU 하나에서 6개 독립 프로세스를 차례로 실행한다. 합성 입력은 128행이며 세션별로 준비 순서, 호출마다 실행 순서를 교대한다. 두 배치가 같은 AXON 전용 NumericPlan과 입력·출력을 사용한다. 모든 결과를 독립 스칼라 계산과 비교하고 두 배치의 출력 일치도 확인한다.

| 시험 | 연산 수 | 중간 행렬 |
|---|---:|---|
| chain | 5 | 128행, 열 수 8 → 16 → 24 → 32 |
| join | 7 | 128×8에서 분기하여 128×16과 4×8을 만들고 128×4와 4×8을 곱해 합류한 뒤 128×24로 확장 |
| control | 2 | 128×8 한 개 |

- `session-*.csv.gz`는 원시 측정, `metadata.json`은 CPU와 실행 파일·소스·원자료 해시다. 재검증은 원자료와 소스 해시를 대조하고 두 결과표를 다시 생성해 비교한다.
- `sessions.csv`는 그래프 준비 시간과 첫 호출을 분리한다. 그 뒤 1,024회의 p50, 최근접 순위 p99, 최댓값, 1ms 초과 건수를 기록한다. 1ms는 사후 비교용이며 실제 취소 시한과 별개다.
- `summed_ns`는 그래프 생성과 첫 호출을 포함한 1,025회 실행 시간의 합이다. 선행 Runtime·NumericPlan 준비, 입력 생산, 검증과 프로세스 시작은 제외한다. `pairs.csv`는 세션별 compact/기본 비율의 중앙값·최소·최대를 제공한다.
- `managed_peak`는 각 GraphPlan의 전용 예산 최대치다. 외부 배열과 기존 NumericPlan은 제외한다. RSS, VRAM, 전송량, 애플리케이션 전체 지연은 측정하지 않는다. 재사용 가능한 두 그래프의 목표는 관리 메모리 20% 이상 절감과 p99 비악화다. 메모리 감소만으로 자동 선택하지 않는다.
