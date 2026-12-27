# AXON 수치 배열과 실행 계획

[공개 C++ 인터페이스](../include/axon/array.hpp) · [C 브리지](../include/axon/array.h) · [고정 슬롯 작업자](rt-slots.ko.md) · [CUDA 빌드 및 Green Contexts](cuda-engine.ko.md)

C++23에서 `axon::runtime`을 링크한다. 기존 `Runtime::prepare_numeric()`, CPU 포인터, `Buffer`와 `Frame`의 의미는 유지한다. 아래 예제에서 `arrays`가 배열과 실행 계획의 공통 진입점이다.

```cpp
#include <axon/array.hpp>
#include <array>

int main() {
    axon::RuntimeOptions options;
    options.numeric_only = true;
    options.calibration_budget_bytes = 0;
    axon::Runtime rt(options);
    rt.initialize();
    auto arrays = rt.arrays();

    std::array<float,4> a{1,2,3,4};
    std::array<float,2> x{2,3}, y{};
    auto weights = arrays.constant(arrays.borrow({a.data(),sizeof(a),2,2,2,32,0,-1,0}));
    auto in = arrays.borrow({x.data(),sizeof(x),2,1,1,32,0,-1,0});
    auto out = arrays.borrow({y.data(),sizeof(y),2,1,1,32,0,-1,1});
    auto plan = arrays.prepare_gemv(weights,in,out);
    plan.execute(weights,in,out);
    return y[0] == 8 && y[1] == 18 ? 0 : 1;
}
```

## 입력과 수명

- 설명자 필드는 데이터 시작 주소, 접근 가능한 바이트 수, 행, 열, 행 간격, 실수 정밀도, 복소수 여부, 장치 번호, 쓰기 허용이다. 행 간격은 논리 원소 단위다. 벡터는 N행 1열이다. C/C++에서 외부 포인터의 범위와 수명은 호출자가 보증한다. `borrow`의 두 번째 인자로 원본 소유자를 넘길 수 있다.
- `constant`는 그 시점의 불변 스냅숏을 한 번 생성한다. 일반적인 계획 준비는 입력을 보관하지 않는다. `Array::rows`는 원본의 수명과 세대를 공유한다. `try_read()`는 읽기 대여권을 유지하면서 다른 AXON 쓰기를 막는다. 호스트 대여권의 `bytes()`는 해당 핸들까지만 유효하다. `try_host_view()`와 원시 포인터 접근은 호출자가 직접 읽기·쓰기를 동기화한다. 독립적으로 빌린 서로 다른 핸들에 공통 원본이 있을 때도 같다.
- `empty`는 CPU 풀 블록 또는 전용 GPU 할당을 준비한다. 반복 호출에서는 결과와 입력을 한 번 준비하고 `execute`에 전달한다. 단발 `matmul`, `gemv`, `transform`은 결과를 새로 만든다. 제자리 배열 변환에는 기존 CPU 수치 API를 사용한다.
- [ArrayGraphPlan](../include/axon/task/graph.hpp)은 입력과 노드 번호를 받는다. 단일 최종 출력의 비순환 그래프를 위상 정렬한다. 마지막 소비가 끝난 같은 형태의 중간 블록을 재사용하며 실행 슬롯별로 독립된 저장소를 둔다. 기본 `staged` 모드는 각 노드의 완료를 기다린다. CUDA에서 `chained`는 같은 스트림으로 이어 실행하고, `replay`는 같은 슬롯과 버퍼로 반복할 때 캡처한 CUDA Graph를 재사용한다. [지원 조건과 대체 경로](cuda-engine.ko.md#동일-스트림의-배열-그래프)를 확인한다. 노드를 단일 커널로 융합하지는 않는다.
- C에서는 `axon_array_config config = AXON_ARRAY_CONFIG_INIT;`로 시작한다. 팩터리가 NULL을 반환하면 같은 스레드에서 `axon_array_status`와 `axon_array_error`를 바로 읽는다. 진단 문자열은 호출 스레드에서 다음 진단 호출 전까지 유효하다. 버퍼·계획과 호출이 끝난 뒤 핸들을 해제한다.

## 장치와 비용

- `rt.arrays()`는 호스트 데이터에 CPU를 쓰며 호환 CUDA 입력이 있으면 그 장치를 따른다. `rt.arrays({.device=0})`은 GPU 0을 요구한다. `device=-1`은 CPU를 강제한다. 한 배열 컨텍스트는 하나의 CUDA 장치에만 연결한다. 기존 CPU 전용 공급자나 필수 자체 풀 정책을 CUDA와 강제로 결합할 수 없다.
- `arrays.empty(desc,true)`는 CPU 설명자에 고정 RAM을 할당한다. GPU 계획에서 일반 RAM은 사전 할당한 전송 버퍼를 거친다. GPU 결과의 CPU 전송은 `to_host`로 명시한다. `copy_never=true`는 호스트 전송, 스냅숏 복제와 입력 보존 복사가 필요한 GPU IRFFT 등을 거절한다. 공급자 내부의 숨은 이동까지 판정하지 않는다.
- `pinned_bytes`는 페이지 단위 고정 영역 상한이고 `device_bytes`는 AXON이 확보하는 장치 데이터와 작업 공간 상한이다. 호스트 관리 예산은 고정 영역도 한 번 포함한다. 공통 `RuntimeResources`를 쓰는 컨텍스트는 영역 상한을 맞춘다. CUDA 컨텍스트, 공급자 내부 메모리, 외부 소유 배열, Python 힙은 이 수치로 제한되지 않는다.
- `ArrayContext::tune`은 자동 모드에서 호스트 입출력과 같은 형상의 합성 입력으로 CPU와 지정한 CUDA 후보를 비교한다. 전송·동기화를 포함해 측정하고 출력 오차를 검증한다. 일반 프로필은 중앙값, 지연 프로필은 관측 최대값을 사용한다. 준비 시간과 첫 호출의 추가 비용은 `expected_calls`로 나눠 반영한다. 생략하면 한 번으로 계산한다.
- 불변 호스트 입력은 슬롯별로 같은 스냅숏의 같은 행 구간을 다시 사용할 때 업로드를 생략한다. 다른 구간이나 변경 가능한 입력으로 바뀌면 다시 전송한다. 계획의 `reused_h2d_bytes`는 생략한 바이트 수다. 외부 입력은 읽기 전용 표시만으로 불변 스냅숏이 되지 않는다.
- 컨텍스트별로 최대 64조건을 보관한다. 측정 후 30초가 지나거나 성공한 호출 3회 연속으로 기존 지연의 1.5배와 다른 후보의 예상 비용을 모두 넘으면 다음 `prepare`에서 재측정을 시도한다. 최소 간격은 1초다. 기존 선택을 바꾸려면 예상 비용이 20% 이상 낮아야 한다. `calibration_due`와 `calibration_revision`으로 재측정 필요 여부와 계획의 측정 세대를 조회한다. 이미 만든 계획은 계속 같은 장치에서 실행한다.
- 명시적으로 지정한 장치, 장치에 상주하는 배열, RT 실행, `copy_never`와 캐시 전용 모드는 자동 장치 비교 대상에서 제외한다. 실행 오류가 난 작업을 다른 장치에서 다시 실행하지 않는다.
- `try_execute`는 실행 슬롯이 없으면 입력을 소비하지 않고 `AXON_NUMERIC_BUSY`를 반환한다. 실행을 시작하면 동기 완료까지 기다리며 GPU는 같은 실행 경로의 스트림을 직렬화한다. RT 스레드는 [측정기 예제](../tests/array_bench.cpp)처럼 미리 확보한 슬롯의 식별자만 `SlotWorker`에 넘기고 별도 작업자가 연산과 완료를 처리한다.

## 재현

```bash
cmake -S . -B build-array -DCMAKE_BUILD_TYPE=Release -DAXON_WITH_BULK=OFF
cmake --build build-array --target axon_array_test axon_array_bench axon_rt_profile --parallel 4
ctest --test-dir build-array -R '^array$' --output-on-failure
build-array/axon_array_bench cpu 1000
build-array/axon_array_bench compare 1000
build-array/axon_rt_profile
```

CUDA 빌드에서는 같은 측정기에 `cuda 1000`을 전달한다. 각 줄의 `context`는 초기화 이후의 누적 카운터다. 두 번째 줄의 그래프 전송량은 첫 번째 줄을 차감해 읽는다.

`compare`는 CPU의 기존 `NumericPlan`과 새 `ArrayPlan`에 같은 외부 메모리를 빌려준다. 매회 호출 순서를 교대하며 두 결과를 모두 확인한다. 준비는 기존 계획부터 한 번씩 수행한다. 각 계획의 `additional_managed_bytes`는 준비 직전 대비 직후의 AXON 관리 메모리 예약 증가분이다.

그래프 호출이나 `Array::try_read(status)`가 `AXON_BAD_LAYOUT`을 반환하면 비어 있거나 손상된 입력을 교체한다. 다른 작업이 쓰고 있어 일시적으로 대여할 수 없는 경우에는 `AXON_NUMERIC_BUSY`를 반환한다.
