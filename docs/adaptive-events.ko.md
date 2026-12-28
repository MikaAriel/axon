# RowPlan 실행 이벤트

[Recorder와 Scope](../include/axon/workload_trace.hpp)를 사용하는 선택형 소스 빌드다.
`AXON_WITH_ADAPTIVE`의 기본값은 OFF다. ON 빌드에서도 관찰 범위를 연 호출
스레드의 `RowPlan::execute`, `execute_bound`, `update_weights`만 계측한다.
외부 앱의 임의 호출이나 별도 스레드의 코드에는 후크를 설치하지 않는다.

```bash
cmake -S . -B build-adaptive -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DAXON_WITH_ADAPTIVE=ON -DAXON_WITH_BULK=OFF -DAXON_WITH_LOCAL=ON
cmake --build build-adaptive --target axon_workload_trace_test -j2
ctest --test-dir build-adaptive -R '^workload_trace$' --output-on-failure
```

## 호출 예시

CMake 프로젝트에서 `axon::heterogeneous`를 링크한다. 아래 예시는 한 번의 읽기와
쓰기에 수명이 명시된 입력·출력을 연결하고, 호출을 마친 뒤 JSON Lines를 출력한다.

```cpp
#include <axon/heterogeneous.hpp>
#include <axon/workload_trace.hpp>
#include <array>
#include <iostream>

int main() {
    using namespace axon::workload;
    axon::hetero::RowEngine engine;
    std::array<float,2> w{1,2}, x{1,3};
    std::array<float,1> y{};
    axon::hetero::RowPlan plan(engine, {1,2,1,32}, {1}, std::as_bytes(std::span(w)));

    Recorder trace({.capacity=64, .sample_every=1, .async=false},
        [](const Event& e, void*) noexcept {
            try { write_json(std::cout,e); }
            catch (...) { std::cout.setstate(std::ios::badbit); }
        });
    {
        Scope watch(trace);
        const Buffer input{1,1,1}, output{2,1,1};
        watch.acquire(input,sizeof x);
        watch.acquire(output,sizeof y);
        watch.context({.op=7, .input=input, .output=output, .deadline_ns=1000000});
        plan.execute<float>(x,y);
        watch.release(output);
        watch.release(input);
    }
    const auto& stats=trace.finish();
    return y[0]!=7 || !std::cout || stats.failed || stats.dropped || stats.recorded!=5;
}
```

## 이벤트 해석

- `kind=1`은 행렬곱이다. input·cpu_weights·gpu_weights가 읽기, output이 쓰기다.
  `rows`, `inner`, `columns`는 W[M,K]와 X[K,N]의 M·K·N이다. `stride`는 X의 원소
  단위 행 간격이다. 논리적 출력 바이트 수는 M×N×bits/8이다. `cpu_rows`와
  `gpu_rows`는 두 장치의 출력 행 수이며 `device=-1`은 CPU 전용이다.
  `bound`는 입력과 출력이 계획의 고정 슬롯인지 나타낸다.
- `kind=2`는 단일 가중치 조각의 명시적 쓰기다. `offset`, `bytes`가 변경 범위이며
  해당 가중치에는 변경 후 버전이 들어간다. 실패한 호출을 갱신으로 취급하지 않는다.
  `kind=3,4`는 호출자가 알린 획득과 반환이다. 이때 대상 버퍼는 output에 기록된다.
- Buffer는 `id,version,generation` 순서다. id=0은 미지정, version=0은 버전 미상이다.
  호출자가 앱에서 고유한 숫자 ID를 정하고 출력에 쓴 버전과 그 결과를 읽는 다음
  입력의 버전을 맞춘다. 저장소를 다시 할당하면 generation을 바꾼다. 가중치의
  식별자는 별도 이름 공간에서 AXON Resident가 관리한다. 포인터, 데이터 내용,
  원본 식별자, 토큰 또는 계정 정보를 숫자 태그에 넣지 않는다.
- `begin_ns`와 `end_ns`는 호출 스레드의 단조 시계다. 큐 대기는 호출자가
  `queue_ns`로 보고한다. 0이 아닌 `deadline_ns`는 큐 대기와 실행 시간을 합한
  상대 기한이다. `sync_ns`는 장치 완료를 기다리는 호스트 측 구간이다.
  `cpu_ns`는 CPU 연산 구간이다. `gpu_interval_ns`는 기존 호출에서 별도로
  `trace=true`를 지정한 GPU 실행의 CUDA 이벤트 간격이다. 지정하지 않았을 때
  기본값 0으로 실제 장치 실행 시간을 판단할 수 없다. CUPTI 시간축과 호스트
  시간축을 직접 빼지 않는다. `correlation`은 호출자가 연결할 외부 숫자 ID다.
- `h2d`, `d2h`, `mapped`, `gdr`, `local`은 기존 Run이 센 입력·출력 바이트다.
  GDR은 H2D에 포함된다. mapped는 논리적 접근량이다. 가중치 업로드·변경 전송은
  기존 `weight_stats`로 따로 측정한다. `fences`는 호스트 완료 대기 횟수다.
- `failed=true`이면 중단 지점 이전까지 확인 가능한 메타데이터만 남는다. 실패,
  미기록 또는 0을 장치 전송이 없었다는 증거로 쓰지 않는다.

## 오버헤드와 수명

한 Recorder는 생산자 한 개와 소비자 한 개를 사용한다. `capacity`는 2에서
65,536 사이의 2의 거듭제곱이다. Scope는 생성한 스레드에서만 사용하고 닫는다.
다중 스레드 앱은 호출 스레드별로 Recorder를 만든다. 중첩 Scope, 동시에 같은
Recorder를 쓰는 두 Scope, 활성 Scope가 있는 동안의 finish는 거부한다.
콜백과 사용자 데이터는 모든 Scope와 Recorder보다 오래 살아야 한다.

`async=true`는 생성 시 만든 소비자 스레드에서 콜백과 집계를 처리한다. 새 항목이
없을 때 250µs를 기다린다. 생산자는 소비자를 깨우거나 기다리지 않는다.
`async=false`는 종료 시점까지 저장한 뒤 내보낸다. `finish()`는 남은 이벤트를
처리하고 소비자를 회수한다. 파일 출력의 성공 여부는 저장 주체가 확인해야 한다.
생산자 쪽 계측은 추가 힙 할당, 잠금, 입출력을 하지 않는다. 실제 연산·예외 처리와
외부 라이브러리의 자원 비용은 별도다.

`sample_every=N`은 행렬곱에서 `phase`만큼 건너뛴 뒤 매 N번째를 기록한다.
샘플을 건너뛸 때는 추가 시계 조회를 하지 않는다. 주기적 그래프에서는 단계가
편향될 수 있다. 변경·수명 이벤트는 매번 기록을 시도한다. `seen`은 전체,
`sampled`는 기록 시도, `recorded`는 소비 완료, `dropped`는 유실 건수다.
링이 가득 차면 새 항목을 버린다. 종료 후 sampled=recorded+dropped다.
집계는 연산 64개, 버퍼 128개로 제한하며 초과한 접근은 `op_overflow`,
`buffer_overflow`에 센다. 재사용 횟수는 같은 버전의 연속된 읽기만 센다.
버퍼의 최초·마지막 시각은 관측 범위다. 샘플 누락, 드롭, 실패, 미지정 버퍼 또는
가시성 부족이 있으면 실제 수명이나 안전한 메모리 공유를 추론하지 않는다.

## 준비 시점의 선택

[adaptive_select.hpp](../include/axon/adaptive_select.hpp)는 기존 `Observation`과
`MemoryLimits`를 이용하는 `hetero::select` 오버로드를 제공한다. 기존 세 인수 호출은
그대로 동작한다. 측정한 기준 경로를 첫 원소에 넣고 나머지 원소에 후보를 넣는다.

```cpp
#include <axon/adaptive_select.hpp>

std::optional<std::size_t> propose(std::span<const axon::hetero::Measured> runs) {
    using namespace axon::hetero;
    constexpr std::size_t MiB = 1024*1024;
    const Tuning options{
        .limits={64*MiB, 64*MiB, 32*MiB, 96*MiB},  // host, device, pinned, physical
        .bar_bytes=0, .calls=1000, .deadline_ns=1000000, .tune=true
    };
    return axon::hetero::select(runs,options);
}
```

`Measured::observed`에는 `RowPlan::actual()`, 완료까지의 p50·p99, 준비 시간,
`RowPlan::storage()`를 넣는다. 시간 단위는 ns다. 후보는 CPU, DMA, pinned, mapped,
GDR, split, reuse, Lt마다 한 개만 허용한다. pinned와 reuse는 DMA 경로에서
호출자가 확인한 입출력 계약이다. 요청이 DMA로 대체됐거나 실제 장치 접근 및
완료를 확인하지 못했다면 원래 요청한 경로에 `available`을 표시하지 않는다.
출력 일치는 `correct`, 버퍼 소유권·겹침·완료 순서 검증은 `ordered`로 확인한다.
장치, 드라이버, 입력, 출력 소유권, 스레드, stride, 기한을 일치시키는 책임은
측정자에게 있다. 표본 수 `n`, 형상, 정밀도는 코드에서도 비교한다.

`tail`은 같은 실행 구간에서 검증한 비용만 제공한다. 동기 대기 중 이미 GPU 시간에
포함된 구간을 다시 더하지 않는다. 별도 측정이 없으면 0으로 두고 전체 지연을 쓴다.

```text
비용 = max(p99, cpu + gpu + transfer - overlap + queue + sync) + setup / calls
```

비교는 정수 몫과 나머지로 한다. p50과 p99, 기한 초과 횟수의 악화를 허용하지
않는다. 준비 비용을 반영했을 때 p50은 기준 이하여야 하며 p99와 위 비용은 모두
줄어야 한다. 기한이 있다면 후보의 기한 초과 기록도 없어야 한다. 예산은 유한한
값으로 지정한다. 부적합한 기준 경로에는 빈 결과를 반환한다. 튜닝을 끄거나
`realtime=true`인 경우, 또는 허용되는 개선이 없으면 유효한 기준 경로(0)를 유지한다.
반환값은 독립 측정에서 검증할 후보 인덱스다. 이 호출은 실행, 재제출, 저장,
프로파일 활성화를 수행하지 않는다. 단위 시험의 모의 측정값은 성능 근거에 포함하지 않는다.
