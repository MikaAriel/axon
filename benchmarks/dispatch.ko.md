# 입력별 커널 선택과 oneTBB 배치 실행

Linux에서 [Runtime](../include/axon/runtime.hpp)을 한 번 초기화해 재사용한다. 공유하기 전에 초기화를 마치고 모든 사용자가 작업을 마친 뒤 파괴한다. 기존 C v1 단건 호출은 자체 선택 규칙을 유지한다.

## 빌드와 확인

AXON 저장소 루트에서 실행한다. 이 구성에서는 gRPC, YAML, PostgreSQL이 필요 없다.

```bash
cmake -S . -B build-board -DCMAKE_BUILD_TYPE=Release -DAXON_WITH_BULK=OFF -DAXON_WITH_TBB=AUTO
cmake --build build-board --parallel 2
ctest --test-dir build-board --output-on-failure
build-board/axon_profile --inspect
build-board/axon_profile --profile embedded --max-threads 2 \
  --shape 8,257,10280,40,1,1 --shape 64,512,4096,8,0,4
build-board/axon_profile --memory-budget 8192 --pool-policy required \
  --frame-bytes 1024 --simultaneous 8 --calibration-budget-bytes 0
```

| 설정 | 동작 |
|---|---|
| `AXON_WITH_TBB=AUTO` | 기본값. CMake에서 oneTBB 2021 이상을 찾으면 별도 모듈을 만든다. |
| `AXON_WITH_TBB=ON` 또는 `OFF` | ON은 빌드 의존성을 필수로 하고 OFF는 모듈을 제외한다. |
| `--backend auto` | 기본값. 지원되는 환경에서 직렬과 동시 실행 상한 2·4를 비교한다. |
| `--backend serial` | oneTBB를 로드하지 않는다. 한 코어에서의 SIMD 선택은 유지한다. |
| `--backend tbb` | 모듈이 없으면 초기화 오류다. 여러 독립 입력은 설정한 상한 안에서 병렬 실행한다. 자동 모드의 유휴 시간 판정은 생략한다. |
| `--max-threads auto` 또는 양의 정수 | 기본 상한은 호출자 포함 4명이다. 허용 CPU, 할당량, 항목 수로 제한한다. 자동 비교는 최대 4까지 수행한다. |

배포 시 `libaxon_tbb.so`를 `libaxon_math.so` 옆에 둔다. 모듈이 없거나 의존성이 누락된 경우 자동 모드는 직렬 처리를 계속한다. 런타임마다 별도 작업 영역을 소유한다. oneTBB의 작업자가 런타임 해제 뒤에도 존재할 수 있어 한번 로드한 모듈의 코드는 프로세스 종료까지 유지한다. 시스템 할당기나 전체 프로세스의 병렬 설정은 바꾸지 않는다.

### 읽어야 할 진단값

- `math_library`, `build_id`, `compiled`, `available`은 로드 경로, 빌드 식별자, 포함된 커널, 현재 실행 가능한 커널이다. `c_path_8`과 `c_path_40`은 기존 C 함수가 선택하는 구현이다. 벡터 폭보다 작은 입력은 해당 구현의 스칼라 처리만 실행할 수도 있다.
- `--shape`의 여섯 필드는 행 수, 열 수, 행 간격(B), 열 간격(B), 시드 유무(0·1), 독립 행렬 수다. 최대 8개를 등록한다. [YAML 예시](../runtime.example.yaml)는 Bulk를 켠 빌드에서 사용할 수 있다.
- 미지정 시 8×3 연속 단건, 8×지정 열 수의 40 B 간격 단건을 등록한다. 자동 병렬 비교가 가능하면 8×지정 열 수 8개와 32×256 4개도 등록한다. 모두 시드가 없다. 기본 단건 보정의 열 수는 256이다.
- 각 입력에서 양수 비율 0·5·50·85·100%를 각각 20쌍씩 비교한다. 연속 열은 기본 C++와 AVX2 또는 NEON, 40 B 간격은 분기와 마스크를 비교한다. 분포별 결론이 다르면 기존 C 함수의 선택을 유지한다. 입력값을 매번 검사해 분포를 추정하지 않는다.
- 병렬 비교는 선택된 커널에 양수 비율 85%를 사용한다. 1차로 반복 수행 비용을 비교한다. 통과한 후보는 실제 배치 실행 경로에서 입력과 주소 중첩 검사, CPU 제한 조회, 작업 분배와 합류까지 포함해 한 묶음씩 20쌍을 다시 비교한다. CLI의 `parallel`과 `dispatch`에 두 결과가 나온다.
- 두 비교에서 각각 [해당 프로필 기준](runtime.ko.md)과 embedded 기준을 모두 통과해야 채택한다. embedded는 20쌍 중 12승 이상, 중앙값 5% 이상 단축, p95 증가 없음이 조건이다. `--cache-dir`을 지정하면 측정값을 저장한다. 입력·제약·빌드·oneTBB 버전이 달라지면 다시 측정한다.

## C++ 배치 사용

```cpp
#include <axon/runtime.hpp>
#include <array>

int main() {
    axon::Runtime runtime({.profile = axon::Profile::embedded});
    runtime.initialize();
    std::array<std::int64_t, 8 * 256> input{};
    std::array<std::array<std::int64_t, 8 * 256>, 8> outputs{};
    std::array<axon::MathJob, 8> jobs{};
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        jobs[i] = {{sizeof(axon_i64_view_v1), 1, input.data(), sizeof(input),
                    8, 256, 2048, 8}, nullptr, 0, outputs[i].data(), outputs[i].size()};
    }
    return runtime.fill_forward_batch(jobs);
}
```

입력끼리는 같은 버퍼를 읽어도 된다. 출력이 다른 출력·입력·시드·작업 설명자와 겹치면 아무것도 쓰기 전에 거절한다. 호출이 끝날 때까지 버퍼와 작업 설명자를 변경하지 않는다. 실행 중 오류가 발생하면 모든 작업이 끝난 뒤 실패를 반환하므로 해당 묶음의 출력 전체를 폐기한다. 각 행렬의 시간 순서는 유지한다.

`selection(shape).threads`는 계획상 최대치다. 실제 요청은 `run_batch(jobs)`의 `status`와 `threads`로 결과와 요청한 분할 수를 확인할 수 있다. 분할 수가 실제 사용된 물리 코어 수를 뜻하지는 않는다. 자동 모드에서 첫 호출, 같은 입력의 직전 완료 후 5 ms 이상 지난 호출, 미등록 묶음, 서로 다른 형상의 묶음은 직렬로 실행한다. 이 5 ms는 기존 유휴 실험에 근거한 보수적 기준이다. 단건을 모으려고 기다리지 않는다.

병렬 실행 전 현재 스레드의 CPU 마스크와 감시 가능한 cgroup v2 한도 파일의 변경을 확인한다. 환경에 따라 파일 감시가 제한될 수 있다. CPU·메모리 할당량 변경이나 cgroup 이동 뒤에는 `refresh_limits()`를 호출한다. 변경이 확인되면 해당 실행기는 계속 직렬로 처리한다. 새 조건을 반영하려면 새 런타임을 초기화한다.

## 메모리와 오류 처리

- `memory_budget`은 런타임 또는 Peer당 프레임 풀 본문 한도다. `pool_policy=auto`는 성능 비교에서 풀을 채택하지 않으면 힙을 사용한다. `required`는 수동 모드에서도 64 B 단위로 올림한 프레임 크기 × 동시 보유 수를 미리 예약한다. 한도가 작으면 초기화에 실패한다. `required`에서 자동 병렬 실행은 꺼지며 강제 `tbb`는 거절한다.
- 스레드 작업은 `apply`로 설정을 전달한 뒤 Peer 생성 시 실제 풀을 예약한다. 필수 모드에서는 동시 보유 수만큼의 큐와 그보다 하나 많은 256 B 요청 슬롯을 사용한다. 요청 풀은 프레임 예산과 별도다. 고갈 시 `try_frame`, `try_prepare`, `ask`는 `busy`를 반환한다. 마지막 참조를 해제하면 재사용할 수 있다.
- `calibration_budget_bytes`의 기본값은 4 MiB, 0은 보정 비활성화다. 입력·출력·정답·시드·병렬 비교용 작업 설명자와 통신 시험의 동시 버퍼 비용을 단계별로 계산한다. 예산을 넘으면 해당 시험을 생략한다. `calibration_peak_bytes`는 계획상 보정 공간의 상한, `reserved_payload_bytes`는 선택한 프레임과 요청 슬롯 본문 합계다. 스택, 메타데이터, 외부 라이브러리, 호출자 배열은 추가 공간이 필요하다. `peak_rss_bytes`는 진단 프로세스의 실측 최대 RSS다.

## C 인터페이스와 벤치마크

선택형 [runtime.h](../include/axon/runtime.h)의 `axon_runtime_create_v1`에 옵션이나 NULL을 전달한다. 계획은 `axon_runtime_path_v1`, 실행은 `axon_runtime_fill_v1`과 `axon_runtime_fill_batch_v1`을 사용한다. 종료 시 호출 완료를 확인하고 `axon_runtime_destroy_v1`을 호출한다. `AXON_WITH_RUNTIME_C=OFF`로 브리지를 제외할 수 있다.

```bash
cmake --build build-board --target axon_batch_bench
build-board/axon_batch_bench > batch.csv
```

[측정 코드](../tests/batch_bench.cpp)는 입력·출력 준비와 결과 비교를 타이머에서 제외한다. 40쌍의 묶음별 지연, 선택된 분할 수, 프로세스 CPU 시간, 프로세스 전체의 누적 최대 RSS를 기록한다. 호출마다 독립 참조값을 확인한다.
