# AXON 장치 프로파일

장치 프로파일은 초기화 전에 사용하는 선택 기능이다. 기존 `RuntimeOptions`를 직접 구성하는 프로그램에는 적용되지 않는다. 장치별 기록, 검토한 설정, 현재 빌드의 보정 캐시를 다음과 같이 관리한다.

| 위치 | 내용 |
|---|---|
| [benchmarks/devices](../benchmarks/devices/INDEX.md) | 일반 Linux의 작업별 실측 요약. 새 기록마다 다른 파일을 쓴다. |
| [profiles/devices](../profiles/devices/README.md) | 검토를 통과한 장치별 고정 풀 설정. CMake 구성 시 검증하고 상수 테이블로 변환한다. |
| `RuntimeOptions.cache_directory` | 장치·빌드·연산 조건별 비교 표본. 로컬 전용이며 빈 경로는 파일 입출력을 끈다. |
| [benchmarks/rt-scaling](../benchmarks/rt-scaling/README.ko.md) | PREEMPT_RT 커널에서 측정한 주기별 기한과 작업자 확장 기록. |

과거 Pi Zero W 기록은 `historical` 상태다. 검증된 새 장치 규칙이 없는 빌드에서도 출력 크기에 맞춘 풀과 진단 기능을 사용할 수 있다. 기록 추가로 실행 정책이 자동 변경되지는 않는다.

## 보드에서 시작하기

소스 루트에서 실행한다. C++23과 CMake 3.20 이상을 사용한다. 수집과 검증 도구에는 Python 3가 필요하다.

```bash
cmake -S . -B build-board -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DAXON_WITH_LOCAL=ON -DAXON_WITH_BULK=OFF -DAXON_WITH_TBB=OFF \
  -DAXON_WITH_OPENBLAS=OFF -DAXON_WITH_ONEMKL=OFF
cmake --build build-board --parallel 1 --target axon_profile axon_device_bench axon_counters
build-board/axon_profile --inspect --json
build-board/axon_profile --json --recommend --endpoint local --profile latency \
  --pool-policy required --numeric matmul,f32,axon,16,16,16 --simultaneous 4 --queue-slots 8
```

- `--inspect`는 기존 텍스트를 유지한다. `--json`을 함께 주면 ABI, VFP, NEON, 현재 사용 가능한 CPU, 캐시 값과 출처, 64비트 원자 연산의 lock-free 여부 및 빌드 ID를 출력한다. 미확인 캐시는 `null`로 표시한다.
- `--recommend`는 출력 크기를 추론할 수 있는 연산 하나를 받는다. `--inspect`, `--config`, `--shape`, 수동 프레임 크기 및 `peer` 엔드포인트와 함께 사용할 수 없다. `--endpoint local`은 스레드 작업자를 선택한다. 일반 자동 보정은 `--endpoint peer`도 지원한다.
- `--json`의 `timings_ns`는 런타임 초기화 단계를 보여 준다. 런타임 캐시와 수치 연산의 `kernel_cache`, `kernel_comparison`, 제공자 `cache`를 각각 확인한다. `cache_only` 미적중으로 보정을 건너뛰면 기본 경로와 `calibration_incomplete`를 확인한다.
- ARM32 설치 시 CMake가 실제 실행 파일 링크를 검사한다. 추가 라이브러리가 필요한 타깃은 `axon::task`와 이를 사용하는 SDK 타깃에 `atomic`을 전달한다. 링크 검사를 할 수 없는 교차 툴체인에는 `AXON_LIBATOMIC=ON` 또는 `OFF`를 명시하고 설치된 SDK의 소비자 링크를 별도로 확인한다.

## 크기에 맞는 고정 풀

```cpp
#include <axon/axon.hpp>

auto op = axon::numeric_options(AXON_NUMERIC_MATMUL, 32, 16);
op.m = op.k = 16;
op.provider = AXON_NUMERIC_AXON;
auto setup = axon::device::recommend({
    .operation = op,
    .profile = axon::Profile::latency,
    .workload = axon::Workload::thread,
    .pool_policy = axon::PoolPolicy::required,
    .max_in_flight = 4,
    .queue_slots = 8,
    .managed_budget = std::make_shared<axon::memory::MemoryBudget>(1024 * 1024)
});
axon::Runtime runtime(setup.options);
const auto& plan = runtime.initialize();
axon::bulk::LocalPeer peer(runtime.thread_config("result"),
    [](axon::context, axon::bulk::Bytes data) { return data.size(); });
axon::task::NumericPipeline pipeline(plan.numeric.front(), setup.max_in_flight,
                                     runtime.managed_budget());
```

이 예시는 1,024바이트짜리 출력 프레임 4개와 완료 객체 5개를 준비한다. 큐 길이는 8, 수치 연산 슬롯은 1이다. 호출자가 추가로 보유할 프레임 수는 `retained_frames`로 지정한다. 별도 입력과 출력을 쓰는 행렬곱·FFT를 지원하며 한 프레임은 최대 65,536바이트다. 고정 FFT는 호출자가 수명과 크기를 보장한 테이블이 필요하다.

- `memory_budget`은 프레임 본문 한도다. 생략하면 64바이트 단위로 올림한 블록 크기에 대여 수를 곱한다. 자동 모드에서 0을 주면 풀을 끈다. 고정 모드에서 모자라면 시작 전에 거절한다.
- `managed_budget`은 여러 소유자가 공유하는 상한이다. 추천에서 검사하는 최소 바이트에 메타데이터와 실행 계획 비용이 추가된다. 스레드 풀은 실제 작업자 생성 시 확보하므로 `worker_storage_deferred=true`인 경우 작업자까지 생성한 뒤 `runtime.budget_stats()`를 확인한다. 실행 중 고정 풀이 고갈되면 `busy`를 처리하고 이미 수락된 요청은 끝까지 회수한다.
- 작업자가 계산하는 `NumericWorker<T>`는 `compute_on_worker=true`, 고정 풀, 관리 예산을 사용한다. 패딩을 포함한 두 입력을 프레임에 담고 입력과 출력용 작업 공간을 한 번 더 예약한다. `worker_workspace_bytes`로 확인한다.
- 추천 결과는 초안이다. 생성 전에 사용자가 값을 바꿀 수 있다. 현재 추천 규칙은 명시한 내장 AXON 제공자, 한 연산 슬롯, 고정 풀, 정방형 연속 행렬을 사용하는 LocalPeer 출력 파이프라인에서만 동작한다. CPU 번호·권한·지원 명령어·벤더 라이브러리를 강제로 변경하지 않는다.

## 새 장치에서 프로파일 만들기

```bash
target=raspberry-pi-zero-w
root=benchmarks/devices
file="$root/$target/$(date -u +%Y%m%dT%H%M%SZ).json"
python3 tools/device_profile.py run build-board "$file" --target "$target" \
  --side 16 --precision 32 --rounds 5 --batches 120 --queues 1 4 8 --seed 103
python3 tools/device_profile.py check "$file"
python3 tools/device_profile.py index "$root"
python3 tools/device_profile.py index "$root" --check
```

측정 형상은 정방형 16·32·64와 FP32·FP64다. 매 회차 실행 순서를 섞는다. 이미 존재하는 파일을 덮어쓰지 않는다. 실패한 조건이 있으면 `incomplete`로 저장하고 종료 코드를 1로 반환한다. 공개하기 전 장치 모델과 환경 정보를 검토한다. 원본 Pi 시험 묶음이 있는 경우 `python3 tools/device_profile.py import <자료폴더> <새파일>`로 공개용 요약을 재현할 수 있다.

| 모드 | 실행 경로 |
|---|---|
| `direct` | 준비한 연산을 호출 스레드에서 실행하고 확인한다. |
| `heap`, `legacy` | 힙 또는 64 KiB × 8 프레임으로 기존 조건을 비교한다. |
| `frame`, `fixed`, `local` | 출력 맞춤 공유 풀, 완료 객체까지 고정한 풀, 생성 스레드 전용 풀 순이다. |
| `worker` | 입력을 포장한 뒤 작업자에서 계산한다. |

처리량은 배치 경과 시간을 한 번씩 합산해 계산한다. `observed_ns`는 각 요청을 시작한 시점부터 일괄 제출 후 순서대로 응답을 회수한 시점까지다. `--trace`를 별도 파일로 실행하면 시작부터 검증 콜백 종료까지의 `callback_ns`, 검증 자체의 `verify_ns`, 종료부터 회수까지의 `collection_ns`를 구분한다. 작업자 모드의 `post_to_result_ns`에는 입력 복사와 계산이 포함된다. `first_observed_ns`에는 준비와 첫 결과 회수가 포함된다. 합산 p99와 회차별 p99를 구분한다. 이 시험은 연속 부하이며 주기 기한은 별도로 검사한다.

```bash
build-board/axon_counters --workload gemm --columns 32 --iterations 1000
build-board/axon_counters --workload gemv --precision 64 --columns 256 --iterations 1000
```

카운터의 `denied`, `unsupported`, `unscheduled` 상태는 미측정으로 처리한다. [수치 커널 측정](numeric-kernels.ko.md)과 [주기 실행 시험](../benchmarks/rt-scaling/README.ko.md)을 별도로 수행한다.
