# Linux 보드에서 AXON 사용하기

처음에는 **고정 풀, 직렬 실행, 자체 커널**로 메모리 사용량을 확인한다. 외부 제공자 탐색과 CPU 고정은 기기에서 병목을 측정한 뒤 켠다. 이 문서의 예제는 Linux 프로세스용이다.

## 빌드와 설치

AXON 소스 디렉터리에서 다음을 실행한다. 로컬 작업자는 gRPC·protobuf·YAML 없이 쓸 수 있다.

```sh
cmake -S . -B build/board -DCMAKE_BUILD_TYPE=Release \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_LOCAL=ON \
  -DAXON_WITH_TBB=OFF -DAXON_WITH_OPENBLAS=OFF -DAXON_WITH_ONEMKL=OFF
cmake --build build/board -j2
ctest --test-dir build/board --output-on-failure
cmake --install build/board --prefix "$PWD/stage"
stage/bin/axon_profile --inspect
stage/bin/axon_profile --profile embedded --backend serial \
  --managed-budget-bytes 1048576 --memory-budget 8192 --pool-policy required \
  --frame-bytes 1024 --simultaneous 8 --calibration-budget-bytes 0 \
  --numeric matmul,f32,axon,64,1,256
```

* 설치한 SDK는 애플리케이션 구성 시 `-DCMAKE_PREFIX_PATH=/설치/경로`로 찾는다. CMake에서 `find_package(axon CONFIG REQUIRED)`와 `target_link_libraries(my_app PRIVATE axon::axon)`을 사용한다. C++23 컴파일러와 해당 OS의 C++ 표준 라이브러리가 필요하다.
* 독립 빌드에서는 Bulk 사용 여부와 관계없이 [SDK](packaging.ko.md)를 설치할 수 있다. [DB 모듈](database.ko.md)을 켜면 선택한 드라이버가 포함된 `axon::db`와 `axon::db_array`, `axon::db_worker`도 내보낸다. PostgreSQL이나 SQLite를 켜면 `bin/axon_db_profile`도 설치된다.
* `tools/package_board.sh build/board board.tar.gz`는 헤더·라이브러리·진단 도구와 CMake 설정을 묶고 SHA-256 파일을 만든다. `AXON_WITH_OPENBLAS=ON`으로 빌드한 경우 같은 소스의 LICENSE를 세 번째 인수로 주면 전용 OpenBLAS 모듈도 넣는다. oneMKL과 TBB는 이 압축 도구의 대상에서 제외했다.
* `AXON_CPU_TARGET=PORTABLE`이 기본값이다. x86-64 기본 ISA와 별개로 함수별 AVX2·FMA 등을 선택한다. 교차 빌드에서는 툴체인이 ABI와 부동소수점 방식을 정하고 `AXON_CPU_TUNE=cortex-a53` 등으로 스케줄링만 지정한다. ARMv7 hard-float 시험은 `-march=armv7-a -mfloat-abi=hard -mfpu=vfpv3-d16`과 `cortex-a7`을 사용했다.
* `AXON_CPU_TARGET=NATIVE`는 같은 기기 전용이다. `AXON_ENABLE_IPO=ON`과 GCC의 `AXON_PGO=GENERATE` 또는 `USE`는 각각 실험용이다. PGO는 `axon_math`에만 적용한다. GENERATE 빌드로 실제 입력을 실행하고 같은 빌드 디렉터리와 `AXON_PGO_DIR`에서 USE로 재구성한다. 누락되거나 소스가 바뀐 프로필은 거부한다. 측정 캐시의 키는 빌드와 대상에 따라 달라진다.

## 예산과 수명

```cpp
#include <axon/axon.hpp>

auto budget = std::make_shared<axon::memory::MemoryBudget>(1U << 20);
axon::Runtime rt({
    .memory_budget = 8192,
    .profile = axon::Profile::embedded,
    .frame_bytes = 1024,
    .simultaneous = 8,
    .pool_policy = axon::PoolPolicy::required,
    .calibration_budget_bytes = 0,
    .backend = axon::Parallel::serial,
    .managed_budget = budget
});
rt.initialize();
auto shape = axon::numeric_options(AXON_NUMERIC_MATMUL, 32, 1);
shape.m = 64;
shape.k = 256;
auto gemv = rt.prepare_numeric(shape);
auto usage = budget->stats();
```

예제의 실행문은 함수 안에 둔다. `gemv.execute(a, 64*256, b, 256, out, 64)`에서 a·b·out은 각각 별도로 보유한 FP32 버퍼다. 입력과 출력 메모리가 겹치면 실행을 거절한다. `required`나 `axon_only`를 쓰는 FFT에는 호출자가 n개 실수의 표를 제공하고 계획의 마지막 사본이 끝날 때까지 보유한다.

| 설정 | 적용 대상 |
|---|---|
| `memory_budget` | 기존 프레임 본문 한도. 바이트를 64의 배수로 올림한 등급에 동시 개수를 곱한다. |
| `calibration_budget_bytes` | 동시에 필요한 보정 데이터의 상한. 0이면 측정 생략. 제자리 복소 FFT는 영구 표 N과 임시 두 영역 4N이 필요하다. |
| `managed_budget` | 같은 객체를 명시적으로 공유하는 풀·큐·요청·계획·FFT 표·보정 작업 공간의 합산 예약. 미지정은 제한 해제, 값 0은 관리 대상 예약 금지. |
| `shm_budget` | 같은 호스트에서 매핑하는 memfd 본문 한도. 송수신이 같은 예산을 공유하면 각 끝의 매핑 몫이 필요하다. |

* 필수 풀이 한도를 넘으면 초기화가 실패하고 예약을 돌려준다. 고정 풀의 대여가 모두 사용 중이면 `status::busy`를 반환한다. 일반 풀의 성장 할당이 실패하면 `status::internal`이다. 다른 등급이나 힙에서 우회 대여하지 않는다. 자동 정책에서 선택 풀을 예약할 수 없을 때는 계획에 풀을 넣지 않는다. 이때도 관리 예산이 있으면 일반 프레임의 본문과 소유권 정보를 예약한 뒤 생성한다.
* `Runtime::apply`는 설정을 전달한다. 큐와 요청 풀은 각 Peer 생성 시 독립적으로 예약한다. 다른 스레드에 남은 Frame, future, 복사한 계획, 배열 뷰가 있으면 예약이 더 오래 유지된다.
* `reserved_bytes`는 확보한 저장소이고 `PoolStats::in_use_bytes`는 대여 중인 블록 크기의 합계다. `peak_bytes`, `failures`, `last_shortfall_bytes`는 예산 단위로 조회한다. 프로세스 RSS에는 추가로 일반 힙, 할당기 관리 정보, 라이브러리 내부 할당, 임시 문자열, 스택과 호출자 배열이 들어간다. 기본 보정은 동시 데이터의 예상 최고치를 예약한다. 운영체제 전체 메모리 상한은 별도로 관리한다.
* `Pool::local`의 대여는 소유 스레드에서 한다. 원격 마지막 반환은 즉시 게시하고 소유자가 모아 회수한다. 다른 스레드에서도 정확한 통계를 조회할 수 있게 잠금을 유지한다. 배치 대여는 빈 `std::optional<Buffer>` 배열을 `try_acquire_batch`에 전달한다. 모든 슬롯이 성공할 때만 대여하고 `release_batch`는 같은 풀의 가변 버퍼들만 받아들인다. 공유 풀의 선택형 `WorkerCache`는 기존 블록을 보관한다. 다른 작업자가 부족하면 유휴 블록을 회수한다.

전송할 본문이 이미 준비돼 있으면 `pool.copy_body(body)` 또는 `peer.copy_body(prefix, body)`로 프레임을 만든다. 두 입력은 호출이 끝날 때까지 읽을 수 있어야 한다. 풀에 본문 전체를 복사하는 경로는 미리 0으로 채우는 단계를 생략한다. 일부 바이트만 직접 쓸 때는 기존 `pool.try_frame(size, fill)`을 사용한다. 쓰지 않은 영역은 0으로 유지된다.

## 보정과 배치

`--tune-kernels`는 자체 정적 선택과 기본 커널을 먼저 비교한다. 외부 제공자가 허용되면 이어서 OpenBLAS와 oneMKL을 비교한다. 수치 후보는 계산과 전체 호출 모두에서 20쌍 중 12승, 중앙값 5% 단축, p95 유지 및 프로필 조건을 만족해야 한다. 강제 선택은 그대로 실행한다. [행렬·FFT의 후보와 제한](numeric-kernels.ko.md)을 참고한다.

`--expected-calls N`은 제공자별 준비 시간과 예상 호출 비용을 함께 비교한다. N이 1~19이면 기존 자료만 재사용한다. `--prepare-budget-us N`은 선택 작업을 표본 묶음 사이에서 중단하는 시간 목표다. 이미 실행한 외부 초기화나 계산을 강제로 중단하지 않는다. 두 값 모두 0은 미지정이다. `--cache-only`는 유효한 파일이 없으면 측정 없이 자체 경로를 쓴다. 유효한 후보가 있는 경우에도 바이너리 식별 확인 비용이 발생한다.

```sh
cache=$(mktemp -d)
stage/bin/axon_profile --cache-dir "$cache" --tune-kernels --expected-calls 1000 \
  --managed-budget-bytes 8388608 --numeric fft,f32,auto,4096,1
stage/bin/axon_profile --cache-dir "$cache" --tune-kernels --cache-only \
  --managed-budget-bytes 8388608 --numeric fft,f32,auto,4096,1
stage/bin/axon_profile --profile embedded --thread --tune-affinity --mixed-fft 4096 \
  --frame-bytes 1024 --managed-budget-bytes 1048576 --backend serial
```

혼합 보정은 전송과 동시에 FFT를 실행해 기본 배치와 두 CPU로 분리한 배치를 비교한다. 호출 스레드의 마스크는 바꾸지 않는다. `rt.apply(config)`로 통신 CPU를 전달하고 계산 작업자는 `axon::task::start_thread(fn, rt.plan().compute_cpu)`로 만든다. 별도 지정한 CPU와 충돌하지 않는지 확인한다. 허용 CPU나 할당량이 바뀌면 런타임을 다시 초기화한다. [직접 출력과 실험용 공유 메모리](local-pipeline.ko.md)는 별도 선택 기능이다.

## C 인터페이스

[runtime.h](../include/axon/runtime.h)에서 `axon_runtime_options options = AXON_RUNTIME_OPTIONS_INIT;`로 옵션을 초기화한다. 기본 설정은 `options.base`, 메모리 예산은 `options.managed`와 `options.managed_budget_bytes`로 지정한다. `axon_runtime_create`로 생성한 핸들은 `axon_runtime_destroy`로 해제한다.

`axon_buffer_acquire`로 받은 버퍼는 모든 뷰의 사용을 끝낸 뒤 `axon_buffer_release`로 한 번만 반환한다. 기존 프로그램을 위한 [버전별 ABI](../include/axon/abi/runtime.h)의 구조체 크기 검사와 함수 심볼도 유지한다.
