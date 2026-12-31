# AXON 실행 환경 감지와 자동 설정

[실행 예제](../docs/guide.ko.md#실행-환경에-맞춰-자동-설정하기) · [C++ API](../include/axon/runtime.hpp) · [CLI](../tools/profile.cpp) · [측정별 CSV](runtime-kvm-20261225.csv)

## 선택 범위

아래는 초기 단일 입력 보정의 기준과 측정 기록이다. 현재 버전은 [입력별 보정과 배치 실행](dispatch.ko.md)을 추가로 지원한다. `pool_policy: required`는 수동 모드에서도 적용된다.

`hardware::detect()`는 호출 스레드의 CPU 허용 목록과 첫 허용 CPU의 캐시 정보를 읽는다. x86은 CPUID와 컴파일러의 기능 검사, ARM Linux는 HWCAP을 사용한다. 게스트에 보이는 모델·캐시 크기·하이퍼바이저 표시만으로 물리 코어 독점 여부를 알 수 없다. 하이퍼바이저 표시가 0인 경우에도 가상화 여부는 불명일 수 있다. cgroup v2의 현재 경로와 읽을 수 있는 부모들의 `cpu.max`, `memory.max` 중 가장 낮은 유한 상한을 사용한다. `unknown_or_max`는 상한을 확인하지 못했거나 제한이 없다는 뜻이다. `worker_limit()`는 CPU 시간 할당량을 올림해 허용 CPU 개수로 제한한 참고값이다. 작업 스레드를 추가로 생성하는 설정은 아니다.

[런타임](../src/runtime.cpp)은 초기화 시 지원되는 구현을 비교한다. 실행마다 새 인스턴스를 만들고 `initialize()`를 마친 뒤 스레드 간에 공유한다. 같은 인스턴스에서 다시 호출하면 기존 계획을 반환한다. `manual`은 자동 측정을 건너뛰며 C ABI의 기본 커널과 일반 할당을 사용한다. `--inspect`는 환경 조회만 한다. 하드웨어 성능 카운터와 관리자 권한은 필요하지 않다. 캐시 적중률이나 레지스터 점유율은 측정하지 않는다.

- **수학 연산**은 연속된 8행 × 지정 열 수(1~4,096)의 양수 전방 채움으로 비교한다. 기존 일반 C++ 루프와 빌드 및 CPU가 함께 지원하는 AVX2 또는 NEON을 검사한다. 두 결과를 독립적인 참조값과 대조한다. ARMv7은 GCC hard-float의 함수별 NEON 타깃 또는 NEON 지원 빌드가 필요하다. SVE·SVE2·FMA·AVX-512는 탐지 정보다. 선택 결과는 `runtime.fill_forward`의 연속 열 경로에 적용한다. 다른 너비를 주로 사용한다면 해당 너비로 다시 보정한다. 기존 C 함수는 자체 선택 규칙을 유지한다.
- **로컬 프레임**은 `memory_budget`이 양수일 때 힙과 고정 풀을 비교한다. 요청 크기 `frame_bytes`는 1~65,536 B, 동시에 보유하는 `simultaneous`는 1~64개다. 64 B 단위로 올림한 크기 × 개수가 풀의 예약 본문이며 예산 이내여야 한다. 측정하는 묶음의 본문은 최대 1 MiB다. 런타임은 `try_frame`에서 지정한 최대 크기를 적용한다. 풀을 선택한 경우 모든 블록이 대여 중이면 `status::busy`를 반환한다. 고정 풀이 필수라면 명시적으로 `memory::Pool`을 생성한다.
- **스레드 왕복**은 Bulk의 `workload: thread`에서 로컬 프레임 비교를 대체한다. [전용 시험 Peer](../src/peer_calibration.cpp)가 최대 32건을 묶어 `prepare → ask → get`을 수행하고 응답과 반납 상태를 검증한다. `tune_affinity`를 켜고 CPU 상한이 2 이상이면 선택한 할당 방식에서 현재 허용 목록 상속과 마지막 허용 CPU 고정을 비교한다. 송신 스레드의 마스크는 유지한다. `apply`는 동일한 CPU 목록에서 `max_bytes == frame_bytes`인 스레드 Peer에 적용한다. 수동 CPU나 풀 설정이 있으면 모두 보존한다. 실제 서비스 핸들러, UDS·SHM·RDMA 전환 임계값, 네트워크 전송은 측정하지 않는다.

`memory_budget`은 한 런타임 또는 Peer의 풀 본문 상한이다. 기본값 0이면 풀을 비교하지 않는다. 일반 힙, 관리 정보, 스레드 스택, 통신 라이브러리, 보정 작업 공간에는 별도 여유가 필요하다. 수학 비교에서 행렬 3개의 본문은 최대 768 KiB다. 프레임 비교 중에는 두 구현이 각각 최대 1 MiB 본문을 보유할 수 있다. 활성 서비스의 큰 메모리 풀에 합산하기 전에 실제 메모리 사용량을 확인한다.

### 추가 풀 설정

`local_frame_pool: true`는 프레임 비교에서 생성 스레드 전용 풀을 후보로 쓴다. 양수인 프레임 예산과 단일 대여 스레드가 필요하다. `workload: thread`에서 `tune_requests: true`를 지정하면 프레임 비교 후 같은 설정에서 일반 요청 할당과 `simultaneous + 1`칸의 요청 풀을 비교한다. 선택된 요청 풀 예산은 칸당 256 B이고 프레임 예산과 별도다. 고정 CPU 비교에서도 앞선 선택을 유지한다. `apply`는 수동 설정을 덮어쓰지 않는다. 수동 큐 크기가 동시에 보유할 프레임 수보다 작으면 서로 맞지 않는 설정으로 거절한다. 두 옵션은 기본적으로 꺼져 있고 프로필 저장 키에 포함된다.

```bash
./build-peer/axon_profile --config runtime.example.yaml --thread --local-frame-pool --tune-requests --tune-affinity
```

## 판정과 저장

[측정 코드](../src/paired.hpp)는 각 구현을 한 번씩 예열한 뒤 20쌍을 실행 순서를 바꿔 가며 측정한다. 한 표본은 묶음 시간을 연산 수로 나눈 값이다. p95는 표본 20개의 정렬 순서에서 19번째다. 개별 요청의 p95와는 구분한다. 12쌍 이상에서 빠르면서 아래 조건도 충족해야 전환한다. 기준은 이번 구현에서 정한 보수적인 기본값이다. 판정이 모호하면 기존 커널, 일반 힙, CPU 목록 상속을 유지한다.

| 프로필 | 중앙값 조건 | p95 조건 |
|---|---:|---:|
| balanced | 5% 이상 단축 | 최대 5% 증가 |
| embedded | 5% 이상 단축 | 증가 없음 |
| latency | 최대 2% 증가 | 5% 이상 단축 |
| throughput | 5% 이상 단축 | 제한 없음 |

[프로필 캐시](../src/profile_cache.cpp)는 선택 사항이다. 사용자 소유의 전용 디렉터리를 미리 만들고 C++의 `cache_directory` 또는 CLI의 `--cache-dir`로 지정한다. 임시 파일을 같은 디렉터리에 쓰고 이름을 바꿔 게시한다. 빌드 식별자, CPU 기능과 허용 목록, 캐시, 보이는 메모리·CPU 한도, 커널 버전, 주요 힙 환경 변수, 프로필과 부하 설정을 대조한다. 저장한 측정값으로 현재 환경에서 선택 규칙을 다시 적용한다. 파일 손상 시 재측정한다. 쓰지 못하면 `unavailable`을 표시하고 메모리에 결정을 유지한다. 동일한 사양으로 보이는 VM의 호스트 교체, 서비스 부하나 온도 변화처럼 자동 식별하기 어려운 변화가 있으면 `--retune` 또는 새 인스턴스의 `retune = true`로 재측정한다. 실행 중 자동으로 전환하지 않는다.

## 초기 런타임 측정 결과 · 2026-12-25

전용 풀과 요청 풀 추가 전의 초기 런타임 표본이다. 이후 [요청 풀 비교](requests.ko.md)는 별도 실험이다. x86-64 KVM, 게스트 표시 Xeon E5-2696 v4, GCC 13.3 Release, Bulk 활성 구성에서 [예제](../runtime.example.yaml)의 embedded 설정으로 측정했다. 각 조건에서 새 프로세스로 강제 측정 10회, 직후 별도 프로세스로 저장값 재사용 10회를 실행했다. 30쌍 모두 저장값과 결정이 일치했다. 아래는 각 조건에서 10회 초기화 시간의 중앙값이다. 프로세스 시작과 YAML 읽기는 제외했다.

| 작업 | 허용 vCPU | 동시 개수 | 보정 및 저장 | 저장값 재사용 | 고정 풀 선택 | CPU 고정 선택 |
|---|---|---:|---:|---:|---:|---:|
| 로컬 프레임 | 18, 21 | 8 | 2.861 ms | 0.661 ms | 9/10 | 비교 안 함 |
| 스레드 왕복 | 18, 21 | 1 | 11.125 ms | 0.678 ms | 0/10 | 1/10 |
| 스레드 왕복 | 18 | 1 | 6.920 ms | 0.756 ms | 0/10 | 비교 안 함 |

로컬 조건의 10회별 중앙값을 다시 집계하면 8×256 수학 연산은 기본 C++ 1,989 ns, AVX2 1,466 ns였다. 기존 x86 C ABI도 이 환경에서 AVX2를 사용한다. 1 KiB 프레임 생성·부분 쓰기·검사·반납은 일반 힙 139.5 ns, 고정 풀 91 ns였다. 두 vCPU의 스레드 왕복은 각각 11.992 µs, 11.687 µs였다. 해당 조건에서 풀을 자동으로 켜지 않았다. 가상화된 공유 환경의 단기 표본이므로 재측정 시 선택이 달라질 수 있다.

### 재현 명령

AXON 루트에서 Bulk 의존성이 설치된 환경을 사용한다. vCPU 번호는 실행 환경에 맞게 지정한다. 아래 명령은 두 CPU를 허용한 스레드 시험이다. 로컬은 `--thread --tune-affinity --simultaneous 1`을 생략한다. 단일 CPU는 `taskset -c 18`로 변경한다.

```bash
cmake -S . -B build-peer -DCMAKE_BUILD_TYPE=Release -DAXON_WITH_BULK=ON -DAXON_WITH_MDNS=OFF
cmake --build build-peer --parallel 2
ctest --test-dir build-peer --output-on-failure
cache_dir=$(mktemp -d)
for i in {1..10}; do
    for mode in --retune ""; do
        taskset -c 18,21 ./build-peer/axon_profile --config runtime.example.yaml \
            --thread --tune-affinity --simultaneous 1 --cache-dir "$cache_dir" ${mode:+"$mode"}
    done
done
```

### 검증 범위

- x86-64 경량, QEMU ARMv7 Cortex-A7, QEMU AArch64 Cortex-A53, x86-64 ASan·UBSan 경량 구성은 각각 CTest 12개를 통과했다. Bulk는 20개를 통과하고 RDMA 장치 검사 하나를 건너뛰었다. mDNS·RDMA·PostgreSQL은 비활성화했다.
- QEMU x86 Nehalem·max에서 AVX2 노출과 차단, Cortex-A7에서 NEON 노출과 차단, AArch64에서 ASIMD 및 SVE·SVE2 인식을 확인했다. 에뮬레이션으로 실행 경로와 출력 일치를 검사했다. 라즈베리 파이 등 ARM 실물의 성능은 측정하지 않았다.
- [런타임 검사](../tests/runtime_test.cpp)는 임시 디렉터리에서 손상된 캐시, CPU·할당기 변경, 예산 초과를 검사한다. 별도로 인위적인 측정값을 넣어 어느 쪽이 빨라도 양쪽 실행 경로, 풀 고갈과 실제 Peer 설정 적용을 검증한다. 위의 성능 집계에는 이러한 테스트 값을 사용하지 않았다.
