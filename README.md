<h1 align="center">
  <img src="docs/assets/readme/axon.jpg" width="100%" alt="AXON · 메모리 관리, 수치 연산과 데이터 전송">
</h1>

<p align="center">
  <strong>한국어</strong> · <a href="README.en.md">English</a> · <a href="README.ja.md">日本語</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="#빌드"><img src="docs/assets/readme/cpp.svg" alt="C++23 빌드"></a>
  <a href="docs/embedded-runtime.ko.md"><img src="docs/assets/readme/linux.svg" alt="Linux 설치와 메모리 예산"></a>
  <a href="docs/numeric-kernels.ko.md"><img src="docs/assets/readme/cpu.svg" alt="ARM과 x86 수치 커널"></a>
  <a href="include/axon/numeric.hpp"><img src="docs/assets/readme/blas.svg" alt="BLAS와 FFT"></a>
  <a href="docs/cuda-engine.ko.md"><img src="docs/assets/readme/cuda.svg" alt="CUDA 빌드"></a>
  <a href="include/axon/net.hpp"><img src="docs/assets/readme/grpc.svg" alt="gRPC와 공유 메모리"></a>
</p>

<p align="center">
  <strong>AXON</strong>은 Linux에서 메모리 풀, CPU·GPU 수치 연산, 실시간 작업과 프로세스 간 통신을 제공하는 C++23 프레임워크입니다.
</p>

<p align="center">
  <a href="#라이브러리-구조">라이브러리 구조</a> ·
  <a href="#빌드">빌드</a> ·
  <a href="#프로파일">프로파일</a> ·
  <a href="#보정-캐시-만들기">보정 캐시 만들기</a> ·
  <a href="#장비별-rt-프로파일-만들기">RT 프로파일 만들기</a>
</p>

<p align="center">
  <a href="#버퍼와-객체를-미리-확보하기"><img src="docs/assets/readme/memory.svg" width="23%" alt="Memory · 버퍼와 객체 풀"></a>
  <a href="docs/arrays.ko.md"><img src="docs/assets/readme/compute.svg" width="23%" alt="Compute · 통합 배열과 연산 그래프"></a>
  <a href="docs/rt-slots.ko.md"><img src="docs/assets/readme/realtime.svg" width="23%" alt="Realtime · 고정 슬롯과 CPU 격리"></a>
  <a href="#전송-경로"><img src="docs/assets/readme/transport.svg" width="23%" alt="Transport · 전송 경로"></a>
</p>

## 라이브러리 구조

| 모듈 | 주요 API | 구현 기능 |
|---|---|---|
| [런타임](include/axon/runtime.hpp) | `Runtime`, `RuntimeResources` | CPU 명령어와 자원 한도 조회, 연산 커널 선택, 작업자와 메모리 예산 관리 |
| [메모리](include/axon/memory.hpp) | `Pool`, `Arena`, `Frame` | 크기별 블록 사전 할당, 객체와 프레임 재사용, 스레드 간 일괄 반환 |
| [수치 연산](include/axon/numeric.hpp) | `NumericPlan` | 행렬·벡터 곱과 행렬곱(자체 SIMD 커널, OpenBLAS, oneMKL), 실수·복소수 FFT와 역변환(자체 커널, oneMKL) |
| [배열과 그래프](docs/arrays.ko.md) | `ArrayContext`, `ArrayPlan` | CPU·CUDA 배열 관리, 고정 호스트 메모리와 GPU 메모리 할당, 연산 간 중간 버퍼 재사용 |
| [실시간 작업](docs/rt-slots.ko.md) | `PeriodicTimer`, `SlotWorker` | 주기 실행, 고정 슬롯으로 작업 제출과 완료 회수, CPU 고정과 메모리 잠금 |
| [로컬 통신](docs/local-pipeline.ko.md) | `LocalPeer`, `SlotHub` | 프로세스 내부 작업자와 메시지 큐, 프로세스 간 공유 메모리 슬롯 |
| [네트워크](include/axon/net.hpp) | `Peer`, `Server` | Unix 도메인 소켓, 공유 메모리, gRPC와 상호 TLS, mDNS 서비스 탐색, 선택적 RDMA 전송 |
| [데이터베이스](docs/database.ko.md) | `db::Pool`, `db::Statement`, `db::Worker` | 연결 풀, 트랜잭션, 준비문, 배치 쓰기, 커서와 고정 슬롯 작업자 |
| [C 인터페이스](include/axon/runtime.h) | `axon_runtime`, `axon_buffer_pool` | 런타임과 [메모리](include/axon/memory.h), [수치 연산](include/axon/numeric.h), [배열](include/axon/array.h)용 C API |

### 버퍼와 객체를 미리 확보하기

[`memory::Pool`](include/axon/memory/pool.hpp)의 크기 등급은 `{블록 크기(바이트), 초기 개수, 최대 개수}`로 지정합니다. `{1024, 8, 8}`은 1 KiB 블록 8개를 미리 확보하고, `{1024, 2, 8}`은 2개로 시작해 최대 8개까지 늘립니다. 8개가 모두 사용 중이면 `pool.try_acquire(1024)`는 `status::busy`를 반환합니다.

### 스레드별 풀과 요청 저장소

`Pool::local`은 생성 스레드에서 블록을 대여하고 다른 스레드에서 반환한 블록을 모아 회수합니다. 같은 풀의 프레임 여러 개는 `pool.release_frames(frames, 32)`로 일괄 반환합니다. [`Peer` 설정](bulk.example.yaml)에서 `frame_pool`은 프레임 저장소, `queue_slots`는 대기열 크기, `request_slots`는 응답을 기다리는 요청의 저장소를 정합니다.

### 전송 경로

- mDNS 서비스 유형의 기본값은 `_axon-bulk._tcp.local.`입니다. 기존 배포와 연동하려면 양쪽의 `discovery.service`에 같은 서비스 유형을 지정합니다.
- `Runtime::network_config()`는 독립 요청 수와 자원 한도에 맞춰 채널 수를 정합니다. `Peer::ask_ordered()`는 같은 키의 요청을 같은 채널로 보내 순서를 유지합니다.
- mDNS에서 서비스 대상이나 프로토콜 호환성이 바뀌면 기존 후보를 철회하고 다시 탐색합니다. 이미 전송한 요청은 원래 연결에서 처리합니다.
- `rdma_pool`은 수신 서버에 고정 개수의 블록을 예약합니다. RDMA 본문은 평문으로 전송하므로 신뢰할 수 있는 격리망에서 사용합니다.

## 빌드

Linux에서 CMake 3.20 이상과 C++23 컴파일러를 사용합니다. 다음 명령은 AXON 저장소 루트에서 CPU 런타임과 프로파일 도구를 빌드합니다.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DAXON_WITH_BULK=OFF -DBUILD_TESTING=ON
cmake --build build --parallel 2 --target axon_profile axon_rt_profile
```

애플리케이션의 `axon/` 디렉터리에 AXON을 두고 [통합 헤더](include/axon/axon.hpp) `<axon/axon.hpp>`를 포함합니다. 상위 프로젝트의 `CMakeLists.txt`에서 서비스 타깃에 연결합니다.

```cmake
set(AXON_WITH_BULK OFF)
add_subdirectory(axon)
target_link_libraries(my_service PRIVATE axon::axon)
```

| CMake 옵션 | 기본값 | 기능 |
|---|---|---|
| `AXON_WITH_TBB`, `AXON_WITH_OPENBLAS`, `AXON_WITH_ONEMKL` | `AUTO` | 사용 가능한 배치 병렬화·수치 연산 모듈 탐색 |
| `AXON_WITH_CUDA` | `OFF` | [CUDA 드라이버, cuBLAS, cuFFT](docs/cuda-engine.ko.md) |
| `AXON_WITH_LOCAL`, `AXON_WITH_SHM_SLOTS` | `OFF` | 로컬 작업자와 공유 슬롯을 각각 활성화 |
| `AXON_WITH_BULK` | `ON` | gRPC, Protobuf, yaml-cpp 기반 통신과 [런타임 YAML](runtime.example.yaml) |
| `AXON_WITH_RDMA` | `OFF` | Bulk에서 rdma-core의 rsockets 사용 |
| `AXON_WITH_DB` | `OFF` | 사용자 정의 드라이버용 공통 DB 모듈 |
| `AXON_WITH_POSTGRESQL`, `AXON_WITH_SQLITE` | `OFF` | PostgreSQL과 SQLite 드라이버를 각각 활성화 |
| `AXON_WITH_MYSQL`, `AXON_WITH_DUCKDB`, `AXON_WITH_ODBC`, `AXON_WITH_ADBC` | `OFF` | MySQL·MariaDB, DuckDB, ODBC, Arrow ADBC 연동 |

## 프로파일

| 종류 | 용도 | 설정 또는 저장 위치 |
|---|---|---|
| 실행 프로파일 | 런타임의 구현 선택 기준 지정 | `RuntimeOptions.profile` 또는 [`runtime.profile`](runtime.example.yaml) |
| 보정 캐시 | 같은 장비와 작업 조건에서 CPU 보정값 재사용 | `<cache-dir>/axon-<키 체크섬>.profile` |
| [DB 보정 캐시](docs/database.ko.md) | SQLite·PostgreSQL의 배치 크기와 파이프라인 선택 | `<cache-dir>/axon-db-<key>.profile` |
| 장비별 RT 프로파일 | Linux PREEMPT_RT에서 작업자 수에 따른 주기 실행 특성 기록 | `benchmarks/rt-scaling/<target>/<UTC 시각>.json` |

### 실행 환경에 맞춰 자동 설정하기

`Runtime::initialize()`는 허용된 CPU, 명령어, 메모리 한도와 작업 설정을 읽어 실행 계획을 만듭니다. [`axon_profile`](tools/profile.cpp)의 `--profile`과 C++의 `axon::Profile`은 같은 이름을 사용합니다.

| 값 | 선택 기준 |
|---|---|
| `balanced` | 기본값. 실행 시간의 중앙값과 95백분위수를 함께 고려합니다. |
| `embedded` | 실행 시간의 중앙값이 줄고 95백분위수가 늘지 않는 구현을 선호합니다. |
| `latency` | 오래 걸리는 호출의 지연을 줄이는 데 우선순위를 둡니다. |
| `throughput` | 반복 작업의 처리량을 우선하며 독립 작업의 병렬 실행을 허용합니다. |

### 보정 캐시 만들기

`--inspect`는 허용 CPU 목록, 명령어, 캐시 크기와 NUMA 구성을 표준 출력에 표시합니다. 보정값을 저장하려면 전용 디렉터리를 만들고 `--cache-dir`로 지정합니다.

```bash
./build/axon_profile --inspect
cache_dir="$HOME/.cache/axon"
mkdir -p -m 700 "$cache_dir"
./build/axon_profile --profile embedded --cache-dir "$cache_dir"
```

처음 저장하면 `cache=written`이 표시됩니다. 같은 빌드와 장비, 작업 설정으로 다시 실행해 캐시를 읽으면 `cache=hit`가 표시됩니다. `--retune`은 보정값을 다시 만들고, `--cache-only`는 캐시가 없을 때 보정을 생략합니다.

아래 C++ 예제는 첫 번째 인수로 받은 경로를 `RuntimeOptions.cache_directory`에 지정합니다. 경로를 설정하지 않으면 런타임은 보정값을 파일에 저장하지 않습니다.

```cpp
#include <axon/axon.hpp>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    axon::Runtime runtime({
        .profile = axon::Profile::embedded,
        .cache_directory = argv[1]
    });
    runtime.initialize();
}
```

### 장비별 RT 프로파일 만들기

[`tools/rt_scaling.py`](tools/rt_scaling.py)는 1ms마다 행렬·벡터 곱을 실행하는 작업자 수를 바꿔 가며 지연 시간, 기한 누락 횟수와 CPU 사용률을 기록합니다. 장비 정보, 커널 버전과 CPU 배치도 JSON에 함께 저장합니다. 이 파일은 장비별 기록용이며 런타임에서 자동으로 읽지 않습니다.

대상 장비에 Python 3, PREEMPT_RT 커널, `SCHED_FIFO` 설정 권한과 메모리 잠금 권한이 필요합니다. 위 빌드에 주기 실행 도구를 추가하고 `axon_rt_profile`의 `allowed_cpus`에서 사용할 논리 CPU 번호를 확인합니다.

```bash
cmake --build build --parallel 2 --target axon_periodic_bench
./build/axon_rt_profile
```

`target`은 장비와 OS를 구분하는 1~80자 이름입니다. 영문 소문자나 숫자로 시작하고 이후에는 하이픈도 쓸 수 있습니다. 기본적으로 작업자 1개부터 `--cpus`에 나열한 논리 CPU 수까지 각 구성을 기록합니다. 특정 작업자 수만 기록하려면 `--counts 1,2,4`처럼 지정합니다.

```bash
target=pi5-debian-rt
root=benchmarks/rt-scaling
file="$root/$target/$(date -u +%Y%m%dT%H%M%SZ).json"
python3 tools/rt_scaling.py run build "$file" --target "$target" --cpus 0,1,2,3
python3 tools/rt_scaling.py check "$file"
python3 tools/rt_scaling.py index "$root"
```

새 장비의 디렉터리는 자동으로 생성됩니다. 같은 장비에서 다시 수집할 때는 새 UTC 시각으로 파일을 추가합니다. Git에는 생성한 JSON과 갱신된 [`INDEX.md`](benchmarks/rt-scaling/INDEX.md)를 함께 등록합니다.
