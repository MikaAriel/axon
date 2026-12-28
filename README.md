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
  <strong>AXON</strong>은 Linux 보드와 서버에서 반복 작업을 실행하는 C++23 프레임워크입니다. 입력·출력 버퍼와 계산 계획을 한 번 준비하고, 제어 주기마다 입력값만 바꿔 같은 계획을 실행합니다. GPU, 네트워크와 DB 모듈은 필요한 기능만 빌드할 수 있습니다.
  Python에서는 NumPy 배열을 AXON에 넘겨 여러 행의 계산을 한 번의 호출로 처리할 수 있습니다.
</p>

<p align="center">
  <a href="#빠른-시작">빠른 시작</a> ·
  <a href="#python과-numpy-연동">Python</a> ·
  <a href="#라이브러리-구조">라이브러리 구조</a> ·
  <a href="#데이터베이스">데이터베이스</a> ·
  <a href="#빌드">빌드</a> ·
  <a href="#테스트한-하드웨어">테스트한 하드웨어</a> ·
  <a href="#프로파일">프로파일</a> ·
  <a href="#장비별-rt-프로파일-만들기">RT 프로파일 만들기</a>
</p>

<p align="center">
  <a href="#버퍼와-객체를-미리-확보하기"><img src="docs/assets/readme/memory.svg" width="23%" alt="Memory · 버퍼와 객체 풀"></a>
  <a href="docs/arrays.ko.md"><img src="docs/assets/readme/compute.svg" width="23%" alt="Compute · 통합 배열과 연산 그래프"></a>
  <a href="docs/rt-slots.ko.md"><img src="docs/assets/readme/realtime.svg" width="23%" alt="Realtime · 고정 슬롯과 CPU 격리"></a>
  <a href="#전송-경로"><img src="docs/assets/readme/transport.svg" width="23%" alt="Transport · 전송 경로"></a>
</p>

## 빠른 시작

Linux에서 CMake 3.20 이상과 C++23을 지원하는 컴파일러 및 표준 라이브러리를 사용합니다. AXON 저장소 루트에서 다음 명령을 실행하면 gRPC 없이 CPU용 SDK를 `build/sdk`에 설치하고 사용 가능한 CPU와 명령어를 표시합니다.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DAXON_WITH_BULK=OFF -DBUILD_TESTING=OFF -DCMAKE_INSTALL_LIBDIR=lib
cmake --build build --parallel 2
cmake --install build --prefix "$PWD/build/sdk"
./build/sdk/bin/axon_profile --inspect
mkdir -p build/example
```

`build/example/CMakeLists.txt`에 다음 내용을 저장해 SDK를 연결합니다.

```cmake
cmake_minimum_required(VERSION 3.20)
project(axon_demo LANGUAGES CXX)
find_package(axon CONFIG REQUIRED)
add_executable(axon_demo main.cpp)
target_link_libraries(axon_demo PRIVATE axon::axon)
```

`build/example/main.cpp`에 2×3 행렬과 벡터를 곱하는 코드를 저장합니다.

```cpp
#include <axon/axon.hpp>
#include <cstdio>

int main() {
    axon::Runtime runtime({.profile = axon::Profile::embedded, .numeric_only = true});
    runtime.initialize();

    const float a[]{1, 2, 3, 4, 5, 6}, x[]{1, 2, 3};
    float y[2]{};
    const axon::math::MatrixView<float> matrix{a, 2, 3};
    auto plan = runtime.prepare_gemv(matrix, x, y);
    if (plan.execute(matrix, x, y) != AXON_OK) return 1;
    std::printf("%g %g\n", y[0], y[1]);
}
```

저장소 루트에서 빌드하고 실행하면 `14 32`가 출력됩니다.

```bash
cmake -S build/example -B build/demo -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/sdk"
cmake --build build/demo --parallel 2
./build/demo/axon_demo
```

입력 행렬의 크기와 메모리 배치가 같으면 `plan`을 재사용할 수 있습니다. `numeric_only`를 켜면 정수 연산 보정과 oneTBB 초기화를 건너뜁니다. 병렬 배치가 필요하면 이 옵션을 빼세요.

## Python과 NumPy 연동

Python에서 작업 순서를 정하고 AXON의 CPython 확장 모듈로 NumPy 배열을 처리합니다. 예를 들어 센서 256개가 각각 보낸 값 3개에 같은 가중치를 적용할 때, 배열 전체를 한 번에 넘기면 Python에서 행별로 반복할 필요가 없습니다. AXON은 입력을 직접 읽고 지정한 출력 배열에 결과를 씁니다.

Linux에서 내장 CPU 커널을 사용하려면 AXON 소스 루트에서 [Python 패키지](docs/install-python.ko.md)를 설치합니다. CPython 3.10 이상, 개발 헤더와 C++23 컴파일러가 필요합니다. 설치 시 NumPy 2.x가 함께 설치됩니다.

```bash
python3 -m venv .venv
. .venv/bin/activate
CMAKE_BUILD_PARALLEL_LEVEL=2 python -m pip install .
```

CUDA나 외부 BLAS를 사용할 때는 [CMake 빌드](docs/python.ko.md#빌드와-설치)에서 필요한 모듈을 켜세요.

```python
import axon
import numpy as np

a = np.arange(1, 769, dtype=np.float32).reshape(256, 3)
x = np.empty(3, dtype=np.float32)
pool = axon.BufferPool(block_bytes=1024, slots=1)
out = pool.empty(256)
plan = axon.prepare_matmul(a, x, out=out)

for weights in ((1, 2, 3), (3, 2, 1)):
    x[:] = weights
    plan.execute()
    print(out[:2].tolist())  # [14.0, 32.0], [10.0, 28.0]
```

한 번 계산할 때는 `axon.matmul(a, x, out=out)`을 사용합니다. 반복할 때는 `prepare_matmul`이 연산 커널을 선택하고 배열을 보관합니다. 같은 배열의 값을 갱신하고 `execute()`를 호출하면 됩니다. 실제 경로는 `plan.provider`와 `plan.kernel`로 확인합니다.

여러 행렬을 3차원 배열로 묶어 처리할 수 있습니다. 아래 코드는 앞에서 만든 `out`을 FFT 입력으로 재사용합니다. `graph.execute()`는 두 계획의 버퍼를 먼저 확인하고 GIL을 한 번 해제한 뒤 순서대로 실행합니다.

```python
fft = axon.prepare_fft(out, op="rfft")
graph = axon.graph([plan, fft])
spectrum = graph.execute()
print(spectrum.shape)  # (129,)
```

이 API는 C 순서로 연속된 `float32` 또는 `float64` CPU 배열을 받습니다. 입력과 출력은 겹치지 않아야 합니다. 실행 중에는 입력을 변경하거나 출력을 읽고 쓰지 마세요. 풀 블록은 실행 계획과 모든 뷰가 참조를 놓으면 반환됩니다.

### 고정 행렬 재사용

같은 가중치를 반복해서 쓸 때는 `rt.constant(B)`로 현재 값을 복사합니다. 원본 `B`의 변경을 매번 반영하려면 `B`를 직접 넘기세요.

```python
import axon
import numpy as np

A = np.ones((128, 128), dtype=np.float64)
B = np.eye(128, dtype=A.dtype)

rt = axon.Runtime()
w = rt.constant(B)
plan = rt.prepare_matmul(A, w, expected_calls=10000)
result = plan.execute()
print(rt.last_selection)
```

`expected_calls`는 예상 호출 횟수입니다. `execute()`는 한 번 계산합니다. `rt.last_selection`에서 실행 경로와 선택 이유를 확인합니다.

`Runtime`의 기본 설정은 `policy="auto"`입니다. `"latency"`, `"throughput"`, `"realtime"`도 선택할 수 있습니다. `memory_limit="64MiB"`는 AXON이 관리하는 호스트 메모리의 상한입니다. `deadline_us=1000`을 지정하면 실행이 끝난 뒤 기한을 확인합니다. 기한에 도달하거나 넘기면 출력이 기록된 상태에서 `TimeoutError`가 발생합니다.

[자동 실행 설정](docs/automatic-runtime.ko.md) · [C++ 실행 정책](docs/runtime-policy.ko.md)

[신호 처리 예제](docs/python.ko.md#행렬곱에서-실수-fft로-연결하기)에서는 중간 배열과 스펙트럼을 풀에서 확보합니다. [센서 예제](docs/sensor.ko.md)는 실제 온도 값을 순서대로 읽고 주파수별 진폭을 계산합니다.

작은 행렬과 실시간 작업은 내장 커널을 사용합니다. 일반 CPU 계획에서 M·N·K가 모두 256 이상이고 20회 이상 반복하면 AVX2·FMA 환경에서 설치된 BLAS를 우선 시도합니다. 사용할 수 없으면 내장 커널로 실행합니다. `Runtime(calibrate=True)`로 공급자 비교를 요청할 수 있습니다. [CPU 계획과 작업 공간](docs/python.ko.md#작업-공간과-입력-수명)의 `rt.prepare_chain`은 중간 배열을 재사용합니다. [고정 메모리와 GPU 상주 배열](docs/python-device.ko.md)은 `rt.cuda`에서 만듭니다.

검토한 [Python 실행 정책](profiles/python/) 파일은 `AXON_PYTHON_PROFILE`로 지정합니다.

[사용법과 버퍼 수명](docs/python.ko.md) · [NumPy·ctypes 성능 비교 도구](tools/benchmark_python.py)

### 행렬곱 여러 개를 한 번에 준비하기

`prepare`는 왼쪽부터 실행하는 2차원 행렬곱을 하나의 계획으로 준비합니다. `constants=(1,)`은 두 번째 인수의 값을 복사해 둡니다. 생략하면 호출할 때 두 인수를 모두 전달합니다. 기본 장치는 CPU입니다. CUDA 빌드에서 `device="auto"`를 지정하면 예상 호출 횟수와 준비 예산에 따라 CPU와 GPU를 비교합니다. 반환 배열은 재사용하므로 결과를 따로 보관하려면 `out=`을 지정합니다.

```python
import axon
import numpy as np

X = np.ones((128, 128), dtype=np.float32)
W = np.eye(128, dtype=X.dtype)
rt = axon.Runtime(device="auto")
plan = rt.prepare(lambda x, w: (x @ w) @ w, X, W,
                  constants=(1,), expected_calls=1000)
result = plan(X)
print(plan.selection["device"])
```

## 라이브러리 구조

| 모듈 | 주요 API | 구현 기능 |
|---|---|---|
| [런타임](include/axon/runtime.hpp) | `Runtime`, `RuntimeResources` | CPU 명령어와 자원 한도 조회, 연산 커널 선택, 작업자와 메모리 예산 관리 |
| [메모리](include/axon/memory.hpp) | `Pool`, `Arena`, `Frame` | 크기별 블록 사전 할당, 객체와 프레임 재사용, 스레드 간 일괄 반환 |
| [수치 연산](include/axon/numeric.hpp) | `NumericPlan`, `NumericBatchPlan` | 행렬·벡터 곱과 행렬곱(자체 SIMD 커널, OpenBLAS, oneMKL), 실수·복소수 FFT와 역변환(자체 커널, oneMKL) |
| [배열과 그래프](docs/arrays.ko.md) | `ArrayContext`, `ArrayPlan` | CPU·CUDA 배열 관리, 고정 호스트 메모리와 GPU 메모리 할당, 연산 간 중간 버퍼 재사용 |
| [실시간 작업](docs/rt-slots.ko.md) | `PeriodicTimer`, `SlotWorker` | 주기 실행, 고정 슬롯으로 작업 제출과 완료 회수, CPU 고정과 메모리 잠금 |
| [로컬 통신](docs/local-pipeline.ko.md) | `LocalPeer`, `SlotHub` | 프로세스 내부 작업자와 메시지 큐, 프로세스 간 공유 메모리 슬롯 |
| [네트워크](include/axon/net.hpp) | `Peer`, `Server` | Unix 도메인 소켓, 공유 메모리, gRPC와 상호 TLS, mDNS 서비스 탐색, 선택적 RDMA 전송 |
| [데이터베이스](docs/database.ko.md) | `db::Pool`, `db::Statement`, `db::Worker` | 연결 풀, 트랜잭션, 준비문, 배치 쓰기, 커서와 고정 슬롯 작업자 |
| [C 인터페이스](include/axon/runtime.h) | `axon_runtime`, `axon_buffer_pool` | 런타임과 [메모리](include/axon/memory.h), [수치 연산](include/axon/numeric.h), [배열](include/axon/array.h)용 C API |

### 버퍼와 객체를 미리 확보하기

[`memory::Pool`](include/axon/memory/pool.hpp)의 크기 등급은 `{블록 크기(바이트), 초기 개수, 최대 개수}`로 지정합니다. `{1024, 8, 8}`은 1 KiB 블록 8개를 미리 확보하고, `{1024, 2, 8}`은 2개로 시작해 최대 8개까지 늘립니다. 8개가 모두 사용 중이면 `pool.try_acquire(1024)`는 `status::busy`를 반환합니다.

`embedded`는 실행 정책입니다. 런타임의 프레임 풀은 기본적으로 꺼져 있습니다. 1 KiB 블록 8개를 고정하려면 `./build/axon_profile --memory-budget 8192 --frame-bytes 1024 --simultaneous 8 --pool-policy required`를 사용합니다.

### 스레드별 풀과 요청 저장소

`Pool::local`은 생성 스레드에서 블록을 대여하고 다른 스레드에서 반환한 블록을 모아 회수합니다. 같은 풀의 프레임 여러 개는 `pool.release_frames(frames, 32)`로 일괄 반환합니다. [`Peer` 설정](bulk.example.yaml)에서 `frame_pool`은 프레임 저장소, `queue_slots`는 대기열 크기, `request_slots`는 응답을 기다리는 요청의 저장소를 정합니다.

본문 전체가 준비돼 있으면 `pool.copy_body(body)`로 풀 블록에 한 번만 복사합니다. 헤더와 본문이 분리돼 있으면 `peer.copy_body(prefix, body)`로 합칠 수 있습니다. 일부만 쓸 때는 `pool.try_frame(size, fill)`이 나머지 영역을 0으로 유지합니다.

### 배치 연산과 CPU·GPU 선택

자동 모드에서 oneTBB를 사용할 수 있으면 `Runtime::prepare_numeric_batch()`가 작업 수와 예상 유휴 시간에 맞춰 직렬 실행과 병렬 실행을 비교합니다. `run_numeric_batch()`는 보정용 대기 없이 준비한 계획을 실행합니다.

`batch_capacity`와 `batch_slots`로 [출력 중첩 검사 공간](docs/execution.ko.md)을 미리 확보할 수 있습니다. 연속된 출력 블록의 순서가 섞인 경우 비트맵을 사용하고, 간격이 불규칙하면 주소 인덱스를 정렬해 검사합니다.

`runtime.arrays()`는 기본적으로 입력이 있는 장치에서 연산합니다. `ArrayContext::tune()`으로 호스트 입력의 CPU·CUDA 실행 비용을 전송과 동기화까지 포함해 비교할 수 있습니다. `copy_never`를 켜면 AXON이 복사해야 하는 계획을 거부합니다.

[C++의 `TuningCosts`](docs/tuning-costs.ko.md) 또는 [Python의 `tuning_costs`](docs/benchmark-python-total.ko.md)로 준비·전송·재배치 비용을 알려주면 예상 호출 횟수 안에 비용을 회수할 수 있을 때만 새 후보를 탐색합니다.

[Python CUDA 실행 계획](docs/gpu-policy.ko.md)은 고정 가중치 배치의 전송 버퍼를 미리 확보하고, 장치에 상주하는 선형 연산의 전치와 열별 bias를 처리합니다. [GPU 프로파일 설치와 복원](docs/gpu-admission.ko.md)에서는 장치와 빌드별로 검증한 실행 규칙을 관리합니다.

### 데이터베이스

필요한 드라이버를 빌드에 포함하면 `axon::db`를 사용할 수 있습니다. `db::Pool` 하나에 드라이버와 저장소를 하나씩 지정합니다. 연결 대여, `:name` 매개변수 바인딩, 트랜잭션과 배치 쓰기는 공통 API를 사용하며 SQL 문법은 각 DB를 따릅니다.

- [`db::query_array()`](include/axon/db/array.hpp)는 조회 결과를 풀 블록에 채우고 같은 메모리를 읽기 전용 FP64 배열로 제공합니다. 사용 가능한 블록이 없으면 행을 읽기 전에 `status::busy`를 반환합니다.
- [`db::Worker`](include/axon/db/worker.hpp)는 전용 스레드에서 쓰기를 처리합니다. 주기 작업에서는 `try_submit()`으로 고정 슬롯에 제출하고 `try_take()`로 커밋 결과를 확인합니다.

### 전송 경로

- mDNS 서비스 유형의 기본값은 `_axon-bulk._tcp.local.`입니다. 기존 배포와 연동하려면 양쪽의 `discovery.service`에 같은 서비스 유형을 지정합니다.
- `Runtime::network_config()`는 독립 요청 수와 자원 한도에 맞춰 채널 수를 정합니다. `Peer::ask_ordered()`는 같은 키의 요청을 같은 채널로 보내 순서를 유지합니다.
- mDNS에서 서비스 대상이나 프로토콜 호환성이 바뀌면 기존 후보를 철회하고 다시 탐색합니다. 이미 전송한 요청은 원래 연결에서 처리합니다.
- `rdma_pool`은 수신 서버에 고정 개수의 블록을 예약합니다. RDMA 본문은 평문으로 전송하므로 신뢰할 수 있는 격리망에서 사용합니다.

## 빌드

독립 빌드에서는 기본 Bulk 구성과 경량 구성 모두 [CMake SDK](docs/packaging.ko.md)를 설치할 수 있습니다. `cmake --install build --component sdk --prefix "$PWD/build/sdk"`로 SDK만 설치합니다. 소스를 직접 포함하려면 애플리케이션의 `axon/`에 저장소를 두고 위 예제의 `find_package`를 다음 두 줄로 바꿉니다. [통합 헤더](include/axon/axon.hpp)는 활성화한 모듈을 포함합니다.

```cmake
set(AXON_WITH_BULK OFF)
add_subdirectory(axon)
```

| CMake 옵션 | 기본값 | 기능 |
|---|---|---|
| `AXON_CPU_TARGET` | `PORTABLE` | 여러 장비에 배포할 기본 명령어 집합. 대상 장비에서 직접 빌드할 때만 `NATIVE` 선택 가능 |
| `AXON_WITH_RUNTIME_C` | `ON` | C 런타임과 배열 브리지. `axon::runtime_c`를 별도로 링크 |
| `AXON_WITH_PYTHON` | `OFF` | CPython 확장 모듈과 NumPy 버퍼 연동 |
| `AXON_WITH_TBB`, `AXON_WITH_OPENBLAS`, `AXON_WITH_ONEMKL` | `AUTO` | 사용 가능한 배치 병렬화·수치 연산 모듈 탐색 |
| `AXON_WITH_ARMV6_TILES` | `OFF` | ARMv6 전용 연속 정방 행렬곱 타일 커널 (16³, 32³, 64³) |
| `AXON_WITH_AVX512` | `ON` | x86-64의 AVX-512F 행렬곱 커널과 보정 후보 포함 |
| `AXON_WITH_CUDA` | `OFF` | [CUDA 드라이버, cuBLAS, cuFFT](docs/cuda-engine.ko.md) |
| `AXON_WITH_CUDA_OPS` | `OFF` | CUDA 빌드에서 NVRTC로 [행 연산과 배치 행렬곱 18종](include/axon/abi/operators.h)을 컴파일 |
| `AXON_WITH_LOCAL`, `AXON_WITH_SHM_SLOTS` | `OFF` | 로컬 작업자와 공유 슬롯을 개별 활성화. 공유 슬롯은 `axon::shm_slots`를 별도로 링크 |
| `AXON_WITH_BULK` | `ON` | gRPC, Protobuf, yaml-cpp 기반 통신과 [런타임 YAML](runtime.example.yaml) |
| `AXON_WITH_MDNS` | 환경에 따라 결정 | Bulk에서 `avahi-core`를 찾으면 기본 활성화 |
| `AXON_WITH_RDMA` | `OFF` | Bulk에서 rdma-core의 rsockets 사용 |
| `AXON_WITH_DB` | `OFF` | 사용자 정의 드라이버용 공통 DB 모듈 |
| `AXON_WITH_POSTGRESQL`, `AXON_WITH_SQLITE` | `OFF` | PostgreSQL과 SQLite 드라이버를 각각 활성화 |
| `AXON_WITH_MYSQL`, `AXON_WITH_DUCKDB`, `AXON_WITH_ODBC`, `AXON_WITH_ADBC` | `OFF` | MySQL·MariaDB, DuckDB, ODBC, Arrow ADBC 연동 |

OpenBLAS 모듈에는 전용 PIC 정적 라이브러리 `libaxon_ob_openblas.a`가 필요합니다. oneMKL은 Linux x86-64에서 지원합니다. [수치 연산 모듈 설정](cmake/NumericProviders.cmake)에서 탐색 조건을 확인할 수 있습니다.

C에서는 `AXON_RUNTIME_OPTIONS_INIT`으로 옵션을 초기화하고 `axon_runtime_create`와 `axon_runtime_destroy`를 사용합니다. 기존 버전별 [ABI 심볼](include/axon/abi/runtime.h)도 유지합니다.

## 테스트한 하드웨어

| 하드웨어 | 실행 환경 | 확인한 기능 |
|---|---|---|
| [Raspberry Pi Zero W Rev 1.1](benchmarks/devices/INDEX.md) | ARMv6 · Raspberry Pi OS 13 | 고정 풀, 로컬 작업자, 행렬곱, Python RFFT와 온도 센서 |
| [Intel Xeon E5-2696 v4](benchmarks/runtime.ko.md) | KVM 게스트 · x86-64 Linux | 프레임 풀, 스레드 간 통신, 보정 캐시 재사용 |
| [Intel Xeon E5-2696 v4](benchmarks/rt-scaling/INDEX.md) | KVM 게스트 · Debian 13 PREEMPT_RT | 작업자 1~4개로 1ms 주기 행렬·벡터 곱과 행렬곱 실행 |
| [Intel Xeon w3-2423](benchmarks/performance-20261227/xeon/counter-summary.csv) | Linux · x86-64 | AVX2·AVX-512, CPU와 L1D 카운터 |
| [NVIDIA DGX Spark · GB10](benchmarks/execution/dgx-spark-gb10/) | Linux · AArch64 · CUDA | NEON, NumPy 연동, CUDA 그래프 |
| [NVIDIA Tesla V100-SXM2-16GB](benchmarks/execution/xeon-e5-2696-v4-kvm-v100/) | Linux · CUDA 12.6 | 고정 호스트 메모리, GPU 상주 배열, cuBLAS, 그래프 재생 |
| [NVIDIA GeForce RTX 2080 Ti](benchmarks/execution/xeon-e5-2696-v4-kvm-2080ti/) | KVM · Linux · CUDA | Python 장치 배열, 전송과 그래프 실행 |
| [NVIDIA RTX A4000 × 2 · RTX PRO 4000 Blackwell](benchmarks/python-fleet-20261227/) | Linux · CUDA | GPU별 Python 연결, 버퍼 재사용과 그래프 실행 |

[QEMU 기능 시험](benchmarks/runtime.ko.md)에서는 Arm Cortex-A7·Cortex-A53과 x86 `Nehalem`·`max` 모델로 명령어 감지와 실행 경로 선택을 확인했습니다. 실물 장치의 성능은 별도로 측정해야 합니다.

## 프로파일

| 종류 | 용도 | 설정 또는 저장 위치 |
|---|---|---|
| 실행 프로파일 | 런타임의 구현 선택 기준 지정 | `RuntimeOptions.profile` 또는 [`runtime.profile`](runtime.example.yaml) |
| 보정 캐시 | 같은 장비와 작업 조건에서 CPU 보정값 재사용 | `<cache-dir>/axon-<키 체크섬>.profile` |
| [DB 보정 캐시](docs/database.ko.md) | SQLite·PostgreSQL 배치 크기와 PostgreSQL 파이프라인 선택 | `<cache-dir>/axon-db-<key>.profile` |
| [장치](docs/device-profiles.ko.md) | 행렬 크기별 직접 실행, 고정 풀과 작업자 비교 | `benchmarks/devices/<target>/<UTC>.json` |
| [앱 워크로드](docs/adaptive-workload.ko.md) | 명시한 실행 계획을 계측하고 독립 검증 후 다음 준비 시 적용 | `<private-dir>/<workload-key>.json` |
| [Python](docs/python.ko.md#python-프로파일) | 배열 형상과 호출 횟수별 실행 경로 기록 | `benchmarks/python/<target>/<UTC>.json` |
| [CPU 패널](benchmarks/panels/) | 고정 행렬의 타일 크기, 행 간격, 선행 읽기 후보 비교 | `benchmarks/panels/<target>/<YYYYMMDD>-<fingerprint>.json` |
| [CUDA 그래프](benchmarks/execution/) | 노드별 대기, 연결 실행, 재생 비교 | `benchmarks/execution/<target>/<UTC>.json` |
| 장비별 RT 프로파일 | Linux PREEMPT_RT에서 작업자 수에 따른 주기 실행 특성 기록 | `benchmarks/rt-scaling/<target>/<UTC 시각>.json` |

[장치별 프로파일 목록](benchmarks/PROFILES.md)에서 원본 JSON을 확인할 수 있습니다. 측정 파일은 실행 설정을 바꾸지 않습니다. 여러 부팅에서 검증한 설정은 [장치](profiles/devices/), [CPU 패널](profiles/panels/), [Python](profiles/python/), [CUDA 그래프](profiles/execution/)별로 관리합니다.

SDK와 wheel은 측정 자료를 포함하지 않습니다. [별도 자료 ZIP 만들기와 검증](docs/benchmark-archive.ko.md)을 참고하세요.

```bash
python3 tools/profile_catalog.py
python3 tools/profile_catalog.py --kind panel --json
python3 tools/profile_catalog.py --kind device --target raspberry-pi-zero-w --json
```

### 장치 프로파일 만들기

`target`은 보드와 OS를 구별할 이름으로 바꾸세요. `--raw`는 각 요청의 시간을 함께 저장합니다. ARMv6 전용 빌드에서는 `-DAXON_WITH_ARMV6_TILES=ON`을 추가할 수 있습니다.

```bash
cmake -S . -B build-board -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_LOCAL=ON
cmake --build build-board --target axon_profile axon_device_bench --parallel 2
target=board-a
root=benchmarks/devices
file="$root/$target/$(date -u +%Y%m%dT%H%M%SZ).json"
python3 tools/device_profile.py run build-board "$file" --target "$target" \
  --side 32 --precision 32 --modes direct fixed worker --depths 1 4 --queues 1 8 --raw
python3 tools/device_profile.py check "$file"
python3 tools/device_profile.py index "$root"
python3 tools/profile_catalog.py --write-index
python3 tools/profile_catalog.py --check-index
```

### 실행 환경에 맞춰 자동 설정하기

`Runtime::initialize()`는 허용된 CPU, 명령어, 메모리 한도와 작업 설정을 읽어 실행 계획을 만듭니다. [`axon_profile`](tools/profile.cpp)의 `--profile`과 C++의 `axon::Profile`은 같은 이름을 사용합니다.

| 값 | 선택 기준 |
|---|---|
| `balanced` | 기본값. 실행 시간의 중앙값과 95백분위수를 함께 고려합니다. |
| `embedded` | 실행 시간의 중앙값이 줄고 95백분위수가 늘지 않는 구현을 선호합니다. |
| `latency` | 오래 걸리는 호출의 지연을 줄이는 데 우선순위를 둡니다. |
| `throughput` | 반복 작업의 처리량을 우선하며 독립 작업의 병렬 실행을 허용합니다. |

### 보정 캐시 만들기

`--inspect`는 장비 정보만 표시합니다. 아래 명령은 64×256 행렬·벡터 곱과 1,024점 실수 FFT에 사용할 커널을 보정합니다. 캐시 디렉터리는 실행 사용자만 접근할 수 있어야 합니다.

```bash
cache_dir="$HOME/.cache/axon"
mkdir -p -m 700 "$cache_dir"
./build/axon_profile --profile embedded --cache-dir "$cache_dir" \
  --tune-kernels --numeric matmul,f32,auto,64,1,256 --numeric rfft,f32,auto,1024
```

처음 저장하면 `cache=written`이 표시됩니다. 같은 빌드와 장비, 작업 설정으로 다시 실행해 캐시를 읽으면 `cache=hit`가 표시됩니다. `--retune`은 보정값을 다시 만들고, `--cache-only`는 캐시가 없을 때 보정을 생략합니다.

C++에서는 초기화 전에 `RuntimeOptions.cache_directory`에 경로를 지정합니다. 비워 두면 파일을 저장하지 않습니다.

### DB 보정 캐시 만들기

SQLite 3.37 이상의 개발 파일이 있으면 [`axon_db_profile`](tools/db_profile.cpp)로 임시 파일에서 배치 크기를 비교할 수 있습니다. 도구는 결과를 JSON으로 출력하고 임시 DB를 삭제합니다.

```bash
cmake -S . -B build-sqlite -DCMAKE_BUILD_TYPE=Release \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_SQLITE=ON -DBUILD_TESTING=OFF
cmake --build build-sqlite --parallel 2 --target axon_db_profile
cache_dir="$HOME/.cache/axon"
mkdir -p -m 700 "$cache_dir"
./build-sqlite/axon_db_profile --driver sqlite --profile embedded --cache-dir "$cache_dir"
```

애플리케이션 초기화 시 같은 조건의 키로 [`load_batch_profile()`과 `configure_batch()`](include/axon/db/profile.hpp)를 호출합니다. PostgreSQL 파이프라인 한도는 `configure_batch()`가 설정합니다. 애플리케이션은 권장 행 수 `rows`를 기준으로 쓰기를 묶습니다. `rows=0`이면 조건에 맞는 후보가 없습니다. [PostgreSQL 프로파일 생성 방법](docs/database.ko.md#db-프로파일-만들기)

### 장비별 RT 프로파일 만들기

[`tools/rt_scaling.py`](tools/rt_scaling.py)는 1ms마다 행렬·벡터 곱을 실행하는 작업자 수를 바꿔 가며 지연 시간, 기한 누락 횟수와 CPU 사용률을 기록합니다. 장비 정보, 커널 버전과 CPU 배치도 JSON에 함께 저장합니다. 이 파일은 장비별 기록용이며 런타임에서 자동으로 읽지 않습니다.

대상 장비에 Python 3, PREEMPT_RT 커널, `SCHED_FIFO` 설정 권한과 메모리 잠금 권한이 필요합니다. 위 빌드에 주기 실행 도구를 추가하고 `axon_rt_profile`의 `allowed_cpus`에서 사용할 논리 CPU 번호를 확인합니다.

```bash
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build --parallel 2 --target axon_periodic_bench axon_rt_profile axon_profile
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
python3 tools/profile_catalog.py --write-index
```

새 장비의 디렉터리는 자동으로 생성됩니다. 같은 장비에서 다시 수집할 때는 새 UTC 시각으로 파일을 추가합니다. Git에는 생성한 JSON과 갱신된 [`INDEX.md`](benchmarks/rt-scaling/INDEX.md)를 함께 등록합니다.
