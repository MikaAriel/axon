<h1 align="center">
  <img src="docs/assets/readme/axon.jpg" width="100%" alt="AXON · 메모리 관리, 수치 연산과 데이터 전송">
</h1>

<p align="center">
  <a href="#빠른-시작"><img src="docs/assets/readme/cpp.svg" alt="C++23 빠른 시작"></a>
  <a href="docs/embedded-runtime.ko.md"><img src="docs/assets/readme/linux.svg" alt="Linux 설치와 메모리 예산"></a>
  <a href="docs/numeric-kernels.ko.md"><img src="docs/assets/readme/cpu.svg" alt="ARM과 x86 수치 커널"></a>
  <a href="benchmarks/providers.ko.md"><img src="docs/assets/readme/blas.svg" alt="BLAS와 FFT 공급자"></a>
  <a href="docs/cuda-engine.ko.md"><img src="docs/assets/readme/cuda.svg" alt="CUDA 선택 빌드"></a>
  <a href="docs/local-pipeline.ko.md"><img src="docs/assets/readme/grpc.svg" alt="gRPC와 공유 메모리"></a>
</p>

<p align="center">
  <strong>AXON</strong>은 Linux에서 메모리 풀, CPU·GPU 연산과 프로세스 간 통신을 함께 쓰는 C++23 프레임워크입니다.<br>
  라즈베리 파이의 센서 처리부터 GPU 서버의 행렬 연산까지, 버퍼와 실행 계획을 미리 준비해 반복해서 사용합니다.
</p>

<p align="center">
  <a href="#빠른-시작"><strong>빠른 시작</strong></a> ·
  <a href="#라이브러리-구조"><strong>구조</strong></a> ·
  <a href="#애플리케이션에서-사용하기">API</a> ·
  <a href="#라즈베리-파이와-소형-linux-보드">소형&nbsp;보드</a> ·
  <a href="#실행-환경에-맞춰-자동-설정하기">자동&nbsp;설정</a> ·
  <a href="#연산과-전송량">전송량</a> ·
  <a href="#전체-빌드와-검증">전체&nbsp;빌드</a> ·
  <a href="#문서-안내">문서</a>
</p>

<p align="center">
  <a href="#버퍼와-객체를-미리-확보하기"><img src="docs/assets/readme/memory.svg" width="23%" alt="Memory · 버퍼와 객체 풀"></a>
  <a href="docs/arrays.ko.md"><img src="docs/assets/readme/compute.svg" width="23%" alt="Compute · 통합 배열과 연산 그래프"></a>
  <a href="docs/rt-slots.ko.md"><img src="docs/assets/readme/realtime.svg" width="23%" alt="Realtime · 고정 슬롯과 CPU 격리"></a>
  <a href="#같은-호출부로-보내기"><img src="docs/assets/readme/transport.svg" width="23%" alt="Transport · 스레드에서 원격 서비스까지"></a>
</p>

## 빠른 시작

Linux에서 CMake 3.20 이상과 C++23 컴파일러를 준비합니다. 저장소 루트에서 아래 명령을 실행하면 gRPC와 CUDA 없이 CPU 환경을 조회하고, 행렬·벡터 곱과 실수 FFT를 시험할 수 있습니다.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_CUDA=OFF -DBUILD_TESTING=ON
cmake --build build --target axon_profile axon_array_test axon_array_bench --parallel 3
ctest --test-dir build -R '^array$' --output-on-failure
./build/axon_profile --inspect
./build/axon_array_bench cpu 10
```

`axon_profile`에서 허용된 CPU와 명령어를 확인합니다. 마지막 명령은 JSON 두 줄을 출력합니다. 첫 줄에는 행렬·벡터 곱의 준비 시간과 10회의 실행 지연이, 둘째 줄에는 행렬·벡터 곱과 FFT를 연결한 그래프의 실행 결과가 표시됩니다. [측정 코드](tests/array_bench.cpp)에서 입력과 검증 방식을 볼 수 있습니다.

> [!TIP]
> 메모리가 작은 보드에서는 `--parallel 1`로 빌드하세요. [소형 보드 설치](docs/embedded-runtime.ko.md)와 [CPU별 설정](docs/numeric-kernels.ko.md)에서 메모리 한도와 ARM 컴파일 옵션을 확인할 수 있습니다.

## 라이브러리 구조

AXON에서는 **어디서 계산할지**, **누가 작업을 실행할지**, **결과를 어디로 보낼지**를 따로 정합니다. 예를 들어 센서 신호를 같은 스레드에서 분석한다면 배열과 연산 계획만 있으면 됩니다. 제어 루프에서 계산을 분리할 때는 작업자를 붙이고, 다른 프로세스에 결과를 전달할 때는 통신 모듈을 붙입니다.

```mermaid
flowchart TB
    app["애플리케이션"] -->|계산 준비| rt["Runtime · ArrayContext<br/>장치 탐색과 보정"]
    app -->|작업 위임| worker["LocalPeer · SlotWorker<br/>작업자와 기한 지정"]
    app -->|결과 전송| peer["Peer · Server<br/>연결과 경로 선택"]
    rt --> plan["NumericPlan · ArrayPlan<br/>행렬곱과 FFT"]
    worker --> work["작업자 콜백<br/>계산 후 완료 게시"]
    peer --> transport["스레드 · UDS · SHM<br/>TCP 또는 RDMA"]
    plan --> array["Array<br/>호스트 또는 장치 버퍼"]
    work --> slot["요청과 완료 슬롯<br/>회수 후 재사용"]
    transport --> frame["Frame · Bytes<br/>전송 중 원본 유지"]
    classDef main fill:#111e38,stroke:#d9b275,color:#fff4dc
    classDef compute fill:#113847,stroke:#57bfb5,color:#e6fffc
    classDef tasks fill:#302451,stroke:#ab91e0,color:#f6f1ff
    classDef net fill:#442e26,stroke:#cd976f,color:#fff0df
    classDef memory fill:#142b4f,stroke:#749fdc,color:#edf5ff
    class app main
    class rt,plan compute
    class worker,work tasks
    class peer,transport net
    class array,slot,frame memory
```

위에서 아래로 각 기능의 진입점, 실행 방식, 보관하는 데이터를 표시했습니다. 세 경로는 조합할 수 있습니다. 예를 들어 작업자 콜백이 준비된 계산을 실행하고 결과를 전송 프레임에 직접 쓰면, 계산 슬롯을 먼저 돌려주고 프레임만 응답이 올 때까지 유지할 수 있습니다.

### 소스에서 따라가는 실행 과정

| 단계 | 핵심 구현 | 이 단계에서 정하는 것 |
|---|---|---|
| 1. 환경 확인 | [하드웨어 탐색](src/hardware.cpp) · [런타임 초기화](src/runtime.cpp) · [공유 자원](src/resources.cpp) | 허용 CPU, 명령어, 캐시, cgroup 한도와 NUMA 배치를 읽습니다. 같은 `RuntimeResources`를 전달한 런타임끼리 CPU 사용 범위와 관리 메모리 예산을 조정합니다. |
| 2. 저장 공간 준비 | [풀](src/pool.cpp) · [프레임](src/frame.cpp) · [배열](src/array.cpp) | 메시지 풀은 크기별로 블록을 확보합니다. 수치 배열은 형상·행 간격·장치 정보와 저장소를 함께 관리합니다. 호스트의 고정 메모리와 장치별 VRAM에는 별도 상한을 둘 수 있습니다. |
| 3. 구현 선택 | [CPU 계획](src/numeric.cpp) · [공급자 비교](src/numeric_calibration.cpp) · [장치 비교](src/array_calibration.inc) | 연산, 정밀도, 배치, 예산에 맞는 후보를 고릅니다. 보정을 요청하면 별도 입력으로 정확도와 실행 비용을 확인합니다. 준비된 계획은 매번 입력값만 바꿔 호출할 수 있습니다. |
| 4. 계산 연결 | [CPU 그래프](src/graph.cpp) · [배열 그래프](src/array_graph.cpp) · [CUDA 엔진](src/cuda_engine.cpp) | 노드 간 의존성을 정렬하고 중간 결과가 마지막으로 읽힌 뒤 버퍼를 재사용합니다. 실행 슬롯마다 별도 작업 공간을 둡니다. |
| 5. 작업 제출과 회수 | [작업자](include/axon/task/numeric_worker.hpp) · [슬롯](include/axon/task/slot_worker.hpp) · [파이프라인](include/axon/task/pipeline.hpp) | 계산을 실행할 스레드, 수락할 요청 수와 기한을 정합니다. 제출 실패와 수락 후 응답 지연은 별도로 처리합니다. |
| 6. 전달 | [송신](src/peer.cpp) · [수신](src/server.cpp) · [공유 슬롯](src/slot_hub.cpp) | 같은 프로세스의 스레드끼리는 프레임을 전달합니다. 같은 호스트의 프로세스 간에는 Unix 도메인 소켓(UDS)이나 공유 메모리(SHM), 원격에서는 TCP gRPC 또는 선택한 RDMA 경로를 사용합니다. |

### 계산과 전송을 조합하는 방법

| 원하는 동작 | 사용할 API | 실제 실행 위치와 수명 |
|---|---|---|
| CPU에서 한 번 계산 | [`math::matmul` 등](include/axon/math.hpp) | 호출한 스레드에서 직접 실행합니다. 별도 런타임 초기화 없이 사용할 수 있습니다. |
| 같은 형상의 입력을 반복 처리 | [`NumericPlan`](include/axon/numeric.hpp) · [`ArrayPlan`](include/axon/array.hpp) | 전자는 CPU 포인터와 길이를, 후자는 장치와 저장소 정보까지 받습니다. `execute`에 실제 입력과 출력을 다시 전달합니다. |
| 여러 계산을 이어 실행 | [`GraphPlan` · `ArrayGraphPlan`](include/axon/task/graph.hpp) | 전자는 이미 준비한 CPU 계획을 연결하고, 후자는 연산 명세와 예제 배열로 노드별 계획을 만듭니다. 배열 그래프는 각 노드 완료 후 다음 노드를 실행합니다. |
| 호출자가 계산하고 결과만 보내기 | [`NumericPipeline::submit`](include/axon/task/pipeline.hpp) | 호출자가 전송 프레임에 직접 계산한 뒤 응답 대기 핸들을 받습니다. 핸들을 버려도 수락된 작업의 점유량은 완료까지 유지됩니다. |
| 입력을 보내 별도 스레드에서 계산 | [`NumericWorker`](include/axon/task/numeric_worker.hpp) | 로컬 작업자가 입력 프레임을 읽고 계산합니다. 출력 뷰는 결과 콜백 안에서만 유효합니다. |
| 짧은 계산을 일정한 주기로 실행하기 | [`PeriodicTimer`](docs/rt-slots.ko.md#한-스레드에서-주기-실행) | 최초 예정 시각을 기준으로 대기하고 놓친 주기 수와 현재 마감을 돌려줍니다. 준비한 계산을 같은 스레드에서 실행할 수 있습니다. |
| 주 연산이 늦을 때 예비 계산의 결과 사용하기 | [`FirstResult<T>`](docs/rt-slots.ko.md#늦은-계산에-예비-스레드-사용) | 같은 입력을 재계산할 수 있는 작업에 사용합니다. 먼저 게시한 결과의 주소를 공유하며 버퍼는 모든 접근이 끝난 뒤 돌려줍니다. |
| 제어 루프에서 작은 요청만 주고받기 | [`SlotWorker`](docs/rt-slots.ko.md) | 한 생산자와 한 작업자가 고정 슬롯을 공유합니다. 큰 배열은 호출자가 유지하고 인덱스만 넘깁니다. 취소한 요청도 `try_take()`로 완료를 회수해야 슬롯을 다시 쓸 수 있습니다. |
| 여러 로컬 구독자에게 같은 데이터 전달 | [`SlotHub`](docs/local-pipeline.ko.md#여러-작업자에게-보내기) | 수락한 구독자마다 전용 공유 매핑에 한 번 복사합니다. `publish`가 끝나면 구독자별 응답과 거절 여부를 확인합니다. |

### 메모리 소유권과 실패 처리

- **외부 입력**은 `borrow`로 감쌉니다. C++에서 소유자를 함께 넘기거나 마지막 사용까지 원본을 유지합니다. `constant`는 현재 값의 불변 사본을 만듭니다. 일반 계획에 넘긴 예제 배열은 다음 호출의 입력값으로 저장되지 않습니다.
- **같은 저장소의 슬라이스**는 세대와 접근 상태를 공유합니다. `try_read()` 대여가 살아 있으면 AXON의 쓰기가 거절됩니다. 원시 포인터나 `try_host_view()`로 직접 접근할 때는 호출자가 동기화합니다.
- **메모리 한도**는 AXON이 관리하는 예약에 적용됩니다. 고정 RAM은 호스트 예산에 한 번 반영하고 고정 영역 한도도 검사합니다. 외부 배열, 작업자 스택, CUDA 드라이버와 수학 라이브러리의 내부 메모리 등은 별도로 산정합니다. [풀 크기와 소진 정책](#버퍼와-객체를-미리-확보하기)
- **반복 경로**에서는 계획과 출력 버퍼를 미리 확보합니다. `Pool`에서 `initial == limit`이면 해당 크기의 블록을 전부 준비하고, 더 작은 초기값을 쓰면 한도 안에서 추가로 확보합니다. 단발 배열 연산과 새로운 계획 생성, 외부 라이브러리 호출에서는 할당이 발생할 수 있습니다.
- **실시간 제어와 GPU 계산**을 함께 쓸 때는 일반 작업자가 CUDA 연산 완료를 확인한 뒤 결과를 게시합니다. `RuntimeOptions::realtime`은 Local 스레드와 필수 풀 구성을 요구합니다. 이 구성은 자체 CPU 연산을 사용하며, GPU 계산은 별도 런타임에 둡니다. [실행 정책](docs/execution.ko.md)

| 관측한 상태 | 호출자가 할 일 |
|---|---|
| `Pool::try_acquire` 실패 | 요청 크기와 해당 등급의 잔여 블록을 확인합니다. 풀은 소진된 등급을 더 큰 등급이나 힙으로 대신하지 않습니다. |
| `ArrayPlan::try_execute`가 `AXON_NUMERIC_BUSY` 반환 | 실행 슬롯이나 버퍼의 다른 사용자가 끝난 뒤 다시 제출할 수 있습니다. 호출에 성공하면 GPU 작업까지 완료하고 반환합니다. |
| 그래프가 `AXON_BAD_LAYOUT` 반환 | 빈 입력, 무효화된 저장소, 형상과 간격을 점검합니다. 손상된 출력은 버리거나 전체를 다시 씁니다. |
| 제출 전 `busy/not_sent` | 수락되지 않은 요청입니다. 남은 기한과 큐 상태를 확인한 뒤 재시도 여부를 정합니다. |
| 제출 후 대기 기한 만료 | 작업이 계속될 수 있습니다. 원본을 유지하고 완료 여부를 확인합니다. 같은 요청을 즉시 재전송하면 중복 실행될 수 있습니다. |

## 연산과 전송량

같은 행렬에 센서 벡터만 바꿔 가며 곱한다면 행렬은 한 번만 복사해 두면 됩니다. 다음은 [통합 배열 예제](docs/arrays.ko.md)의 반복 실행 부분입니다. `a`, `x`, `y`는 같은 배열 컨텍스트에서 준비한 행렬, 입력 벡터, 출력 버퍼입니다.

```cpp
auto weights = arrays.constant(a);
auto plan = arrays.prepare_gemv(weights, x, y);
plan.execute(weights, x, y);  // x를 새로 채운 뒤 같은 계획과 y를 재사용
```

CPU와 GPU에서 같은 호출을 사용합니다. 자동 모드는 호스트 배열만 있으면 CPU를, CUDA 배열이 있으면 그 장치를 사용합니다. 한 배열 컨텍스트에는 CUDA 장치 하나만 연결됩니다. 호스트 입력을 GPU에서 처리하려면 [CUDA 모듈](docs/cuda-engine.ko.md)을 빌드하고 `runtime.arrays({.device = 0})`으로 장치를 지정하거나, 준비 단계에서 `ArrayContext::tune`으로 두 경로를 비교합니다.

### 한 요청이 지나가는 경로

다음은 [측정기](tests/array_bench.cpp)의 두 번째 작업입니다. 보정 행렬을 입력에 곱하고 주파수 성분을 구합니다. 행렬·벡터 곱(GEMV)과 실수 고속 푸리에 변환(RFFT)을 GPU에서 연달아 실행합니다.

```mermaid
flowchart LR
    x["CPU 입력<br/>실수 1,024개"] -->|"4,096 B"| mul
    subgraph device["GPU에 유지"]
        a["고정 행렬 A"] --> mul["GEMV"]
        mul -->|"중간 벡터"| fft["RFFT"]
    end
    fft -->|"4,104 B"| y["CPU 출력<br/>복소수 513개"]
    classDef host fill:#142b4f,stroke:#749fdc,color:#edf5ff
    classDef kernel fill:#113847,stroke:#57bfb5,color:#e6fffc
    class x,y host
    class a,mul,fft kernel
    style device fill:#e8f1ff,stroke:#7091c0,color:#142b4f
    linkStyle default stroke:#5681b0,stroke-width:2px
```

준비할 때 `constant`로 행렬을 올리고, 두 노드를 [`ArrayGraphPlan`](src/array_graph.cpp)으로 연결합니다. 호출자는 미리 확보한 입력을 채워 작업자에 제출합니다. 작업자에서 그래프가 끝난 후 완료를 회수하면 최종 출력 버퍼를 읽을 수 있습니다. 두 노드의 실행 순서와 중간 버퍼의 수명은 AXON이 관리합니다.

| 1,024 × 1,024 FP32 행렬을 GPU에 고정한 경우 | CPU → GPU | GPU → CPU |
|---|---:|---:|
| 준비할 때 행렬을 한 번 전송 | 4,194,304 B | 0 B |
| 입력 벡터를 바꿔 행렬·벡터 곱을 한 번 실행 | 4,096 B | 4,096 B |
| 행렬·벡터 곱에서 실수 FFT로 이어지는 그래프 한 번 | 4,096 B | 4,104 B |

따라서 행렬이 이미 올라간 뒤에는 그래프 한 번에 **8,200 B**가 오갑니다. 중간 벡터를 CPU로 내렸다가 다시 올리면 추가될 8,192 B를 아낍니다. 표는 AXON이 요청한 복사량입니다. 실제 PCIe 트래픽과 라이브러리 내부 이동은 별도 측정이 필요합니다.

입출력도 같은 GPU의 호환 배열이면 AXON의 명시적 복사를 생략할 수 있습니다. `copy_never`로 복사를 금지하면 상수 복제나 입력 보존용 장치 복사가 필요한 연산은 거절됩니다. [배열의 소유권과 복사 정책](docs/arrays.ko.md)

<details>
<summary><strong>V100에서 전송량과 지연을 함께 확인하는 방법</strong></summary>

[CUDA 빌드](docs/cuda-engine.ko.md)를 준비한 뒤 같은 측정기에서 CPU와 GPU를 차례로 실행합니다.

```bash
cmake --build build-cuda --target axon_array_bench --parallel 3
./build-cuda/axon_array_bench cpu 1000
./build-cuda/axon_array_bench cuda 1000
```

첫 번째 JSON의 `context`에 행렬 초기 전송이 포함됩니다. 두 번째 JSON에서 첫 번째의 누적 카운터를 빼면 그래프 한 번의 전송량을 얻습니다.

</details>

## 애플리케이션에서 사용하기

여러 모듈을 함께 쓰는 서비스는 [통합 헤더](include/axon/axon.hpp) 하나를 포함합니다. [실행 예제](tests/public_api_test.cpp)는 수학 연산의 결과를 채널에 넣고 작업 스레드로 전달합니다.

```cpp
#include <axon/axon.hpp>
```

프로젝트의 `axon/`에 저장소를 두고 서비스 타깃에 연결합니다. 헤더 경로와 C++23 설정이 전달됩니다. AXON 자체 시험 프로그램은 상위 프로젝트에 추가되지 않습니다.

```cmake
add_subdirectory(axon)
target_link_libraries(my_service PRIVATE axon::axon)
```

일부 기능만 사용하면 아래에서 해당 헤더와 타깃을 선택합니다. [CMake 구성](CMakeLists.txt)에서 `axon::axon`은 선택한 기능을 묶어 주는 인터페이스 타깃입니다. [실험용 공유 슬롯](cmake/Local.cmake)은 `AXON_WITH_SHM_SLOTS=ON`으로 빌드하고 소비자가 `axon::shm_slots`를 추가로 링크합니다.

| 헤더 | CMake 타깃 | 제공 기능 |
|---|---|---|
| [`<axon/core.hpp>`](include/axon/core.hpp) | `axon::core` | 기한과 취소를 담는 `context`, 오류와 `result<T>` |
| [`<axon/task.hpp>`](include/axon/task.hpp) | `axon::task` | 메시지 채널과 CPU를 지정할 수 있는 작업 스레드 |
| [`<axon/memory.hpp>`](include/axon/memory.hpp) | `axon::memory` | `memory::Pool`, `memory::Arena`, `bulk::Frame`과 읽기 전용 `bulk::Bytes` |
| [`<axon/memory.h>`](include/axon/memory.h) | `axon::memory_c` | C와 Python에서 봉인된 Linux memfd 생성 |
| [`<axon/math.hpp>`](include/axon/math.hpp) | `axon::math` | 정수 전방 채움, [실수 행렬곱과 복소수·실수 FFT 및 역변환](benchmarks/numeric.ko.md). C에서는 `<axon/math.h>` 사용 |
| [`<axon/numeric.hpp>`](include/axon/numeric.hpp) | `axon::runtime` | [OpenBLAS·oneMKL·자체 구현 선택과 실행 계획](benchmarks/providers.ko.md). C에서는 `<axon/numeric.h>` 사용 |
| [`<axon/counters.hpp>`](include/axon/counters.hpp) | `axon::hardware` | Linux CPU 성능 카운터 6종과 실행 시간 측정 |
| [`<axon/hardware.hpp>`](include/axon/hardware.hpp) | `axon::hardware` | 허용 CPU, 명령어, 캐시와 cgroup v2 상한 조회 |
| [`<axon/runtime.hpp>`](include/axon/runtime.hpp) | `axon::runtime` | 실행 환경에 맞춘 수학 연산·메모리 풀·스레드 설정과 [벤치마크](include/axon/benchmark.hpp) |
| [`<axon/runtime.h>`](include/axon/runtime.h) · [`numeric.h`](include/axon/numeric.h) · [`array.h`](include/axon/array.h) | `axon::runtime_c` | C 런타임, 예산 통계와 버퍼 대여, 준비된 수치 계획과 배열 핸들 |
| [`<axon/array.hpp>`](include/axon/array.hpp) | `axon::runtime` | CPU·GPU 배열, 상수 스냅숏과 출력 재사용 |
| [`<axon/task/graph.hpp>`](include/axon/task/graph.hpp) | `axon::runtime` | 고정 연산 순서와 그래프의 중간 버퍼 재사용 |
| [`<axon/task/slot_worker.hpp>`](include/axon/task/slot_worker.hpp) | `axon::runtime` | 고정 슬롯을 사용한 작업 제출과 완료 회수 |
| [`<axon/net/local.hpp>`](include/axon/net/local.hpp) | `axon::local` | gRPC 없이 프로세스 내부 작업자 사용 |
| [`<axon/net/slot_hub.hpp>`](include/axon/net/slot_hub.hpp) | `axon::shm_slots` | 신뢰하는 로컬 연결에 구독자별 전달과 ACK 처리 |
| [`<axon/net.hpp>`](include/axon/net.hpp) | `axon::net` | 경로 선택, YAML 설정, 서비스 탐색, `bulk::Peer`와 `bulk::Server` |
| [`<axon/db.hpp>`](include/axon/db.hpp) | `axon::db` | 선택적 PostgreSQL 연결 풀과 트랜잭션 |

기본값인 `AXON_WITH_BULK=ON`에서 `axon::runtime`은 Bulk와 YAML에 연결됩니다. OFF로 구성하면 메모리 모듈에 직접 연결되므로 gRPC 없이 실행할 수 있습니다. `AXON_WITH_LOCAL=ON`은 프로세스 내부 작업자를 추가합니다. [설치형 SDK](cmake/Board.cmake)는 AXON을 최상위 프로젝트로 빌드하고 Bulk와 PostgreSQL을 모두 끈 경우에 제공합니다. 선택한 oneTBB·BLAS 모듈은 따로 배포합니다.

기존 `axon::bulk` 타깃과 `<axon/bulk.hpp>`, `<axon/channel.hpp>`, `<axon/policy.hpp>`, `<axon/config.hpp>`, `<axon/discovery.hpp>` 경로도 유지합니다.

## 라즈베리 파이와 소형 Linux 보드

AXON 저장소 루트에서 CMake 3.20 이상과 C++23 컴파일러로 빌드합니다. 아래 구성은 메모리·수학·채널·스레드를 검사합니다. `Peer`와 `Server`를 쓰는 애플리케이션에는 별도로 Bulk 빌드가 필요합니다.

```bash
cmake -S . -B build-board -DCMAKE_BUILD_TYPE=Release -DAXON_WITH_BULK=OFF -DBUILD_TESTING=ON
cmake --build build-board --parallel 1
ctest --test-dir build-board --output-on-failure
cmake --build build-board --target axon_memory_bench --parallel 1
./build-board/axon_memory_bench 1024
```

[측정 도구](tests/memory_bench.cpp)에 접두부 64바이트를 포함한 프레임 크기를 KiB로 넘깁니다. 매번 새 프로세스에서 크기 하나를 측정합니다. 3회 예열 후 30회 동안 봉인 함수의 실행 시간(ns), 호출 중 경미한 페이지 폴트 수, 송신 프로세스의 누적 최대 RSS(KiB)를 CSV로 출력합니다. 호출 후 별도 매핑 없이 전체 바이트를 읽어 대조합니다. 파일 자체와 수신자의 메모리는 이 RSS만으로 알 수 없습니다.

공유 라이브러리 두 개만 필요하면 빌드 명령에 `--target axon_memory_c axon_math`를 추가합니다. 채널은 임의의 양수 용량을 지원하며 마지막 슬롯 다음에 인덱스를 0으로 되돌립니다. 대기 중인 메시지의 바이트 예산은 슬롯 수와 따로 지정합니다.

## 실행 환경에 맞춰 자동 설정하기

자동 설정은 장비가 지원하는 기능을 확인한 뒤, 입력 모양과 자원 한도 안에서 실행할 수 있는 후보를 비교합니다. 라이브러리를 링크하는 것만으로 보정이 시작되지는 않습니다.

| 선택 대상 | 실제 동작 |
|---|---|
| [자체 CPU 커널](docs/numeric-kernels.ko.md) | 행렬곱은 여러 행에서 같은 입력을 재사용하고 SIMD 누산기를 병렬로 씁니다. x86은 AVX2와 FMA를 각각 확인하고 ARM은 NEON을 사용합니다. FFT의 비트 역순 계산은 변환 길이와 CPU에 따라 ARM RBIT, x86 BMI1·BMI2 또는 일반 경로를 선택합니다. |
| [CPU 수학 라이브러리](benchmarks/providers.ko.md) | GEMV·GEMM은 AXON과 사용 가능한 OpenBLAS·oneMKL을, x86-64 FFT는 AXON과 oneMKL DFTI를 비교할 수 있습니다. 필수 풀 정책은 자체 구현을 사용합니다. `embedded`, `balanced`, `latency`, `throughput`에 따라 중앙값과 p95의 채택 기준이 달라집니다. |
| [배치 병렬화](src/batch.cpp) | 기본 빌드는 oneTBB를 찾으면 별도 모듈을 만듭니다. `fill_forward_batch`는 입력별로 병렬 실행을 비교합니다. `run_numeric_batch`는 oneTBB 지정 또는 `throughput` 자동 모드에서 독립 작업을 나눌 수 있습니다. 다중 스레드 BLAS와 바깥쪽 병렬 분할은 중첩하지 않습니다. `numeric_only`는 oneTBB 초기화를 생략합니다. |
| [CPU와 GPU](src/array_calibration.inc) | 일반 호스트 입출력에서 `tune()`을 요청하면 준비 비용을 `expected_calls`로 나누고 반복 시간에 더합니다. `latency`는 관측 최대, 그 외에는 중앙값을 씁니다. 선택 결과는 현재 배열 컨텍스트 안에서만 최대 64개 조건까지 재사용합니다. |

CPU 보정 결과를 파일로 저장하는 [프로필 캐시](src/profile_cache.cpp)와 장치 비교 결과의 수명은 다릅니다. 실행 중 후보가 실패해도 이미 제출한 작업을 다른 장치에서 자동으로 다시 실행하지 않습니다. [배치 API와 설정 예제](benchmarks/dispatch.ko.md)

[axon_profile](tools/profile.cpp)은 위의 경량 빌드에 포함됩니다. 첫 명령은 환경만 조회합니다. 다음 두 명령은 같은 조건에서 각각 최초 측정과 저장값 재사용을 확인합니다.

```bash
./build-board/axon_profile --inspect
cache_dir=$(mktemp -d)
for i in 1 2; do
    ./build-board/axon_profile --profile embedded --columns 256 \
        --frame-bytes 1024 --simultaneous 8 --memory-budget 8192 --cache-dir "$cache_dir"
done
```

애플리케이션에서는 초기화한 `Runtime`을 통해 선택한 구현을 사용합니다. 기존 C 함수와 별도로 생성한 Peer의 설정은 그대로 유지됩니다. [프로필 선택 조건과 실측 결과](benchmarks/runtime.ko.md)에 CPU 제한, 메모리 예산, 캐시 무효화와 ARM 검사 범위를 정리했습니다.

```cpp
#include <axon/axon.hpp>
#include <cstddef>

int main() {
    axon::Runtime runtime({
        .memory_budget = 8192,
        .profile = axon::Profile::embedded,
        .columns = 256,
        .frame_bytes = 1024,
        .simultaneous = 8
    });
    const auto& plan = runtime.initialize();
    auto frame = runtime.try_frame(1024, [](auto out) { out.front() = std::byte{42}; });
    return frame && axon::math::supported(plan.kernel) ? 0 : 1;
}
```

Bulk 빌드에서는 [별도 런타임 YAML](runtime.example.yaml)도 지원합니다. 스레드 통신을 쓰면 아래처럼 `apply`를 Peer 생성 전에 호출합니다. 수동 `peer_cpu`, `request_slots` 또는 `frame_pool`이 있으면 수동 설정을 유지합니다. `thread` 전용이며 네트워크나 공유 메모리 전환 기준은 바꾸지 않습니다.

```cpp
#include <axon/axon.hpp>

int main() {
    auto options = axon::load_runtime_options("runtime.example.yaml");
    options.workload = axon::Workload::thread;
    options.tune_affinity = true;
    axon::Runtime runtime(options);
    runtime.initialize();
    axon::bulk::Config config;
    config.target = "worker";
    config.max_bytes = config.inline_bytes = options.frame_bytes;
    runtime.apply(config);
    axon::bulk::Peer peer(config, [](axon::context, axon::bulk::Bytes b) { return b.size(); });
}
```

## 버퍼와 객체를 미리 확보하기

[`memory::Pool`](include/axon/memory/pool.hpp)은 크기별로 정한 개수만큼 시작할 때 메모리를 확보하고 페이지에 0을 씁니다. 아래 예제는 8 KiB로 시작해 최대 136 KiB까지 본문을 확보합니다. 블록 시작 주소는 64바이트 정렬이며, 관리 정보는 본문과 별도로 저장합니다. C++ `Frame`과 `Config`의 레이아웃이 바뀌었으므로 사용하는 C++ 프로그램도 함께 다시 빌드합니다.

```cpp
#include <axon/memory.hpp>
#include <cstdint>
#include <utility>
#include <vector>

int main() {
    axon::memory::Pool pool{
        {1024, 8, 8},   // 1 KiB 블록 8개 고정
        {65536, 0, 2}   // 필요할 때 하나씩 최대 2개
    };
    auto made = pool.try_frame(480, [](auto dst) { dst.front() = std::byte{42}; });
    auto item = pool.try_make<std::uint64_t>(7);
    if (auto scratch = pool.try_acquire(4096)) {
        axon::memory::Arena arena(std::move(*scratch));
        std::pmr::vector<int> indices(arena.resource());
        indices.resize(100);
    }
    return made && item ? 0 : 1;
}
```

- 각 항목은 `{bytes, initial, limit}` 순서입니다. 크기는 오름차순인 64의 양의 배수입니다. `0 ≤ initial ≤ limit`이고 `limit`은 양수입니다. 해당 크기가 모두 사용 중이면 `status::busy`를 반환합니다. 더 큰 블록을 빌리거나 설정 밖에서 추가 할당하지 않습니다. 잘못된 크기는 `invalid`, 확장 중 메모리 확보 실패는 `internal`입니다.
- `try_acquire`는 가장 작은 적합한 등급에서 최근 반납된 블록을 먼저 빌립니다. `Buffer::bytes()`로 요청한 길이만큼 0으로 초기화된 뷰를 얻습니다. `std::move(buffer).freeze()`로 복사 없이 읽기 전용 `Frame`으로 전환하면 기존 쓰기 뷰는 폐기합니다. 마지막 프레임이 사라져야 재사용할 수 있습니다. `try_frame` 콜백은 잠금 밖에서 실행되고 예외가 발생하면 블록이 반납됩니다.
- `try_make<T>`는 객체를 블록 안에 생성하고 마지막 단독 소유자가 사라질 때 소멸자를 실행합니다. 정렬 요구량이 64바이트 이하이고 소멸자가 예외를 던지지 않는 타입을 씁니다. 객체 내부의 추가 할당은 별도로 관리합니다.
- [`Arena`](include/axon/memory/arena.hpp)는 빌린 범위에서 요청 단위로 임시 메모리를 나눠 줍니다. 범위를 넘으면 `std::bad_alloc`이 발생합니다. 컨테이너와 뷰의 사용을 모두 끝낸 뒤 `reset()`으로 공간을 재사용할 수 있습니다. 이 호출은 내용을 지우거나 객체를 소멸시키지 않습니다. 아레나가 소멸할 때 블록을 반납합니다.
- 풀을 복사하면 같은 용량을 공유합니다. 작업 스레드마다 독립된 `thread_local` 풀을 두면 최대 용량도 스레드 수만큼 늘어납니다. 기본 공유 풀에서는 마지막 참조를 놓을 때 원래 풀에 직접 반납합니다. 풀 핸들이나 생성 스레드가 먼저 사라져도 대여 중인 데이터는 유지됩니다.
- `pool.stats()`의 `limit_bytes`, `reserved_bytes`, `in_use_bytes`, `peak_bytes`는 블록의 전체 본문 용량을 셉니다. `in_use_blocks`는 사용 중인 블록 수입니다. `hits`는 기존 빈 블록을 얻은 횟수, `growths`는 확장 횟수, `misses`는 고갈·확장 실패 횟수입니다. 이 통계에는 관리 정보, 시스템 할당기의 여유 공간과 통신 라이브러리의 할당이 포함되지 않습니다.

### Peer에서 사용하기

[`bulk.example.yaml`](bulk.example.yaml)의 `worker` 항목에 다음 설정을 추가하거나 C++에서 `config.frame_pool = {{1024, 8, 8}, {65536, 0, 2}};`로 지정합니다.

```yaml
frame_pool:
  - {bytes: 1024, initial: 8, limit: 8}
  - {bytes: 65536, initial: 0, limit: 2}
```

설정은 `Peer`별로 독립적입니다. 생략하면 기존 할당 방식을 유지합니다. `Server`에는 지정할 수 없습니다. `peer.try_prepare(size, fill)`로 고갈을 확인하고 `peer.frame_pool_stats()`로 사용량을 조회합니다. 기존 `prepare`는 요청이 잘못되면 `std::invalid_argument`, 풀이 고갈되거나 확장에 실패하면 `std::bad_alloc`을 던집니다. 활성화한 풀은 준비 단계에서 일반 프레임만 담당합니다. 별도로 생성해 넘긴 프레임, 봉인된 memfd, `ask`의 응답 저장소와 gRPC 내부 메모리는 이 상한 밖입니다.

[실측 결과와 재현 명령](benchmarks/pool.ko.md)에는 프레임 생성·복사와 실제 스레드 간 왕복을 구분했습니다.

### 스레드별 풀과 요청 저장소

여러 송신 스레드가 Peer 하나를 공유한다면 각 송신 스레드에 다음과 같은 전용 풀을 둘 수 있습니다. `try_frame`이 성공하면 `std::move(*frame)`을 `Peer::ask`나 `send`로 넘깁니다. 프레임을 직접 만들 때는 해당 전송 방식이 일반 프레임을 허용하는지 확인합니다.

```cpp
thread_local auto pool = axon::memory::Pool::local({{1024, 8, 8}});
auto frame = pool.try_frame(512, [](auto out) { out.front() = std::byte{42}; });
```

`Pool::local`은 생성 스레드에서만 대여합니다. 마지막 참조를 놓는 스레드는 블록을 원래 풀의 목록에 원자적으로 등록합니다. 다음 대여나 `stats()`가 한 번에 수거합니다. `remote_returns`는 다른 스레드에서 반납한 블록 수, `return_batches`는 그 블록을 포함한 수거 횟수입니다. [반납 측정](benchmarks/local-pool.ko.md)에 경합과 수명 검사가 있습니다.

단일 송신자가 Peer를 생성하고 `prepare`를 호출한다면 `worker` 연결에 아래처럼 설정합니다. 기본값은 공유 모드, 큐 32칸, 요청 풀 비활성화입니다. 적용 시 C++ 프로그램을 함께 재빌드합니다.

```yaml
queue_slots: 8
request_slots: 9
local_frame_pool: true
frame_pool:
  - {bytes: 1024, initial: 8, limit: 8}
```

- `queue_slots`는 생성 시 확보할 FIFO 칸 수로 1~32다. 큐의 기존 64 MiB 본문 상한도 유지합니다. `local_frame_pool`을 켜면 Peer를 만든 스레드 외의 일반 프레임 대여 요청은 `status::invalid`로 거절합니다.
- `request_slots`는 0~65,536입니다. 0이면 기존 할당기를 사용합니다. 양수이면 칸당 256 B에 `std::promise`와 결과의 공유 상태를 담으며 `peer.request_pool_stats()`로 사용량을 확인합니다. 이 예에서 프레임과 요청 풀의 예약 본문 합계는 10,496 B다. 큐와 풀 관리 정보는 별도입니다.
- `future`와 `shared_future`는 마지막 참조까지 칸을 보유합니다. 응답을 받은 직후 작업 스레드도 잠시 참조를 보유할 수 있어 동시 요청 수보다 한 칸 더 두는 편이 좋습니다. 응답 대기 객체를 장기 보관할 때는 그 수만큼 추가 여유가 필요합니다. `send`는 요청 칸을 쓰지 않습니다. 큐나 요청 풀 고갈 시 `ask`는 `busy`와 `not_sent`를 반환하고 입력 프레임을 보존합니다. 표준 라이브러리의 공유 상태가 한 칸에 들어가지 않으면 `internal`을 반환합니다.
- [자동 설정](benchmarks/runtime.ko.md)에서는 `local_frame_pool`과 `tune_requests`로 각각 전용 프레임 풀 비교와 요청 풀 비교를 켭니다. [요청별 할당 검사 및 왕복 시간](benchmarks/requests.ko.md), [CPU 카운터와 캐시 모형](benchmarks/counters.ko.md), [ARM NEON 실행 추적](benchmarks/neon.ko.md)을 참고합니다.

## 작업 스레드의 CPU 지정

기본 동작은 생성 스레드의 CPU 허용 목록을 상속합니다. [스레드 API](include/axon/task/thread.hpp)는 Linux에서 현재 스레드에 허용된 논리 CPU 번호를 조회합니다. 컨테이너에서는 번호가 0부터 시작하지 않거나 중간에 빈 번호가 있을 수 있습니다.

```cpp
#include <axon/task.hpp>

const auto cpus = axon::task::allowed_cpus();
auto worker = axon::task::start_thread([](std::stop_token stop) {
    // stop.stop_requested()를 확인하면서 메시지를 처리한다.
}, cpus.back());
```

두 번째 인자를 생략하면 CPU를 고정하지 않습니다. CPU를 지정하면 새 스레드에서 적용 결과를 확인한 뒤 콜백을 실행합니다. 허용 범위 밖의 번호를 지정하면 생성자 쪽에서 `std::invalid_argument`가 발생합니다. 커널 호출 실패는 `std::system_error`로 전달합니다. 이미 실행 중인 전용 작업 스레드에서는 `axon::task::pin_current_thread(cpu)`로 그 스레드의 허용 범위를 좁힐 수 있습니다. 하위 스레드도 이 범위를 상속합니다.

[`bulk::Config`](include/axon/net/config.hpp)의 `peer_cpu` 또는 [YAML 연결 항목](bulk.example.yaml)의 `peer_cpu`로 `bulk::Peer`의 메시지 처리 스레드 하나를 고정합니다. `bulk::Server`는 이 필드를 거부합니다. gRPC 내부 스레드, IRQ, 호스트의 물리 코어 배치와 CPU 독점 할당은 각각 따로 관리합니다.

## 로컬 워커에 봉인된 메모리 전달

C++에서는 `axon::bulk::Frame::sealed(size, fill)`로 최종 매핑에 직접 기록합니다. 쓰기 가능한 뷰는 콜백 안에서만 사용합니다. `frame.duplicate_fd()`가 반환한 복제본은 프레임 소멸 후에도 유효하며 호출자가 닫습니다.

C와 Python에서는 `libaxon_memory_c.so`의 `axon_memory_seal_v1(prefix, prefix_size, data, data_size)`를 호출합니다. 함수는 선택적 접두부와 비어 있지 않은 본문을 순서대로 한 번 복사하고 쓰기와 크기 변경을 봉인합니다. 두 크기는 바이트 단위이며 입력은 반환 시점까지 읽을 수 있어야 합니다. 실패하면 음수 errno, 성공하면 호출자가 닫아야 하는 3 이상의 `CLOEXEC` 파일 디스크립터를 반환합니다. Python에서 자식 프로세스에 전달하려면 `subprocess.Popen(..., pass_fds=(fd,))`를 사용합니다. 자식은 읽기 전용으로 매핑할 수 있습니다.

```bash
cmake -S . -B build-memory -DAXON_WITH_BULK=OFF -DBUILD_TESTING=ON
cmake --build build-memory --target axon_memory_test axon_memory_io_test -j4
ctest --test-dir build-memory -R '^memory(_io)?$' --output-on-failure
```

이미 채워진 입력을 받는 C API는 `fallocate`로 공간을 확보하고 `pwritev`로 두 구간을 memfd에 기록합니다. 송신자는 이 파일을 매핑하지 않습니다. 인터럽트와 부분 쓰기 이후에는 남은 바이트만 기록합니다. 반환한 fd의 읽기 위치는 0입니다. C++ 생산자 콜백은 계속 최종 매핑을 직접 채웁니다.

## 정수 배열의 전방 채움

[AXON Math](include/axon/math.h)는 열마다 마지막 양수를 이어 채웁니다. 최초 양수 이전에는 양수인 기준값을 사용하고 없으면 0을 씁니다. 기준 벡터는 출력 행에 포함되지 않습니다. 전송 계층 없이 빌드할 수 있습니다.

열 간격이 8바이트이면 행마다 연속된 열을 묶어 처리하도록 컴파일러가 최적화합니다. GCC·Clang의 x86-64 빌드는 실행 시 CPU가 지원하면 AVX2 함수를 사용합니다. ARM과 기본 x86-64 경로는 대상 CPU에 맞춰 같은 C++ 루프를 컴파일합니다. 전체 라이브러리에 `-mavx2`를 지정할 필요가 없습니다. 다른 열 간격은 별도 복사 없이 원래 간격대로 읽습니다. [C++ 커널 API](include/axon/math/kernel.hpp)는 ARM64와 일부 ARMv7 빌드에서 NEON도 제공합니다. `math::supported`로 확인합니다. `runtime.fill_forward(...)`는 기존 C 함수와 같은 인자를 받아 해당 런타임의 커널로 처리합니다. 지원하지 않는 명령어를 명시적으로 선택하면 출력을 쓰지 않고 `AXON_INTERNAL`을 반환합니다.

```bash
cmake -S . -B build-math -DCMAKE_BUILD_TYPE=Release -DAXON_WITH_BULK=OFF
cmake --build build-math -j4
ctest --test-dir build-math --output-on-failure
```

CMake에서는 `axon::math`에 링크합니다. C와 Python에서는 `libaxon_math.so`의 `axon_math_fill_forward_positive_i64_v1`을 호출합니다. 입력은 양의 바이트 간격으로 접근할 수 있고 행이 겹치지 않는 native-endian int64 행렬입니다. `extent_bytes`는 첫 원소부터 마지막 원소 끝까지의 간격을 포함해야 합니다. 입력 배열이 다른 배열의 일부이면 실제 할당 범위도 호출자가 확인합니다.

출력에는 별도로 할당한 연속 행 우선 배열을 사용합니다. 포인터는 동기 호출 중에만 유효해야 하며, 호출 중에는 외부에서 배열을 변경하지 않습니다. 반환값이 `AXON_OK`인 경우에만 결과를 사용합니다. [ABI 검사](tests/math_test.cpp)는 간격, 경계값, 잘못된 범위와 메모리 겹침을 검증합니다.

## PostgreSQL 연결 풀

`AXON_WITH_POSTGRESQL`의 기본값은 `OFF`다. 이 옵션을 켜면 libpq 개발 헤더와 라이브러리를 찾아 `axon::db` 타깃을 추가하고 통합 헤더에서도 [DB API](include/axon/db.hpp)를 제공합니다. gRPC 없이 빌드할 수 있습니다.

```bash
cmake -S . -B build-db -DAXON_WITH_BULK=OFF -DAXON_WITH_POSTGRESQL=ON
cmake --build build-db -j4
ctest --test-dir build-db --output-on-failure
```

DB 시험은 일반 사용자로 실행하며 `pg_config`로 찾은 서버 도구로 임시 클러스터를 만듭니다. 전용 디렉터리의 Unix 소켓만 사용합니다. 서버 도구가 없거나 root로 실행하면 DB 시험은 건너뜁니다.

```cpp
#include <axon/db.hpp>

void register_worker(axon::db::Pool& pool, const std::string& node) {
    auto connection = pool.acquire(std::chrono::milliseconds(250));
    auto tx = connection.transaction();
    tx.query("INSERT INTO workers(name) VALUES ($1) ON CONFLICT DO NOTHING", {node});
    tx.commit();
}
```

- 서비스 시작 시 `axon::db::Pool pool(dsn, 8)`처럼 상한을 정해 생성하고 여러 스레드에서 공유합니다. 연결은 처음 빌릴 때 만들어집니다. 각 연결과 트랜잭션은 한 번에 하나의 스레드에서 사용합니다. `pool.stats()`는 대여 중·유휴 연결 수, 누적 대여 및 대기 만료 횟수를 제공합니다.
- `acquire`의 기한은 슬롯 대기에 적용됩니다. 연결 수립에는 DSN의 `connect_timeout`을 사용하며 기본값은 5초입니다. 동기 쿼리와 잠금 대기 한도는 PostgreSQL의 `statement_timeout`과 `lock_timeout`으로 별도 설정합니다. 쿼리와 커밋 실패 시 자동 재전송하지 않습니다.
- SQL 한 문장과 텍스트 매개변수를 분리해 전달합니다. `std::nullopt`가 SQL NULL에 대응합니다. `result.get(row, column)`의 인덱스는 0부터 시작합니다. 텍스트 안의 NUL 바이트와 스트리밍 COPY는 지원하지 않습니다.
- 트랜잭션 안에서는 `tx.query`만 사용합니다. 명시적 커밋 전에 범위를 벗어나면 롤백합니다. 연결 반납 시 `DISCARD ALL`로 세션 상태를 지우며 복구할 수 없는 연결은 폐기합니다. 세션 잠금이나 장기 구독의 소유자는 전용 연결을 유지합니다.

## 전체 빌드와 검증

Ubuntu 24.04, g++ 13 환경에서 CMake, pkg-config, libgrpc++-dev, libprotobuf-dev, protobuf-compiler, protobuf-compiler-grpc, libyaml-cpp-dev를 사용했습니다. 통합 시험에는 bash, Python 3, openssl 명령이 필요합니다. RDMA를 선택하면 librdmacm-dev와 libibverbs-dev도 필요합니다.

AXON 저장소 루트에서 실행합니다.

```bash
cmake -S . -B build-bulk -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DAXON_WITH_BULK=ON -DAXON_WITH_MDNS=OFF -DAXON_WITH_RDMA=OFF
cmake --build build-bulk -j4
ctest --test-dir build-bulk --output-on-failure
bash tests/run.sh build-bulk/integration bulk.example.yaml bench
```

일반 테스트는 임시 디렉터리의 전용 소켓과 루프백 임시 포트를 사용합니다. 마지막 명령은 전송 성능을 별도로 측정합니다.

## 같은 호출부로 보내기

[Peer API](include/axon/net/peer.hpp)로 한 프로세스의 스레드, 같은 호스트의 다른 프로세스, 원격 서비스에 바이트 배열을 보냅니다. 서비스 간에는 [Bulk v1 프로토콜](proto/bulk.proto)을 사용합니다.

아래 코드는 [예제 설정](bulk.example.yaml)의 `local` 연결을 사용합니다. 로컬 gRPC 소켓의 부모 디렉터리는 실행 계정이 소유한 0700 디렉터리로 미리 만듭니다. 실제로는 수신 프로세스에서 Server를 소유하고 송신 프로세스에서 Peer를 소유해도 됩니다.

```cpp
#include <axon/net.hpp>
#include <algorithm>
#include <chrono>
#include <utility>

int main() {
    using namespace axon::bulk;
    auto cfg = load_config("bulk.example.yaml", "local");
    Server server(cfg, [](axon::context, Bytes input) -> std::uint64_t {
        return input.size();
    });
    Peer peer(cfg);
    auto frame = peer.prepare(4 * 1024 * 1024, [](std::span<std::byte> out) {
        std::ranges::fill(out, std::byte{42});
    });
    axon::context ctx{axon::clock::now() + std::chrono::seconds(5)};
    auto accepted = peer.ask(ctx, std::move(frame));
    if (!accepted) return 1;
    auto result = accepted->get();
    return result && result->reply == 4 * 1024 * 1024 ? 0 : 2;
}
```

- **스레드**는 `Peer(cfg, handler)`를 사용합니다. 내부 전용 스레드 한 개가 순서대로 처리합니다. 같은 작업 스레드에서 자기 큐의 다음 요청을 동기 대기하지 않습니다.
- **로컬 프로세스**는 `Server(cfg, handler)`와 `Peer(cfg)`를 사용합니다. 일반 본문은 gRPC/UDS에 담습니다. 공유 메모리는 별도 UDS에 봉인된 memfd를 전달하고 수신자가 읽기 전용으로 매핑합니다. `prepare()`는 선택된 버퍼에 직접 작성합니다. 이미 만든 `Frame(std::move(vector))`를 SHM으로 보낼 때에는 memfd에 한 번 복사합니다. 입력의 쓰기 가능한 별칭은 보관하지 않습니다.
- **TCP**는 `Server(cfg, handler, tls)`와 `Peer(cfg, {}, tls)`를 사용합니다. 각각 전용 CA, 본인의 인증서 체인과 개인 키를 PEM 문자열로 전달합니다. 상호 TLS가 필수입니다. 수신자는 이 서비스에 허용된 클라이언트만 발급받는 CA를 사용합니다. 키는 YAML에 두지 않습니다.
- **수신 처리기**는 호출 중에만 유효한 읽기 뷰와 기한을 받습니다. 여러 네트워크 요청이 동시에 실행될 수 있습니다. 반환값은 64비트 정수입니다. 이 버전의 공통 메시지는 바이트 프레임이며 도메인별 직렬화와 응답 형식은 해당 서비스의 책임입니다.

## mDNS 서비스 등록과 탐색

Ubuntu의 `libavahi-core-dev`를 사용합니다. CMake는 처음 구성할 때 `avahi-core`를 찾으면 mDNS를 기본으로 켭니다. `-DAXON_WITH_MDNS=OFF`로 빌드해도 고정 주소 연결은 사용할 수 있습니다. 아래 명령은 이 기능을 명시적으로 켜고 Python `zeroconf`와의 상호 운용성을 시험합니다. AXON은 프로세스 안에서 Avahi를 실행하므로 별도 데몬이 필요 없습니다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install zeroconf
cmake -S . -B build-mdns -DCMAKE_BUILD_TYPE=Release \
  -DAXON_WITH_MDNS=ON -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build-mdns -j4
ctest --test-dir build-mdns -R '^mdns_' --output-on-failure
```

[YAML v2 예제](bulk.example.yaml)에서 `mdns_listener`는 서버용, `mdns_peer`는 탐색하는 클라이언트용입니다.

```yaml
version: 2
connections:
  mdns_listener:
    transport: grpc
    target: 127.0.0.1:50552
    discovery: {type: mdns, name: axon-bulk-worker, interface: lo}
  mdns_peer:
    transport: grpc
    discovery: {type: mdns, name: axon-bulk-worker, interface: lo}
```

수신 프로세스는 `Server(load_config("bulk.example.yaml", "mdns_listener"), handler, server_tls)`로 만든 객체를 유지합니다. 송신 프로세스에서는 연결마다 `Peer`를 한 번 생성하고 같은 객체를 재사용합니다.

```cpp
using namespace axon::bulk;
Peer peer(load_config("bulk.example.yaml", "mdns_peer"), {}, client_tls);
if (peer.wait_ready({axon::clock::now() + std::chrono::seconds(5)})) {
    // 기존 prepare(), send(), ask()를 그대로 사용한다.
}
```

- **서버**는 지정한 인터페이스의 IPv4 주소와 포트에 바인딩한 뒤 서비스를 등록합니다. `lo`는 루프백 전용입니다. VM 간에는 같은 링크에서 IPv4 멀티캐스트(UDP 5353)가 도달해야 합니다. 각 VM의 인터페이스 하나를 명시하고 서버의 `target`도 해당 주소로 변경합니다. 탐색기는 선택한 인터페이스의 서브넷에 속한 주소만 허용합니다.
- **클라이언트**는 `target`이 있으면 그 주소로 고정하고 서버 인증서의 IP SAN을 확인합니다. `target`을 생략하면 mDNS로 후보를 찾고 설정에서 정한 이름의 DNS SAN을 검증합니다. 예제에서는 `axon-bulk-worker.local`입니다. 두 방식으로 접속할 서버 인증서에는 두 SAN을 모두 넣습니다.
- **시작과 재연결** — 탐색형 `Peer`는 백그라운드에서 연결합니다. `prepare()` 전에 `peer.wait_ready(ctx)`로 기한 내 준비 여부를 확인합니다. 주소가 바뀌면 상호 TLS와 `Hello`로 다시 확인합니다. 같은 주소에서의 재기동을 감지하기 위해 연결 중에는 약 5초마다 `Hello`로 서버 세대를 확인합니다. 접속 실패 후에는 100ms에서 최대 2초까지 간격을 늘려 다시 연결합니다.
- **전송 중단** — 연결이 없을 때 `send()`와 `ask()`는 `unavailable`과 `not_sent`를 반환하고 프레임을 보존합니다. 이미 접수한 요청은 이전 연결에 남으며 다른 서버로 재전송하지 않습니다.
- **서비스 구분** — `_axon-bulk._tcp.local.`을 사용합니다. `discovery.service`를 생략해도 같은 값입니다. 이름은 `axon-bulk-`로 시작하고 영문 소문자·숫자·하이픈으로 총 63자 이내로 정합니다. TXT의 `component`가 인스턴스 이름과 같고 `protocol=axon.bulk.v1`이어야 합니다.

[mdns_live](tests/mdns_live.cpp)는 루프백에서 주소 변경, 서버 재기동, 인증서 이름 불일치와 고정 주소 우선순위를 검사합니다. [mdns_interop](tests/mdns_interop.py)은 Python과 C++ 사이의 등록·탐색·해제, 등록을 유지한 채 SRV·A·TXT 변경, 서브넷 제한을 확인합니다. 선택한 Python에 `zeroconf`가 없으면 이 상호 운용성 시험을 건너뜁니다. 같은 호스트에서 여러 mDNS 구현이 실행되면 Avahi가 중복 스택 경고를 출력할 수 있습니다. 실제 VM 간 탐색과 기존 데몬과의 공존은 배포 환경에서 별도로 검증해야 합니다.

## 연결과 실패 처리

버전 2 설정은 시작 시 이름별로 읽습니다. [설정 로더](src/config.cpp)는 미등록 키, 중복 키, 범위 오류와 잘못된 전송 조합을 거절합니다. `Hello`에서 세대와 본문 한도, 추가 경로를 확인하고 `path_for(size)`로 예상 경로를 조회합니다. 한 연결의 상한은 송신자·수신자 중 작은 값이며 프레임은 1바이트부터 32MiB까지 지원합니다. `inline_bytes`는 본문에 적용하며 gRPC 봉투에는 별도로 4KiB를 허용합니다.

| bulk.mode | 송신 동작 |
|---|---|
| `auto` | 지원하는 경로에 `crossover_bytes` 이상의 입력을 보낼 때 SHM 또는 RDMA를 선택합니다. 임계값이나 지원 기능이 없으면 허용 범위 안에서 일반 전송을 쓴다 |
| `inline_only` | UDS나 TCP의 gRPC 본문을 사용한다 |
| `require_shm` | 로컬 SHM 협상이 실패하면 연결을 거절한다 |
| `require_rdma` | 양쪽이 명시한 RDMA 경로를 쓸 수 없으면 연결을 거절한다 |

수신자가 특정 경로를 강제하면 송신자도 같은 필수 모드로 설정합니다. `auto`의 전환 크기는 송신자 설정입니다. 예제의 256KiB는 동작 시험을 위한 값입니다. YAML을 변경하거나 고정 주소의 수신 프로세스를 재기동하면 `Peer`를 새로 만듭니다. mDNS가 찾은 IP도 설정에 고정한 `rdma_ipv4`가 있으면 그 값과 일치해야 합니다.

1. `send()` 성공은 로컬 큐 접수까지 의미합니다. 이후 실패 건수는 `failed_sends()`로 읽습니다. 처리 확인에는 `ask()`를 사용합니다. 반환된 future의 결과는 실제 전송 경로, 바이트 수, 수신자 응답을 담습니다.
2. 송신 대기열의 기본 한도는 Peer당 32건·64 MiB입니다. [`queue_slots`](src/net/constraints.hpp)로 건수 한도를 1~32 사이에서 정할 수 있습니다. 접수 거절 시 기존 프레임은 호출자에게 남습니다. `close()` 후에는 신규 접수를 차단하고 접수분을 처리합니다. 송신 중인 데이터, 이미 할당한 프레임과 gRPC 내부 버퍼는 대기열 예산과 별도입니다.
3. SHM과 RDMA는 수신자가 `Reserve`에서 일회용 32바이트 토큰을 발급합니다. 수신 서버당 예약 및 실행 중인 요청을 합해 32건·64MiB를 허용합니다. 시간 만료, 세대 변경, 크기 불일치, 중복 등록을 차단합니다. 유효한 `Deliver`만 처리기를 호출합니다.
4. 입력 준비부터 실행까지 기한을 확인합니다. 취소는 실행 전에 확인하며 진행 중인 gRPC에는 취소를 요청합니다. 이미 시작한 처리기나 보조 채널 I/O는 즉시 멈춘다고 보장하지 않습니다. 응답 유실 시 `uncertain`을 보존합니다. 자동 재전송이나 전송 경로 변경은 하지 않습니다. 영구 중복 제거 기능은 없습니다.

## RDMA 선택 빌드

`-DAXON_WITH_RDMA=ON`으로 빌드하고 두 끝의 `grpc` 설정에 `bulk.rdma_ipv4`와 `bulk.rdma_port`를 지정합니다. IP는 TCP 상대와 같은 패브릭 주소여야 합니다. `require_rdma` 또는 측정한 전환 크기와 `auto`를 사용합니다. 활성 장치가 없으면 필수 모드는 시작하지 못합니다.

**신뢰하는 격리망 전용입니다.** 제어 RPC에는 상호 TLS를 사용합니다. RDMA 본문과 전송 토큰은 별도 평문 rsocket 스트림을 사용합니다. 이 경로에서는 전송별로 연결을 열고 RDMA 라이브러리가 메모리 관리를 담당합니다. 애플리케이션이 직접 등록한 메모리 풀이나 단방향 RDMA WRITE, 종단 간 무복사를 보장하지 않습니다.

### AXON RDMA 통합 시험

[axon_rdma_pair](tests/rdma_pair.cpp)는 별도 프로세스의 `Peer.ask()`와 `Server`를 연결합니다. 두 쪽 모두 `require_rdma`를 사용합니다. 4KiB, 64KiB, 512KiB, 1MiB, 512KiB를 순서대로 보내고 두 번째 512KiB에는 다른 데이터를 넣습니다. 4KiB는 일반 RPC에 들어가는 크기여도 RDMA로 전달해야 합니다. 수신자는 모든 바이트와 호출 순서를 확인하고 송신자는 협상 경로, 응답 경로, 길이, 프레임별 응답 값을 확인합니다.

두 호스트에 같은 AXON 버전을 빌드합니다. 아래 예제의 `10.77.0.1`은 **수신 측 RDMA 인터페이스의 IPv4**로 바꿉니다. InfiniBand는 IPoIB 주소를 사용합니다. 양쪽에서 이 주소로 gRPC와 RDMA 연결이 가능해야 합니다.

```bash
cmake -S . -B build-rdma -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DAXON_WITH_RDMA=ON
cmake --build build-rdma --target axon_rdma_pair rdma_test -j4
```

수신 호스트에서 일회용 인증서를 만듭니다. 새로 생성한 디렉터리의 `client/`만 송신 호스트의 전용 디렉터리로 안전하게 복사합니다. 서버 키는 수신 호스트에 둡니다. 테스트 인증서의 유효 기간은 하루이며 시험 후 양쪽 키를 폐기합니다.

```bash
# 수신 호스트에서 한 번 실행
bash tests/rdma_certs.sh 10.77.0.1 build-rdma/tls
# client/ 복사 후 수신 호스트에서 실행
build-rdma/axon_rdma_pair server 10.77.0.1 48540 48541 build-rdma/tls/server
# AXON LISTENING 출력 후 송신 호스트에서 실행
build-rdma/axon_rdma_pair client 10.77.0.1 48540 48541 build-rdma/tls/client
```

첫 번째 포트는 gRPC, 두 번째는 RDMA다. 양쪽에 `AXON PASS`와 `frames=5 bytes=2166784`가 출력되고 두 프로세스가 모두 코드 0으로 종료해야 성공입니다. Linux Soft-RoCE(RXE)에서도 같은 시험을 실행할 수 있습니다. 이 시험은 전송 정확성과 종료 동작을 확인합니다. 물리 링크의 대역폭과 지연은 별도로 측정해야 합니다.

한 호스트에서 확인하려면 로컬 패브릭 주소와 빈 포트를 지정합니다. `rdma_hardware`는 장치 경로에서 티켓 거부와 ACK 시간 초과 후 재전송 없이 다음 요청을 처리하는지 확인합니다. `rdma_e2e`는 임시 인증서를 생성하고 포트 불일치 거부와 위 두 프로세스 시험을 수행합니다. 장치 시험은 기본적으로 건너뜁니다.

```bash
AXON_RDMA_SMOKE_IPV4=10.77.0.1 AXON_RDMA_SMOKE_PORT=48541 AXON_RDMA_GRPC_PORT=48540 \
  ctest --test-dir build-rdma -R '^rdma_(hardware|e2e)$' --output-on-failure
```

## v0.5 KVM 게스트 측정 결과 · 2026-12-24

아래 기록은 현재 구현의 전송 시험과 빌드 옵션 및 실행 시점이 다릅니다.

<details>
<summary><strong>v0.5의 측정 환경과 전송 크기별 왕복 시간</strong></summary>

같은 VM 안의 두 프로세스를 사용했습니다. g++ 13.3 Release, gRPC 1.51.1, protobuf 3.21.12, yaml-cpp 0.8, RDMA 모듈 활성 빌드입니다. 각 조합에서 5번 예열한 뒤 100회씩 세 프로세스 쌍으로 반복했습니다. 각 실행의 p50과 p99를 따로 계산한 뒤 각각의 중앙값을 표시합니다. [실행별 CSV](benchmark-kvm-20261224.csv)에 송신 프로세스의 프레임당 평균 CPU 시간도 포함했습니다.

아래 값은 **p50 / p99 왕복 시간**이며 단위는 ms다.

| 본문 | gRPC/UDS | 일반 배열 → SHM | 준비된 SHM | TCP gRPC + mTLS 루프백 |
|---|---:|---:|---:|---:|
| 64 KiB | 0.509 / 0.733 | 0.851 / 1.092 | 0.716 / 0.860 | 0.833 / 0.990 |
| 256 KiB | 1.279 / 2.164 | 1.025 / 1.428 | 0.680 / 0.895 | 2.187 / 2.705 |
| 1 MiB | 4.021 / 6.156 | 1.850 / 2.242 | 0.878 / 0.999 | 7.103 / 9.451 |
| 4 MiB | 15.313 / 20.070 | 4.842 / 6.033 | 1.488 / 1.638 | 20.619 / 25.756 |
| 16 MiB | 58.574 / 75.115 | 22.073 / 25.927 | 4.514 / 5.450 | 68.749 / 101.459 |

- [측정 코드](tests/integration.cpp)는 한 번에 하나씩 같은 합성 프레임의 핸들을 제출합니다. 큐 접수, 전송, 수신자가 원본과 전체 바이트를 대조하는 시간과 처리 응답을 포함합니다. 최초 연결과 원본 생성은 제외했습니다. 100회 표본에서 계산한 p99는 드문 지연을 추정하기에는 표본이 적습니다.
- 일반 배열 → SHM은 호출마다 memfd를 만들고 본문을 한 번 복사합니다. 준비된 SHM은 측정 전에 작성·봉인한 버퍼를 재사용합니다. 매번 새 데이터를 만들고 봉인하는 비용은 이 열에 포함되지 않습니다. 테스트는 직접 비교를 위해 UDS 본문 한도를 32MiB로 올렸습니다. 운영 서비스의 한도는 변경하지 않았습니다.
- 이 VM의 측정 지점 중 SHM 두 방식의 p50·p99와 송신 CPU 시간이 모두 UDS보다 낮아지는 첫 크기는 256KiB였습니다. 예제의 임계값을 이 VM에서 검토할 출발점으로 쓸 수 있습니다. 실제 새 프레임 생성 비용, 동시성, VM 간 링크 및 RDMA는 배포 환경에서 따로 측정해야 합니다.
- 릴리스에서 설정·SHM·RDMA 장치 부재 처리·프로토콜·통합 시험을 각각 3회 통과했습니다. RDMA 비활성 Debug에서 AddressSanitizer와 UndefinedBehaviorSanitizer로 같은 범위를 통과했습니다. 이 게스트에는 활성 RDMA 장치가 없어 실장치 시험을 건너뛰었습니다. 실서비스나 주문 경로에서는 실행하지 않았습니다.

</details>

## 문서 안내

| 목적 | 안내와 예제 |
|---|---|
| 보드에 설치하고 자원 한도 정하기 | [설치와 메모리 예산](docs/embedded-runtime.ko.md) · [CPU 자동 설정](benchmarks/runtime.ko.md) · [런타임 YAML](runtime.example.yaml) |
| 연산 계획과 라이브러리 선택하기 | [배열과 그래프](docs/arrays.ko.md) · [OpenBLAS·oneMKL](benchmarks/providers.ko.md) · [oneTBB와 배치 처리](benchmarks/dispatch.ko.md) |
| GPU로 전송하고 결과 받기 | [고정 메모리와 CUDA](docs/cuda-engine.ko.md) · [GEMV → RFFT 예제](tests/array_bench.cpp) |
| 작업 기한과 코어 배치 확인하기 | [실행 정책과 메모리 잠금](docs/execution.ko.md) · [슬롯과 CPU 격리 진단](docs/rt-slots.ko.md) · [KVM 시험의 물리 코어 중복 검사](docs/rt-slots.ko.md#kvm-시험의-물리-코어-중복-검사) |
| 다른 스레드나 프로세스에 넘기기 | [로컬 작업자와 공유 슬롯](docs/local-pipeline.ko.md) · [Peer API](include/axon/net/peer.hpp) · [Bulk 설정](bulk.example.yaml) |
| C 코드와 연결하기 | [배열 ABI](include/axon/array.h) · [수치 ABI](include/axon/numeric.h) · [메모리 ABI](include/axon/memory.h) · [런타임 ABI](include/axon/runtime.h) |

<p align="center">
  <a href="#빠른-시작">빠른 시작으로 돌아가기</a> ·
  <a href="proto/bulk.proto">Bulk v0.6 · Protocol v1</a> ·
  <a href="include/axon/math.h">Math ABI v1</a> ·
  <a href="include/axon/memory.h">Memory ABI v1</a>
</p>
