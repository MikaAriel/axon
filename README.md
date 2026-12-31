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
  <strong>당신의 Python 프로젝트를 가속해 보세요!</strong><br>
  AXON은 반복 계산, AI 추론, 실시간 데이터 처리에 필요한 메모리와 실행 자원을 효율적으로 활용하는 오픈소스 C++23 런타임입니다.<br>
  익숙한 NumPy 배열은 그대로 사용하면서, C++의 실행 계획과 작업 공간을 재사용할 수 있습니다. Linux 임베디드 보드부터 CPU·GPU 서버까지, 프로젝트에 맞는 실행 경로를 찾아보세요.
</p>

<p align="center">
  <a href="#ai-적용-분야">AI 적용 분야</a> ·
  <a href="#빠른-시작">빠른 시작</a> ·
  <a href="#python과-numpy-연동">Python</a> ·
  <a href="#라이브러리-구조">라이브러리 구조</a> ·
  <a href="#axon-inference">모델 추론</a> ·
  <a href="#베어메탈에서-pytorch와-비교">실측 결과</a> ·
  <a href="#자동-설정과-실행-중-감시">자동 설정</a> ·
  <a href="#메모리-구조와-명령-순서">메모리와 실행 순서</a> ·
  <a href="#cuda-데이터-이동">CUDA</a> ·
  <a href="#공동-연산과-분산-실행">공동 연산과 분산 실행</a> ·
  <a href="#데이터베이스">데이터베이스</a> ·
  <a href="#빌드">빌드</a> ·
  <a href="#테스트한-하드웨어">하드웨어</a> ·
  <a href="#프로파일">프로파일</a>
</p>

<p align="center">
  <a href="#버퍼와-객체를-미리-확보하기"><img src="docs/assets/readme/memory.svg" width="23%" alt="Memory · 버퍼와 객체 풀"></a>
  <a href="docs/arrays.ko.md"><img src="docs/assets/readme/compute.svg" width="23%" alt="Compute · 통합 배열과 연산 그래프"></a>
  <a href="docs/rt-slots.ko.md"><img src="docs/assets/readme/realtime.svg" width="23%" alt="Realtime · 고정 슬롯과 CPU 격리"></a>
  <a href="#전송-경로"><img src="docs/assets/readme/transport.svg" width="23%" alt="Transport · 전송 경로"></a>
</p>

## AXON을 만나보세요

Python으로 만든 프로그램에서 같은 계산을 반복하고 있나요? AI 모델을 실행하거나 센서 데이터를 처리할 때, 계산뿐 아니라 데이터를 옮기고 버퍼를 확보하는 데에도 시간이 듭니다. AXON은 그 과정까지 최적화할 수 있도록 만들어졌습니다.

- **Python 프로젝트를 더 효율적으로:** 익숙한 NumPy 배열과 인터페이스로 행렬 연산·FFT를 준비하고 반복 실행해 볼 수 있습니다. [Python 예제로 시작하기](#python과-numpy-연동)
- **AI 모델을 가볍게 실행:** 지원되는 정적 FP32 모델을 변환해 C++ 또는 선택적 CUDA 추론 경로에서 실행해 보세요. [모델 추론 알아보기](#axon-inference)
- **지연을 직접 확인:** 메모리 풀, 고정 슬롯, CPU/GPU 실행 경로와 프로파일링을 활용해 자신의 장비에서 성능을 측정할 수 있습니다. [프로파일 활용하기](#프로파일)
- **다양한 환경으로 확장:** 임베디드 Linux부터 서버, 공유 메모리, 네트워크와 DB까지 앱의 데이터 흐름에 필요한 기능을 선택할 수 있습니다. [라이브러리 구조 살펴보기](#라이브러리-구조)

혼자 모든 설정을 이해한 뒤 시작할 필요는 없습니다. 작은 예제로 먼저 경험해 보고, 필요한 기능을 하나씩 더해 보세요. AXON은 MIT 라이선스로 공개되어 있습니다. 새로운 적용 사례와 피드백을 언제든 환영합니다.

## AI 적용 분야

AXON은 **Physical AI, 로보틱스, 엣지 AI, AI 추론 서비스 및 방산·항공우주 소프트웨어 개발**에서 반복 계산과 데이터 흐름을 효율적으로 실행하기 위한 기반 라이브러리로 사용할 수 있습니다. 다음 분야의 개발자들이 AXON을 활용하고, 실제 워크로드와 실측 결과를 공유해 주기를 바랍니다.

| 분야 | 적용 예시 | 관련 AXON 기능 |
|---|---|---|
| Physical AI · 로보틱스 | 센서 입력 전처리, 로봇 상태 추정·정책 모델 추론 | [주기 실행 슬롯](docs/rt-slots.ko.md), [수치 커널](docs/numeric-kernels.ko.md), [모델 추론](docs/inference.md) |
| Edge AI · 임베디드 AI | Linux 임베디드 장치의 로컬 추론, 반복 센서 처리 | [경량 런타임](docs/embedded-runtime.ko.md), 메모리 풀, [자동 프로파일링](docs/automatic-profiling.ko.md) |
| 산업 AI · 스마트 팩토리 | 설비 상태 모니터링, 이상 탐지, 머신 비전 모델의 입력·출력 처리 | [프레임 전달](docs/cpu-frames.ko.md), [배열과 그래프](docs/arrays.ko.md), [CUDA](docs/cuda-engine.ko.md) |
| 방산·항공우주 소프트웨어 개발 | 개발·시험 환경의 반복 연산, 장비 상태 진단, 유지보수 데이터 분석 | [실행 환경 및 자원](docs/embedded-runtime.ko.md), [수치 커널](docs/numeric-kernels.ko.md), [로컬 데이터 전달](docs/local-pipeline.ko.md) |
| AI 추론 인프라 | CPU/GPU 추론, 다중 요청의 지연 측정, 이기종 데이터 전송 | [추론 세션](docs/inference-session.ko.md), [지연 계약](docs/inference-latency.ko.md), [DB-추론 파이프라인](docs/database-inference.ko.md) |

이는 기존 런타임 기능을 적용할 수 있는 분야이며, 완성된 로봇 제어·비전 스택이나 모든 모델의 지원, 하드 실시간 또는 안전 인증을 의미하지 않습니다. 실제로 적용할 때에는 대상 장치와 부하에서 정확도, 지연, 마감 누락을 검증하는 것이 중요합니다. [예제와 실측 기록](benchmarks/)을 살펴보고 [기여 안내](CONTRIBUTING.md)를 통해 새로운 사용 사례를 공유해 주세요.

## 빠른 시작

처음이라면 이미 익숙한 언어나 작업부터 선택해 보세요. 몇 줄의 예제로 AXON을 경험한 다음 프로젝트에 연결할 수 있습니다.

처음 쓴다면 [NumPy 계산](#python과-numpy-연동), [C++ SDK](#cpp-sdk), [모델 추론](#cpu에서-첫-모델-실행하기), [DB 조회와 저장](#데이터베이스) 중 자신에게 필요한 예제부터 시작해 보세요. 기존의 명시적 초기화, 배열 서술자, 인덱스 기반 상수와 CLI 위치 인자도 계속 사용할 수 있습니다.

| 앱에서 하려는 일 | 시작할 API | 재사용하는 자원 |
|---|---|---|
| 새 NumPy 배열에 같은 가중치 적용 | [`rt.prepare_product(x, w)`](#python과-numpy-연동) | 가중치 사본, 작업 공간, 기본 출력 |
| 고정된 배열에 입력값만 갱신 | [`rt.prepare_matmul`](#고정-버퍼와-fft), `rt.prepare_chain` | 입력·출력 바인딩과 중간 버퍼 |
| 정적 FP32 모델을 C++로 추론 | [`inference::Engine`과 AXIR 변환](docs/inference.md) · [정적 텐서 변환과 CUDA 참조 검증](docs/inference.md#packed-tensor-graphs) · [재현 벤치마크](benchmarks/inference/) | 상주 가중치, 마지막 사용 시점에 맞춰 재사용하는 버퍼 |
| GPU 없이 CPU로 모델 실행 | [CPU 실행·선택 기준과 TensorRT 연동 설계](docs/inference-cpu.ko.md) · [합성 실험](benchmarks/inference/cpu_tiles.py) | 단일 입력 내적, 캐시 크기에 맞춘 행 분할, 스레드 상한 |
| TensorRT 엔진을 C++에서 실행 | [TensorRT 슬롯과 전송 비교](docs/inference-tensorrt.ko.md) | 고정 장치 주소, pinned 입력·출력, 완료 후 결과 공개 |
| 모델별 자원과 요청 마감 관리 | [실행 계약과 전용 슬롯](docs/inference-latency.ko.md) · [단독·혼합 부하 시험](benchmarks/inference/latency.md) | SM 분할 검증, 전송 제한, 마감 전 거절 및 결과 수명 관리 |
| 모델과 목표 지연으로 실행 경로 선택 | [자동 설정](#자동-설정과-실행-중-감시) · [Session 준비·설명·실행](docs/inference-session.ko.md) · [CPU 단독·혼합 측정](benchmarks/inference/session.md) | 장치 조사, 두 구간 실측, 프로파일 재검증, 엄격한 접수 제한 |
| C++에서 주기적으로 프레임 처리 | [`Runtime::prepare_gemv`](#cpp-sdk), [`SlotWorker`](docs/rt-slots.ko.md) | 수치 연산 계획, 고정 슬롯, 메모리 풀 |
| GPU에 가중치를 유지하며 입력 교체 | [`rt.prepare_cuda_slots`](#cuda-데이터-이동) | GPU 배열, 전송 버퍼, 실행 스트림 |
| 프로세스나 서버 사이에 요청 전달 | [`Peer`, `Server`](#전송-경로) | 요청 슬롯과 통신 채널 |
| DB에서 한 값 읽기·여러 행 저장하기 | [`db::Pool`](#데이터베이스)의 `execute()`와 `execute_batch()` | 연결 풀 |
| DB 입력으로 추론하고 결과 소비 확인하기 | [`db::InferencePipeline`](docs/database-inference.ko.md) | 준비문, FP32 입력 버퍼, 추론 세션 |
| 주기 작업에서 DB 쓰기를 별도 스레드로 넘기기 | [`db::Worker`](#데이터베이스) | 고정 슬롯과 DB 연결 |

### Python 설치

Python에서 바로 경험해 보고 싶다면 CPU 패키지가 가장 간단한 시작점입니다.

Linux에서 CPython 3.10 이상과 해당 개발 헤더, C++23 컴파일러를 준비하고 저장소 루트에서 설치합니다. 배포 패키지 이름은 `axon-runtime`이고 코드에서는 `import axon`을 사용합니다.

```bash
python3 -m venv .venv
. .venv/bin/activate
CMAKE_BUILD_PARALLEL_LEVEL=2 python -m pip install .
python -m pip check
```

[CPU wheel](docs/install-python.ko.md)은 NumPy 2.x, 내장 CPU 커널과 로컬 작업자를 사용합니다. CUDA, 외부 BLAS, oneTBB 또는 gRPC가 필요하면 [CMake 빌드](#빌드)를 활용할 수 있습니다.

<a id="cpp-sdk"></a>

### C++ SDK

Python 없이 네이티브 앱에 연결하고 싶다면 C++ SDK도 사용할 수 있습니다. 작은 행렬·벡터 곱 예제로 함께 시작해 볼까요?

<details>
<summary>CPU SDK 설치부터 행렬·벡터 곱 실행까지</summary>

Linux에서 CMake 3.20 이상, Make, C++23을 지원하는 컴파일러와 표준 라이브러리를 사용합니다. 저장소 루트에서 [`cpu` 프리셋](CMakePresets.json)으로 빌드하면 gRPC 없이 CPU용 SDK를 `build/cpu/sdk`에 설치할 수 있습니다.

```bash
cmake --preset cpu
cmake --build --preset cpu
cmake --install build/cpu --component sdk
./build/cpu/sdk/bin/axon_profile --inspect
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
    auto runtime = axon::Runtime::start({.profile = axon::Profile::embedded, .numeric_only = true});

    const float a[]{1, 2, 3, 4, 5, 6}, x[]{1, 2, 3};
    float y[2]{};
    const auto matrix = axon::math::matrix(a, 3);
    auto plan = runtime.prepare_gemv(matrix, x, y);
    if (plan.execute(matrix, x, y) != AXON_OK) return 1;
    std::printf("%g %g\n", y[0], y[1]);
}
```

저장소 루트에서 빌드하고 실행하면 `14 32`가 출력됩니다.

```bash
cmake -S build/example -B build/demo -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/cpu/sdk"
cmake --build build/demo --parallel 2
./build/demo/axon_demo
```

입력 행렬의 크기와 메모리 배치가 같으면 `plan`을 재사용할 수 있습니다. `numeric_only`를 켜면 정수 연산 보정과 oneTBB 초기화를 건너뜁니다. 병렬 배치에는 이 옵션을 생략하면 됩니다.

`math::matrix(a, 3)`은 원소 수를 열 수 3으로 나눠 행 수를 구합니다. 빈 배열과 불완전한 행은 거부합니다. 행 끝에 패딩이 있으면 기존 `MatrixView`에 stride를 지정할 수 있습니다.

`ArrayContext`로 작업할 때도 같은 입력을 쓸 수 있습니다. `borrow_host`는 복사 없이 연속된 FP32·FP64 버퍼를 빌립니다. 열 수를 생략하면 열 벡터입니다. 빌린 배열과 모든 슬라이스의 마지막 사용 시점까지 원본 메모리의 주소와 수명이 유지되어야 합니다.

```cpp
auto ctx = runtime.arrays();
auto m = ctx.borrow_host(a, 3);
auto v = ctx.borrow_host(x);
auto result = ctx.empty_host<float>(2);
auto product = ctx.prepare_gemv(m, v, result);
product.execute(m, v, result);
```

</details>

## Python과 NumPy 연동

한 번 계산할 때는 `axon.matmul(x, w, out=out)`을 사용합니다. 프레임마다 같은 계산을 반복한다면 **루프 밖에서 계획을 준비**해 보세요. 준비에 필요한 비용을 반복마다 지불하지 않을 수 있습니다. 아래 코드는 센서 256개가 각각 보낸 값 3개에 같은 가중치를 적용합니다. 프레임마다 배열 주소가 달라도 한 번의 호출로 전체 행을 처리합니다.

```python
import axon
import numpy as np

rt = axon.Runtime(device="cpu")
x = np.ones((256, 3), dtype=np.float32)
w = np.array([[1], [2], [3]], dtype=x.dtype)
plan = rt.prepare_product(x, w, expected_calls=1000)

for frame in (x, 2 * x):
    print(plan(frame)[0, 0])  # 6.0, 12.0
```

- `prepare_product`는 준비할 때 가중치를 복사합니다. 원본 `w`를 바꿔도 계획은 그대로입니다. `(frame @ w) @ v`는 `rt.prepare_product(x, w, v)`로 준비합니다. `expected_calls`는 경로 선택에 쓸 예상 횟수입니다.
- 가중치도 매번 바뀌면 `plan = rt.prepare(lambda x, w: x @ w, x, w)`로 준비한 뒤 `plan(frame, w)`로 호출할 수 있습니다. 고정할 인수는 함수 매개변수 이름 `constants="w"` 또는 기존 순번 `constants=(1,)`으로 지정할 수 있습니다.
- `prepare`는 왼쪽부터 계산하는 2차원 행렬곱 식을 지원합니다. CPU에서는 C++이 형상·자료형·정렬·출력 권한을 확인하고 GIL을 해제해 계산합니다. 일반 Python 함수 전체를 컴파일하지 않습니다.
- 지원되는 입력은 기본 바이트 순서의 `float32` 또는 `float64` 배열입니다. 메모리는 정렬되어 있고 C 순서로 연속돼야 합니다. CPU에서 `rt.prepare`로 만든 계획은 출력과 겹친 가변 입력만 작업 공간에 복사합니다. `plan.transfer_stats["last_snapshot_bytes"]`에서 이 복사량을 확인합니다.
- `plan(frame)`은 다음 기본 출력 호출에서 같은 메모리를 덮어씁니다. 결과를 보관하려면 `plan(frame, out=dest)`에 별도 배열을 넘기거나 결과를 복사하면 됩니다. 실행 중에는 배열의 내용과 수명이 유지되어야 합니다. 동시 호출에는 계획과 출력을 각각 준비합니다.

[입력과 출력 계약](docs/python-boundary.ko.md) · [장치 자동 선택](docs/automatic-runtime.ko.md) · [프레임에 직접 쓰기](docs/cpu-frames.ko.md)

### 고정 버퍼와 FFT

배열 주소까지 일정하면 입력과 출력을 한 번 연결합니다. `execute()`는 매번 같은 배열을 사용합니다. 아래 예제는 풀에서 빌린 배열을 행렬곱의 출력과 실수 FFT의 입력으로 공유합니다.

```python
import axon
import numpy as np

rt = axon.Runtime(device="cpu")
a = np.arange(1, 769, dtype=np.float32).reshape(256, 3)
x = np.empty(3, dtype=a.dtype)
pool = axon.BufferPool(block_bytes=1024, slots=1)
out = pool.empty(256, dtype=a.dtype)
product = rt.prepare_matmul(a, x, out=out, expected_calls=1000)
fft = axon.prepare_fft(out, op="rfft")
graph = axon.graph([product, fft])

for weights in ((1, 2, 3), (3, 2, 1)):
    x[:] = weights
    spectrum = graph.execute()
    print(out[:2].tolist(), spectrum.shape)
```

첫 두 결과는 `[14.0, 32.0]`과 `[10.0, 28.0]`이고 스펙트럼 형상은 `(129,)`입니다. 고정 행렬곱의 입력과 출력은 겹치지 않아야 합니다. 풀 블록은 계획과 모든 뷰가 참조를 놓으면 반환됩니다. 실행에 쓴 커널과 공급자는 `product.kernel`과 `product.provider`에서, 선택 이유는 `rt.last_selection`에서 확인합니다.

| 요구 사항 | 사용 방법 |
|---|---|
| 고정 가중치의 원본이 바뀌어도 준비한 값 유지 | 같은 Runtime의 `rt.constant(B)`를 `rt.prepare_matmul`에 전달 |
| 여러 행렬을 차례로 곱할 때 중간 배열 재사용 | `rt.prepare_chain([A, B, C], out=out)`으로 준비하고 `execute()` 호출 |
| `(X @ W) @ V`의 큰 중간 배열 제한 | `rt.prepare`로 만든 CPU 계획에 [`tile_rows=4096`](docs/cpu-tiles.ko.md)처럼 행 수 지정. FP32 중간 폭 32라면 512 KiB 사용 |
| 다른 프로세스로 프레임 전달 | [`axon_frames.FrameWriter`](docs/cpu-frames.ko.md)로 Linux memfd에 직접 쓰고 봉인 후 읽기 전용으로 매핑 |

[Python API](docs/python.ko.md) · [센서와 FFT 예제](docs/sensor.ko.md) · [수치 커널과 SIMD](docs/numeric-kernels.ko.md)

## 라이브러리 구조

프로젝트 전체를 바꿀 필요는 없습니다. 필요한 기능을 골라 기존 앱과 함께 사용할 수 있도록 모듈별로 나누어 두었습니다.

| 모듈 | 주요 API | 구현 기능 |
|---|---|---|
| [런타임](include/axon/runtime.hpp) | `Runtime`, `RuntimeResources` | CPU 명령어와 자원 한도 조회, 연산 커널 선택, 작업자와 메모리 예산 관리 |
| [메모리](include/axon/memory.hpp) | `Pool`, `Arena`, `Frame` | 크기별 블록 사전 할당, 객체와 프레임 재사용, 스레드 간 일괄 반환 |
| [수치 연산](include/axon/numeric.hpp) | `NumericPlan`, `NumericBatchPlan` | 행렬·벡터 곱과 행렬곱(자체 SIMD 커널, OpenBLAS, oneMKL), 실수·복소수 FFT와 역변환(자체 커널, oneMKL) |
| [배열과 그래프](docs/arrays.ko.md) | `ArrayContext`, `ArrayPlan` | CPU·CUDA 배열 관리, 고정 호스트 메모리와 GPU 메모리 할당, 연산 간 중간 버퍼 재사용 |
| [모델 추론](#axon-inference) | `inference::Engine`, `inference::Session`, `inference::TensorRTSlot` | 정적 모델 준비, 장치별 실행 계획 검증, 전송과 마감 관리 |
| [실시간 작업](docs/rt-slots.ko.md) | `PeriodicTimer`, `SlotWorker` | 주기 실행, 고정 슬롯으로 작업 제출과 완료 회수, CPU 고정과 메모리 잠금 |
| [로컬 통신](docs/local-pipeline.ko.md) | `LocalPeer`, `SlotHub` | 프로세스 내부 작업자와 메시지 큐, 프로세스 간 공유 메모리 슬롯 |
| [네트워크](include/axon/net.hpp) | `Peer`, `Server` | Unix 도메인 소켓, 공유 메모리, gRPC와 상호 TLS, mDNS 서비스 탐색, 선택적 RDMA 전송 |
| [데이터베이스](docs/database.ko.md) | `db::Pool`, `db::Statement`, `db::Worker` | 연결 풀, 트랜잭션, 준비문, 배치 쓰기, 커서와 고정 슬롯 작업자 |
| [C 인터페이스](include/axon/runtime.h) | `axon_runtime`, `axon_buffer_pool` | 런타임과 [메모리](include/axon/memory.h), [수치 연산](include/axon/numeric.h), [배열](include/axon/array.h)용 C API |

<a id="모델-추론과-메모리-재사용"></a>

## AXON Inference

**고정된 FP32 모델을 한 번 준비하고 입력만 바꿔 실행합니다.** GPU가 없는 Linux 장비에서는 `inference` 프리셋으로 CPU 추론 SDK를 설치해 시작할 수 있습니다. PyTorch 모델은 변환 환경에서 AXIR로 내보냅니다. 추론 호스트에는 Python과 PyTorch가 필요 없습니다. C++ 실행 파일은 학습을 수행하지 않습니다.

[CPU·CUDA 커널 비교와 적용 조건](docs/isa-qualification.ko.md)에서 AVX2 행렬·벡터 곱과 CUDA 행 연산 7개의 선택 방법을 설명합니다. [DB 재현 시험](benchmarks/db/isa/README.md)에는 스냅샷 복사와 PostgreSQL 읽기 전체의 결과가 있습니다.

| 가지고 있는 모델 | 시작점 | 준비하는 자원 |
|---|---|---|
| 정적 PyTorch 모델 | [`torch.export` → AXIR v1](docs/inference.md#what-converts) · [고차원 중간 텐서](docs/inference.md#packed-tensor-graphs) | 변환기가 가중치와 연산을 저장합니다. 로더는 버전·형상·자료형·stride를 검사하고 가중치가 포함된 페이로드의 SHA-256을 확인합니다. |
| Python에서 AXIR 반복 실행 | [설치와 NumPy 바인딩](docs/inference-optimized.ko.md) · `axon.prepare`, `axon.load_cpu`, `bind`, `run` | `prepare`는 후보를 측정합니다. `load_cpu`는 측정을 생략하고 단일 CPU 엔진과 입출력 배열을 재사용합니다. |
| AXIR 파일과 예시 입력 또는 형상 | [`axon::prepare`](#자동-설정과-실행-중-감시) · [`Session::prepare`](include/axon/inference_session.hpp) · [`axon_infer_session`](docs/inference-session.ko.md) | 장치와 부하에 맞춰 실행 계획을 비교하고 가중치, 중간 버퍼와 요청 슬롯을 확보합니다. |
| 실행 설정을 직접 정한 AXIR | [`Engine::load`](include/axon/inference.hpp) · [`axon_infer`](docs/inference.md#c-api) | CPU 또는 지정 CUDA 장치에서 같은 실행 계획과 메모리를 반복 사용합니다. |
| 신뢰하는 TensorRT 10 엔진과 SHA-256 | [`TensorRTSlot::load`](include/axon/inference_tensorrt.hpp) · [`axon_infer_trt`](docs/inference-tensorrt.ko.md) | 별도 모듈에서 입력·출력 주소, 실행 컨텍스트, 스트림과 작업 공간을 고정합니다. |

AXIR 입출력은 연속된 행 우선 FP32 행렬 한 개씩입니다. 행렬곱, bias, 활성화, 원소별 연산, 행별 축약, softmax, LayerNorm과 제한된 단일 헤드 attention을 지원합니다. `export_packed`는 일부 1~4차원 중간 텐서와 배치 행렬곱을 변환합니다. 동적 형상, 다중 출력과 지원하지 않는 연산은 거부합니다. ONNX는 ORT 비교나 TensorRT 엔진 생성에 사용하며 AXIR 로더에서는 읽지 않습니다.

### CPU에서 첫 모델 실행하기

아래 예제에서는 작은 PyTorch 모델을 AXIR로 변환하고, CPU에서 실행한 결과가 원래 모델과 같은지 확인할 수 있습니다.

<details>
<summary>저장소 루트에서 SDK 빌드, 예제 모델 변환, 결과 검증까지</summary>

Linux에서 CMake 3.20 이상, Make, C++23 컴파일러와 OpenSSL 개발 파일을 준비합니다. 아래 예제는 NumPy와 PyTorch가 설치된 변환 환경에서 실행합니다. `export_model`은 변환 중 모델 코드를 실행합니다. 신뢰할 수 있는 CPU 모델을 `eval()`로 전환하고 연속된 2차원 CPU FP32 입력 하나를 전달하는 방식입니다.

```sh
cmake --preset inference
cmake --build --preset inference
cmake --install build/inference --component sdk
sdk="$PWD/build/inference/sdk"
work=$(mktemp -d)
cd "$work"
PYTHONPATH="$sdk/share/axon" python3 -B - <<'PY'
import torch
from axon_export import export_model

torch.manual_seed(5)
model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.SiLU(),
                            torch.nn.Linear(32, 8)).eval()
x = torch.randn(4, 16)
export_model(model, x, "demo.axir")
x.numpy().astype("<f4").tofile("input.f32")
model(x).detach().numpy().astype("<f4").tofile("expected.f32")
PY
```

고차원 중간 텐서는 `export_model(model, x, "demo.axir", packed=True)`로 변환할 수 있습니다. 이미 변환한 `ExportedProgram`은 `export(program, path)` 또는 `export_packed(program, path)`로 저장합니다.

바로 실행하려면 `axon_infer`에 모델, 입력과 새 출력 경로를 전달합니다. 이 도구는 기존 출력 파일을 덮어쓸 수 있습니다. 장치와 반복 횟수를 생략하면 CPU에서 첫 호출 후 한 번 측정합니다. 기존의 `5 100 -1`도 아래 옵션과 같습니다.

```sh
"$sdk/bin/axon_infer" demo.axir input.f32 direct.f32 --device cpu --warmup 5 --repeats 100
```

실행 경로를 비교하고 선택 근거를 보려면 `axon_infer_session`을 사용합니다. 이 도구는 새 출력 파일만 만듭니다. `--profiles`에 지정하는 디렉터리는 현재 사용자만 접근할 수 있어야 합니다. 두 도구 모두 `--device cpu`와 `--device=cpu`를 받으며, `--help`에서 각 도구가 허용하는 장치를 확인할 수 있습니다.

```sh
profiles=$(mktemp -d)
"$sdk/bin/axon_infer_session" demo.axir input.f32 output.f32 \
  --device cpu --cpu-threads 2 --mode latency --expected-calls 1024 --profiling auto --profiles "$profiles"
```

변환 환경에서 모든 출력 원소를 대조할 수 있습니다.

```sh
python3 -B - <<'PY'
import numpy as np
expected = np.fromfile("expected.f32", "<f4")
for path in ("direct.f32", "output.f32"):
    np.testing.assert_allclose(np.fromfile(path, "<f4"), expected, atol=1e-5, rtol=1e-4)
PY
```

</details>

반복 호출하는 앱은 `find_package(axon CONFIG REQUIRED COMPONENTS inference)`와 `axon::inference`를 사용합니다. 아래 예제는 `demo.axir`이 있는 디렉터리에서 실행합니다. 모델과 출력 공간은 한 번 준비하며, 입력과 출력은 겹치지 않아야 합니다.

```cpp
#include <axon/axon.hpp>
#include <chrono>
#include <iostream>
#include <vector>

int main() {
    using namespace std::chrono_literals;
    std::vector<float> x(4 * 16, 1.f);
    auto session = axon::prepare("demo.axir", x, {.latency = 1ms});
    std::cout << session.explain() << '\n';
    auto y = session.make_output();
    session.run(x, y);
    x.front() = 2.f;
    session.run(x, y);
}
```

`1ms`는 후보 선택에 쓰는 목표입니다. `make_output()`은 호출자가 소유하는 버퍼를 할당하므로 반복문 밖에서 한 번 호출하면 반복적으로 할당할 필요가 없습니다. `Engine`에서도 같은 방법으로 출력을 준비할 수 있습니다. 예시 입력은 프로파일 키에 포함됩니다. 재시작할 때마다 값이 바뀐다면 고정된 대표 입력을 사용하거나 예시 인자를 생략할 수 있습니다. 형상이나 재사용 횟수를 직접 지정할 때는 [`Goal`과 `Session::prepare`](docs/inference-session.ko.md)에서 `goal.input = {4, 16}`과 `goal.expected_calls = 1024`를 설정합니다.

### CPU와 GPU를 비교할 때

GPU가 언제나 더 빠른 것은 아니죠. 준비 시간과 데이터 이동까지 포함해 자신의 워크로드에 유리한 실행 경로를 찾아볼 수 있습니다.

`--expected-calls`에는 준비한 모델을 몇 번 사용할지, `--samples`에는 한 번의 측정에서 처리할 요청 수를 넣습니다. 둘의 기본값은 각각 128입니다. 지연 모드는 준비 비용을 예상 호출 수로 나눠 비교합니다. GPU가 보여도 허용되는 CPU 타일과 스레드 수를 함께 비교합니다. `explain()`의 `evidence`와 `cache_drift`에서 전체 탐색, 저장 후보 재측정과 성능 저하 여부를 확인할 수 있습니다.

준비와 결과 소비까지 포함한 [총시간 비교](benchmarks/inference/total.md)는 별도 프로세스에서 실행합니다. 아래 예시는 합성 입력으로 기본 CPU와 자동 선택을 비교합니다. 종료 코드 2는 채택 조건 미달입니다. 측정만으로 서비스 설정을 변경하지 않습니다.

```sh
PYTHONPATH="$sdk/share/axon" python3 -B -m axon_session_total demo.axir \
  --binary "$sdk/bin/axon_infer_total" --calls 1024 --samples 8
```

공유 CPU의 합성 모델에서 자동 선택의 총시간은 8표본으로 준비했을 때 기본 CPU 대비 128건에서 2.446배, 1,024건에서 0.734배였습니다. 1,024건을 결합 CPU와 비교한 값은 1.043배였습니다. 각각 독립 검증 6쌍의 비율 중앙값입니다. 세 경우 모두 선택 경로가 달라져 자동 승인을 거절했습니다. 같은 모델의 256행·2스레드 고정 경로는 1,024건에서 결합 CPU 대비 0.698배로 통과했고 4,096건에서는 첫 비교의 p99 악화로 탈락했습니다.

[실제 GPU를 포함한 별도 시험](benchmarks/inference/total.md#device-search-on-2026-12-29)에서는 같은 합성 모델로 CPU 4개와 CUDA 10개 경로를 비교했습니다. 1,024건에서 준비 후 p99 중앙값은 낮아졌지만 전체 탐색까지 포함한 총시간은 결합 CPU 대비 RTX A4000에서 3.824배, RTX PRO 4000 Blackwell에서 3.456배였습니다. 각 장비에서 6쌍 모두 총시간이 늘었고 일부 실행은 CPU를 선택했습니다. 두 조건 모두 탈락했습니다. 짧은 작업에서 매번 탐색하는 비용을 확인하고, 반복 요청에서는 준비한 세션을 재사용하는 편이 좋습니다.

별도 8×64 행렬곱에서 마감 1 ms, 주기 2 ms, 동시 2건, 배경 1,000건/초를 적용한 [고정 도착 시험](benchmarks/inference/total.md#scheduled-device-check)에서 결과 소비까지의 p99는 CPU 89.713 µs, A4000 241.294 µs, Blackwell 261.066 µs였습니다. 세 경로 모두 128건을 기한 안에 처리했습니다. 두 슬롯에 3건을 동시 요청한 조건은 모두 탈락했습니다. 이 표본은 하드 실시간을 보장하지 않습니다.

### 실행 경로와 메모리 선택

계산에 필요한 장치와 작업 공간을 효율적으로 관리하고 싶다면, AXON의 각 경로가 무엇을 재사용하는지 살펴보세요.

- **CPU**는 `NumericPlan`과 `GraphPlan`을 사용합니다. AVX2/FMA 결합, 전치 생략, L2 크기에 맞춘 행 분할과 스레드 수를 [지원하는 형상에서 비교](docs/inference-cpu.ko.md)합니다. 마지막 사용이 끝난 중간 버퍼는 다음 연산에 재사용합니다.
- **CUDA**는 `ArrayContext`와 `OperatorChain`에서 상주 가중치와 고정 호스트 메모리를 활용합니다. [CUDA Graph 재생, cuBLASLt, 선형층과 bias 결합, add와 정규화 결합, 분할 attention](docs/inference.md#storage-and-execution)에는 각각 적용 조건이 있습니다. `--device auto --cuda-idle`은 사용이 허가된 유휴 GPU 한 장의 전체 UUID를 `CUDA_VISIBLE_DEVICES`로 지정했을 때 CPU와 CUDA를 비교합니다. 장치 조사 실패 시 CPU 사용 사유를 남깁니다. 필수 SM 분할과 [CUDA 전용 참조 검사](docs/inference.md#cuda-only-reference-checks)는 실패하면 거절합니다.
- **선택과 재검증**은 `prepare`에서 진행합니다. `latency`는 지연과 준비 비용을, `throughput`은 구간 처리량을 비교합니다. `explain()`은 후보별 결과와 탈락 사유를 반환합니다. [프로파일](docs/inference-session.ko.md#프로파일과-계측)은 모델·가중치, 입력, 장치·드라이버, 빌드, 실행 설정과 경합 조건에 묶입니다. 기존 `axon_adaptive.workload_key`와 같은 키를 사용합니다. 조건이 달라지거나 만료되면 재평가합니다. 요청 처리 중에는 고정 크기 추적 버퍼를 쓰고 튜닝과 [CUPTI 수집](benchmarks/inference/packed.md)은 별도 단계에서 수행합니다.
- **TensorRT**는 `Session`의 자동 후보와 독립적입니다. 정적 2차원 FP32 입출력 한 쌍, 프로파일 하나, 보조 스트림이 없는 엔진을 사용합니다. `run()`은 장치 배열을 직접 연결하고 `run_pinned()`는 H2D, `enqueueV3`, D2H를 같은 스트림에서 처리합니다. 결과를 읽는 동안 덮어쓰기를 막고 완료가 불확실하면 슬롯을 격리합니다.

### 자동 설정과 실행 중 감시

매번 최적의 설정을 찾는 번거로움을 줄이고 싶다면 자동 프로파일링과 재검증 기능을 활용해 볼 수 있습니다.

[`axon::prepare`](docs/automatic-profiling.ko.md)는 자동 설정을 기본으로 사용합니다. CLI와 `Session::prepare`의 기본값은 `standard`입니다. 자동 설정을 켜려면 CLI에 `--profiling auto`를 주거나 C++에서 `goal.profiling = axon::inference::Profiling::automatic`을 지정하면 됩니다. CUDA 사용은 유휴 GPU에 대한 별도 허용이 필요합니다.

| 상황 | AXON의 동작 |
|---|---|
| 일반 모델을 처음 실행할 때 | 두 입력으로 후보의 정확도와 지연을 비교하고 사용자 전용 캐시에 선택 결과를 저장합니다. |
| 같은 조건으로 다시 시작할 때 | 저장 후보와 기준 경로를 다시 측정합니다. 성능이 계속 떨어지거나 목표를 놓치면 탐색 범위를 넓힙니다. |
| 주기와 마감을 함께 지정할 때 | [별도 검증](#주기-요청과-지연-검증)을 통과한 경로만 짧게 확인합니다. 기록이 없거나 만료·손상됐거나 조건이 바뀌면 시작을 거절합니다. |
| 실행 중 지연이 지속될 때 | [`session.performance()`](docs/performance-guard.ko.md)에서 p99, 거절 수와 재측정 요청을 확인합니다. 앱이 `try_background_credit()`을 확인하고 제출하는 선택적 작업의 허용량을 줄입니다. |

자동 준비 예산은 기본 2초입니다. 측정 단계 사이에서 초과 여부를 확인하므로 이미 실행 중인 GPU 호출이나 운영체제 대기를 중단할 수 없습니다. 일반 CPU 자동 세션은 모든 요청과 배경 작업이 끝난 뒤 [`session.refresh_if_needed(path, goal, example)`](docs/automatic-profiling.ko.md#실행-중-부하-변화)로 재측정할 수 있습니다.

CPU 런타임의 보정값을 재사용하려면 [`RuntimeOptions::automatic()`](docs/profile-cache.ko.md)으로 캐시를 켭니다. DB에서 입력을 읽고 결과를 저장하는 앱은 [`db::AutomaticProfiles`](docs/database-inference.ko.md)로 별도 검증한 경로를 선택합니다. 프로파일을 고를 때 운영 DB에 시험 쿼리를 보내지 않습니다.

[합성 CPU 재시작 시험 10쌍](benchmarks/inference/automatic.md)에서 같은 단일 슬롯 경로를 사용했습니다. 최초 별도 검증에는 230.78 ms가 들었습니다. 자동 시작은 검증한 시간표의 재생을 생략해 준비 비용을 줄였습니다.

| 측정 구간의 중앙값 | 전체 재생 `standard` | 승인 기록 확인 `auto` |
|---|---:|---:|
| 세션 준비 | 227.68 ms | 16.70 ms |
| 준비 후 추론 1회와 결과 합산 | 85.82 µs | 78.72 µs |

### 주기 요청과 지연 검증

평균 속도뿐 아니라 예정된 요청이 제시간에 끝나는지도 궁금하실 수 있습니다. 아래 기능은 결과가 소비될 때까지의 시간을 검증하는 데 도움이 됩니다.

`try_submit_at`의 예정 시각부터 앱의 결과 처리까지 재려면 [`Session::try_consume`](docs/inference-session.ko.md#앱의-소비-시간)에서 복사나 집계를 수행합니다. 결과를 사용하기 전에는 반환된 티켓과 성공 여부, `uncertain`, `late`, `delivery_late`의 확인이 필요합니다.

첫 모델 예제와 같은 셸에서 아래 두 단계로 검증을 경험해 볼 수 있습니다. 첫 명령은 100 ms마다 두 건씩 총 네 건을 제출하는 시간표를 여러 구간에 걸쳐 검증합니다. 마감은 예정 시각부터 50 ms입니다. 두 번째 명령은 승인 기록과 실제 출력을 확인합니다. 두 명령은 서로 다른 새 출력 파일을 사용합니다. `--concurrency`는 회수하지 않은 티켓 수의 상한입니다.

```sh
profiles=$(mktemp -d)
run_axon_periodic_demo() {
  "$sdk/bin/axon_infer_session" demo.axir input.f32 "$profiles/$1.f32" \
    --device cpu --mode strict --deadline-us 50000 --period-us 100000 \
    --concurrency 2 --burst 2 --samples 4 --repeats 2 --async \
    --profiles "$profiles" --profiling "$1"
}
run_axon_periodic_demo qualify && run_axon_periodic_demo auto
```

`qualify`는 전체 검증을 통과하면 `.qualified`를 저장하고 `auto`는 유효한 기록을 읽습니다. 기본 `standard`는 주기 시험을 매번 실행하며 자동 시작용 승인을 저장하지 않습니다. 검증과 시작에는 동일한 실행 파일, 모델, 예시 입력, 장비와 부하 조건이 필요합니다. C++ 앱은 해당 앱에서 [두 단계를 직접 실행](docs/automatic-profiling.ko.md#주기가-있는-요청)해야 합니다. CLI에서 만든 기록은 다른 실행 파일에 적용할 수 없습니다.

구간당 표본 네 건은 동작 확인용입니다. 실제 서비스에서는 대표 부하에서 충분한 반복 검증이 필요합니다. 검증 결과는 관측한 조건에서만 유효하며 하드 실시간을 보장하지 않습니다.

`strict`는 예상 처리 시간과 남은 마감을 비교해 접수합니다. [고정 도착 시험](benchmarks/inference/arrivals.md)은 빈 슬롯을 기다리지 않습니다. 모든 예정 요청을 분모에 넣고 제출 지연, 슬롯 부족, 건너뜀, 거부, 만료, 늦은 완료, 완료 여부 불명과 실행 오류를 구분합니다. 같은 전경·배경 도착표로 튜닝과 독립 검증을 나눕니다. 배경 처리량 하한까지 만족하는 후보가 없으면 C++은 `NotQualified` 예외를 던지고 CLI는 종료 코드 2와 `qualified=false`를 반환하며 새 출력 파일을 만들지 않습니다. [비동기 API](docs/inference-latency.ko.md#마감과-소유권)에서는 `try_submit_at`으로 원래 도착 시각을 전달합니다. 취소를 요청한 티켓도 `try_take`로 회수해야 합니다.

<details>
<summary>모델별 자원 예산, SM 분할과 보장 범위</summary>

- [`ResourcePool`과 `DeadlineService`](docs/inference-latency.ko.md)는 참여하는 모델의 인스턴스 수, 장치·pinned 메모리와 슬롯 사용을 제한합니다. 실행 시 중간 버퍼는 `--arena-bytes`로, 검증 기준과 실행 후보가 동시에 쓰는 arena 합은 `--prepare-arena-bytes`로 제한합니다. IR 연산과 전송에는 `--max-work`와 `--max-dma-bytes`를 사용합니다. 가중치와 드라이버 내부 할당 등은 arena 한도에서 제외됩니다.
- 단일 고정 가중치 행렬곱은 전경·배경의 실제 SM 수와 스트림 소속을 확인하고 스트림별 cuBLAS 작업 공간을 확보합니다. 배경 DMA는 `chunk_bytes`와 `chunks_per_wait`로 선행 제출량을 제한합니다. 전용 큐, Green Context 또는 분할 전송을 쓰는 경로에서는 [그래프 재생을 허용하지 않습니다](docs/inference-latency.ko.md#실행-경로-선택).
- Green Context로 SM을 나눠도 L2, HBM, PCIe와 복사 엔진을 공유합니다. 스트림 우선순위는 DMA에 적용되지 않으며 실행 중인 작업을 선점하지 않습니다. `--affinity`는 CPU 고정을, `--require-rt-kernel`은 PREEMPT_RT 확인을 요청합니다. `SCHED_DEADLINE`을 자동으로 적용하지 않습니다. [Triton 언어의 AOT 시험과 NVIDIA Triton Inference Server](docs/inference-latency.ko.md#두-가지-triton의-적용-범위)는 별개이며 자동 실행 경로에 포함하지 않았습니다.

**측정값은 시험한 장비와 부하에서만 유효합니다.** 최악 실행 시간(WCET)을 증명하거나 무제한 경쟁과 장치 오류에서 하드 실시간성을 보장하지 않습니다.

</details>

### 베어메탈에서 PyTorch와 비교

**입력 모양과 실행 방식에 따라 가장 빠른 경로가 달랐습니다.** 2026-12-31에 Xeon w3-2423, RTX PRO 4000 Blackwell, RTX A4000에서 같은 FP32 입력을 사용했습니다. 매 요청마다 호스트에서 출력 전체를 FP64로 더할 때까지 쟀습니다. 다음은 [2차 커널 시험](benchmarks/inference/kernel-followup.ko.md)의 요청당 **p50 / p99**입니다. 단위는 µs이며 작은 값이 빠릅니다.

| 모델과 장치 | PyTorch | AXON 기존 | AXON 신규 |
|---|---:|---:|---:|
| Attention 32×64 · Xeon 1스레드 | eager 33.34 / 39.09 | AVX2 23.05 / 25.35 | **AVX-512 6.82 / 6.91** |
| MLP 8×64 · Python 1스레드 | eager 27.81 / 32.45 | `prepare` 7.89 / 8.49 | **`load_cpu` 7.38 / 7.92** |
| MNIST 배치 32 · Xeon 1스레드 | eager 138.19 / 165.14 | **32열 83.47 / 96.49** | 64열 83.76 / 98.06 |
| MNIST 배치 128 · Xeon 1스레드 | eager 409.33 / 483.04 | 32열 340.17 / 403.64 | 64열 348.04 / 402.82 |
| MNIST 배치 32 · Xeon 4스레드 | eager 77.00 / 100.28 | 32열 **27.06** / 47.37 | 64열 35.62 / **43.48** |
| MNIST 배치 128 · Xeon 4스레드 | eager 187.30 / 229.06 | **32열 102.42 / 114.04** | 64열 102.60 / 114.95 |
| Attention 32×64 · RTX PRO 4000 | Graph 35.87 / 39.48 | **융합 그래프 17.42 / 23.17** | warp 그래프 19.66 / 28.23 |
| Attention 32×64 · RTX A4000 | Graph 40.04 / 49.06 | **융합 그래프 29.75 / 38.43** | warp 그래프 29.93 / 38.61 |

- **짧은 Attention**은 고정 K/V, 폭 64, 64토큰, 질의 32개입니다. CPU에서 K를 16토큰 단위로 재배열하고 V를 네 질의가 공유해 eager 대비 p50의 대응 시간비가 **4.89배**였습니다. 95% 구간은 4.31~4.98배입니다. ONNX Runtime(ORT)은 12.79 / 15.93µs였습니다. 이 입력에서 두 GPU를 각각 허용한 `Session`은 모두 CPU AVX-512를 골랐습니다.
- **Python 앱**에서 [`axon.load_cpu(model, fuse=True)`](docs/inference-optimized.ko.md)는 자동 탐색을 생략합니다. 이 MLP에서 시작부터 첫 소비까지 `prepare` 367.53ms, `load_cpu` 323.22ms, ORT 277.63ms였습니다. 두 AXON 호출의 반복 p50 시간비 구간은 0.98~1.15배로 우위가 불확실합니다.
- **CPU 배치와 GPU 커널**은 실제 형상으로 비교하세요. MNIST 배치 128·1스레드에서 ORT는 334.93 / 389.51µs로 두 패널보다 빨랐습니다. 4스레드에서 32열 패널은 초당 9,542건을 처리했지만 관측 최대 지연은 1.85ms였습니다. GPU의 새 warp 경로도 256스레드 융합 경로를 일괄 대체할 근거가 없었습니다.

<details>
<summary>2차 추론 시험 전체 8개 조건과 37개 경로 · 준비, 첫 결과, p50·p95·p99·최대, 처리량과 메모리</summary>

[실행 조건과 재현](benchmarks/inference/kernel-followup.ko.md) · [경로별 CSV](benchmarks/inference/kernel-results/inference.csv) · [대응 비교와 95% 구간](benchmarks/inference/kernel-results/pairs.csv) · [프로세스 기록과 주기 검증](benchmarks/inference/kernel-results/measurements.json.gz) · [SHA-256](benchmarks/inference/kernel-results/measurements.sha256)

- 각 경로를 새 프로세스로 10회 실행하고 라운드마다 순서를 뒤집었습니다. 370개 프로세스에서 각각 입력 32개를 순환해 4,096건을 처리하고 100회 더 예열한 다음 2,000건씩, **총 740,000건**의 지연을 측정했습니다. 표의 분위수는 프로세스별 분위수의 중앙값입니다. 시간비는 같은 라운드끼리 나눈 값의 중앙값입니다.
- 준비 열은 작업자 내부의 모델 준비 구간입니다. PyTorch 모듈 로딩은 이 구간보다 앞섭니다. 시작 비용을 비교하려면 프로세스 실행부터 첫 출력 소비까지인 첫 결과 열을 보세요. 파일 변환은 별도입니다. 처리량은 1,024번째부터 4,096번째까지의 구간이며 한 배치가 한 요청입니다.
- RSS는 프로세스 최고치, VRAM은 NVML 50ms 간격의 관측 최고치입니다. 짧은 할당은 놓칠 수 있습니다. CPU 시험과 GPU 제어 스레드를 다른 논리 CPU에 배치했고 일부 시간대는 겹쳤습니다. 두 GPU는 순차 사용했습니다.
- `native-python`은 `axon.prepare`, `fixed-python`은 `axon.load_cpu`, `bridge`는 실험용 ctypes 바인딩입니다. GPU에서 `graph`는 PyTorch CUDA Graph입니다. AXON `dense`와 `warp`는 질의당 각각 256·32스레드를 사용합니다. `-replay`는 계산 그래프 재생을 뜻합니다.

**Attention 32×64 · CPU 1스레드**

| 실행 경로 | 준비 ms | 첫 결과 ms | p50 µs | p95 µs | p99 µs | 최대 µs | 요청/s | RSS MiB | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `eager` | 6.43 | 2,222.06 | 33.34 | 36.99 | 39.09 | 62.89 | 29,264 | 743 | — |
| `ort` | 46.05 | 281.70 | 12.79 | 15.32 | 15.93 | 36.72 | 74,770 | 75 | — |
| `blocked` | 1.37 | 45.11 | 23.05 | 23.69 | 25.35 | 81.93 | 43,128 | 188 | — |
| `vectorized` | 1.34 | 45.48 | 6.82 | 6.86 | 6.91 | 26.37 | 146,297 | 188 | — |

**MLP 8×64 · CPU 1스레드**

| 실행 경로 | 준비 ms | 첫 결과 ms | p50 µs | p95 µs | p99 µs | 최대 µs | 요청/s | RSS MiB | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `eager` | 7.21 | 2,161.51 | 27.81 | 31.63 | 32.45 | 106.99 | 35,404 | 740 | — |
| `ort` | 46.11 | 277.63 | 11.49 | 13.09 | 13.62 | 35.03 | 87,420 | 75 | — |
| `bridge` | 50.05 | 288.58 | 11.12 | 11.67 | 12.59 | 39.04 | 89,976 | 221 | — |
| `native-python` | 136.50 | 367.53 | 7.89 | 8.26 | 8.49 | 41.65 | 130,699 | 229 | — |
| `fixed-python` | 94.56 | 323.22 | 7.38 | 7.70 | 7.92 | 49.08 | 135,141 | 228 | — |

**MNIST B32 · CPU 1스레드**

| 실행 경로 | 준비 ms | 첫 결과 ms | p50 µs | p95 µs | p99 µs | 최대 µs | 요청/s | RSS MiB | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `eager` | 7.96 | 2,169.22 | 138.19 | 158.91 | 165.14 | 244.94 | 7,082 | 742 | — |
| `ort` | 45.59 | 275.45 | 92.33 | 104.65 | 109.78 | 144.32 | 10,723 | 79 | — |
| `panel32` | 4.76 | 49.49 | 83.47 | 95.05 | 96.49 | 138.92 | 11,703 | 195 | — |
| `panel64` | 4.74 | 48.51 | 83.76 | 95.32 | 98.06 | 156.33 | 11,808 | 195 | — |

**MNIST B32 · CPU 4스레드**

| 실행 경로 | 준비 ms | 첫 결과 ms | p50 µs | p95 µs | p99 µs | 최대 µs | 요청/s | RSS MiB | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `eager` | 20.87 | 2,107.02 | 77.00 | 89.33 | 100.28 | 158.85 | 12,791 | 738 | — |
| `ort` | 50.73 | 307.46 | 49.83 | 56.56 | 62.28 | 95.55 | 19,704 | 79 | — |
| `panel32` | 5.53 | 53.14 | 27.06 | 43.23 | 47.37 | 1,022.29 | 38,051 | 195 | — |
| `panel64` | 5.63 | 51.22 | 35.62 | 40.03 | 43.48 | 273.18 | 28,459 | 195 | — |

**MNIST B128 · CPU 1스레드**

| 실행 경로 | 준비 ms | 첫 결과 ms | p50 µs | p95 µs | p99 µs | 최대 µs | 요청/s | RSS MiB | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `eager` | 8.54 | 2,145.81 | 409.33 | 472.41 | 483.04 | 824.19 | 2,364 | 751 | — |
| `ort` | 47.14 | 282.71 | 334.93 | 384.06 | 389.51 | 561.67 | 3,078 | 88 | — |
| `panel32` | 7.29 | 57.94 | 340.17 | 393.88 | 403.64 | 575.57 | 2,960 | 204 | — |
| `panel64` | 7.30 | 58.36 | 348.04 | 394.93 | 402.82 | 575.81 | 2,863 | 204 | — |

**MNIST B128 · CPU 4스레드**

| 실행 경로 | 준비 ms | 첫 결과 ms | p50 µs | p95 µs | p99 µs | 최대 µs | 요청/s | RSS MiB | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `eager` | 20.58 | 2,107.35 | 187.30 | 203.70 | 229.06 | 373.47 | 5,289 | 752 | — |
| `ort` | 51.29 | 310.42 | 150.61 | 156.38 | 181.84 | 382.39 | 6,584 | 88 | — |
| `panel32` | 8.20 | 62.14 | 102.42 | 107.73 | 114.04 | 1,852.48 | 9,542 | 205 | — |
| `panel64` | 8.37 | 62.24 | 102.60 | 108.96 | 114.95 | 2,163.92 | 9,554 | 205 | — |

**Attention 32×64 · PRO 4000**

| 실행 경로 | 준비 ms | 첫 결과 ms | p50 µs | p95 µs | p99 µs | 최대 µs | 요청/s | RSS MiB | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `eager` | 302.58 | 3,011.00 | 109.25 | 138.90 | 143.91 | 872.02 | 8,868 | 1,262 | 344 |
| `graph` | 816.76 | 3,038.13 | 35.87 | 36.97 | 39.48 | 637.43 | 27,138 | 1,275 | 416 |
| `dense` | 176.31 | 225.94 | 23.51 | 24.08 | 24.53 | 622.01 | 43,210 | 361 | 228 |
| `dense-replay` | 175.79 | 225.36 | 17.42 | 22.66 | 23.17 | 598.13 | 52,571 | 361 | 228 |
| `warp` | 174.66 | 222.62 | 23.48 | 24.09 | 25.05 | 613.83 | 42,627 | 361 | 228 |
| `warp-replay` | 174.80 | 223.38 | 19.66 | 27.74 | 28.23 | 579.86 | 43,454 | 361 | 228 |

**Attention 32×64 · A4000**

| 실행 경로 | 준비 ms | 첫 결과 ms | p50 µs | p95 µs | p99 µs | 최대 µs | 요청/s | RSS MiB | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `eager` | 328.98 | 2,644.62 | 112.86 | 125.89 | 137.01 | 888.65 | 8,713 | 1,158 | 254 |
| `graph` | 432.22 | 2,632.69 | 40.04 | 48.16 | 49.06 | 694.16 | 20,630 | 1,166 | 278 |
| `dense` | 165.85 | 221.52 | 29.76 | 37.86 | 38.37 | 690.44 | 31,983 | 367 | 164 |
| `dense-replay` | 158.30 | 210.01 | 29.75 | 37.90 | 38.43 | 670.70 | 31,819 | 367 | 164 |
| `warp` | 159.92 | 213.52 | 29.93 | 38.09 | 38.53 | 630.95 | 31,613 | 367 | 164 |
| `warp-replay` | 166.70 | 218.99 | 29.93 | 38.33 | 38.61 | 628.39 | 31,697 | 367 | 164 |

</details>

#### 마감 시간과 정확성

[독립 도착 시험](benchmarks/inference/kernel-results/arrivals.csv)은 예정 시각부터 결과 소비 완료까지 셉니다. CPU에서 두 입력을 번갈아 1ms 주기로 보냈고 동시 요청은 최대 2개였습니다. 후보별 탐색 2회와 별도 검증 2회, 선정 후 최종 확인을 구분했습니다. 배경 부하는 없었습니다.

| 마감 | 시험 | 정시 / 예정 | p99 | 최대 | 판정 |
|---|---|---:|---:|---:|---|
| 500µs | AVX-512 독립 검증 1 | 128 / 128 | 113.93µs | 116.19µs | 통과 |
| 500µs | AVX-512 독립 검증 2 | 127 / 128 | 124.20µs | 723.76µs | 1건 지연으로 탈락 |
| 500µs | AVX2 최종 확인 | 128 / 128 | 170.53µs | 171.88µs | 채택 |
| 1µs | 전 후보 독립 검증 8구간 | 0 / 1,024 | 측정 불가 | 측정 불가 | 제출 전 기한 경과로 전부 거절 |

빠른 반복 호출만으로 마감 준수를 판정할 수 없습니다. AVX2 최종 확인에서도 생산자가 예정 시각보다 늦게 깨어난 횟수는 128회, 최대 지각은 56.37µs였습니다. 마감 1µs에서 선택한 경로와 결과 파일은 없었습니다. 이 시험은 하드 실시간이나 최악 실행 시간을 보장하지 않습니다.

- 모든 입력과 첫 입력 재사용 결과를 원소별 `atol=2e-5`, `rtol=1e-4`로 대조했습니다. MNIST 분류기의 기준 정답은 10,000개 중 9,709개였고 비교한 경로 사이의 top-1 불일치는 0건이었습니다. 별도 `--audit-order` 시험에서 CPU 6개 경로와 GPU별 4개 경로의 출력 소비 순서도 확인했습니다.
- 상쇄가 큰 입력에서 초기 CPU·GPU Attention의 출력이 0.5312094에서 0.5로 달라졌습니다. 내적의 부분합을 8개로 맞춘 뒤 세 장치에서 0.5312094를 확인했습니다. [회귀 시험](tests/split_attention_test.cpp)에는 32·33·65·96·97토큰 경계, 마스크와 형상 거절, 비유한 입력, 오버플로 검사도 포함합니다. 수정 전 예비 자료는 표에서 제외했습니다.

<details>
<summary>1차 최적화 전체 10개 조건과 40개 경로 · 전송 대기, CUDA Graph, cuBLASLt, CPU 패널과 Python</summary>

[1차 보고서](benchmarks/inference/optimized.ko.md) · [경로별 CSV](benchmarks/inference/optimized-results/inference.csv) · [쌍별 시간비](benchmarks/inference/optimized-results/pairs.csv) · [원자료](benchmarks/inference/optimized-results/measurements.json.gz)

400개 프로세스에서 2차와 별도로 실행했습니다. 두 실험 각각에서 기준과 변경 경로를 다시 측정했습니다. RTX PRO 4000의 8×64 MLP에서 입력과 출력 각각 2,048바이트를 그대로 전송하면서 같은 스트림에 H2D, 계산, D2H를 순서대로 제출해 한 번만 기다렸습니다. p50이 51.13→19.43µs로 줄었고 같은 시험의 PyTorch CUDA Graph는 35.19µs였습니다. RTX A4000에서는 cuBLASLt 결합 경로가 16.37µs를 기록했습니다.

Attention은 준비 시 K/V 32,768바이트를 GPU에 한 번 올립니다. 질의와 결과 각각 8,192바이트의 전송은 매 호출에 남습니다. GPU 계산만 캡처한 융합 그래프의 p50은 PRO 4000에서 기존 293.21→17.47µs, A4000에서 346.24→30.74µs였습니다. 전용 버퍼와 [메모리 계산식](docs/inference-optimized.ko.md)을 참고하세요. 표의 단위와 집계 방식은 2차와 같습니다.

**MLP 8×64 · CPU 1스레드**

| 실행 경로 | 준비 ms | 첫 결과 ms | p50 µs | p95 µs | p99 µs | 최대 µs | 요청/s | RSS MiB | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ort` | 46.48 | 272.38 | 10.94 | 12.97 | 13.67 | 46.29 | 88,890 | 75 | — |
| `bridge` | 49.72 | 279.63 | 11.27 | 11.78 | 12.92 | 46.41 | 89,343 | 221 | — |
| `native-python` | 135.82 | 369.10 | 7.50 | 7.82 | 8.03 | 39.02 | 133,137 | 229 | — |

**Attention 32×64 · CPU 1스레드**

| 실행 경로 | 준비 ms | 첫 결과 ms | p50 µs | p95 µs | p99 µs | 최대 µs | 요청/s | RSS MiB | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ort` | 46.01 | 274.22 | 12.82 | 15.35 | 16.12 | 49.56 | 74,675 | 75 | — |
| `axon` | 1.40 | 44.23 | 45.18 | 50.86 | 52.21 | 84.89 | 21,653 | 188 | — |
| `blocked` | 1.34 | 44.03 | 23.32 | 23.93 | 25.70 | 38.29 | 42,612 | 188 | — |

**MNIST B32 · CPU 1스레드**

| 실행 경로 | 준비 ms | 첫 결과 ms | p50 µs | p95 µs | p99 µs | 최대 µs | 요청/s | RSS MiB | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ort` | 47.87 | 280.42 | 92.24 | 104.10 | 106.84 | 150.52 | 10,702 | 79 | — |
| `fused` | 5.50 | 50.69 | 232.27 | 266.71 | 269.64 | 318.83 | 4,236 | 195 | — |
| `panel16` | 4.94 | 50.20 | 177.91 | 203.14 | 206.83 | 249.57 | 5,555 | 195 | — |
| `panel32` | 4.88 | 49.57 | 83.30 | 94.65 | 95.21 | 151.69 | 11,755 | 195 | — |

**MNIST B32 · CPU 4스레드**

| 실행 경로 | 준비 ms | 첫 결과 ms | p50 µs | p95 µs | p99 µs | 최대 µs | 요청/s | RSS MiB | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ort` | 52.34 | 320.22 | 49.90 | 55.24 | 62.76 | 1,907.32 | 19,792 | 79 | — |
| `fused` | 6.55 | 57.28 | 71.54 | 77.72 | 85.29 | 304.78 | 13,943 | 195 | — |
| `panel16` | 6.02 | 55.14 | 78.78 | 85.99 | 94.28 | 301.99 | 12,578 | 195 | — |
| `panel32` | 5.65 | 55.61 | 25.16 | 29.73 | 33.88 | 1,192.36 | 38,432 | 195 | — |

**MNIST B128 · CPU 1스레드**

| 실행 경로 | 준비 ms | 첫 결과 ms | p50 µs | p95 µs | p99 µs | 최대 µs | 요청/s | RSS MiB | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ort` | 51.96 | 306.35 | 342.74 | 386.91 | 398.16 | 505.82 | 2,829 | 88 | — |
| `fused` | 9.60 | 64.64 | 946.48 | 1,078.63 | 1,093.72 | 1,360.86 | 1,036 | 204 | — |
| `panel16` | 9.19 | 62.72 | 664.81 | 756.79 | 769.40 | 973.33 | 1,440 | 204 | — |
| `panel32` | 7.42 | 62.68 | 349.56 | 398.05 | 407.41 | 632.03 | 2,754 | 204 | — |

**MNIST B128 · CPU 4스레드**

| 실행 경로 | 준비 ms | 첫 결과 ms | p50 µs | p95 µs | p99 µs | 최대 µs | 요청/s | RSS MiB | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ort` | 54.74 | 327.54 | 152.18 | 161.16 | 183.11 | 633.47 | 6,507 | 88 | — |
| `fused` | 10.29 | 67.12 | 279.78 | 313.54 | 454.09 | 1,114.11 | 3,444 | 205 | — |
| `panel16` | 9.99 | 65.23 | 216.08 | 238.82 | 336.49 | 7,366.01 | 4,498 | 205 | — |
| `panel32` | 8.48 | 65.91 | 103.85 | 114.25 | 128.79 | 8,930.92 | 9,272 | 205 | — |

**MLP 8×64 · PRO 4000**

| 실행 경로 | 준비 ms | 첫 결과 ms | p50 µs | p95 µs | p99 µs | 최대 µs | 요청/s | RSS MiB | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `graph` | 743.47 | 3,212.35 | 35.19 | 37.97 | 40.09 | 712.37 | 28,364 | 1,187 | 416 |
| `replay` | 496.16 | 550.38 | 51.13 | 54.24 | 56.69 | 693.82 | 19,426 | 543 | 264 |
| `single-replay` | 497.37 | 553.39 | 19.43 | 20.46 | 20.97 | 659.82 | 50,557 | 543 | 264 |
| `mlp-replay` | 503.92 | 558.09 | 19.43 | 19.97 | 20.89 | 782.73 | 50,322 | 543 | 264 |
| `lt-replay` | 491.19 | 545.77 | 19.44 | 20.45 | 20.54 | 641.24 | 51,012 | 538 | 228 |

**Attention 32×64 · PRO 4000**

| 실행 경로 | 준비 ms | 첫 결과 ms | p50 µs | p95 µs | p99 µs | 최대 µs | 요청/s | RSS MiB | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `graph` | 801.11 | 2,915.48 | 35.88 | 37.02 | 39.45 | 691.98 | 27,204 | 1,275 | 416 |
| `axon` | 448.35 | 499.45 | 293.21 | 356.20 | 369.56 | 970.49 | 3,319 | 542 | 264 |
| `dense` | 165.23 | 214.68 | 23.54 | 23.98 | 25.45 | 549.15 | 42,359 | 360 | 228 |
| `dense-replay` | 154.19 | 202.72 | 17.47 | 23.56 | 23.73 | 610.04 | 52,848 | 360 | 228 |

**MLP 8×64 · A4000**

| 실행 경로 | 준비 ms | 첫 결과 ms | p50 µs | p95 µs | p99 µs | 최대 µs | 요청/s | RSS MiB | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `graph` | 417.39 | 2,555.30 | 29.72 | 37.53 | 37.89 | 627.19 | 32,504 | 1,129 | 278 |
| `replay` | 243.90 | 298.34 | 85.56 | 90.78 | 92.58 | 718.88 | 12,354 | 487 | 200 |
| `single-replay` | 243.68 | 298.20 | 24.56 | 24.69 | 25.70 | 705.67 | 40,293 | 487 | 200 |
| `mlp-replay` | 223.98 | 273.54 | 24.56 | 24.68 | 25.63 | 702.68 | 40,310 | 487 | 200 |
| `lt-replay` | 214.28 | 265.14 | 16.37 | 16.49 | 17.40 | 587.34 | 60,028 | 489 | 164 |

**Attention 32×64 · A4000**

| 실행 경로 | 준비 ms | 첫 결과 ms | p50 µs | p95 µs | p99 µs | 최대 µs | 요청/s | RSS MiB | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `graph` | 432.82 | 2,559.23 | 47.90 | 48.25 | 50.06 | 674.43 | 20,642 | 1,166 | 278 |
| `axon` | 224.70 | 279.77 | 346.24 | 354.26 | 373.49 | 1,082.73 | 2,856 | 484 | 200 |
| `dense` | 167.45 | 222.40 | 30.32 | 37.80 | 38.70 | 630.64 | 31,349 | 367 | 164 |
| `dense-replay` | 154.12 | 205.95 | 30.74 | 38.95 | 39.29 | 647.01 | 31,064 | 367 | 164 |

</details>

<details>
<summary>TensorRT, 학습 입력, GPU 부하와 데이터베이스 시험</summary>

**TensorRT**에서 [동일한 엔진을 직접 실행한 비교](benchmarks/inference/metal-results/tensorrt.csv)는 일관된 가속이 없었습니다. [전후 처리 시험](benchmarks/inference/trt_resident.md)은 ReLU → TensorRT → tanh → 호스트 소비까지 8회 예열 후 128쌍을 측정했습니다. 두 경로 모두 세 번 대기합니다. 중간 결과를 GPU에 유지한 경우 ResNet-18 배치 32의 논리 전송량은 58,186,752→19,395,584바이트로 줄었습니다. 실제 PCIe 카운터는 측정하지 않았습니다.

| 장치 | MLP p50 µs | ResNet-18 배치 1 p50 ms | ResNet-18 배치 32 p50 ms |
|---|---:|---:|---:|
| RTX PRO 4000 | 29.06 → 25.91 | 0.701 → 0.672 | 8.565 → 7.093 |
| RTX A4000 | 36.67 → 25.76 | 1.031 → 0.925 | 13.825 → 10.742 |

[전체 지연표](benchmarks/inference/optimized-results/tensorrt.csv). 사전학습 ResNet-18의 엔진 비교는 공개 이미지 2장의 크롭 32개로 logits와 top-1을 대조했습니다. 이 표에서 ImageNet 정확도나 다른 엔진의 속도를 추정할 수 없습니다.

**학습 입력**은 [두 GPU에서 배치 32·128, 7개 시드, 7개 경로](benchmarks/inference/optimized-results/training.csv)를 비교했습니다. 합성 표본 4,099개와 4에폭, DataLoader 작업자 0명 조건입니다. PyTorch가 역전파와 SGD를 수행했습니다. 첫 에폭을 뺀 최종 처리량은 AXON 직접 입력이 PyTorch CPU 전처리 대비 0.993~1.029배, 상주 입력끼리는 1.000~1.026배였습니다. 일반적인 학습 가속은 확인되지 않았습니다. [작업자 2·4명 시험](benchmarks/inference/metal-results/loader-controls.csv)은 데이터 크기와 시드 수가 다른 연동 점검입니다.

**GPU 요청과 전송**은 [단일 슬롯에 1·10ms 주기, 동시 도착 1·2·4건](benchmarks/inference/metal-results/arrivals.csv)을 재생했습니다. 배경 전송은 1ms마다 256KiB입니다. 두 GPU에서 각각 AXON의 단건은 576/576건이 정시였지만 2건 버스트는 576/1,152건, 4건 버스트는 576/2,304건이었습니다. 장치마다 슬롯 만석 2,304건도 분모에 넣었습니다. [CUPTI 진단](benchmarks/inference/metal-results/activity.csv)에서 초기 MLP 재생의 커널은 7개였고 합산 시간은 PRO 4000 11.65µs, A4000 17.54µs였습니다. 한 호출을 별도로 관찰한 값입니다.

**DB 시험**은 [격리한 Linux 가상 머신의 합성 데이터](benchmarks/db/isa/README.md)를 사용했습니다. [스냅샷 20개 조건](benchmarks/db/isa/window-summary.csv)에서 p50과 p99가 모두 줄었지만 4개 조건에서 최댓값이 늘었습니다. [PostgreSQL 준비문 읽기](benchmarks/db/isa/pg-summary.csv)는 6개 중 4개 조건에서 p99가 증가해 `AXON_WITH_PG_BYTESWAP`을 기본으로 끄고 있습니다.

</details>

#### 최적화 전 24개 조건의 기준 측정

**미리 변환한 모델로 시작해 1,024건을 처리할 때 AXON C++의 총시간이 PyTorch eager보다 짧았던 조건은 24개 중 24개였습니다.** 이미 실행 중인 프로세스에서 반복 지연 p50이 더 낮았던 조건은 17개였습니다. GPU에서는 12개 조건 모두 PyTorch CUDA Graph의 반복 지연이 가장 낮았습니다.

[24개 조건](benchmarks/inference/metal-results/contrasts.csv)은 잔차 MLP 두 형상, 단일 헤드 attention, MNIST 분류기 세 배치를 CPU 1·4스레드와 GPU 두 장에서 실행한 결과입니다. 같은 모델을 여러 형상에서 반복했으므로 전체 모델의 승률로 해석할 수 없습니다. 아래는 8×64 잔차 MLP의 한 요청마다 호스트에서 전체 결과를 소비한 시간입니다.

| 장치 | 실행 경로 | 시작 → 1,024건 ms | 반복 p50 µs | 반복 p99 µs | 최대 RSS MiB | 관측 VRAM MiB |
|---|---|---:|---:|---:|---:|---:|
| Xeon w3-2423 · 1스레드 | PyTorch eager | 2,269.64 | 27.88 | 33.30 | 740 | — |
| | ONNX Runtime | 296.38 | 11.85 | 14.27 | 75 | — |
| | AXON C++ 융합 | **49.83** | **5.06** | **5.36** | 189 | — |
| RTX PRO 4000 Blackwell | PyTorch eager | 3,298.08 | 140.97 | 182.93 | 1,169 | 344 |
| | PyTorch CUDA Graph | 3,250.10 | **33.61** | **39.54** | 1,187 | 416 |
| | AXON C++ 그래프 재생 | **598.93** | 51.37 | 56.61 | 543 | 264 |
| RTX A4000 | PyTorch eager | 2,885.60 | 140.11 | 180.93 | 1,114 | 254 |
| | PyTorch CUDA Graph | 2,759.09 | **30.57** | **37.91** | 1,128 | 278 |
| | AXON C++ 그래프 재생 | **392.85** | 61.42 | 91.00 | 487 | 200 |

2026-12-31, AXON [3143848](https://github.com/MikaAriel/axon/commit/3143848deeda38a30ee300b010532de18e596590), PyTorch 2.10.0, FP32. 32개 입력을 순환했습니다. 시간은 실행 경로별 새 프로세스 10개의 중앙값이며 각 프로세스의 반복 측정은 2,000회입니다. Python 모듈 로드·초기화와 GPU 전송은 시작 시간에 포함합니다. 변환은 별도이며 이 모델의 첫 AXIR 내보내기는 3.78초였습니다. VRAM은 50ms 간격으로 관찰해 짧은 정점을 놓칠 수 있습니다.

- **Python에서 모두 호출**한 별도 비교에서 같은 CPU의 반복 p50은 PyTorch eager 27.74µs, AXON 시험용 바인딩 11.39µs, ONNX Runtime 10.87µs였습니다. 같은 방식의 RTX PRO 4000 비교는 PyTorch eager 140.33µs, AXON 53.81µs, PyTorch CUDA Graph 32.76µs였습니다.
- **모델과 배치에 따라 순위가 달라졌습니다.** CPU 1스레드 MNIST 배치 128은 PyTorch eager 421.86µs, AXON C++ 744.71µs였습니다. 사전학습 ResNet-18의 동일 TensorRT plan을 비교한 배치 1도 AXON의 일관된 이점이 없었습니다.
- **학습**은 PyTorch CUDA가 수행합니다. 고정 전처리를 AXON CPU에 맡긴 시험에서 PyTorch CPU 전처리 대비 처리량은 조건별 0.987~1.026배였습니다.

[실험 조건과 재현 방법](benchmarks/inference/metal.ko.md) · [모델별 총시간·지연·메모리](benchmarks/inference/metal-results/inference.csv) · [쌍별 시간비와 신뢰구간](benchmarks/inference/metal-results/pairs.csv) · [Python 호출](benchmarks/inference/metal-results/python.csv) · [학습 입력](benchmarks/inference/metal-results/training.csv) · [주기 요청과 거절](benchmarks/inference/metal-results/arrivals.csv) · [TensorRT](benchmarks/inference/metal-results/tensorrt.csv)

<details>
<summary>최적화 전 24개 조건 전체 · p50 / p99 (µs)</summary>

| 장치 | 모델 | PyTorch eager | CPU는 ORT, GPU는 CUDA Graph | AXON C++ | AXON 경로 |
|---|---|---:|---:|---:|---|
| Xeon 1스레드 | MLP 8×64 | 27.88 / 33.30 | 11.85 / 14.27 | 5.06 / 5.36 | `fused` |
| Xeon 1스레드 | MLP 1×256 | 39.39 / 47.08 | 21.13 / 26.25 | 18.71 / 20.67 | `fused` |
| Xeon 1스레드 | Attention 32×64 | 35.52 / 42.75 | 14.40 / 16.85 | 48.79 / 60.05 | `axon` |
| Xeon 1스레드 | MNIST B1 | 36.74 / 44.70 | 16.54 / 19.17 | 13.45 / 15.96 | `fused` |
| Xeon 1스레드 | MNIST B32 | 137.68 / 163.74 | 92.96 / 109.24 | 182.61 / 213.74 | `fused` |
| Xeon 1스레드 | MNIST B128 | 421.86 / 491.16 | 341.62 / 400.86 | 744.71 / 868.38 | `fused` |
| Xeon 4스레드 | MLP 8×64 | 33.73 / 37.03 | 18.45 / 21.21 | 6.35 / 12.69 | `fused` |
| Xeon 4스레드 | MLP 1×256 | 33.18 / 35.80 | 18.80 / 21.23 | 16.44 / 18.33 | `fused` |
| Xeon 4스레드 | Attention 32×64 | 42.86 / 46.03 | 17.85 / 20.92 | 47.35 / 57.57 | `axon` |
| Xeon 4스레드 | MNIST B1 | 33.08 / 36.27 | 15.22 / 17.67 | 13.45 / 15.48 | `fused` |
| Xeon 4스레드 | MNIST B32 | 76.87 / 101.69 | 49.34 / 61.65 | 55.24 / 64.72 | `fused` |
| Xeon 4스레드 | MNIST B128 | 192.70 / 238.52 | 151.71 / 183.35 | 227.38 / 291.99 | `fused` |
| PRO 4000 | MLP 8×64 | 140.97 / 182.93 | 33.61 / 39.54 | 51.37 / 56.61 | `replay` |
| PRO 4000 | MLP 1×256 | 103.39 / 132.16 | 32.76 / 36.90 | 51.01 / 58.17 | `replay` |
| PRO 4000 | Attention 32×64 | 111.84 / 141.01 | 36.75 / 39.76 | 297.82 / 366.49 | `axon` |
| PRO 4000 | MNIST B1 | 130.44 / 167.45 | 32.72 / 35.65 | 46.74 / 55.65 | `replay` |
| PRO 4000 | MNIST B32 | 201.91 / 263.67 | 54.19 / 60.28 | 79.62 / 88.41 | `replay` |
| PRO 4000 | MNIST B128 | 253.51 / 323.14 | 93.87 / 106.79 | 119.62 / 146.15 | `replay` |
| A4000 | MLP 8×64 | 140.11 / 180.93 | 30.57 / 37.91 | 61.42 / 91.00 | `replay` |
| A4000 | MLP 1×256 | 103.06 / 131.65 | 38.74 / 42.51 | 61.43 / 89.85 | `replay` |
| A4000 | Attention 32×64 | 115.36 / 138.90 | 41.49 / 50.13 | 345.04 / 368.07 | `axon` |
| A4000 | MNIST B1 | 129.50 / 164.19 | 38.02 / 42.04 | 58.82 / 89.48 | `replay` |
| A4000 | MNIST B32 | 210.67 / 260.37 | 65.79 / 76.18 | 93.49 / 99.10 | `replay` |
| A4000 | MNIST B128 | 268.93 / 332.30 | 111.41 / 123.92 | 171.77 / 194.05 | `replay` |

CPU 1스레드의 8×64 MLP를 [따로 컴파일해 비교](benchmarks/inference/metal-results/compiled.csv)한 반복 p50은 `torch.compile` 47.91µs, AOTInductor 25.51µs, AXON 시험용 Python 브리지 11.35µs, AXON C++ 5.03µs였습니다. 같은 AOTInductor 패키지를 썼으며 컴파일 캐시 적중 여부는 매번 확인하지 못했습니다. 2차 시험에서는 컴파일 경로를 다시 측정하지 않았습니다.

[준비 및 실행 제어](benchmarks/inference/metal-results/controls.csv) · [입력 순서 검사](benchmarks/inference/metal-results/order.csv) · [측정 환경](benchmarks/inference/metal-results/telemetry.csv) · [원자료](benchmarks/inference/metal-results/measurements.json.gz)

</details>

#### 검증 범위와 재현 방법

- CPU 전용 CTest 153개가 통과했습니다. 확장 빌드에서 204개 중 194개가 통과하고 장비가 필요한 10개는 건너뛰었습니다. 그중 CUDA 9개는 두 GPU에서 각각 실행해 통과했습니다. cuBLASLt, L2, 행 연산, 엔진, Green Context, 파이프라인과 오류 주입, 배열 그래프, 추론을 포함합니다. RDMA 실장비 시험은 하지 않았습니다.
- [Python wheel 설치와 SDK 예제](docs/inference-optimized.ko.md)를 확인했습니다. `load_cpu`의 융합 켜기·끄기와 C++ 실행 결과는 예제 PyTorch 출력과 최대 절대 오차 1.20×10⁻⁷ 이내였습니다. 잘못된 장치·형상, 버퍼 겹침, 예산 초과, 후보 누락과 측정 기록 손상도 시험했습니다.
- NVRTC 12.6으로 만든 `attention_warp64`를 `ptxas` 12.8로 조립한 결과 SM70·75·86·120에서 각각 레지스터 48·68·46·46개, 스필 읽기와 쓰기는 모두 0바이트였습니다. 이 커널의 실장비 실행은 SM86과 SM120에서만 확인했습니다.
- [빌드와 입력 생성](benchmarks/inference/metal.ko.md) · [단계별 명령](benchmarks/inference/kernel-followup.ko.md) · [CPU 및 GPU 커널 선택](docs/isa-qualification.ko.md). 아래 명령은 저장된 원자료에서 표를 다시 계산합니다. Python과 NumPy가 필요합니다. GPU나 DB에 접속하지 않습니다.

```sh
python3 -B benchmarks/inference/metal_report.py
python3 -B benchmarks/inference/optimized_report.py
python3 -B benchmarks/inference/optimized_report.py --kernels
```

### 합성 모델 벤치마크

직접 비교할 때 출발점이 될 수 있도록 측정 조건과 결과를 함께 공개합니다. 아래 수치는 특정 합성 모델의 결과입니다.

예열 후 지연은 메모리에 준비된 입력부터 호스트에서 전체 출력을 FP64로 합산하기까지 측정했습니다. 표마다 모델과 실행 조건이 다릅니다.

<details>
<summary>CPU에서 PyTorch, AOTInductor, ONNX Runtime과 비교</summary>

[8 × 64 FP32 MLP 측정 기록](benchmarks/inference/cpu/)은 x86-64 논리 CPU 한 개에서 각 경로를 50회 예열한 뒤 1,000회 측정했습니다. 준비와 첫 호출은 별도 측정값입니다. 모델 변환 비용은 제외합니다.

| 실행 경로 | 준비 ms | 첫 호출 ms | p50 µs | p95 µs | p99 µs |
|---|---:|---:|---:|---:|---:|
| PyTorch eager | 6.832 | 1.122 | 142.130 | 172.554 | 196.786 |
| `torch.compile` | 2206.880 | 15696.802 | 222.274 | 257.753 | 278.280 |
| AOTInductor | 7550.667 | 1.136 | 114.985 | 139.336 | 151.496 |
| ONNX Runtime | 10.408 | 0.960 | 42.509 | 56.066 | 62.521 |
| AXON 기본 | 4.714 | 0.027 | 17.409 | 18.404 | 26.890 |
| AXON 결합 | 5.737 | 0.013 | 11.051 | 11.116 | 18.904 |

실행 시간에는 C++ CLI와 Python API 각각의 호출 비용과 C++ 또는 NumPy의 합산 비용이 포함됩니다. [기본 비교](benchmarks/inference/cpu/README.md)는 한 순서로 진행했고 AXON 결합은 별도 실행했습니다. 이 수치를 GPU나 다른 모델의 성능으로 일반화할 수 없습니다.

</details>

| 실험과 조건 | 기준 p50 | 후보 p50 |
|---|---:|---:|
| [CPU 그룹 행렬곱](benchmarks/inference/grouped.md) 6 × 5 × 64, 전치 생략 | 25.04~25.06 µs | 13.64~13.66 µs |
| CPU 그룹 행렬곱 2 × 64 × 64, 전치 생략 | 199.27~199.34 µs | 240.04~241.66 µs |
| [TensorRT 10.13.3 합성 MLP](docs/inference-tensorrt.ko.md#합성-모델-실측) 6 × 32, RTX A4000 | 31.03~36.85 µs | 20.23~22.00 µs |
| 같은 MLP, RTX PRO 4000 Blackwell | 31.06~31.44 µs | 15.07~15.13 µs |

CPU 실험에서 전치 버퍼는 각각 1,280 B와 16,384 B 줄었고 두 번째 형상에서는 지연이 늘었습니다. TensorRT는 동일한 엔진에서 입출력 각 768 B를 유지하고 단계별 동기화를 마지막 한 번으로 줄였습니다. [GPU 상주 실행 시간](benchmarks/inference/tensorrt-synthetic.csv)은 호스트 전송과 합산을 제외한 별도 측정값입니다.

[고정 도착 36개 조건](benchmarks/inference/arrivals-gpu.md)에서는 CPU·SM86·SM120에서 두 슬롯에 한 번에 1~2건을 보낸 24개 조건이 통과했습니다. 3건을 동시에 보낸 12개 조건은 모두 탈락했습니다. 각 128건 중 42건이 슬롯 부족으로 처리되지 않았습니다. [재현 절차](benchmarks/inference/)에서 준비 시간, p99.9, 최대 지연, 메모리, 마감 미달과 배경 처리량의 측정 범위를 확인하세요.

## 메모리 구조와 명령 순서

프로젝트가 커질수록 메모리 복사와 할당도 중요한 비용이 됩니다. AXON이 이를 줄이는 방법을 그림과 예제로 살펴볼 수 있습니다.

버퍼를 재사용하려면 **누가 소유하는지**, **어떤 연산이 마지막으로 읽는지** 알아야 합니다. 아래 그림은 앞의 Python 예제와 C++ 풀, CUDA 슬롯을 따라갑니다. 화살표는 소유권 이전이나 연산 의존성을 나타내며, 실제 데이터 복사는 `memcpy`, `H2D`, `D2H`로 표시합니다.

### 한 블록의 수명

C++ [`memory::Pool`](include/axon/memory/pool.hpp)은 크기별로 64바이트 경계에 정렬한 블록을 관리합니다. `try_acquire(n)`에 성공하면 요청한 영역을 0으로 채워 쓰기 권한이 한 곳에만 있는 `Buffer`를 줍니다. 아래 세 경로 중 하나를 선택합니다.

```mermaid
flowchart TD
    P[("Pool · size class")] -->|"try_acquire(n)"| B["Buffer · 1 writer"]
    B -->|"freeze()"| F["Frame · N readers"]
    B -->|"move"| A["Arena · PMR"]
    B -->|"~Buffer()"| R["Release block"]
    F -->|"last reference"| R
    A -->|"~Arena()"| R
    R -->|"local pool · remote thread"| Q["pending"]
    Q -->|"owner collects"| S[("Free list")]
    R -->|"direct return"| S
```

- **직접 사용** — `Buffer`를 파괴하면 블록이 반환됩니다. 반환하거나 `freeze()`한 뒤에는 기존 쓰기 뷰가 더 이상 유효하지 않습니다.
- **읽기 공유** — `std::move(buf).freeze()`는 같은 블록을 읽기 전용 [`Frame`](include/axon/memory/frame.hpp)으로 넘깁니다. 마지막 참조가 사라질 때 반환합니다. 프로세스 간 전달을 위한 memfd 봉인은 별도 작업입니다.
- **요청 안에서 여러 번 할당** — [`Arena`](include/axon/memory/arena.hpp)는 넘겨받은 블록 안에서 순서대로 할당합니다. 객체를 모두 파괴한 뒤 `reset()`하면 같은 영역을 처음부터 다시 씁니다. 공간이 부족하면 할당이 실패하고, 블록은 Arena를 파괴할 때 풀로 돌아갑니다.

### 버퍼와 객체를 미리 확보하기

매번 버퍼를 할당하는 대신 미리 준비한 공간을 재사용하고 싶다면 메모리 풀부터 시작해 보세요.

[`memory::Pool`](include/axon/memory/pool.hpp)의 크기 등급은 `{블록 크기(바이트), 초기 개수, 최대 개수}`로 지정합니다. `{1024, 8, 8}`은 1 KiB 블록 8개를 미리 확보하고, `{1024, 2, 8}`은 2개로 시작해 최대 8개까지 늘립니다. 8개가 모두 사용 중이면 `pool.try_acquire(1024)`는 `status::busy`를 반환합니다. 이때 더 큰 등급이나 힙에서 대신 할당하지 않습니다.

`PoolStats`는 실제 빌린 크기를 블록 단위로 집계합니다. [`MemoryBudget`](include/axon/memory/budget.hpp)을 연결하면 풀의 관리 정보도 예산을 사용합니다.

`embedded`는 실행 정책입니다. 런타임의 프레임 풀은 기본적으로 꺼져 있습니다. 1 KiB 블록 8개를 고정하려면 `./build/axon_profile --memory-budget 8192 --frame-bytes 1024 --simultaneous 8 --pool-policy required`를 사용합니다.

### 스레드별 풀과 요청 저장소

멀티스레드 작업에서는 블록 반환과 요청 대기 공간도 관리할 수 있습니다.

[`Pool::local`](src/pool.cpp)에서는 생성 스레드만 블록을 빌립니다. 다른 스레드가 마지막 참조를 놓으면 블록은 `pending`에 들어갑니다. 생성 스레드는 다음 대여나 `stats()` 호출 때 모아서 회수합니다. 같은 풀의 프레임 여러 개는 `pool.release_frames(frames, 32)`로 일괄 반환합니다. [`Peer` 설정](bulk.example.yaml)에서 `frame_pool`은 프레임 저장소, `queue_slots`는 대기열 크기, `request_slots`는 응답을 기다리는 요청의 저장소를 정합니다.

본문 전체가 준비돼 있으면 `pool.copy_body(body)`로 풀 블록에 한 번만 복사합니다. 헤더와 본문이 분리돼 있으면 `peer.copy_body(prefix, body)`로 합칠 수 있습니다. 일부만 쓸 때는 `pool.try_frame(size, fill)`이 나머지 영역을 0으로 유지합니다.

### 실행 계획과 메모리 한도

Python에서는 호출자가 넘긴 NumPy 배열, 계획이 보관하는 작업 공간, 장치 메모리의 수명이 다릅니다.

| 저장소 | 누가 확보하는가 | 다시 쓸 수 있는 시점 |
|---|---|---|
| 프레임과 `out` | 호출자가 NumPy로 준비 | 동기 호출이 반환된 뒤. 출력을 보존하려면 다음 호출에 다른 `out` 사용 |
| [`BufferPool`](src/python_pool.cpp) 블록 | 고정 슬롯을 빌려 NumPy 배열로 노출 | 해당 배열과 이를 붙잡은 뷰·계획의 마지막 참조가 사라진 뒤 |
| [`HostArena`](python/_axon_planner.py) | 준비 시 지정된 풀을 사용하거나 예산 안에서 맞는 크기의 유휴 블록을 찾고 필요하면 추가 | 임대가 끝난 블록을 다음 준비에서 재사용. 풀과 Arena가 없으면 [일부 임시 배열](python/_axon_policy.py)은 `np.empty`로 확보 |
| C++ [`GraphPlan`](src/graph.cpp) | 준비 시 실행 슬롯별 작업 블록 확보 | 그래프 내 마지막 소비가 끝난 공간은 다른 중간값에 배정 가능. 실행이 끝나면 슬롯을 반납하고 블록은 계획에 유지 |
| CUDA 슬롯 | 준비 시 장치 입력·중간값·출력과 선택적 고정 호스트 버퍼 확보 | 동기 실행이 끝나거나 장치 결과의 대여가 끝난 뒤 |

Python의 기본 설정은 `device="cpu"`와 `policy="auto"`입니다. [실행 정책](docs/automatic-runtime.ko.md#실행-정책)은 `latency`, `throughput`, `realtime` 중에서 선택할 수도 있습니다. `rt.hardware_profile`에서 사용 가능한 CPU와 메모리 한도를 확인합니다.

- **CPU** — [수치 커널](docs/numeric-kernels.ko.md)은 형상과 지원 명령어에 따라 스칼라, NEON, AVX2·FMA, AVX-512 경로를 선택합니다. FP32 행렬곱에서 출력 열이 2~7개일 때는 크기에 따라 전용 AVX2 커널도 사용합니다. 외부 공급자 빌드에서는 OpenBLAS·oneMKL을 비교할 수 있습니다.
- **배치** — [`Runtime::prepare_numeric_batch()`](docs/execution.ko.md)는 독립된 작업의 직렬 실행과 oneTBB 병렬 실행을 비교할 수 있습니다. `batch_capacity`와 `batch_slots`로 출력 중첩 검사 공간을 예약합니다.
- **그래프** — C++ [`GraphPlan`](docs/graph-lifetime.ko.md)은 마지막 소비가 끝난 임시 공간을 재사용합니다. 선택형 `GraphLayout::compact`는 수명이 겹치지 않는 CPU 임시 버퍼를 더 조밀하게 배치하고, 배치가 불가능하면 기본 영역을 유지합니다.
- **메모리** — Python `Runtime(memory_limit="64MiB")`은 AXON이 관리하는 호스트 메모리를 제한합니다. `rt.memory_stats()`에서 예약량과 최고치를 확인합니다. 외부 NumPy 배열, 프로세스 전체 RSS, GPU 메모리는 별도 계산 대상입니다.
- **주기 실행** — [고정 슬롯과 PREEMPT_RT](docs/rt-slots.ko.md)를 사용할 때는 실행 전에 풀과 작업자를 준비합니다. Python 고정 계획의 `deadline_us`는 완료 후 기한을 검사하므로 `TimeoutError`가 발생해도 출력이 기록됐을 수 있습니다. 하드 실시간을 보장하지 않습니다.

[실행 정책](docs/runtime-policy.ko.md) · [준비 비용과 손익분기](docs/tuning-costs.ko.md) · [임베디드 구성](docs/embedded-runtime.ko.md) · [Python 준비·전송 비용 비교](docs/benchmark-python-total.ko.md)

### 새 배열을 받는 CPU 호출

첫 예제의 `rt.prepare_product(x, w)`는 전달한 순서대로 행렬을 곱합니다. 함수를 받는 `rt.prepare`에서는 [식 캐시](python/_axon_runtime.py)가 피연산자 순서만 기억합니다. 두 경우 모두 가중치 사본과 기본 출력, 입력 보존 공간은 계획이 소유합니다. 준비할 때는 예제 입력 `x`도 보존 공간에 복사합니다. 아래는 이후 호출에서 직접 `out`을 지정한 경우입니다.

```mermaid
sequenceDiagram
    participant App as Python
    participant Plan as Runtime / plan
    participant Mem as CPU buffers
    participant Op as C++ kernel
    App->>Plan: prepare_product(x, w, expected_calls=1000)
    Plan->>Mem: copy x and w, reserve default out
    Plan->>Op: bind product
    loop per frame
        App->>Plan: plan(frame, out=out)
        Plan->>Plan: busy, shape, dtype, strides, access
        alt frame overlaps out
            Plan->>Mem: memcpy frame to input slot
        else disjoint
            Plan->>Plan: bind frame directly
        end
        Plan->>Op: release GIL, run
        Op->>Mem: write out
        Op-->>Plan: status
        Plan-->>App: reacquire GIL, return out
    end
```

위 그림은 성공 경로입니다. [C++ 진입점](src/python_expression.inc)은 쓰기 불가능한 출력과 잘못된 형상을 계산 전에 거부합니다. 입력 `frame`이 출력과 일부라도 겹치면 해당 입력 전체를 먼저 보존합니다. FP32 `256 × 3` 예제에서 `last_snapshot_bytes`는 겹치지 않을 때 0, 겹칠 때 3,072입니다. 준비 시 복제한 가중치는 이 값에 포함되지 않습니다.

### 고정 버퍼에서 행렬곱과 FFT 연결하기

두 번째 예제는 `product`의 출력과 `fft`의 입력에 **같은 `out` 배열**을 지정합니다. [`graph.execute()`](src/python.cpp)는 모든 단계의 바인딩을 먼저 확인하고 GIL을 한 번 놓은 뒤 등록 순서대로 실행합니다. 실패하면 뒷단계를 건너뜁니다.

```mermaid
flowchart LR
    A["a · FP32<br/>256 × 3"] --> M["GEMV"]
    X["x · FP32<br/>3"] --> M
    M --> B[("out · FP32<br/>1,024 B")]
    B --> F["RFFT"]
    F --> Y["complex64<br/>129 bins"]
```

풀이 제공하는 1,024바이트는 중간값 256개에 해당합니다. 스펙트럼 129개는 별도 배열에 1,032바이트를 차지합니다. 입력과 커널 작업 공간도 따로 계산합니다. CPU의 `prepare_chain`에서는 왼쪽부터 곱하며 중간 버퍼를 최대 두 개까지 번갈아 씁니다. 예를 들어 `A @ B @ C @ D @ E`의 쓰기 순서는 `scratch[0] → scratch[1] → scratch[0] → out`입니다.

<details>
<summary>CPU 명령 순서 예시 · AVX2와 FMA로 센서 8행 처리</summary>

[커널 선택기](src/matmul.cpp)가 이 예제에서 `gemv_short_avx2_fma`를 고른 경우입니다. [`short_gemv<3>`](src/matmul_simd.inc)는 가중치 세 개를 각각 8개 레인에 펼쳐 두고, 8행씩 32번 처리합니다. 각 레인이 센서 하나의 결과를 계산합니다.

```text
a[8 × 3]  →  3 × loadu  →  permute + shuffle  →  c0, c1, c2
s0         =  c0 × x[0]
s1         =  fmadd(c1, x[1], s0)
s2         =  fmadd(c2, x[2], s1)
out[8]    ←  storeu(s2)
```

`c0`부터 `c2`까지는 8행에서 같은 열을 모은 벡터입니다. FMA가 없으면 곱셈과 덧셈을 분리합니다. NEON 경로는 4행씩 처리하며, 벡터에 못 채운 나머지 행은 스칼라로 계산합니다. 이 순서는 소스의 데이터 의존성을 보여 줍니다. CPU의 실제 명령 발행 순서는 달라질 수 있습니다.

</details>

### CUDA 데이터 이동

GPU 연산뿐 아니라 호스트와 장치 사이의 데이터 이동도 함께 살펴보면 더 적합한 실행 경로를 찾을 수 있습니다.

CUDA 빌드에서 CPU와 GPU를 자동으로 비교하려면 `device="auto"`를 지정합니다. [`ArrayContext::tune()`](docs/arrays.ko.md)은 호스트 입력의 전송·동기화 비용을 포함해 비교합니다. `copy_never`는 AXON이 복사해야 하는 계획을 거부합니다.

`W`와 `V`를 먼저 GPU에 올리고 `rt.prepare_cuda_slots([x, W, V], stage_host=True, mode="chained", transfer="whole")`로 만든 슬롯 하나를 예로 들겠습니다. [`slot.execute(x, out=out)`](src/python_exchange.inc)는 입력과 출력을 확인하고 아래 순서로 한 프레임을 처리합니다.

```mermaid
sequenceDiagram
    participant H as NumPy
    participant P as Pinned RAM
    participant G as GPU stream
    participant D as Device buffers
    Note over G,D: W, V resident
    H->>P: memcpy x
    P->>G: H2D
    G->>D: X
    G->>D: T = X @ W
    G->>D: Y = T @ V
    D-->>P: D2H Y
    Note over H,P: wait for completion
    P-->>H: validate out, memcpy Y
```

[전송과 연산](src/array.cpp)을 같은 스트림에 순서대로 제출하고 마지막에 한 번 기다립니다. 위 경로는 프레임마다 호스트 내부 복사 2회와 장치 전송 2회가 있습니다. 같은 컨텍스트에서 만든 서로 다른 고정 버퍼를 `stage_host=False`로 직접 연결할 수 있으면 호스트 내부 복사 두 번을 생략합니다. [`borrow()`](python/_axon_runtime.py)는 D2H를 생략하며, 슬롯을 반환하기 전에 GPU 쪽 소비를 마쳐야 합니다.

| 데이터의 위치와 사용 방식 | 권장 경로 |
|---|---|
| 고정 가중치와 매번 바뀌는 NumPy 입력 | [`rt.cuda.upload`](docs/python-device.ko.md)로 가중치를 한 번 올리고 `rt.prepare_cuda_slots(..., stage_host=True)`로 고정 호스트 버퍼 재사용 |
| 생산자가 입력 버퍼를 직접 채울 수 있음 | `rt.cuda.pinned`로 페이지 고정 배열을 만들고 [슬롯](docs/host-transfer.ko.md)에 전달 |
| 다음 연산도 같은 GPU에서 실행 | `with slot.borrow(x) as y:` 안에서 장치 결과를 소비하고 슬롯 반환 전에 완료 |
| 독립적인 FP32 배치와 고정 가중치 | [`axon_duplex.prepare`](docs/adaptive-duplex.ko.md)는 기본 한 슬롯을 요청하며, `mode="apply"`에서 검증한 경우에만 두 슬롯 사용. 출력은 `ticket.wait()` 후 사용 |

일반 `rt.prepare_gemm_pipeline`의 `update_weights`는 유휴 상태에서 버전을 검사하고 변경한 구간만 전송합니다. 고정 가중치 전용 `axon_duplex`에서는 가중치가 바뀌면 계획을 다시 준비합니다.

[CUDA 엔진](docs/cuda-engine.ko.md) · [그래프 실행과 재생](docs/gpu-policy.ko.md) · [호스트 전송](docs/host-transfer.ko.md) · [GPU 추적](docs/gpu-tracing.ko.md)

### 공동 연산과 분산 실행

여러 장치가 있다면 하나의 작업을 어떻게 나누어 처리할 수 있는지 실험해 보세요.

다음 기능은 소스에서 명시적으로 켜는 실험용 모듈입니다. 기본 CPU wheel과 설치형 C++ SDK에는 해당 모듈이 포함되지 않습니다.

| 모듈 | 동작과 적용 범위 |
|---|---|
| [PCIe 전송](docs/pcie-copy.ko.md) | 장치 지원과 메모리 한도를 확인해 고정 메모리 DMA, 매핑된 호스트 메모리, 선택형 GDRCopy 경로를 비교합니다. |
| [`RowPlan`](docs/heterogeneous.ko.md) | FP32·FP64의 `W @ X`를 출력 행 기준으로 CPU와 GPU에 나눠 계산합니다. [상주 가중치](docs/residency.ko.md)는 버전을 확인해 변경 구간만 갱신합니다. |
| [`SplitAttention`](docs/split-attention.ko.md) | 고정된 K·V를 토큰 기준으로 나누고 두 장치의 최대 점수, 지수합, 가중합을 결합한 뒤 정규화합니다. |
| [AXON Fabric](docs/fabric.ko.md) | [작업자별 데이터](docs/fabric-resident.ko.md)를 유지하고 [실행 계획](docs/fabric-planner.ko.md)에서 준비·대기·통신·계산·결합 비용을 비교합니다. 검증된 원격 대안이 없으면 유효한 로컬 경로를 사용합니다. |

<details>
<summary>CPU와 GPU가 같은 행렬곱의 출력 행을 나누는 순서</summary>

[`RowPlan`의 `Schedule::overlap`](src/heterogeneous.cpp)은 GPU 쪽 전송과 연산을 먼저 제출한 뒤 CPU가 나머지 행을 계산합니다. `g`는 GPU가 담당할 행 수입니다.

```mermaid
flowchart TD
    X["X"] --> U["H2D · X"]
    U --> G["GPU · W[:g] @ X"]
    G --> D["D2H · Y[:g]"]
    X --> C["CPU · W[g:] @ X"]
    C --> H["Y[g:]"]
    D --> J["CPU complete + GPU fence"]
    H --> J
    J --> O["Y"]
```

두 경로는 같은 `X`를 읽고 서로 다른 행을 씁니다. 부분 결과를 더하는 단계는 없습니다. 두 경로가 모두 완료되어야 `Y`를 사용할 수 있습니다. 실제 동시 실행 시간은 장치와 메모리 대역폭에 따라 달라집니다.

</details>

[Fabric 전송](docs/fabric-transport.ko.md)은 제출 여부가 불분명한 요청을 다른 장치에 중복 제출하지 않고 요청 ID로 결과를 조회합니다. [UCX·NCCL·NIXL 연동](docs/fabric-vendor.ko.md)은 각 환경에서 별도로 구성합니다. 여러 장치의 VRAM은 장치별로 관리합니다.

### 데이터베이스

데이터베이스에서 입력을 읽고 결과를 저장하는 앱에도 AXON을 활용할 수 있습니다. 작은 인메모리 SQLite 예제로 출발할 수 있습니다.

SQLite로 시작하려면 `AXON_WITH_SQLITE=ON`을 켜고 `axon::db`를 링크하면 됩니다. 아래 예제는 메모리에 두 행을 저장한 뒤 값 하나를 읽습니다.

```cpp
#include <axon/db.hpp>

int main() {
    auto db = axon::db::Pool::sqlite(":memory:");
    db.execute("CREATE TABLE samples(id INTEGER PRIMARY KEY, value REAL)");
    db.execute_batch("INSERT INTO samples VALUES (:id, :value)", {{1, 21.5}, {2, 22.0}});
    auto value = db.execute("SELECT value FROM samples WHERE id = :id", {{"id", 2}}).scalar<double>();
    return value == 22.0 ? 0 : 1;
}
```

PostgreSQL은 `AXON_WITH_POSTGRESQL=ON`을 켜고 풀 생성 코드를 `auto db = axon::db::Pool::postgresql(dsn);`으로 바꿉니다. 예제 DDL과 INSERT는 실제 테이블과 운영 데이터를 사용하는 환경에서 실행하면 안 됩니다.

| 작업 | 사용할 API |
|---|---|
| 단건 조회·일괄 저장·트랜잭션 | [`db.execute()`, `db.execute_batch()`, `db.transaction()`](docs/database.ko.md) |
| 같은 SQL을 반복 실행 | `auto conn = db.acquire();` 후 `conn.prepare(sql)`을 한 번 호출 |
| 모델 입력 읽기 | [`db::Reader`와 `BatchView::dense`](docs/database-inference.ko.md), 버전 정보가 완전하면 `SnapshotWindow`로 증분 읽기 |
| 추론 후 결과 저장·소비 확인 | [`InferencePipeline::run()`과 `run_at()`](docs/database-inference.ko.md), 비동기는 `try_submit_at()`과 `try_take()` |
| 풀에서 FP64 입력 배열 확보 | [`db::query_array()`](include/axon/db/array.hpp), 블록이 부족하면 행을 읽기 전에 `status::busy` 반환 |
| 주기 스레드 밖에서 DB 쓰기 | [`db::Worker`](include/axon/db/worker.hpp)의 `try_submit()`과 `try_take()` |

DB와 추론을 함께 켠 뒤 `axon::db_inference`를 링크하면 활용할 수 있습니다. [준비한 파이프라인](docs/database-inference.ko.md)에서 `auto result = app.run(cycle, std::chrono::milliseconds{50});`를 호출하면 마감이 지나도 제출한 작업의 최종 상태를 기다립니다. `result && result->on_time()`은 새 결과의 저장과 소비 확인까지 기한 안에 끝난 경우에만 참입니다. `ReceiptStore`는 중복과 내용 충돌을 구분합니다. 소비 여부가 불명확할 때는 저장 상태 확인이 필요하며 자동 재전송은 피해야 합니다.

[합성 CPU 실험](benchmarks/db/20261230/README.md)에서 준비문 전체 조회 → 증분 조회 순으로 비교했습니다. 입력은 256행 × 4열, 초당 요청 50건과 배경 쓰기 100건입니다. 전체 지연은 예정 도착부터 추론과 결과 저장을 거쳐 소비 확인을 기록할 때까지입니다. 단위는 ms입니다.

| DB | 읽기 p50 | 전체 p50 | 전체 p99 |
|---|---:|---:|---:|
| PostgreSQL | 0.634 → 0.239 | 2.441 → 1.923 | 3.254 → 2.585 |
| SQLite | 0.368 → 0.056 | 3.295 → 2.959 | 4.025 → 3.468 |

두 DB 모두 검증 실행당 64건으로 자동 선택에 필요한 10,000건에 미달했습니다. 판정은 `not_qualified`이며 기본 경로는 그대로입니다. PostgreSQL 1,024행 시험에서는 증분 조회 시 전체 p50이 오히려 늘었습니다.

### 전송 경로

프로세스와 서버가 나뉘어 있는 프로젝트라면 통신 방식도 필요한 환경에 맞게 선택할 수 있습니다.

- mDNS 서비스 유형의 기본값은 `_axon-bulk._tcp.local.`입니다. 기존 배포와 연동하려면 양쪽의 `discovery.service`에 같은 서비스 유형을 지정합니다.
- `Runtime::network_config()`는 독립 요청 수와 자원 한도에 맞춰 채널 수를 정합니다. `Peer::ask_ordered()`는 같은 키의 요청을 같은 채널로 보내 순서를 유지합니다.
- mDNS에서 서비스 대상이나 프로토콜 호환성이 바뀌면 기존 후보를 철회하고 다시 탐색합니다. 이미 전송한 요청은 원래 연결에서 처리합니다.
- `rdma_pool`은 수신 서버에 고정 개수의 블록을 예약합니다. RDMA 본문은 평문으로 전송하므로 신뢰할 수 있는 격리망에서 사용합니다.

## 빌드

기능을 모두 설치할 필요는 없습니다. CPU, 추론, CUDA 중 프로젝트에 맞는 구성을 고를 수 있습니다.

[프리셋](CMakePresets.json)은 저장소 루트에서 `cmake --list-presets`로 확인합니다. 세 구성 모두 Release, Unix Makefiles, 내장 CPU 커널을 사용하며 테스트와 gRPC는 기본으로 끕니다. 별도 구성 디렉터리를 사용하므로 목적에 맞춰 전환할 수 있습니다.

| `cmake --preset`에 줄 이름 | 구성 | `cmake --install`에 줄 경로 |
|---|---|---|
| `cpu` | C++ CPU SDK와 프로파일러 | `build/cpu` |
| `inference` | CPU SDK, AXIR 실행 파일과 변환기. OpenSSL 개발 파일 필요 | `build/inference` |
| `cuda-inference` | 추론 SDK와 [CUDA 연산 엔진](docs/cuda-engine.ko.md). CUDA 도구와 라이브러리 필요 | `build/cuda-inference` |

빌드는 `cmake --build --preset 이름`으로 실행합니다. 설치 시 `--component sdk`를 붙이면 각 구성 디렉터리의 `sdk/`에 설치합니다. `--prefix`로 위치를 바꿀 수 있습니다. 테스트는 구성할 때 `-DBUILD_TESTING=ON`을 추가하고 빌드 후 `ctest --test-dir build/inference --output-on-failure`처럼 확인할 수 있습니다.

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
| `AXON_WITH_INFERENCE` | `OFF` | [AXIR 추론 SDK와 CLI](#axon-inference). OpenSSL Crypto 필요 |
| `AXON_WITH_TENSORRT` | `OFF` | [TensorRT 10 실행기](docs/inference-tensorrt.ko.md). INFERENCE·CUDA·CUDA_OPS와 TensorRT 헤더 및 라이브러리 필요 |
| `AXON_WITH_CUDA` | `OFF` | [CUDA 드라이버, cuBLAS, cuFFT](docs/cuda-engine.ko.md) |
| `AXON_WITH_CUDA_OPS` | `OFF` | CUDA 빌드에서 NVRTC로 [행 연산, 배치 행렬곱과 텐서 변환](include/axon/abi/operators.h)을 컴파일 |
| `AXON_WITH_PCIE` | `OFF` | 64비트 Linux의 실험용 CUDA 전송 슬롯. `AXON_WITH_GDRCOPY`와 `AXON_WITH_CUDA_BATCH_COPY`는 별도 옵션 |
| `AXON_WITH_HETEROGENEOUS` | `OFF` | `axon::heterogeneous` 행 분할과 상주 메모리. GPU 분할 어텐션은 CUDA와 CUDA_OPS 필요 |
| `AXON_WITH_ADAPTIVE` | `OFF` | C++ [워크로드 이벤트](docs/adaptive-events.ko.md). [CUPTI](docs/adaptive-activity.ko.md)는 `AXON_ADAPTIVE_WITH_CUPTI`로 별도 활성화 |
| `AXON_WITH_FABRIC` | `OFF` | `axon::fabric` 분산 계획. Peer/Server 전송에는 Bulk 필요. `AXON_FABRIC_WITH_UCX`·`AXON_FABRIC_WITH_NCCL` 선택 가능 |
| `AXON_WITH_LOCAL`, `AXON_WITH_SHM_SLOTS` | `OFF` | 로컬 작업자와 공유 슬롯을 개별 활성화. 공유 슬롯은 `axon::shm_slots`를 별도로 링크 |
| `AXON_WITH_BULK` | `ON` | gRPC, Protobuf, yaml-cpp 기반 통신과 [런타임 YAML](runtime.example.yaml) |
| `AXON_WITH_MDNS` | 환경에 따라 결정 | Bulk에서 `avahi-core`를 찾으면 기본 활성화 |
| `AXON_WITH_RDMA` | `OFF` | Bulk에서 rdma-core의 rsockets 사용 |
| `AXON_WITH_DB` | `OFF` | 사용자 정의 드라이버용 공통 DB 모듈 |
| `AXON_WITH_POSTGRESQL`, `AXON_WITH_SQLITE` | `OFF` | PostgreSQL과 SQLite 드라이버를 각각 활성화 |
| `AXON_WITH_MYSQL`, `AXON_WITH_DUCKDB`, `AXON_WITH_ODBC`, `AXON_WITH_ADBC` | `OFF` | MySQL·MariaDB, DuckDB, ODBC, Arrow ADBC 연동 |

`AXON_WITH_ADAPTIVE` 또는 `AXON_WITH_FABRIC`을 켜면 `AXON_WITH_HETEROGENEOUS`도 활성화됩니다. Python CPU 관찰기는 이 C++ 옵션 없이 wheel에서 사용할 수 있습니다. CUDA용 Python 확장은 [CMake에서 Python과 CUDA를 함께 활성화](docs/python.ko.md#빌드와-설치)합니다.

OpenBLAS 모듈에는 전용 PIC 정적 라이브러리 `libaxon_ob_openblas.a`가 필요합니다. oneMKL은 Linux x86-64에서 지원합니다. [수치 연산 모듈 설정](cmake/NumericProviders.cmake)에서 탐색 조건을 확인할 수 있습니다.

C에서는 `AXON_RUNTIME_OPTIONS_INIT`으로 옵션을 초기화하고 `axon_runtime_create`와 `axon_runtime_destroy`를 사용합니다. 기존 버전별 [ABI 심볼](include/axon/abi/runtime.h)도 유지합니다.

## 테스트한 하드웨어

다양한 장비에서 AXON을 경험할 수 있도록 확인된 실측 자료를 공개하고 있습니다. 사용하려는 장비와 비슷한 환경을 찾아보세요.

각 행은 링크된 기록의 장치와 기능 범위를 나타냅니다. 빌드나 드라이버가 달라지면 해당 환경에서 재검증이 필요합니다.

| 하드웨어 | 실행 환경 | 확인한 기능 |
|---|---|---|
| [Raspberry Pi Zero W Rev 1.1](benchmarks/devices/INDEX.md) | ARMv6 · Raspberry Pi OS 13 | 고정 풀, 로컬 작업자, 행렬곱, Python RFFT와 온도 센서 |
| [Intel Xeon E5-2696 v4](benchmarks/runtime.ko.md) | KVM 게스트 · x86-64 Linux | 프레임 풀, 보정 캐시, [Python 실행 계획과 CPU 그래프](benchmarks/adaptive-execution-20261228/README.ko.md) |
| [Intel Xeon E5-2696 v4](benchmarks/rt-scaling/INDEX.md) | KVM 게스트 · Debian 13 PREEMPT_RT | 작업자 1~4개로 1ms 주기 행렬·벡터 곱과 행렬곱 실행 |
| [Intel Xeon w3-2423](benchmarks/performance-20261227/xeon/counter-summary.csv) | Linux · x86-64 | AVX2·AVX-512, CPU와 L1D 카운터, [FP32 추론과 주기 검증](benchmarks/inference/kernel-followup.ko.md) |
| [NVIDIA DGX Spark · GB10](benchmarks/execution/dgx-spark-gb10/) | Linux · AArch64 · CUDA | NEON, CUDA 그래프, [통합 메모리 전송](benchmarks/pcie-20261228/README.md), [공동 연산](benchmarks/heterogeneous-20261228/README.md) |
| [NVIDIA Tesla V100-SXM2-16GB](benchmarks/execution/xeon-e5-2696-v4-kvm-v100/) | Linux · CUDA 12.6 | 고정 호스트 메모리, GPU 상주 배열, cuBLAS, 그래프 재생 |
| [NVIDIA GeForce RTX 2080 Ti](benchmarks/execution/xeon-e5-2696-v4-kvm-2080ti/) | KVM · Linux · CUDA | 장치 배열, 고정·매핑 메모리, 그래프 실행과 행 분할 |
| [NVIDIA RTX A4000 × 2 · RTX PRO 4000 Blackwell](benchmarks/python-fleet-20261227/) | Linux · CUDA | GPU별 Python 연동, [일부 장치의 GDRCopy](benchmarks/pcie-20261228/README.md), [Fabric과 NCCL](benchmarks/fabric-20261228/README.md), [A4000 1장과 PRO 4000의 추론 비교](benchmarks/inference/optimized.ko.md) |

추론 전용 검증에서는 [고정 도착과 SM 분할](benchmarks/inference/arrivals-gpu.md), [TensorRT 슬롯](docs/inference-tensorrt.ko.md#합성-모델-실측)을 SM86과 SM120에서 실행했습니다. V100과 2080 Ti의 기존 배열 시험과 [CUDA 12.6 오프라인 커널 컴파일](benchmarks/inference/cpu/cuda-compile.json)만으로는 두 장치에서 추론 엔진의 동작이나 성능을 확인할 수 없습니다.

[QEMU 기능 시험](benchmarks/runtime.ko.md)에서는 Arm Cortex-A7·Cortex-A53과 x86 `Nehalem`·`max` 모델로 명령어 감지와 실행 경로 선택을 확인했습니다. 실물 장치의 성능은 별도로 측정해야 합니다.

## 프로파일

내 프로젝트에서 어떤 실행 경로가 유리한지 직접 측정하고, 검증된 설정을 재사용할 수 있습니다.

**측정과 적용은 별도 단계입니다.** `benchmarks/`에는 장치별 측정 기록이 있고, `profiles/`에는 검토 절차가 있습니다. 현재 저장소에는 기본 배포용 정책 JSON이 없습니다. 파일을 선택하지 않아도 기본 실행 경로를 사용할 수 있습니다.

| 종류 | 용도 | 설정 또는 저장 위치 |
|---|---|---|
| 실행 프로파일 | 런타임의 구현 선택 기준 지정 | `RuntimeOptions.profile` 또는 [`runtime.profile`](runtime.example.yaml) |
| 보정 캐시 | 같은 장비와 작업 조건에서 CPU 보정값 재사용 | `<cache-dir>/axon-<키 체크섬>.profile` |
| [자동 추론 보정 및 주기 검증](docs/automatic-profiling.ko.md) | 실행 후보와 독립 검증 결과를 분리 | 사용자 전용 캐시의 `.inference`와 `.qualified` |
| [DB 보정 캐시](docs/database.ko.md) | SQLite·PostgreSQL 배치 크기와 PostgreSQL 파이프라인 선택 | `<cache-dir>/axon-db-<key>.profile` |
| [장치](docs/device-profiles.ko.md) | 행렬 크기별 직접 실행, 고정 풀과 작업자 비교 | `benchmarks/devices/<target>/<UTC>.json` |
| [CPU 앱 정책](docs/adaptive-execution.ko.md) | 호출 횟수와 시작 상태별로 검증한 고정 행렬곱 경로 | `<private-dir>/<storage-key>.json` · `adaptive.Profiles` |
| [GPU 연산 정책](docs/gpu-admission.ko.md) | 장치와 빌드에 맞는 연산 선택 | `AXON_GPU_PROFILE` 또는 `AXON_GPU_PROFILE_DIR/<device_key>.json` |
| [호스트 전송 정책](docs/host-transfer.ko.md) | CUDA 슬롯의 전송 방법 선택 | `~/.local/share/axon/gpu/transfers/installed/<device_key>.json` 또는 `AXON_TRANSFER_PROFILE_DIR` |
| [Python](docs/python.ko.md#python-프로파일) | 배열 형상과 호출 횟수별 실행 경로 기록 | `benchmarks/python/<target>/<UTC>.json` |
| [CPU 패널](benchmarks/panels/) | 고정 행렬의 타일 크기, 행 간격, 선행 읽기 후보 비교 | `benchmarks/panels/<target>/<YYYYMMDD>-<fingerprint>.json` |
| [CUDA 그래프](benchmarks/execution/) | 노드별 대기, 연결 실행, 재생 비교 | `benchmarks/execution/<target>/<UTC>.json` |
| 장비별 RT 프로파일 | Linux PREEMPT_RT에서 작업자 수에 따른 주기 실행 특성 기록 | `benchmarks/rt-scaling/<target>/<UTC 시각>.json` |

[장치별 프로파일 목록](benchmarks/PROFILES.md)에서 원본 JSON을 확인할 수 있습니다. 측정 파일은 실행 설정을 바꾸지 않습니다. 여러 부팅에서 검증한 설정의 등록 절차는 [장치](profiles/devices/), [CPU 패널](profiles/panels/), [Python](profiles/python/), [CUDA 그래프](profiles/execution/)에서 확인합니다.

SDK와 wheel은 측정 자료를 포함하지 않습니다. [별도 자료 ZIP 만들기와 검증](docs/benchmark-archive.ko.md)에서도 자세히 살펴볼 수 있습니다.

```bash
python3 tools/profile_catalog.py
python3 tools/profile_catalog.py --kind panel --json
python3 tools/profile_catalog.py --kind device --target raspberry-pi-zero-w --json
```

### 앱에서 프로파일 사용하기

평소 사용하는 앱의 반복 연산부터 관찰하고, 더 나은 경로가 확인되었을 때만 적용해 볼 수 있습니다.

기존 [Python 실행 정책](profiles/python/)은 `AXON_PYTHON_PROFILE`로 지정합니다. 다음 예제는 별도 [앱 정책](docs/adaptive-execution.ko.md)으로 고정 CPU 행렬곱을 준비합니다. 빈 디렉터리에서는 기본 경로로 실행됩니다.

```python
from pathlib import Path
import axon
import axon_adaptive as adaptive
import numpy as np

root = Path.home() / ".local" / "share" / "axon" / "sensor"
root.mkdir(mode=0o700, parents=True, exist_ok=True)
rt = axon.Runtime(profile=adaptive.Profiles(root, app="sensor"), device="cpu")
w = np.ones((512, 16), dtype=np.float32)
w.flags.writeable = False
x = np.ones((16, 1), dtype=w.dtype)
out = np.empty((512, 1), dtype=w.dtype)
plan = rt.prepare_matmul(w, x, out, expected_calls=512)
print(rt.adaptive_status, rt.last_selection["reason"])
watch = adaptive.observe_plan(plan, sample_every=32, capacity=32)
for i in range(512):
    x.fill(i)
    watch.execute()
seen, dropped, lines = watch.finish()
print(seen, dropped, len(lines.splitlines()))  # 512 0 16
plan.execute()
```

1. **관찰** — [`adaptive.observe_plan`](docs/adaptive-workload.ko.md)은 지정한 계획만 관찰합니다. 위 예제에서는 512회 중 32회마다 한 번씩 총 16건을 기록하고 0건을 누락합니다. `finish()` 후에는 원래 `plan.execute()`를 사용합니다.
2. **검증과 저장** — [`assess_total`과 `publish_total`](docs/adaptive-total.ko.md)은 준비부터 마지막 결과 소비까지 직접 측정한 자료를 사용합니다. 별도 검증 6쌍 이상에서 모든 쌍의 총시간이 줄고 p99가 악화되지 않으며, 짝별 총시간 비율 중앙값이 0.9 이하여야 합니다. 정확성·표본 수·메모리 한도도 검사합니다.
3. **적용과 복구** — Runtime 생성 시 사용자 전용 디렉터리에서 최대 128개 항목을 읽습니다. 파일 변경이나 `rollback_total` 후에는 `rt.reload_adaptive()`를 호출하고 계획을 다시 준비합니다. 이미 실행 중인 계획은 바꾸지 않습니다. 만료·손상·불일치 시 기본 경로를 사용합니다.

### 장치 프로파일 만들기

새 장비에서 AXON을 사용한다면 해당 환경의 측정 기록을 남겨 비교하기 쉽도록 할 수 있습니다.

`target`에는 보드와 OS를 구별할 이름을 사용할 수 있습니다. `--raw`는 각 요청의 시간을 함께 저장합니다. ARMv6 전용 빌드에서는 `-DAXON_WITH_ARMV6_TILES=ON`을 추가할 수 있습니다.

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

반복 실행할 프로그램이라면 한 번 측정한 보정값을 다음 실행에서도 활용할 수 있습니다.

`--inspect`는 장비 정보만 표시합니다. 아래 명령은 64×256 행렬·벡터 곱과 1,024점 실수 FFT에 사용할 커널을 보정합니다. 캐시 디렉터리는 실행 사용자만 접근할 수 있어야 합니다.

```bash
cache_dir="$HOME/.cache/axon"
mkdir -p -m 700 "$cache_dir"
./build/axon_profile --profile embedded --cache-dir "$cache_dir" \
  --tune-kernels --numeric matmul,f32,auto,64,1,256 --numeric rfft,f32,auto,1024
```

`--cache-only`에서는 기존 검증값을 사용하며 임시 공간이 필요한 후보가 선택될 수 있을 때만 해당 공간을 확보합니다.

처음 저장하면 `cache=written`이 표시됩니다. 같은 빌드와 장비, 작업 설정으로 다시 실행해 캐시를 읽으면 `cache=hit`가 표시됩니다. `--retune`은 보정값을 다시 만들고, `--cache-only`는 캐시가 없을 때 보정을 생략합니다.

C++에서는 초기화 전에 `RuntimeOptions.cache_directory`에 경로를 지정합니다. 비워 두면 파일을 저장하지 않습니다.

### DB 보정 캐시 만들기

DB 작업에서는 배치 크기와 전송 경로가 전체 성능에 영향을 줍니다. 테스트용 임시 DB로 후보를 비교할 수 있습니다.

<details>
<summary>SQLite에서 배치 크기 선택하기</summary>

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

</details>

### DB 조회부터 모델 결과 소비까지 비교하기

[합성 입력으로 실행하기](docs/database-inference.ko.md#1-먼저-합성-입력으로-실행하기)를 따라 `axon_db_path_profile compare`로 두 경로에 같은 요청을 보내 비교해 볼 수 있습니다. 슬롯이 가득 차 거절된 요청도 예정 건수에 포함합니다. 저장한 측정값은 `python3 -I -B python/axon_db_path.py verify runs.jsonl --paired`로 검사합니다. [설계](docs/database-transfer-plan.ko.md)와 [시험 명세](benchmarks/db/README.md)에서 정합성, 복구와 자동 선택 조건을 확인할 수 있습니다.

### 장비별 RT 프로파일 만들기

주기적인 작업이 목표라면 평균 처리량뿐 아니라 지연과 기한 누락도 직접 비교해 볼 수 있습니다.

<details>
<summary>PREEMPT_RT 환경에서 작업자 수와 CPU 배치 기록하기</summary>

[`tools/rt_scaling.py`](tools/rt_scaling.py)는 1ms마다 행렬·벡터 곱을 실행하는 작업자 수를 바꿔 가며 지연 시간, 기한 누락 횟수와 CPU 사용률을 기록합니다. 장비 정보, 커널 버전과 CPU 배치도 JSON에 함께 저장합니다. 이 파일은 장비별 기록용이며 런타임에서 자동으로 읽지 않습니다.

대상 장비에 Python 3, PREEMPT_RT 커널, `SCHED_FIFO` 설정 권한과 메모리 잠금 권한이 필요합니다. 위 빌드에 주기 실행 도구를 추가하고 `axon_rt_profile`의 `allowed_cpus`에서 사용할 논리 CPU 번호를 확인합니다.

```bash
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build --parallel 2 --target axon_periodic_bench axon_rt_profile axon_profile
./build/axon_rt_profile
```

`target`은 장비와 OS를 구분하는 1~80자 이름입니다. 영문 소문자나 숫자로 시작하고 이후에는 하이픈도 쓸 수 있습니다. 기본적으로 작업자 1개부터 `--cpus`에 나열한 논리 CPU 수까지 각 구성을 기록합니다. 특정 작업자 수만 기록하려면 `--counts 1,2,4`처럼 지정합니다.

```bash
target=board-a-debian-rt
root=benchmarks/rt-scaling
file="$root/$target/$(date -u +%Y%m%dT%H%M%SZ).json"
python3 tools/rt_scaling.py run build "$file" --target "$target" --cpus 0,1,2,3
python3 tools/rt_scaling.py check "$file"
python3 tools/rt_scaling.py index "$root"
python3 tools/profile_catalog.py --write-index
```

새 장비의 디렉터리는 자동으로 생성됩니다. 같은 장비에서 다시 수집할 때는 새 UTC 시각으로 파일을 추가합니다. Git에는 생성한 JSON과 갱신된 [`INDEX.md`](benchmarks/rt-scaling/INDEX.md)를 함께 등록합니다.

</details>

## 더 알아보기

여러분의 프로젝트에서 AXON이 어떤 도움을 줄지 함께 알아가고 싶습니다. 사용 중 발견한 문제, 개선 아이디어, 재현 가능한 실험 결과를 환영합니다.

[기여 안내](CONTRIBUTING.md) · [라이선스](LICENSE) · [Python 입력과 출력](docs/python.ko.md) · [프로파일 목록](benchmarks/PROFILES.md) · [원자료와 재현 절차](benchmarks/adaptive-execution-20261228/README.ko.md)
