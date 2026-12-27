# Linux C++ SDK 설치와 검증

AXON 저장소 루트에서 독립 빌드하면 기본 Bulk 구성과 경량 보드 구성 모두 CMake SDK를 설치할 수 있다. 다른 프로젝트가 `add_subdirectory()`로 AXON을 포함하면 상위 프로젝트에서 설치 대상을 관리한다.

## 기본 설치

Ubuntu 24.04에서 C++23 컴파일러, CMake, gRPC, Protocol Buffers, YAML 개발 파일을 준비한다. OpenSSL과 Python은 로컬 통합 시험에 사용한다.

```bash
sudo apt-get install build-essential cmake pkg-config libgrpc++-dev libprotobuf-dev \
  protobuf-compiler protobuf-compiler-grpc libyaml-cpp-dev openssl python3
cmake -S . -B build/sdk -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/sdk --parallel 2
ctest --test-dir build/sdk -R '^sdk_' --output-on-failure
cmake --install build/sdk --prefix "$PWD/stage"
"$PWD/stage/bin/axon_profile" --inspect
```

일반 설치와 `cmake --install build/sdk --component sdk --prefix "$PWD/stage"` 모두 헤더, 라이브러리, 진단 도구, 라이선스와 `lib/cmake/axon` 설정을 포함한다. 라이브러리 경로는 `CMAKE_INSTALL_LIBDIR`에 따라 달라진다. 설치 경로를 옮기려면 디렉터리 구조를 유지한다. 다른 옵션으로 다시 설치할 때는 이전 파일이 섞이지 않도록 빈 경로를 사용한다.

네트워크 기능이 필요 없는 [보드 구성](embedded-runtime.ko.md)은 별도 빌드 디렉터리에서 `-DAXON_WITH_BULK=OFF -DAXON_WITH_LOCAL=ON`을 지정한다. 이 경우 gRPC, Protocol Buffers, YAML 개발 파일을 생략할 수 있다.

## 애플리케이션 연결

```cmake
cmake_minimum_required(VERSION 3.20)
project(example LANGUAGES CXX)
find_package(axon CONFIG REQUIRED COMPONENTS runtime bulk OPTIONAL_COMPONENTS db)
add_executable(example main.cpp)
target_link_libraries(example PRIVATE axon::runtime)
if(axon_db_FOUND)
    target_link_libraries(example PRIVATE axon::db)
endif()
```

앱을 구성할 때 `-DCMAKE_PREFIX_PATH=/설치/경로`를 전달한다. `COMPONENTS`에 지정한 기능이 없으면 구성이 실패한다. `OPTIONAL_COMPONENTS`는 `axon_<이름>_FOUND`로 확인한다. 사용 가능한 기능은 대상의 공개 의존성을 따라 전달된다.

| CMake 대상 | 설치 조건 |
| --- | --- |
| `axon::axon` | 설치한 C++ 기능을 한 번에 연결 |
| `axon::core`, `axon::task`, `axon::memory`, `axon::math`, `axon::hardware`, `axon::runtime` | 기본 제공 |
| `axon::memory_c`, `axon::runtime_c` | 메모리 C API는 기본 제공, 런타임 C API는 `AXON_WITH_RUNTIME_C=ON` |
| `axon::bulk`, `axon::net` | `AXON_WITH_BULK=ON`. 두 이름은 같은 전송 라이브러리를 가리킨다. |
| `axon::local`, `axon::shm_slots` | 각각 `AXON_WITH_LOCAL=ON`, `AXON_WITH_SHM_SLOTS=ON` |
| `axon::db`, `axon::db_array`, `axon::db_worker` | 공통 DB 인터페이스 또는 [DB 드라이버](database.ko.md) 활성화 |

SDK를 사용하는 장치에도 빌드에서 선택한 시스템 라이브러리와 개발 파일이 필요하다. CMake는 SDK를 찾을 때 Bulk의 `grpc++`, `protobuf`, `yaml-cpp`를 pkg-config로 조회하고, mDNS 사용 시 `avahi-core`도 조회한다. RDMA는 `rdmacm`, `ibverbs`가 필요하다. [CUDA](cuda-engine.ko.md)는 호환 드라이버, cuBLAS, cuFFT가 필요하며 별도 설치 경로는 앱 구성 시에도 `AXON_CUDA_ROOT`로 지정한다. 비표준 경로의 동적 라이브러리를 실행 시 로더가 찾을 수 있어야 한다.

SDK에는 외부 공급자 라이브러리와 선택적 oneTBB·OpenBLAS·oneMKL 플러그인이 포함되지 않는다. 해당 플러그인을 사용하는 배포에서는 빌드와 일치하는 모듈 및 의존성을 별도로 준비한다. `AXON_WITH_PYTHON=ON`이면 확장 모듈과 보조 파일이 SDK 라이브러리 경로에 함께 설치된다. [CPU용 Python wheel](install-python.ko.md)은 전용 `python` 설치 구성 요소를 사용한다.

## 검증 범위

`sdk_installed`는 임시 경로에 SDK를 설치하고 디렉터리를 이동한 뒤 [독립 앱](../tests/sdk_consumer)을 새로 구성한다. 네이티브 빌드는 앱과 설치된 `axon_profile`을 실행하고 Python을 활성화했다면 풀 버퍼로 행렬·벡터 곱도 확인한다. 교차 빌드는 설치한 SDK에 대한 앱 컴파일과 링크를 확인한다.

[CI](../.github/workflows/ci.yml)는 CPU, Python wheel, 기본 Bulk, 로컬·공유 슬롯·RDMA·mDNS, SQLite·PostgreSQL·oneTBB를 나눠 검사한다. PostgreSQL은 임시 로컬 소켓을 사용한다. 필수 항목이 CTest 결과에서 누락되거나 건너뛰면 해당 작업이 실패한다. 실제 RDMA 장치와 호스트 쌍을 요구하는 시험은 별도 환경에서 실행한다. ARMv6는 컴파일과 링크, AArch64는 추가로 QEMU에서 행렬곱과 FFT를 검사한다.

CPU 작업은 Git이 추적하는 `benchmarks/` 파일을 `axon-evidence.zip`으로 묶고 [검증 도구](../tools/benchmark_archive.py)로 원본과 비교한다. 태그 푸시와 수동 실행에서 이 ZIP과 체크섬을 `axon-evidence` 아티팩트로 별도 보관한다. SDK 및 wheel에는 측정 자료가 포함되지 않는다.

CUDA·OpenBLAS·oneMKL 작업은 `main`에서 수동 실행 시 `accelerators`를 선택하면 시작한다. 전용 `axon-accelerators` Linux x86-64 러너에 다음 항목을 준비한다.

- GPU와 드라이버, cuBLAS·cuFFT·NVRTC가 있는 CUDA 환경. 필요하면 `AXON_CUDA_ROOT`와 `AXON_CUDA_HEADERS`를 지정한다.
- `AXON_OPENBLAS_ROOT` 아래에 LP64, PIC, `USE_LOCKING=1 USE_THREAD=0` 구성의 `libaxon_ob_openblas.a` 및 대응 `cblas.h`를 둔다. oneMKL LP64는 `AXON_ONEMKL_ROOT` 또는 `MKLROOT`로 지정한다.
- CMake 3.22 이상, C++23 컴파일러, binutils, Python 3.10 이상과 개발 헤더, NumPy 2.x, threadpoolctl을 준비한다.

GPU 장치 연산, 배열 그래프, Python 장치 연결, 수치 공급자와 SDK 설치가 필수 시험이다. 그린 컨텍스트는 지원하는 장치에서 실행한다.
