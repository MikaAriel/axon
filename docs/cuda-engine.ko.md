# AXON CUDA 연산과 실시간 작업 간섭 진단

[통합 배열 API](../include/axon/array.hpp) · [드라이버 구현](../src/cuda_engine.cpp) · [기능 시험](../tests/cuda_engine_test.cpp) · [혼합 시험](../tests/cuda_mixed_bench.cpp)

## 빌드

64비트 Linux, CUDA Driver API 12.5 이상 헤더와 호환 드라이버, cuBLAS, cuFFT가 필요하다. GPU 연산은 공급자 라이브러리에서 제공하므로 AXON 자체 빌드에는 C++ 컴파일러만 쓴다. `AXON_WITH_CUDA`의 기본값은 OFF다. CUDA 전용 헤더와 링크 설정은 해당 옵션을 켠 빌드에만 들어간다. NVIDIA 드라이버와 라이브러리는 대상 시스템에도 별도로 준비한다. V100은 [CUDA 13.0의 Volta 지원 범위 변경](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html) 때문에 CUDA 12.x로 빌드한다.

AXON 저장소 루트에서 다음과 같이 빌드한다. `AXON_CUDA_ROOT`는 완전한 Toolkit 또는 Python 환경의 `site-packages/nvidia` 디렉터리다.

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DAXON_WITH_CUDA=ON -DAXON_CUDA_ROOT=/usr/local/cuda-12.6 \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_RUNTIME_C=OFF \
  -DAXON_WITH_TBB=OFF -DAXON_WITH_ONEMKL=OFF -DAXON_WITH_OPENBLAS=OFF
cmake --build build-cuda --target axon_cuda_engine_test axon_cuda_mixed_bench \
  axon_array_graph_cuda_test axon_array_graph_bench --parallel 3
ctest --test-dir build-cuda -L cuda --output-on-failure
build-cuda/axon_cuda_mixed_bench > gpu-mixed.jsonl
```

짧은 작업은 `-DAXON_CUDA_EVENT_POLLS=64`를 추가한 별도 빌드와 비교할 수 있다. 기본값은 0이고 허용 범위는 0~256회다. 새 컨텍스트의 두 스트림은 이 값을 기본으로 사용한다. 장치별로 별도 컨텍스트를 만들어 `ArrayOptions::latency_polls`와 `bulk_polls`를 각각 지정한다. −1은 빌드값 상속, 0은 즉시 차단, 1~256은 최대 조회 횟수다. 진단의 `latency_polls`, `bulk_polls`는 실제 사용값이다. 각 스트림의 `*_query_hits`와 `*_blocking_waits`는 조회 중 완료한 대기와 차단으로 넘어간 대기의 누적 건수다. 런타임 빌드 ID에 이 값을 포함하며 CUDA 진단의 `event_polls`에서 확인할 수 있다.

```bash
cmake --build build-cuda --target axon_array_bench
build-cuda/axon_array_bench cuda 2400
```

`cpu`와 `cuda` 모드의 GEMV 1024 시험은 준비 시간과 첫 호출을 분리한다. 추가로 5회 예열한 뒤 지정한 횟수만큼 입력을 바꾸고 매번 전체 출력을 검사한다. p50·p95·p99·최대 시간은 연산 호출만 측정한다. `thread_cpu_ns`는 측정 반복 전체에서 호출 스레드가 사용한 CPU 시간이며 입력 갱신과 결과 검사도 포함한다. 계획의 누적 호출 수는 `samples + 6`이다. 뒤따르는 GEMV → RFFT 그래프는 단일 실행이다.

이번 시험은 CUDA 12.6 wheel의 `cuda_runtime`, `cublas`, `cufft`를 사용했다. 해당 환경에 `crt/host_defines.h`와 `nv/target`이 없어 `nvidia-cuda-nvcc-cu12==12.6.85`, `nvidia-cuda-cccl-cu12==12.6.77`을 별도 임시 경로에 설치하고 그 아래 `nvidia` 디렉터리를 `-DAXON_CUDA_HEADERS=...`로 추가 지정했다. 완전한 Toolkit에서는 별도 경로가 필요 없다.

## 준비와 실행

- 선택한 장치의 primary context를 참조하고 호출마다 현재 스레드의 이전 컨텍스트를 복원한다. AXON은 장치를 재설정하거나 다른 프로세스의 GPU 설정을 바꾸지 않는다. 컨텍스트 생성과 라이브러리 준비·파기는 RT 스레드 밖에서 처리한다.
- 입력과 출력의 고정 RAM은 `cuMemHostAlloc`, 장치 데이터와 작업 공간은 `cuMemAlloc`으로 확보한다. 최초 할당 시 0으로 채운다. 승인한 영역과 크기를 검사하고 같은 primary context의 외부 장치 포인터는 드라이버가 보고한 주소 범위로 검증한다. 외부 메모리 소유자가 관리하는 하위 배열의 실제 크기 및 별칭은 호출 측에서도 검사해야 한다.
- FP32·FP64 GEMM은 행 우선 행렬곱을 전치 순서로 호출한다. 출력이 한 열이면 GEMV를 사용한다. cuBLAS는 명시적 스트림과 4MiB 작업 공간을 사용한다. cuFFT 자동 작업 공간 할당을 끄고 계획별 요구량을 조회한다. 역변환은 1/N로 정규화한다. IRFFT는 [cuFFT의 입력 변경 가능성](https://docs.nvidia.com/cuda/archive/12.6.3/cufft/index.html) 때문에 장치 안에서 입력을 한 번 보존한다. 이 복사도 비용에 포함해야 한다. 공급자 내부 할당량까지 AXON의 예약 한도로 제한되는 것은 아니다.
- 한 스트림에 한 제출자가 순서대로 복사·실행·완료 확인을 맡는다. 완료 이벤트는 준비 단계에서 생성해 재사용한다. 오류가 나면 해당 스트림의 종료를 확인한다. 회수가 불가능하면 엔진을 차단하고 안전한 반환을 확인할 수 없는 AXON 할당을 격리한다. 정상 상태의 실행 경로에는 장치 전체 동기화 호출이 없다.
- 기본값에서는 이벤트를 기록한 직후 차단 대기한다. 양수를 지정하면 완료 여부를 최대 지정 횟수만큼 조회한다. 성공하면 바로 반환하고, 계속 미완료이면 같은 이벤트에서 차단 대기한다. 다른 오류는 즉시 기존 오류 처리로 전달한다. 배경 전송을 분할하면 각 조각 묶음에도 적용된다. 짧은 호출의 지연을 줄일 수 있지만 CPU 시간이 증가할 수 있다. [DGX Spark와 RTX 실측](../benchmarks/cuda-wait.ko.md)을 참고해 실제 작업 부하에서 비교한다.

## 대형 역변환 회귀 시험

복소수 IFFT의 길이가 2³⁰이면 정규화할 실수 성분은 2³¹개다. FP32와 FP64 모두 cuBLAS의 64비트 길이 API로 처리한다. `build-cuda/axon_cuda_engine_test --large-ifft`는 FP32 제자리 변환으로 모든 복소수의 실수부와 허수부를 검사한다. 입력 8 GiB 외에 cuFFT 작업 공간과 CUDA 컨텍스트 메모리가 필요하다. GB10에서 작업 공간은 8 GiB로 측정됐다. 이 명령은 기본 CTest에 포함되지 않는다.

## 동일 스트림의 배열 그래프

`ArrayOptions::graph_mode`는 준비하는 그래프에만 적용한다. 호출이 반환되면 성공한 최종 결과를 읽을 수 있다. 기존 `ArrayPlan` 단독 호출은 계속 완료를 기다린다.

| ArrayGraphMode | 동작 |
|---|---|
| `staged` | 기본값. 각 노드의 제출과 완료 대기를 순서대로 실행한다. |
| `chained` | 같은 CUDA 장치와 스트림에 노드를 차례로 제출하고 마지막에 한 번 기다린다. 전송 분할용 대기는 별도로 유지한다. |
| `replay` | 먼저 한 번 연결 실행하고, 같은 슬롯과 버퍼의 다음 호출에서 CUDA Graph를 캡처하고 실행한다. 이후에는 인스턴스를 재사용한다. |

```cpp
auto ctx = runtime.arrays({.device=0, .latency_polls=64, .bulk_polls=0,
                           .graph_mode=axon::ArrayGraphMode::replay});
```

- 준비된 계획과 상수를 반복 사용한다. 슬롯마다 별도의 중간 배열, 커널 작업공간과 그래프 인스턴스를 사용한다. 마지막 완료까지 읽기·쓰기 권한을 보유한다. 실행 중 오류가 나면 출력을 무효화하고 같은 작업을 중복 제출하지 않는다.
- 캡처 대상은 AXON이 소유한 장치 배열 또는 연속된 고정 호스트 배열이다. 행 슬라이스나 주소가 바뀌면 기존 인스턴스를 버리고 새 주소로 한 번 실행한 뒤 다시 캡처할 수 있다. 약한 참조는 사용자 배열의 수명을 늘리지 않는다. 캡처 또는 인스턴스 생성 비용은 두 번째 호출에 포함된다. 외부 코드가 AXON 스트림에 동시에 명령을 제출하지 않도록 한다.
- 일반 호스트 메모리, 외부 장치 메모리, Green Context, 전송 분할, 실시간 설정에서는 연결 실행을 사용한다. CPU 그래프는 단계별 실행을 유지한다. 캡처 미지원 등으로 실행 전에 안전하게 취소한 경우 해당 슬롯에서 연결 실행을 계속한다.
- `ArrayGraphPlan::diagnostics()`의 `mode`는 요청값이다. 실제 성공 경로는 `staged_calls`, `chained_calls`, `replay_calls`로 확인한다. `captures`는 성공한 인스턴스 생성 수다. `capture_failures`는 연결 실행으로 전환한 캡처 실패 수다. `nodes`는 실행 순서이며 `node_indices`는 각 노드의 입력 명세 순번이다.
- C 인터페이스는 기존 설정 구조체를 유지하고 `axon_arrays_create_ex_v1`과 `axon_array_graph_prepare_v1` 등을 추가했다. [C ABI](../include/axon/abi/array.h)에서 인자와 버전을 확인할 수 있다.

### 통합 GPU에서 고정 메모리 매핑

`mapped_io=true`를 지정하고 통합 GPU, 호스트 매핑, 통합 주소 지정 조건이 모두 충족되면 AXON의 고정 호스트 배열을 직접 사용한다. 장치 소유권과 범위는 계속 검사한다. 미지원 장치에서는 기존 복사 경로로 실행한다. IRFFT의 입력 보존을 위한 장치 복사는 유지한다. `copy_never`의 기존 제한도 유지한다. `cuda.mapped_io`는 유효 설정, `mapped_bytes`는 직접 접근한 논리적 입력·출력 바이트 합계다. 메모리 버스에서 측정한 트래픽과 차이가 있다.

```bash
build-cuda/axon_array_graph_bench --mode replay --polls 64 --samples 1200 --warmup 10
build-cuda/axon_array_graph_bench --mode replay --polls 64 --mapped 1 --samples 1200
```

[반복 그래프 시험](../tests/array_graph_bench.cpp)은 프로세스당 한 조건의 준비 시간, 첫 호출, 예열 합계, 매 호출의 지연과 진단을 JSON으로 출력한다. 동일한 장치와 전송 설정에서 `--mode staged`, `--mode chained`, `--mode replay`를 비교한다.

## 두 스트림과 SM 분할

`latency_sms=0`이면 두 비차단 스트림이 전체 SM에 접근한다. 양수를 지정하면 [CUDA 12.6 Green Contexts](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html)의 동일한 분할 호출에서 첫 그룹을 지연 민감 경로에, 나머지를 배경 경로에 연결한다. 두 그룹은 모두 비어 있지 않아야 한다. 요청 수는 하한이며 드라이버가 정렬한 실제 수를 다시 조회한다. 나머지 그룹의 특성은 첫 그룹과 다를 수 있다. 필수 분할이 실패하면 준비가 실패한다.

스트림 우선순위는 계산 커널에 대한 힌트다. 이미 실행 중인 작업을 선점하거나 호스트 전송에 우선권을 부여하지 않는다. `chunk_bytes`를 양수로 지정하면 배경 전송을 나누고 `chunks_per_wait`개마다 완료를 기다린다. 기본은 1이고 1~64개까지 지정할 수 있다. 마지막 불완전한 묶음도 기다린다. 분할을 끄면 1만 허용한다. 지연 민감 전송이 제출을 기다리면 먼저 보내고, 미완료 전송이 있으면 배경 스트림에 해당 이벤트 대기를 건다. 이미 넣은 DMA 작업을 중단할 수 없고 각 묶음의 이벤트 대기로 비용이 증가한다. 0이면 이 추가 제어를 생략한다.

SM 분할이 다른 컨텍스트·다른 프로세스, 복사 엔진, L2·메모리 대역폭 또는 GPU 작업 큐까지 독점하지는 않는다. [CUDA 13.1의 작업 큐 설정](https://docs.nvidia.com/cuda/archive/13.1.0/cuda-programming-guide/04-special-topics/green-contexts.html)은 이 엔진에서 사용하지 않는다. 동시 실행과 마감 기한은 보장되지 않는다.

## 혼합 시험 읽는 법

`axon_cuda_mixed_bench`는 명시적으로 빌드하고 실행하는 소형 진단이다. 장치 0에서 미분할, 지연 민감 경로 8 SM, 16 SM을 차례로 시험한다. 각 조건에서 전송 제어를 끄거나 16KiB로 설정한 뒤 단독 GEMV, 단독 GEMM, 두 작업의 병행 제출을 비교한다.

- FP32 입력 행렬 A는 GPU에 상주시킨다. 지연 민감 작업은 256×256 GEMV이며 호스트 입출력은 각각 1KiB다. 배경 작업은 128×128 GEMM이며 입출력은 각각 64KiB다.
- 각 조건은 4회 예열 후 128회 측정한다. 한 표본은 고정 RAM에서 GPU로 입력 전송을 시작하기 직전부터 결과를 고정 RAM으로 돌려받고 완료 이벤트가 끝날 때까지의 호스트 경과 시간이다. 매번 입력을 바꾸고 결과 전체를 확인한다. 입력 갱신과 검증은 개별 지연에서 제외하고 스레드 CPU 시간과 처리량에는 포함한다. 이전 자료는 조건별 마지막 출력만 검증했다.
- `--mode paired`는 매회 두 스레드가 장벽에서 출발한다. `--mode independent`는 측정 시작만 맞춘다. `--chunk-bytes all`은 미분할, 16·32·64 KiB를 시험한다. `--seed`를 지정하면 구성과 모드의 순서를 섞는다. 각 지연 표본은 장벽을 제외한다. 처리량은 첫 측정 입력 갱신부터 마지막 검증까지의 공통 경과 시간으로 계산하므로 병행 시험에서는 느린 작업을 기다린 시간도 포함한다. 두 경로의 처리량이 같게 나오는 이유다. `engine_cumulative`는 해당 엔진 생성 이후 준비·예열을 포함한 누적 통계다.
- `over_1ms`는 진단용 1ms를 넘긴 표본 수다. 각 작업의 `samples_ns`에서 가장 가까운 상위 순위를 사용한다. 128회에서 p99.9는 최댓값과 일치한다. 이 표본은 긴 꼬리 지연을 추정하기에 작다. 실제 CUDA 커널 간 동시 실행, 공급자 내부의 SM 사용 위치, PREEMPT_RT 장비의 기한 보장 여부는 별도로 측정해야 한다.

## V100 소형 시험 결과

2026-12-26 02:18:41~02:19:02 UTC, Linux 6.8.0-155-generic, GCC 13.3 Release, Tesla V100-SXM2-16GB, SM 80개, 드라이버 580.196.07, CUDA 12.6 빌드다. 시험 직전 `nvidia-smi`에서 GPU 사용률 100%, 남은 VRAM 5,588MiB를 관측했다. 외부 부하가 있는 공유 장비에서 고정된 순서로 한 번 실행했다. 각 행은 실제 조회된 SM 배치와 전송 설정을 나타낸다. 미분할 시 양쪽 스트림이 각각 80개 SM에 접근한다.

| 지연 경로 + 배경 SM | 배경 조각 | GEMV 단독 p50 / 최대 (ms) | 단독 1ms 초과 | GEMM 단독 (회/s) | 동시 GEMV p50 / 최대 (ms) | 동시 1ms 초과 | 동시 처리량 (쌍/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 미분할 | 꺼짐 | 4.650 / 4.873 | 128 | 227.9 | 4.634 / 4.843 | 128 | 229.6 |
| 미분할 | 16KiB | 4.652 / 4.962 | 128 | 46.1 | 4.268 / 4.616 | 105 | 56.4 |
| 8 + 72 | 꺼짐 | 4.664 / 4.927 | 128 | 228.7 | 4.638 / 4.921 | 128 | 228.1 |
| 8 + 72 | 16KiB | 4.658 / 4.932 | 128 | 65.2 | 4.153 / 4.616 | 81 | 67.1 |
| 16 + 64 | 꺼짐 | 4.631 / 4.889 | 100 | 302.8 | 2.525 / 4.837 | 67 | 401.3 |
| 16 + 64 | 16KiB | 4.437 / 4.988 | 74 | 62.3 | 4.287 / 4.612 | 91 | 60.2 |

모든 조합에서 1ms를 넘긴 작업이 있었다. 16 + 64 시험 중에는 단독 실행의 초과 횟수도 변해 분할 효과와 외부 부하의 영향을 분리할 수 없다. 16KiB 조각을 적용한 세 경우 모두 이번 시험에서 쌍 처리량이 감소했다. 이 결과만으로 SM 배분이나 전송 설정을 자동 기본값으로 채택할 근거는 부족하다. 실제 운용 조건의 격리된 장비에서 실행 순서를 섞어 반복하고 실제 주기와 마감을 적용해야 한다.
