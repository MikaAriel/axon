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
cmake --build build-cuda --target axon_cuda_engine_test axon_cuda_mixed_bench --parallel 3
ctest --test-dir build-cuda -R '^cuda_(engine|green)$' --output-on-failure
build-cuda/axon_cuda_mixed_bench > gpu-mixed.jsonl
```

이번 시험은 CUDA 12.6 wheel의 `cuda_runtime`, `cublas`, `cufft`를 사용했다. 해당 환경에 `crt/host_defines.h`와 `nv/target`이 없어 `nvidia-cuda-nvcc-cu12==12.6.85`, `nvidia-cuda-cccl-cu12==12.6.77`을 별도 임시 경로에 설치하고 그 아래 `nvidia` 디렉터리를 `-DAXON_CUDA_HEADERS=...`로 추가 지정했다. 완전한 Toolkit에서는 별도 경로가 필요 없다.

## 준비와 실행

- 선택한 장치의 primary context를 참조하고 호출마다 현재 스레드의 이전 컨텍스트를 복원한다. AXON은 장치를 재설정하거나 다른 프로세스의 GPU 설정을 바꾸지 않는다. 컨텍스트 생성과 라이브러리 준비·파기는 RT 스레드 밖에서 처리한다.
- 입력과 출력의 고정 RAM은 `cuMemHostAlloc`, 장치 데이터와 작업 공간은 `cuMemAlloc`으로 확보한다. 최초 할당 시 0으로 채운다. 승인한 영역과 크기를 검사하고 같은 primary context의 외부 장치 포인터는 드라이버가 보고한 주소 범위로 검증한다. 외부 메모리 소유자가 관리하는 하위 배열의 실제 크기 및 별칭은 호출 측에서도 검사해야 한다.
- FP32·FP64 GEMM은 행 우선 행렬곱을 전치 순서로 호출한다. 출력이 한 열이면 GEMV를 사용한다. cuBLAS는 명시적 스트림과 4MiB 작업 공간을 사용한다. cuFFT 자동 작업 공간 할당을 끄고 계획별 요구량을 조회한다. 역변환은 1/N로 정규화한다. IRFFT는 [cuFFT의 입력 변경 가능성](https://docs.nvidia.com/cuda/archive/12.6.3/cufft/index.html) 때문에 장치 안에서 입력을 한 번 보존한다. 이 복사도 비용에 포함해야 한다. 공급자 내부 할당량까지 AXON의 예약 한도로 제한되는 것은 아니다.
- 한 스트림에 한 제출자가 순서대로 복사·실행·완료 확인을 맡는다. 완료 이벤트는 준비 단계에서 생성해 재사용한다. 오류가 나면 해당 스트림의 종료를 확인한다. 회수가 불가능하면 엔진을 차단하고 안전한 반환을 확인할 수 없는 AXON 할당을 격리한다. 정상 상태의 실행 경로에는 장치 전체 동기화 호출이 없다.

## 두 스트림과 SM 분할

`latency_sms=0`이면 두 비차단 스트림이 전체 SM에 접근한다. 양수를 지정하면 [CUDA 12.6 Green Contexts](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html)의 동일한 분할 호출에서 첫 그룹을 지연 민감 경로에, 나머지를 배경 경로에 연결한다. 두 그룹은 모두 비어 있지 않아야 한다. 요청 수는 하한이며 드라이버가 정렬한 실제 수를 다시 조회한다. 나머지 그룹의 특성은 첫 그룹과 다를 수 있다. 필수 분할이 실패하면 준비가 실패한다.

스트림 우선순위는 계산 커널에 대한 힌트다. 이미 실행 중인 작업을 선점하거나 호스트 전송에 우선권을 부여하지 않는다. `chunk_bytes`를 양수로 지정하면 배경 전송 한 조각을 마친 뒤 다음 조각을 넣는다. 지연 민감 전송이 제출을 기다리면 먼저 보내고, 미완료 전송이 있으면 배경 스트림에 해당 이벤트 대기를 건다. 이미 넣은 DMA 작업을 중단할 수 없고 각 조각의 이벤트 대기로 비용이 증가한다. 0이면 이 추가 제어를 생략한다.

SM 분할이 다른 컨텍스트·다른 프로세스, 복사 엔진, L2·메모리 대역폭 또는 GPU 작업 큐까지 독점하지는 않는다. [CUDA 13.1의 작업 큐 설정](https://docs.nvidia.com/cuda/archive/13.1.0/cuda-programming-guide/04-special-topics/green-contexts.html)은 이 엔진에서 사용하지 않는다. 동시 실행과 마감 기한은 보장되지 않는다.

## 혼합 시험 읽는 법

`axon_cuda_mixed_bench`는 명시적으로 빌드하고 실행하는 소형 진단이다. 장치 0에서 미분할, 지연 민감 경로 8 SM, 16 SM을 차례로 시험한다. 각 조건에서 전송 제어를 끄거나 16KiB로 설정한 뒤 단독 GEMV, 단독 GEMM, 두 작업의 병행 제출을 비교한다.

- FP32 입력 행렬 A는 GPU에 상주시킨다. 지연 민감 작업은 256×256 GEMV이며 호스트 입출력은 각각 1KiB다. 배경 작업은 128×128 GEMM이며 입출력은 각각 64KiB다.
- 각 조건은 4회 예열 후 128회 측정한다. 한 표본은 고정 RAM에서 GPU로 입력 전송을 시작하기 직전부터 결과를 고정 RAM으로 돌려받고 완료 이벤트가 끝날 때까지의 호스트 경과 시간이다. 조건마다 마지막 출력의 모든 원소를 확인한다.
- 병행 시험은 매회 두 스레드가 장벽에서 출발한다. 각 지연 표본은 장벽을 제외한다. 처리량은 첫 측정 제출부터 마지막 완료까지의 공통 경과 시간으로 계산하므로 병행 시험에서는 느린 작업을 기다린 시간도 포함한다. 두 경로의 처리량이 같게 나오는 이유다. `engine_cumulative`는 해당 엔진 생성 이후 준비·예열을 포함한 누적 통계다.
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
