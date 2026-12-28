# AXON 작업과 CUDA Activity 연결

[AXON 작업 기록](../include/axon/workload_trace.hpp)과 [CUPTI 어댑터](../include/axon/adaptive_activity.hpp)는 독립적으로 켠다. Activity 수집은 격리한 진단 프로세스에서 CUDA 호출과 장치 실행을 연결하는 용도다. 한 프로세스의 다른 CUDA 호출도 기록될 수 있으므로 같은 프로세스에 다른 사용자 작업이나 프로파일러가 있으면 시작하지 않는다. 성능 비교와 정책 선택은 이 진단을 끈 실행에서 수행한다.

## 빌드와 검증

```bash
cmake -S . -B build-activity -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_ADAPTIVE=ON \
  -DAXON_WITH_CUDA=ON -DAXON_CUDA_ROOT="$CUDA_HOME" \
  -DAXON_ADAPTIVE_WITH_CUPTI=ON -DAXON_CUPTI_ROOT="$CUDA_HOME"
cmake --build build-activity --target axon_adaptive_activity_test
ctest --test-dir build-activity -R '^adaptive_activity$' --output-on-failure
```

CMake 소스 빌드에서 `axon::adaptive_activity`를 링크한다. 기본 CTest는 CUDA를 호출하지 않는다. CPU 전용 구성에서는 위의 CUDA·CUPTI 옵션 네 개를 생략한다. CUPTI 헤더가 없으면 비활성 구현으로 빌드한다. 활성 구현은 `start(true)`에서만 Linux 동적 로더로 CUDA 버전에 맞는 `libcupti.so.12` 또는 `libcupti.so.13`을 연다. 로더가 신뢰할 수 있는 SDK를 찾을 수 있어야 한다. 컴파일 헤더와 실행 라이브러리의 CUPTI API 버전이 다르면 수집하지 않는다.

권한과 유휴 상태를 확인한 전용 GPU 한 장만 프로세스에 보이게 한 뒤 다음 명령을 실행한다. 종료 코드 77은 이용 불가, 1은 실패다.

```bash
build-activity/axon_adaptive_activity_test --exclusive-gpu > activity.json
```

[시험 프로그램](../tests/adaptive_activity_test.cpp)은 FP32 64×32와 32×8을 곱하는 GPU 전용 DMA `RowPlan`을 예열하고 입력을 바꿔 한 번 더 실행한다. 두 번째 출력의 모든 값이 −96인지 확인한다. 호스트 기록 한 건, 연산 ID, API와 연결된 커널 및 H2D 1,024바이트와 D2H 2,048바이트, 계획의 전송 카운터, 누락과 오류를 검사한다. 이 한 번의 진단으로 지연 분포나 GPU 점유율을 추정할 수 없다.

보존한 세 장치의 진단 원자료에서는 외부 연산 ID에서 각 CPU API와 GPU 활동으로 이어지는 연결, 단일 스트림 실행 순서와 전송량을 오프라인에서 다시 검사할 수 있다. 연산당 A4000은 커널 1개, RTX PRO 4000 Blackwell과 GB10은 각각 2개가 관찰됐다. 공개 원자료의 장치 구분은 수집 시 지정한 파일명을 따른다.

```bash
python3 tools/verify_adaptive_links.py benchmarks/adaptive-20261228 --activity > activity.csv
```

## 연결과 한계

- 전용 프로세스에서 `start(true)`로 한 번 시작한다. `compiled()`는 SDK 빌드 여부만 뜻한다. 활성화 실패 시 앱은 별도로 동작할 수 있다.
- 제출 스레드에서 호출 전에 `push(id)`, 호출 뒤에 같은 스레드에서 `pop(id)`를 짝지어 사용한다. 예외 경로도 정리한다. `id`는 0이 아닌 순번을 쓰고 AXON `Scope`의 `correlation`과 맞춘다. 포인터, 입력 값, 이름을 쓰지 않는다. 다른 작업자 스레드로 자동 전파되지 않는다.
- 모든 제출을 끝내고 스트림 완료를 확인한 뒤 한 소유자가 `stop()`을 호출한다. 이후 `records()`에서 수집 순서의 기록을 얻는다. SDK 콜백과 라이브러리는 프로세스 종료까지 유지한다. 어댑터를 포함한 공유 라이브러리를 도중에 내리지 않는다.
- JSON의 `records`는 순서대로 종류, correlationId, runtimeCorrelationId, API callback ID, 복사 방향, 장치 번호, 스트림 번호, 시작 ns, 종료 ns, 바이트, 연산 ID를 담는다. 종류는 0 런타임, 1 드라이버, 2 복사, 3 커널, 4 외부 연산 ID다. 외부 ID의 시간은 0이다. 복사 방향 1은 H2D, 2는 D2H다. 이름, 주소, 입력과 출력 내용은 내보내지 않는다.
- `linked(api, record)`는 복사에서 런타임 ID와 드라이버 ID를 구분한다. 커널과 외부 ID는 각각 API의 correlationId로 연결한다. JSON의 CUPTI 시각은 첫 기록 시작점 기준 상대값이다. AXON 호스트 소요시간은 별도 시계로 계산한다. 두 시계의 절대 시각을 직접 빼지 않는다.
- 어댑터는 128 KiB 버퍼 4개와 기록 4,096개를 예약한다. `overflow`, `vendor_dropped`, `refused_buffers`, `invalid`, `errors` 중 하나라도 양수이면 불완전한 결과로 처리한다. SDK 내부 버퍼와 스레드는 AXON 할당 상한 밖이다. 계측 비용 1% 또는 실시간 실행을 보장하지 않는다.
- [기존 NVTX·Nsight 진단](gpu-tracing.ko.md)은 별도 실행으로 유지한다. 수집 시점과 ID의 의미는 NVIDIA [CUPTI 가이드](https://docs.nvidia.com/cupti/main/main.html)와 [Activity API](https://docs.nvidia.com/cupti/api/group__CUPTI__ACTIVITY__API.html)를 따른다.

## 링크 측정 원자료 재검증

```bash
python3 tools/verify_adaptive_links.py benchmarks/adaptive-20261228 > links.csv
```

이 검증기는 해당 실험의 장비 스냅숏 3개와 장비별 세 세션, 방향·크기·경로, 바이트 검사 통과 수와 시각 필드를 검사한다. 원자료에 남은 수치에서 표를 재생성하며 GPU를 호출하지 않는다. 장치 모형과 세션 조건을 대조한다. 전송 시점의 실제 하드웨어 신원이나 바이트 일치를 독립적으로 다시 검증하지는 못한다. GB10에서 얻지 못한 VRAM·BAR1 통계는 미측정 상태로 둔다.

[측정기](../tests/pcie_bench.cpp)는 각 조건의 첫 완료 한 건과 이후 재사용 표본을 나눈다. `setup`은 같은 세션 전체에 공유된 슬롯을 만드는 시간이며 가능한 경우 GDR 준비도 포함한다. `setup_first`는 세션별 준비와 해당 조건의 첫 완료를 더한 값이다. 프로세스 시작이나 경로별 독립 초기화 시간으로 해석하지 않는다. `submit`은 이벤트 제출까지, 완료 시간은 이벤트 대기와 필요한 호스트 출력 복사까지 포함한다. 별도 바이트 비교는 제외한다. `cpu`는 제출 스레드의 CPU 소요시간이다. `logical_GBps`는 ping에서 논리 바이트를 두 번 센다.

표는 조건별 재사용 표본 384개 또는 96개를 합쳐 최근접 순위 p50·p99와 최댓값을 기록한다. 96개 조건에서 p99는 최댓값과 같다. 첫 완료는 조건별 세 건뿐이다. `wins_vs_pinned`는 같은 세션에서 p50과 p99가 모두 pinned보다 낮은 횟수다. 이 결과만으로 장치 자동 정책을 켜지 않는다.
