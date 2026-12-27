# AXON 기능별 시험과 성능 측정

2026-12-26 UTC · [시험별 결과와 수치 JSON](features-20261226.json) · [CTest 분류](../cmake/FeatureTests.cmake) · [벤치마크 실행기](../tools/benchmark_features.py)

**Debian RT에서 새 시험 9개는 각각 3회 통과했다. 전체 65개 중 기존 mDNS 상호운용 시험 1개가 실패했다.** 통신과 동시에 실행한 1ms 작업은 10,000주기 중 3주기를 놓쳤다. 성능 수치는 이 시험 환경에서 관찰한 값이다.

## 기능별 검증

시험은 당시 작업 트리에 시험 및 실행 도구를 추가해 진행했다. 공개 이력에서 당시 기준점에 대응하는 커밋은 [`66388f8`](https://github.com/MikaAriel/axon/commit/66388f8be6c9f1d55b69f4e38a2f2450ad5e59b9)이다. 이력 정리로 일부 파일이 달라졌으며 시험 당시의 파일 해시는 JSON에 기록했다. Release로 빌드했으며 라이브러리 동작은 변경하지 않았다. 빌드별로 중복되는 시험이 있어 아래 개수를 합산하지 않는다.

| 실행 환경 | 통과 | 실패 | 건너뜀 | 범위 |
|---|---:|---:|---:|---|
| Debian 13.8 PREEMPT_RT · GCC 14.2 | 62 | 1 | 2 | Bulk, Local, SHM 슬롯, oneTBB, Avahi, 독립 PostgreSQL 17, RDMA 빌드 |
| V100 호스트 CPU · GCC 13.3 | 63 | 0 | 2 | Bulk, Local, SHM 슬롯, oneTBB, OpenBLAS, oneMKL, Avahi, RDMA 빌드 |
| CPU 전용 경량 빌드 | 43 | 0 | 0 | 설치한 SDK의 소비자, 내장 수학 커널, 런타임, C API |
| V100 CUDA 선택 시험 | 10 | 0 | 0 | CUDA 엔진과 Green Contexts 2개, 새 CPU 단위 시험 8개 |

Debian RT에서는 `profile` 11개, `task` 10개, `memory` 8개, `runtime`·`math`·`array` 각 6개, `ipc`·`sdk` 각 3개, `storage` 1개가 모두 통과했다. `transport` 11개 중 8개가 통과했다. PostgreSQL은 별도의 임시 디렉터리와 Unix 소켓만 사용했고 시험 후 종료했다. V100 호스트의 최초 시험에서 Python zeroconf를 찾지 못해 건너뛴 상호운용 시험은 프로젝트 가상환경을 지정한 전체 재실행에서 통과했다.

| 추가한 독립 시험 | 확인한 동작 |
|---|---|
| [pool_lock_rollback](../tests/runtime_features.cpp) | 잠금용 예산 부족 때 부분 예약 회수와 기존 풀 재사용 |
| pool_remote_reuse | 일괄 확보 실패 후 타 스레드에서 반환한 블록 재사용과 데이터 초기화 |
| slot_close_drain | 가득 찬 큐를 닫은 뒤 취소된 요청을 포함해 접수 순서대로 회수 |
| slot_budget_recovery | 1바이트 부족 시 실패 후 보유 프레임을 반납해 작업자 재생성 |
| [array_lease](../tests/numeric_features.cpp) | 원본 객체가 사라진 뒤에도 복소수 슬라이스의 읽기 권한이 유지되는지 확인 |
| array_matmul | 잘못된 행 간격을 거절한 뒤 패딩이 있는 행렬곱과 출력 경계 검증 |
| array_spectrum | 시간 이동한 임펄스의 RFFT 전 주파수 성분과 위상 검증 |
| array_graph | 예산을 모두 예약한 상태에서 출력 충돌 복구와 GEMV → RFFT → IRFFT 검증 |
| [bulk_network](../tests/bulk_network_bench.cpp) | 상호 TLS 루프백에서 손상된 프레임을 거절하고 정상 요청의 전체 본문과 순번·길이·경로 대조 |

### 남은 실패와 미검증 항목

- **mDNS**. Debian의 Avahi 0.8-16과 Python zeroconf 0.147.0 조합에서 [mdns_interop](../tests/mdns_interop.py#L168)이 두 번의 전체 시험과 개별 재실행에서 실패했다. 같은 이름을 빠르게 재등록하고 앞서 사용한 비호환 TXT로 돌아갈 때 8초 안에 `DOWN`을 받지 못했다. 진단용 기록에서 Python의 갱신 호출 이후 C++ 레코드 콜백에 해당 TXT 변경이 보이지 않았다. 철회 후 1.1초를 기다린 조건, 새 감시기를 만든 조건, 서로 다른 TXT를 쓴 조건에서는 통과했다. 이 진단으로 원래 실패를 통과로 처리하지 않았다. 정확한 원인과 수정은 아직 확인해야 한다.
- **RDMA**. 두 통신 빌드에서 `rdma_hardware`와 `rdma_e2e`는 장치 및 시험 포트 구성이 없어 건너뛰었다. 소프트웨어 경로의 `rdma` 시험은 통과했다.

## Debian RT 성능

KVM, Linux `6.12.122+deb13-rt-amd64`, Xeon E5-2696 v4, 4 vCPU, RAM 4 GiB, AVX2·FMA 환경이다. 표에서 메모리와 요청 수치는 회차별 총시간을 작업 수로 나눈 뒤 중앙값을 구했다. 행렬곱, FFT와 배치는 각 호출 시간의 중앙값이다.

| 작업 | 기준 | 비교 경로 | 표본 |
|---|---:|---:|---|
| 1 KiB 프레임 확보·사용·반환 | 일반 154.6 ns | 풀 152.2 ns | 각 30회차 |
| 64 KiB 프레임 확보·사용·반환 | 일반 49.747 µs | 풀 7.329 µs | 각 30회차 |
| 1 KiB 타 스레드 반환 | 공유 풀 1.183 µs | 로컬 풀 1.213 µs | 각 30회차 |
| 1 KiB 요청 | 힙 5.190 µs | 프레임·요청 풀 4.371 µs | 각 20회차 |
| FP32 128×128 행렬곱 | 기본 553.804 µs | AVX2 FMA 261.020 µs | 각 40회 |
| FP32 4,096점 FFT | 기본 44.747 µs | AVX2 16.005 µs | 각 40회 |
| FP32 4,096점 RFFT | 기본 24.947 µs | AVX2 13.851 µs | 각 40회 |
| 64×512 작업 4개 연속 배치 | 직렬 109.023 µs | 자동 44.431 µs | 각 40회 |
| 같은 배치, 호출 전 5ms 대기 | 직렬 146.392 µs | 자동 144.299 µs | 각 40회 |
| FP32 1,024×1,024 GEMV | NumericPlan 191.459 µs | ArrayPlan 191.926 µs | 각 300회 |

64 KiB 프레임에서 풀 사용 시 측정 구간의 C++ 신규 할당이 0건이었다. 1 KiB 타 스레드 반환은 로컬 풀 쪽이 소폭 느렸다. 8바이트 슬롯 왕복 5,000회의 p50은 15.328µs, p99는 23.005µs, 최대는 108.292µs였다. 이 슬롯 시험은 일반 스케줄러에서 연속 실행했고 아래 1ms 정기 작업과는 조건이 다르다.

일반 사용자에게 허용되지 않은 성능 카운터는 시험 VM에서만 권한을 부여한 별도 프로세스로 256회 측정했다. 힙·공유 풀·로컬 풀의 `cache-misses`는 각각 83·65·55회였다. 이벤트별로 작업을 다시 실행하므로 이 값만으로 캐시 적중률이나 처리량 차이의 원인을 단정할 수 없다.

### 라이브러리와 GPU

V100 호스트에서 FP32 128×128 행렬곱의 준비된 계획을 각각 별도 프로세스에서 실행했다. 중앙값은 AXON 227.521µs, OpenBLAS 79.392µs, oneMKL 78.745µs였다. 4,096점 RFFT는 AXON 13.520µs, oneMKL 9.012µs였다. 출력 오차가 각 시험의 허용치 안에 있음을 확인했다.

같은 호스트에서 1,024×1,024 GEMV를 상수 행렬과 호스트 입출력으로 300회 실행했다. CPU 중앙값은 175.426µs, CUDA는 4,605.526µs였다. 시작 시 Tesla V100의 사용률은 100%였다. 전용 GPU, 장치 상주 입출력 또는 다른 크기에 이 차이를 일반화할 수 없다.

## 통신과 1ms 작업

**프로세스 간 통신**. Debian RT 안에서 1 MiB 프레임을 미리 준비하고 5회 예열 후 100회 왕복했다. p50은 봉인된 SHM 0.990ms, 복사를 거치는 SHM 1.943ms, gRPC UDS 3.660ms, 로컬 상호 TLS 6.586ms였다.

**AXON 상호 TLS**. 같은 물리 호스트에 있는 V100 VM에서 RT VM의 데이터 NIC로 보냈다. 일회용 인증서와 단일 채널을 사용했다. 매 크기 5회 예열 후 순차 요청을 보냈으며 프레임 준비, 서버의 전체 바이트 검사와 응답 확인을 포함했다. 처리량은 검증된 요청 데이터의 비트 수를 경과 시간으로 나눈 값이다.

| 요청 크기 | 검증 건수 | p50 ms | p99 ms | 유효 Gbit/s |
|---|---:|---:|---:|---:|
| 64 B | 500 | 0.596 | 0.817 | 0.00085 |
| 64 KiB | 200 | 0.998 | 1.217 | 0.530 |
| 1 MiB | 100 | 6.686 | 7.496 | 1.246 |
| 4 MiB | 100 | 19.861 | 24.375 | 1.656 |

**노드 간 TCP**. 다른 호스트의 시험 VM과 RT VM 사이에서 MTU 65,520의 VirtIO 데이터 경로와 56 Gbit/s InfiniBand 링크를 사용했다. Python 소켓으로 256 KiB 블록의 내용을 대조했다. 방향별로 예열 후 1연결 128 MiB 또는 4연결 합계 256 MiB를 3회씩 보내 수신 기준 중앙값을 구했다. 단일 연결 송신·수신은 RT VM 기준 10.68·9.97 Gbit/s, 4연결은 16.20·19.10 Gbit/s였다. 짧은 애플리케이션 전송 시험으로 물리 선속도나 RDMA 처리량을 입증할 수 없다.

**주기 간섭**. 기존 RT 시험 클라이언트로 vCPU 2·3에 고정된 FIFO 50 작업자가 FP32 256×256 GEMV를 수행했다. 100회 예열, 현재 매핑 잠금, 회차별 5,000주기이며 순서는 대기 → 통신 → 통신 → 대기였다. 통신 구간에는 앞의 AXON 상호 TLS 클라이언트를 연속 실행했다. 지연은 예정 시각부터 응답 회수까지이며 p99.9는 회차별 검증된 응답에서 구했다.

| 조건 | 기한 미준수 / 예정 | 1회차 p99.9 | 2회차 p99.9 |
|---|---:|---:|---:|
| 추가 통신 없음 | 0 / 10,000 | 204.030 µs | 188.452 µs |
| AXON 통신 중 | 3 / 10,000 | 642.510 µs | 569.184 µs |

통신 첫 회차에서 1주기를 건너뛰고 2건이 작업 시작 전에 만료됐다. 두 번째 회차는 모두 기한을 지켰다. 잘못된 결과나 접수된 요청의 응답 유실은 없었다. 공유 호스트의 다른 작업과 IRQ 배치를 통제하지 않아 세 건의 원인을 통신으로 확정할 수 없다.

## 다시 실행하기

AXON 저장소에서 실행한다. 아래 구성은 Linux x86-64의 gRPC, protobuf, yaml-cpp, Avahi, libpq, oneTBB, rdma-core 개발 패키지를 사용한다. PostgreSQL 시험에는 일반 사용자 권한과 `pg_config --bindir`의 서버 도구, 상호운용 시험에는 Python zeroconf가 필요하다.

```bash
cmake -S . -B build-features -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DAXON_WITH_BULK=ON -DAXON_WITH_LOCAL=ON -DAXON_WITH_SHM_SLOTS=ON \
  -DAXON_WITH_TBB=ON -DAXON_WITH_MDNS=ON -DAXON_WITH_RDMA=ON -DAXON_WITH_POSTGRESQL=ON
cmake --build build-features --parallel 3 --target all axon_benchmarks
ctest --test-dir build-features --print-labels
ctest --test-dir build-features -L '^(memory|task|array)$' --no-tests=error --output-on-failure
ctest --test-dir build-features --output-on-failure --output-junit "$PWD/unit.xml"
python3 tools/benchmark_features.py build-features "results-$(date -u +%Y%m%d%H%M%S)"
```

실행기는 빌드한 프로그램을 순차 실행하고 원본 CSV, JSONL, 로그와 체크섬을 새 폴더에 남긴다. `--suite memory --suite math`처럼 범위를 선택할 수 있다. 기본 통신 시험은 루프백만 사용한다. 외부 통신, 권한이 필요한 카운터 재측정, CUDA와 1ms 간섭 시험은 별도 실행이다.

두 VM의 AXON 측정은 수신 VM에서 [임시 인증서 도구](../tests/rdma_certs.sh)로 서버 IP에 맞는 인증서를 만들고 `client` 디렉터리만 안전하게 송신 VM으로 전달한다. 두 VM 모두 이 저장소의 `bulk.example.yaml`을 사용한다. 수신기는 지정 주소에만 바인딩하고 최대 120초 후 종료한다. 다음 예시의 `SERVER_IP`와 `PORT`는 시험망의 수신 주소와 비어 있는 포트다.

```bash
# 수신 VM
bash tests/rdma_certs.sh "$SERVER_IP" tls
build-features/axon_bulk_network_bench serve bulk.example.yaml tls/server "$PORT" "$SERVER_IP"

# 송신 VM
build-features/axon_bulk_network_bench bench bulk.example.yaml tls/client "$PORT" "$SERVER_IP"

# 수신 VM의 다른 터미널
touch tls/server/stop
```

종료 후 두 시험용 키를 폐기한다. 새 측정은 별도 디렉터리에 기록한다.
