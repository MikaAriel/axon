# 스냅샷 복사와 PostgreSQL 이진 디코딩 비교

2026-12-31 · 합성 데이터 · Linux x86-64 가상 머신 · GCC 13.3 · PostgreSQL 및 libpq 16.16. 기준 소스는 [4682017](https://github.com/MikaAriel/axon/tree/46820173b01cf758861d1eb8872308944d117e44)이다.

**스냅샷의 연속 일치 구간을 한 번에 복사하면 이 시험의 20개 조건에서 중앙값과 p99가 모두 낮아졌다.** PostgreSQL의 고정 폭 로드는 디코딩만 측정한 6개 조건에서 개선됐다. 준비문 실행부터 결과 소비까지 측정하면 6개 중 4개에서 p99가 늘었다. 이 때문에 `AXON_WITH_PG_BYTESWAP`은 기본 꺼짐이다.

| 구간 | 행 × 특징 열 | 기존 p50 → 변경 p50 (µs) | 기존 p99 → 변경 p99 (µs) |
|---|---|---:|---:|
| 전체 일치 | 1024 × 4 | 10.402 → 3.898 | 16.539 → 4.282 |
| 한 행 이동 | 1024 × 4 | 12.213 → 5.314 | 20.342 → 6.105 |
| 산발 정정 | 1024 × 32 | 77.762 → 74.493 | 93.400 → 92.377 |
| bigint 디코딩과 결과 확인 | 1024 × 16 | 404.740 → 360.844 | 464.902 → 423.143 |
| bigint 준비문 읽기와 결과 확인 | 1024 × 16 | 2929.446 → 2887.674 | 3548.491 → 3696.725 |

[스냅샷 전체 요약](window-summary.csv) · [PostgreSQL 전체 요약](pg-summary.csv). CSV의 시간 단위는 µs이며 원자료는 ns이다. A는 기준, B는 변경 경로다. 프로세스 내에서 AB와 BA 순서를 교대했다. 세 프로세스의 표본을 합쳐 p50은 중앙값, p99는 올림 순위로 계산했다. 단축률은 각 쌍의 `100 × (1 − B/A)` 중앙값이며 `wins`는 B가 더 빠른 쌍의 수다. CPU 두 개에 실행 범위를 제한하고 낮은 우선순위로 실행했다. 가상 머신과 다른 작업의 영향은 남는다. 스냅샷도 4개 조건에서 최댓값이 늘었다. 순차 반복 결과로 실제 부하의 마감 시간이나 처리량을 보장할 수 없다.

선택 옵션을 추가한 뒤 아래 스크립트로 1회 더 실행해 정확성과 빌드를 확인했다. 이 재현 점검은 위 세 프로세스의 통계에 포함하지 않았다. 1024 × 16 혼합 자료형의 디코딩 p99는 이때 390.445 → 470.325µs로 늘었고 준비문 읽기 p99도 4232.783 → 4454.435µs로 늘었다. 디코딩만 보아도 꼬리 지연 개선이 모든 실행에서 반복된다는 근거는 부족하다.

## 측정 범위

- [window.cpp](window.cpp)는 `SnapshotWindow::refresh`에서 기존 행별 복사와 연속 구간 복사를 비교한다. 전체 일치, 한 행 이동, 중앙 한 행 정정, 17행 간격의 정정, 매회 epoch 변경을 각각 시험했다. 합성 메모리 로더의 복사는 시간에 포함한다. 매번 독립 생성한 전체 FP32 배열과 재조회 범위 길이를 시간 밖에서 확인한다. 프로세스마다 조건별 32쌍 예열 후 512쌍을 측정해 총 30,720쌍을 기록했다. DB 접속과 SQL은 포함하지 않는다.
- [pg.cpp](pg.cpp)와 [pg_driver.cpp](pg_driver.cpp)는 임시 PostgreSQL의 Unix 소켓에서 이진 단일 행 결과를 받는다. `decode`는 같은 저장된 PGresult 열을 두 드라이버에서 반복 디코딩한다. `read`는 별도 준비된 두 연결에서 `Statement::read_into`를 실행하므로 서버의 합성 행 생성과 정렬, 전송, libpq, 디코딩도 포함한다. 두 구간 모두 정렬 키를 확인하고 측정 종료 전에 모든 FP32 바이트를 기대값과 대조한다. 연결과 준비문 생성은 제외한다.
- 키는 항상 bigint이고 특징은 PostgreSQL의 `int8`(bigint) 또는 smallint, integer, bigint, real, double precision 순환 조합이다. 폭 4에서는 앞 네 종류를 사용한다. 각 프로세스는 별도 임시 DB를 쓴다. 조건별 16쌍 예열 후 256쌍을 측정해 총 9,216쌍을 기록했다. 디스크 테이블 읽기, 원격 TCP·TLS, 경합, 쓰기, 추론은 포함하지 않는다.

## 재현

저장소 루트에서 실행한다. 기준 커밋의 객체가 로컬에 필요하다. Linux, GCC 13 이상과 C++23, Python 3, CMake, PostgreSQL 서버 및 libpq·SQLite 개발 패키지를 사용한다. 출력 디렉터리는 새 경로를 지정한다.

```bash
cmake -S . -B build-isa -DCMAKE_BUILD_TYPE=Release \
  -DAXON_WITH_SQLITE=ON -DAXON_WITH_POSTGRESQL=ON -DAXON_WITH_PG_BYTESWAP=ON
cmake --build build-isa --target axon_db --parallel 2
bash benchmarks/db/isa/reproduce.sh build-isa measurements-isa
```

[실행 스크립트](reproduce.sh)는 기준과 현재 소스를 별도로 컴파일한다. 새 PostgreSQL 드라이버에만 `-DAXON_WITH_PG_BYTESWAP=1`을 준다. 이 비교에는 little-endian CPU와 `std::byteswap`이 필요하다. 저장 표본은 이 옵션의 기본값을 정하기 위해 같은 최적화 본문을 직접 활성화해 측정했다.

접속 정보를 입력받지 않는다. 비특권 사용자·네트워크 네임스페이스 안에서 [tests/db.sh](../../../tests/db.sh)가 새 임시 DB를 만들고 종료한다. 이 기능을 쓸 수 없는 환경에서는 `WINDOW_ONLY=1 bash benchmarks/db/isa/reproduce.sh . measurements-window`로 스냅샷만 측정한다. `REPEATS=1`은 단일 실행 점검용이다. 기본은 허용 CPU 목록의 처음 두 개이며 `CPUS`로 실행 범위를 지정할 수 있다.

새 DB를 띄우지 않고도 저장 표본을 다시 집계할 수 있다.

```bash
cd benchmarks/db/isa
python3 summary.py window-[123].csv.gz | diff -u window-summary.csv -
python3 summary.py pg-[123].csv.gz | diff -u pg-summary.csv -
```
