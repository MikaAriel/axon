# DB 조회부터 모델 결과 소비까지의 가속 계획

2026-12-30 · 기준 [30ba608](https://github.com/MikaAriel/axon/tree/30ba6085ad908ac47a5b03e352a143ced90d3fab) · **설계 기준선과 후속 과제**. 이 문서는 변경 전 코드와 전체 목표를 기록한다. 구현된 부분은 [현재 API와 제약](database-inference.ko.md), [검증 결과](../benchmarks/db/20261230/README.md)에서 확인한다. 관련 문서로 [DB 사용법](database.ko.md), [Session](inference-session.ko.md), [Fabric](fabric.ko.md)을 참조한다.

**첫 목표는 한 주기에 필요한 데이터를 한 번 읽고, 사용 가능한 결과를 확인한 시각까지의 지연을 줄이는 것이다.** 가장 먼저 입력이 늦게 도착한 시간과 이미 도착한 입력을 기다린 시간을 분리한다. 전체 키를 한 번에 조회하는 구현에서는 연결 열기, 재시도, 서버 내부 반복, 행 변환과 결과 저장이 실제로 차지하는 시간을 확인한 뒤 한 항목씩 교체한다.

[실험과 승인 기준](../benchmarks/db/README.md) · [기존 DB 예비 실험](database-plan.ko.md#2-저장-경로를-결정한-예비-실험) · [준비 비용을 포함한 모델 비교](../benchmarks/inference/total.md)

## 1. 한 주기의 계약

합성 예제는 매 60초마다 센서 집합의 완료된 관측창을 읽어 한 번 추론하고 결과와 근거를 원자적으로 기록한다. 다른 주기에도 동일한 원칙을 적용한다. 앱은 필수 키, 결측·정정·시각 규칙, 결과 유효 기한, 읽기 관측점과 쓰기 단위를 정한다. AXON은 허용된 방법 안에서 실행·전송만 바꾼다.

```text
예정 마감 t0 ─ 원본 수신 ─ 적재 커밋 ─ 입력 완성 확인 ─ 불변 snapshot 발행
                         │                │                 │
                         └─ 후속 정정      └─ 미완성 재조회   └─ 변환·특징·입력 검증
                                                                │
독립 로그 큐 ← 계측       소비 확인 ← 결과 커밋 확인 ← 출력 검증 ← 추론 완료
```

- `t0`는 원래 예정된 데이터 구간의 끝이다. 실제 제출 시각, 생산자 지각, 의도적으로 정한 공개 대기와 최초 조회 시각을 별도로 남긴다. 슬롯이 없어도 새 주기를 센다.
- `T_visible`은 커밋 시각을 신뢰성 있게 연결할 수 있으면 그 관측을 사용한다. 폴링만 가능하면 마지막 미완성 확인과 첫 완성 확인 사이의 구간으로 보고한다. 조회가 끝난 시간이 커밋 시각을 알려주지는 않는다.
- `T_input`은 원본 버전을 검증한 모델 입력이 지정 장치에서 읽힐 때까지, `T_result`는 추론 완료부터 결과 트랜잭션의 커밋 응답까지, `T_e2e`는 `t0`부터 소비자가 결과 전체와 버전을 확인할 때까지다. 소비 이후 효과가 비동기라면 그 응답·대사도 별도 기록한다.
- 실제 승인 기한은 앱의 원래 절대 시한과 외부 요청 기한 중 이른 값이다. 60초 주기 자체가 60초의 처리 여유를 주지는 않는다. 지각 후 시작해도 시계가 재설정되지 않는다. 데이터 누락·모호한 쓰기·늦은 소비를 성공률에서 제외하지 않는다.

### 예산을 먼저 고정한다

아래는 **격리 실험용 가정**이다. 예시는 마감 후 60초 내 소비를 목표로 둔다. 데이터 공개·생산자 폴링과 전체 키 완성 확인에 50초, 완료 후 실행에 5초, 여유에 5초를 둔다. 실제 시스템의 시한을 바꾸지 않는다. 완성 확인에 들어간 쿼리와 후속 최종 읽기는 각자의 실행 구간에 한 번씩만 포함한다.

| 완료 데이터 확인 이후 구간 | 실험 예산 | 포함할 비용 |
|---|---:|---|
| 최종 읽기와 버전 재확인 | 500 ms | 대여, 접속, 계획, 실행, 응답 전량 소비 |
| 디코딩과 입력 구성 | 400 ms | 정렬, 정합성, 특징, 복사, 입력 버전 |
| 외부 상태 확인 및 동기화 | 2,000 ms | 다른 모델 대기, 잠금 획득, 상태 RPC |
| 추론과 결과 검증 | 800 ms | 장치 큐, DMA, 연산, 동기화, 후처리 |
| 결과 기록 | 500 ms | 직렬화, 잠금 대기, 커밋 응답 |
| 소비와 확인 | 800 ms | 전달, 소비자 검증, 확인 기록 |

벤치마크에서는 첫 완성 확인이 모델의 최종 읽기라면 그 비용을 다시 더하지 않는다. 합계는 설계 예산이다. 동시 구간의 합이나 구간별 p99의 합으로 전체 p99를 계산하지 않는다. 실제 측정으로 예산을 바꾸면 새 실험 ID를 사용한다. 초과 시 기존 정책에 따라 대기·거절·만료하고 검증·내구성·상태 확인을 생략하지 않는다.

## 2. 기존 구현에서 출발할 곳

| 구현 위치 | 현재 제공하는 동작 | 제안 변경 |
|---|---|---|
| [db.hpp](../include/axon/db.hpp), [db.cpp](../src/db.cpp#L275) | `Pool::acquire(wait)`는 슬롯 대기만 제한한다. 빈 연결은 그 뒤 열고 반납 때 reset을 마쳐야 다시 쓸 수 있다. | queue, connect, checkout, hold, reset을 분리한다. 신규 읽기 작업자는 전용 lease를 재사용한다. |
| [PostgreSQL](../src/db/drivers/postgresql.cpp#L162) | 동기 접속, `PQexecParams`, `PQprepare`, 반납 시 `DISCARD ALL`. 준비문 소멸 시 이름으로 `DEALLOCATE`한다. | 공용 풀의 정리 규칙을 유지한다. 대여 기간을 넘어 준비문을 재사용하지 않는다. |
| [기존 쓰기](../src/db/drivers/postgresql.cpp#L205), [배치 경계](../src/db.cpp#L382) | 지원 빌드에 제한된 DML pipeline이 있다. 기본 한도는 64행과 1 MiB다. 내부 poll은 무기한 대기할 수 있다. | 남은 기한에 맞춰 송수신·오류 정리 상태를 제어한다. 연속 SELECT에 이 기능을 그대로 적용할 수 없다. |
| [행 스트림](../src/db/drivers/postgresql.cpp#L291), [배열](../include/axon/db/array.hpp) | 단일 행 모드, 텍스트 셀과 `Row` 복사, `query_into`의 행 우선 FP64 및 선택적 유효성, `query_array`의 풀 선점·읽기 전용 FP64 대여와 NULL 거절 | 명시한 타입과 stride로 직접 채우는 선택 API를 추가한다. 마지막 행 이후 오류나 중도 종료 시 결과를 공개하지 않는다. |
| [ADBC](../src/db/drivers/adbc.cpp#L209), [SQLite](../src/db/drivers/sqlite.cpp#L186) | ADBC도 현재 셀을 Row로 옮긴다. SQLite는 busy timeout과 선택적 WAL을 지원한다. | 검증한 Arrow 배치 대여, SQLite의 고정 소유자와 짧은 트랜잭션을 독립 비교한다. |
| [쓰기 작업자](../include/axon/db/worker.hpp), [배치 프로파일](../include/axon/db/profile.hpp), [보정기](../tools/db_profile.cpp) | `Worker::try_submit/try_take`와 `WriteState`, 단일 합성 쓰기 시험, 채움 시간 추정, `configure_batch`의 pipeline 한도 | 실제 도착·소비·복구 검사와 읽기 후보를 추가한다. 기존 캐시는 배치 후보를 줄이는 데만 사용한다. |
| [workload](../include/axon/workload_trace.hpp), [Session](../src/inference_session.cpp#L39), [총시간 검증](../python/axon_session_total.py) | 버퍼 세대, 고정 계측, `try_submit_at`, `try_consume`, 독립 프로세스 검증 | 외부 주기 ID와 티켓을 결합한다. DB 완료 시각과 소비자 확인은 추론 완료 뒤에도 추적한다. |

현재 결과를 해석할 때 주의할 점이 있다. [초기 KVM 실험](database-plan.ko.md)에서 PostgreSQL 한 행씩 대여·반납과 유지의 처리량은 각각 1,903·2,288행/초, 묶음 p95는 0.691·0.560ms였다. 별도 직접 libpq 64행 실험은 순차 12,639행/초, pipeline 51,434행/초였다. SQLite 직접 호출 1행 준비문 재사용 시 p95는 0.584에서 0.337ms로 줄었다. 최초 연결, 채움 시간, 결과 재조회가 빠진 로컬 쓰기 실험이다. 현재 모델 읽기나 원격 TLS 환경의 개선율은 미측정이다.

## 3. 조회와 저장을 나눠 최적화한다

### 반복 조회

1. 먼저 요청당 실제 SQL 수를 센다. 키별 쿼리 K회, 기존 배열 조회 1회, 작은 범위와 큰 범위의 실행 계획을 대조한다. 서버 내부의 K회 인덱스 탐색은 K회의 클라이언트 왕복과 구분한다. 첫 행과 마지막 행, 쿼리 횟수와 FETCH 횟수를 따로 잰다.
2. 단일 범위는 바인딩한 배열과 시간 조건, 키별 상한이 있으면 `unnest WITH ORDINALITY`와 `LATERAL`을 비교한다. 요청 키의 중복·원순서·결측을 명시적으로 복원한다. 그룹별 최신행에는 안정된 동률 기준이 필요하다. 동일 우선순위 충돌은 앱의 원래 규칙으로 검증한다.
3. 기본 후보는 짧은 읽기 전용 트랜잭션과 한 작업자당 준비문 한 벌이다. 쿼리·역할·스키마·파라미터 OID·결과 형식이 달라지면 새로 준비한다. 큰 배열과 작은 배열에서 PostgreSQL [generic/custom plan](https://www.postgresql.org/docs/16/sql-prepare.html) 차이를 기록한다.
4. PostgreSQL [다열 인덱스](https://www.postgresql.org/docs/16/indexes-multicolumn.html)의 선두 동등 조건과 첫 범위 조건을 맞춘다. 이미 쓸 수 있는 PK부터 확인한다. 전체 키의 짧은 시간대는 시간 우선 인덱스도 비교한다. [Timescale 인덱스](https://docs.timescale.com/use-timescale/latest/schema-management/about-indexing/)는 실제 hypertable·버전·청크·압축 유무를 먼저 구분한다. [고유 인덱스](https://docs.timescale.com/use-timescale/latest/hypertables/hypertables-and-unique-indexes/)에는 모든 분할 열이 필요하다. 인덱스 추가는 격리 복제 스키마에서 쓰기·WAL·공간 증가까지 대조한다.
5. [Read Committed](https://www.postgresql.org/docs/16/transaction-iso.html)에서 두 조회의 관측점은 달라질 수 있다. 단일 문장 또는 짧은 read-only Repeatable Read는 앱이 동일 관측점을 요구할 때만 후보로 둔다. 재시도마다 미완성 snapshot을 닫고 새로 읽는다. 이전 관측점의 버전이 필요하면 해당 세대의 불변 입력을 사용한다. DB 트랜잭션을 GPU 완료까지 물고 있지 않는다.

격리 시험용 SQL 후보는 다음과 같다. `observations`는 합성 관계다. 원본의 시간 경계 규칙은 어댑터에서 변환한다. 숫자형 시간 열을 함수로 감싸기 전에 청크와 인덱스 제거 효과를 확인한다.

```sql
SELECT sensor_id, sample_ns, revision, value
FROM observations
WHERE group_id = $1 AND sensor_id = ANY($2::bigint[])
  AND sample_ns >= $3 AND sample_ns < $4
ORDER BY sensor_id, sample_ns, revision;
```

대용량 조회는 두 단계로 나눈다. 첫 단계에서 기존 [바인딩](../include/axon/db/driver.hpp#L39)에 정수·실수·문자열·바이너리·NULL만 있다는 점을 반영해 앱의 기존 드라이버 바인딩과 비교한다. 두 번째 단계에서 PostgreSQL 전용 타입 지정 배열 인자를 추가한다. 원소별 OID, 길이 합계, 배열 차원, 중복 키와 빈 집합을 검사한다. 배열을 SQL 문자열에 보간하지 않는다. 쿼리 템플릿의 역할·권한과 반환 schema를 명시한다.

### 증분과 프리페치

- 버전은 데이터와 같은 트랜잭션에서 관측할 수 있어야 한다. 범위별 변경 벡터, 삭제, 지연 정정, 키 집합, 시간대·달력과 변환 버전을 포함한다. 시간 최대값이나 [시퀀스](https://www.postgresql.org/docs/16/functions-sequence.html) 하나로 커밋 순서를 정하지 않는다.
- 최초에는 전체 기준창을 읽고 이후 새 구간과 정정 구간을 재조회한다. 오래된 의존 구간 변경, 삭제, 세대 단절, 무효화 스트림 누락 시 영향 구간을 다시 구성한다. 신뢰할 수 있는 변경 증거가 없으면 기존 범위를 그대로 읽는다. 최초 적재와 재시작 비용은 별도 비교한다.
- 닫힌 구간의 불변 특징만 선계산한다. 정정 시 이후 이월값과 롤링 특징의 의존 범위까지 무효화한다. 모델 호출 직전에 버전·필수 키·시각·입력 layout을 대조한다. 공유 가능한 관측과 요청별 상태를 분리한다. 미래 데이터, 이전 상태와 미완료 창은 사용하지 않는다.
- 여러 소비자가 같은 범위를 요구하면 하나의 읽기를 공유하되 소비자별 필수 조건을 다시 검사한다. 취소한 소비자가 다른 소비자의 버퍼를 해제하지 못하게 한다. 메모리 한도가 차면 미리 읽기를 먼저 줄인다.

## 4. 연결, 프로토콜과 쓰기 확인

| 후보 | 언제 비교할지 | 계약 및 기각 사유 |
|---|---|---|
| 전용 읽기 연결, 작은 공용 풀 | 요청마다 연결을 여는 경로와 다중 모델 경합 | 동시 연결 상한은 앱·프로세스·워커를 모두 합쳐 정한다. 대기·연결 생성·정리 비용과 유휴 점유를 별도 기록한다. 동일한 [PGconn 동시 사용](https://www.postgresql.org/docs/16/libpq-threading.html)은 금지한다. |
| PgBouncer | 짧고 독립적인 트랜잭션이 많을 때 별도 격리 환경에서 직결과 비교 | [모드별 기능](https://www.pgbouncer.org/features.html)과 [준비문 추적](https://www.pgbouncer.org/config.html#max_prepared_statements)을 확인한다. session advisory lock, 세션 상태와 세션 간 커서에는 직결 또는 세션 고정이 필요하다. 프로토콜 준비문 추적이 켜져도 SQL 이름별 DEALLOCATE는 그대로 전달된다. 기존 드라이버의 소멸·reset까지 검증 전 transaction pooling 후보를 제외한다. |
| 비동기 libpq | 접속·응답 대기가 다른 독립 작업을 막을 때 | [연결](https://www.postgresql.org/docs/16/libpq-connect.html)은 `PQconnectStartParams/PQconnectPoll`, 전체 절대 기한과 DNS 비용을 별도 관리한다. [요청](https://www.postgresql.org/docs/16/libpq-async.html)은 nonblocking + `PQsendQueryParams` 또는 `PQsendQueryPrepared` 계열, `PQflush`, 읽기 및 쓰기 준비 감시, `PQconsumeInput/PQisBusy/PQgetResult` 순서로 처리한다. 결과·오류를 끝까지 읽는다. |
| libpq pipeline | RTT 비중이 크고 서로 결과에 의존하지 않는 짧은 쿼리가 남았을 때 | [확장 프로토콜](https://www.postgresql.org/docs/16/libpq-pipeline-mode.html), 클라이언트 지원 확인, 동일 연결의 순서 실행, 행·바이트·미회수 결과·최장 대기 상한. 요청 순서와 Sync를 대응시킨다. 한 문장 오류 뒤 `PGRES_PIPELINE_ABORTED`와 `PGRES_PIPELINE_SYNC`를 구분해 소진하고 트랜잭션을 복구한다. Sync는 명시적 COMMIT을 대신하지 않는다. COPY와 섞지 않는다. |
| 작은 쓰기와 묶음 | 확인이 필요한 단건은 즉시 커밋한다. 독립 적재는 앱이 허용한 원자 단위 내에서 준비문 반복·multi-values·pipeline을 비교한다. | 행·바이트·첫 도착 후 최대 대기·남은 기한 중 먼저 도달한 조건으로 닫는다. 입력이 모이는 지연을 첫 행에 청구한다. 상태 변경·외부 효과 사이의 커밋 장벽은 합치지 않는다. |
| 대량 binary COPY | 큰 초기 창·아카이브·대량 적재 | [COPY 프로토콜](https://www.postgresql.org/docs/16/libpq-copy.html) 전용 연결에서 `COPY FROM STDIN`과 `COPY TO STDOUT` 방향을 구분한다. 고정 SQL과 안전한 바인딩을 쓴다. [binary 형식](https://www.postgresql.org/docs/16/sql-copy.html)은 네트워크 바이트 순서와 타입별 표현을 디코딩한다. staging → 건수·중복·정정 검증 → 같은 트랜잭션에서 merge → 커밋으로 진행한다. 트리거 횟수, 부수 효과, 반환 매핑과 순서가 달라지면 사용하지 않는다. |
| SQLite | 로컬 원장, 확인 큐, 단일 writer | [WAL](https://www.sqlite.org/wal.html)은 동일 호스트 파일에서만 후보로 둔다. writer는 한 번에 하나이며 긴 reader와 checkpoint가 영향을 준다. [busy timeout](https://www.sqlite.org/c3ref/busy_timeout.html)과 [트랜잭션](https://www.sqlite.org/lang_transaction.html) 획득 시간을 분리하고 FULL 등 원래 동기화·잠금 시작 규칙을 유지한다. 연결 재사용 중 파일 교체·프로세스 변경·스키마 변경을 검사한다. |

**실패 상태**를 먼저 정의한다. 실행 전 거절·만료, 실행 중, 서버가 확인한 롤백, 커밋 확인, 확인 불명, 소비 확인을 구분한다. `late`는 독립 속성이다. [취소 요청](https://www.postgresql.org/docs/16/libpq-cancel.html)의 송신 성공이나 타임아웃은 롤백 증거가 아니다. 취소와 drain은 작업자에서 수행하고 정리 기한을 넘기거나 상태가 불명확하면 연결을 폐기한다. 드라이버의 in-flight 호출과 별도 취소 연결까지 허용 메모리와 시간에 포함한다.

앱이 부여한 안정 요청 ID와 내용 식별자를 결과·근거·진행 지점과 함께 같은 DB 트랜잭션에 기록한다. 같은 ID와 다른 내용은 충돌이다. 커밋 응답 유실 시 새 연결에서 해당 ID와 내용을 조회하고 확정 전 중복 실행을 금지한다. 서로 다른 DB나 외부 서비스는 독립 확인을 유지한다. 앱이 허용하면 같은 커밋 안의 outbox와 소비자 중복 방지를 조합한다. 효과가 불명확한 외부 요청은 자동 재발행하지 않는다. DB 내구성, 전달 확인, 소비 성공을 서로 대신 쓰지 않는다.

## 5. 데이터 이동과 메모리

| 구간 | 비교 후보 | 소유권과 측정 |
|---|---|---|
| DB → CPU | 텍스트 Row → FP64, 타입 지정 binary 결과, [단일 행](https://www.postgresql.org/docs/16/libpq-single-row-mode.html) 또는 제한된 블록, Arrow C Stream | OID·열 순서·길이·NULL·부호·byte order·스케일·시간대를 검증한다. 정수 시각과 키를 FP64로 우회하지 않는다. FP32 반올림은 명시한 입력 변환 단계에서만 수행한다. 부분 결과는 마지막 상태와 행 수 검증까지 격리한다. |
| CPU → 모델 입력 | 사전 할당 행 우선 버퍼에 직접 쓰기, 열별 변환 후 하나의 pack 커널, Arrow 대여 | 열 포맷에서 조밀한 행렬로 변환하는 비용을 포함한다. [ADBC PostgreSQL](https://arrow.apache.org/adbc/current/driver/postgresql.html)의 COPY 사용 가능 여부를 기록한다. [C Data](https://arrow.apache.org/docs/format/CDataInterface.html)와 [C Stream](https://arrow.apache.org/docs/format/CStreamInterface.html)의 release를 배열별로 한 번 실행한다. 동일 프로세스 안에서 공유해도 DB와의 통신·형 변환은 남는다. |
| 동일 호스트 | 직접 호출, 일반 UDS, 봉인한 memfd, [TrustedSlots](../include/axon/net/shm_slots.hpp) | 신뢰·크기·세대·권한을 검증한다. `consume` 콜백 반환 전에 읽기를 끝내야 한다. 비동기 DMA가 남으면 전용 pinned 버퍼로 복사하거나 이벤트 완료까지 반환을 지연한다. 소비자 소멸 시 기존 세대를 폐기한다. |
| 다른 호스트 | 인증한 장기 연결, [Bulk](../include/axon/net/peer.hpp), 비동기 TCP | [FabricTransport](../include/axon/fabric_transport.hpp)의 기본 4,096바이트 결과 한도와 [메모리 journal](fabric-transport.ko.md)을 존중한다. 큰 불변 데이터는 별도 승인한 Bulk로 보내고 작은 참조·확인만 제어 경로에 둔다. [FabricPlanner](../include/axon/fabric_planner.hpp)는 순수 연산 분할에만 쓴다. DB 쓰기 재시도 권한을 주지 않는다. |
| Linux I/O와 배치 | 기존 poll, epoll, [io_uring](https://man7.org/linux/man-pages/man7/io_uring.7.html) 준비 알림, 독립 Bulk TCP 수신 | libpq 소켓은 libpq만 읽고 쓴다. TLS·gRPC 소유 소켓에서 직접 recv/send하지 않는다. 등록 버퍼·취소 완료·커널 지원·복사 비용을 재확인한다. [MSG_ZEROCOPY](https://docs.kernel.org/networking/msg_zerocopy.html)의 완료 통지는 버퍼 재사용 신호다. 상대 소비 증거는 따로 받는다. |
| NIC·CPU·메모리 | [RSS, RPS, RFS, XPS](https://docs.kernel.org/networking/scaling.html) 노출, NIC·GPU PCI 위치와 CPU·메모리 NUMA 근접성 | 배치 정보는 읽기 전용으로 수집한다. 벤치 프로세스에 허용된 CPU 안에서 작업자·첫 메모리 접촉만 바꾼다. IRQ·NIC·OS 전역 설정은 그대로 둔다. 가상 장치의 NUMA -1은 미상이다. |
| CPU ↔ GPU | pageable, 사전 예약 pinned, 듀플렉스와 상주 데이터, 부분 갱신 | [CUDA 전송 가이드](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-best-practices-guide/index.html#data-transfer-between-host-and-device)대로 복사 엔진·스트림·입력 수명과 이벤트를 확인한다. `ArrayOptions`의 pinned/device 예산, chunk와 credit을 적용한다. 그래프와 RT 슬롯·Green Context·분할 전송의 기존 비호환은 [Session 규칙](inference-session.ko.md#cuda의-선택-범위)으로 걸러낸다. |

커널·메모리·DB 대기 시간은 독립 변인으로 검사한다. [KVM 64 KiB 왕복](../benchmarks/shm-session-20261227/README.md)에서 일반 UDS p50 521.49µs, 사전 봉인 SHM 764.80µs, 복사 후 봉인 905.05µs였다. [4 MiB 항등 왕복](../benchmarks/pcie-20261228/README.md)에서 A4000의 staged, pinned, mapped p50은 각각 1,433.530, 687.356, 467.770µs였다. D2H 단독 비교에서는 pinned가 유리했다. [Fabric의 독립 검증](../benchmarks/fabric-20261228/README.md)에서 두 노드 분할 네 조건 모두 목표에 미달했다. 같은 Fabric 실험의 두 대상에서 ping p50/p99는 각각 4.950/10.261ms와 6.164/11.284ms였다. 이는 인증 전송의 왕복이며 DB 왕복 시간은 별도 측정한다. 이 자료는 후보를 고르는 단서다. 해당 크기나 전송 방식을 모든 조회에 적용하지 않는다.

## 6. 제안 API와 자동 선택

**현재 제공하는 호출**은 `recommend(key, profiles, now, policy)`, `InferencePipeline::prepare(spec, plan, key, policy, options)`와 `prepare_fixed(spec, options)`다. 아래 코드는 상위 편의 API를 구상한 초기안이다. 합성 결과를 자동으로 실제 접속에 적용하는 동작은 없다.

[기존 Session](../include/axon/inference_session.hpp)은 DB 의존성을 갖지 않는다. 선택 모듈 `axon::db_inference`가 앱의 읽기·결과 계약과 `Session::prepare` 또는 `prepare_family`를 연결한다. 아래는 **제안한 C++ 호출 형태**다.

```cpp
auto goal = axon::inference::Goal::strict_periodic(
    {.period = 60s, .deadline = 5s, .concurrency = 2});
goal.expected_calls = 1024;
auto plan = axon::db::recommend(source, sink, model, example, goal, profiles);
auto explanation = plan.explain();
auto app = axon::db::InferencePipeline::prepare(plan.require_qualified());
auto ticket = app.try_submit_at(released_at, context, request);
auto done = app.try_take();
```

예시의 5초는 준비된 입력 이벤트부터의 추가 제한이다. `context`에는 원래 주기의 절대 마감이 있다. 두 시한 중 이른 값을 적용한다. 기존 Session의 `try_submit_at(arrival, input)`에는 별도 context 인수가 없다. 어댑터가 원래 도착을 추적하고 `try_submit(context, input)`에 남은 절대 기한을 전달하거나, 원래 도착과 더 이른 기한을 함께 받는 오버로드를 추가한다. `try_take`는 비차단으로 완료가 없을 수 있다. 제출 성공 후 취소·기한 초과에도 반드시 완료를 회수한다. 실행 중 동적 탐색이나 컴파일을 하지 않는다.

- **앱 계약**인 `SourceSpec`과 `SinkSpec`은 사전 등록한 바인딩·스키마·형 변환·snapshot 검증·소비 확인·트랜잭션 경계와 허용 정책을 제공한다. SQL 자동 생성, 인덱스 DDL, 도메인 특징 및 외부 효과는 앱 책임이다. DB 접속 정보는 비밀 공급자를 통해 런타임에만 전달한다.
- **추천**은 capability → 불법 후보 제외 → 용량·기한 검사 → 기존 프로파일 조회 → 독립 검증 결과 대조 순이다. `recommend`와 `explain`은 실제 데이터를 읽거나 시험 쓰기를 하지 않는다. 보정은 별도 합성 실험에서만 수행한다. `prepare` 시 대상 식별자와 리소스를 다시 확인한다.
- **프로파일**은 [기존 `BatchProfileKey`](../include/axon/db/profile.hpp)와 [`batch_profile_id`](../src/db/profile.cpp#L55), [Session binding](../src/inference_planner.cpp#L120), [adaptive workload_key](../python/axon_adaptive.py)를 참조한다. 새 외부 키 `axon.db.path.v1`에 SQL 템플릿 ID·파라미터 타입·행수 구간·분포·스키마/인덱스·통계 세대·인증 등급·TLS·풀 모드·격리/내구성·스토리지·토폴로지·부하·주기·예상 N·입력 layout·모델/가중치·장치/드라이버/빌드·한도를 묶는다. 변경되는 요청값과 snapshot 세대는 개별 증거로 남긴다. 기존 `AXON-db/1`이나 추론 캐시의 의미를 바꾸지 않는다.
- **선택 근거**는 `qualified / not_qualified / stale / unsupported`로 반환한다. 제외 사유, 예상과 실측, 기한별 성공 분모, 실제 경로, 검증 날짜·반복·불명 결과·프로파일 만료를 표시한다. 숫자 전체가 맞지 않거나 선택 경로가 변한 비교는 폐기한다. 자격이 없으면 엄격 모드는 거절하고 일반 모드는 앱이 허가한 검증 기준선만 사유와 함께 제시한다.
- **실행**은 고정 큐, 제한된 lease와 읽기·쓰기 전용 작업자를 사용한다. 요청 경로에서 대형 할당, 파일 접근, 튜닝, CUPTI를 금지한다. DB 드라이버 내부 할당과 블로킹은 작업자에서 별도 계측한다. 저장 승인은 재사용 허가와 별도이며 기존 세션을 교체하지 않는다. 부하 범위 이탈, 키·TTL·권한 변경 시 재검증한다. 기존 Session의 두 구간 25% 저하 검사는 재탐색 신호로만 쓴다.

### 계획 선택 예시

| 검사 결과 | `explain()`에 남길 근거 | 다음 조치 |
|---|---|---|
| 예상 호출 N이 작고 접속 비용이 큼 | 새 연결과 대여의 실제 준비 시간, 고정 경로 대비 T(N), 손익분기 호출 수 | 유효한 전용 연결이나 고정 계획을 먼저 비교한다. 매 요청 전체 탐색은 제외한다. |
| 요청이 몰리고 처리량은 충분하지만 마감 미달 | 접수·큐·서비스·소비 최대 관측치, 남은 시한, 최소 배경 처리량 | 독립 부하 재생을 통과한 크레딧과 슬롯만 사용한다. 통과 후보가 없으면 거절한다. |
| 준비문은 빠르지만 세션 잠금이 필요함 | 역할·연결 고정 여부와 풀 모드의 비호환 | transaction pooling을 후보에서 제외한다. |
| 일괄 적재는 빠르지만 확인 시각이 늦음 | 첫 행 채움 지연, 커밋 응답, 배경 유효 처리량 | 영향받는 확인 장벽 앞에서 분리하거나 단건을 유지한다. |

상위 계획에는 동시에 살아 있는 메모리의 피크를 계산한다. 연결별 송수신·디코딩 버퍼, 미회수 결과, snapshot 복제, 준비와 실행 arena, SHM 매핑, 장치·pinned 슬롯, 오류 정리 중 남은 lease를 중복 소유자 없이 센다. 동일 매핑의 프로세스별 한도와 물리 사용량은 구분한다. 한도를 알 수 없는 드라이버의 내부 메모리는 관측값으로 표시한다. 필수 예산을 검증할 수 없으면 엄격 모드에서는 제외한다.

## 7. 구현 순서와 완료 기준

| 범위 | 이번 구현 | 남은 조건 |
|---|---|---|
| P0–P1 | [계측](../include/axon/db/trace.hpp), [전용 연결·키 검증](../include/axon/db/reader.hpp), PostgreSQL 배열과 비차단 binary 조회 | 서버별 CPU와 잠금 시간, TLS 네트워크, 계측 비용의 독립 검증 |
| P2 | [FP32 배치](../include/axon/db/batch_view.hpp), [증분 창](../include/axon/db/window.hpp) | ADBC 대여·IPC·비동기 GPU 전송 수명 검증 |
| P3 | [결과 기록과 대사](../src/db/receipt.cpp), [binary COPY 입력](../src/db/drivers/pg_copy.cpp), 기존 DML pipeline 대기 상한 | 도메인별 병합·복구, COPY 출력, 원격 단절과 외부 효과 대사 |
| P4 | [측정 근거 선택](../src/db/path_profile.cpp), [Session 연결](../src/db/inference.cpp), [시간표 재검사](../python/axon_db_path.py) | 장기·다중 프로세스 자격 검증과 실제 앱별 키 공급 |
| P5 | 후보 조건과 기존 실험 검토 | 새 장치·Fabric 경로는 미선택, 미검증 |

아래 표는 전체 설계 당시의 파일 제안과 각 단계가 끝나기 위한 조건이다.

| 단계 | 변경 위치와 신규 파일 제안 | 완료 기준 |
|---|---|---|
| P0. 계측 | `include/axon/workload_trace.hpp`, `src/workload_trace.cpp`, `src/db.cpp`, `src/inference_session.cpp`, 신규 `include/axon/db/trace.hpp`, `tools/db_path_profile.cpp` | [계측 계약](../benchmarks/db/README.md)으로 모든 도착·계층·버퍼·커밋을 대사한다. 계측 자체의 비용을 공개한다. |
| P1. 읽기 | `src/db/drivers/postgresql.cpp`, `src/db/drivers/sqlite.cpp`, 신규 `include/axon/db/reader.hpp`, `src/db/reader.cpp`, `tests/db_reader_test.cpp` | 먼저 전용 연결과 집합 조회를 독립 검증한다. 읽기 오류, 세션 오염, stale 재사용이 없고 연결 대기와 준비 효과가 분리된다. |
| P2. 변환 및 IPC | `include/axon/db/array.hpp`, `src/db/drivers/adbc.cpp`, 신규 `include/axon/db/batch_view.hpp`, `src/db/decoder.cpp`, `tests/db_layout_test.cpp` | 버퍼 초과·NULL·정정·혼합 endian·비동기 해제 시험과 기준 입력·출력 동등성을 통과한다. |
| P3. 대량·복구 | 신규 `src/db/drivers/pg_async.cpp`, `src/db/drivers/pg_copy.cpp`, `include/axon/db/worker.hpp`, `tests/db_recovery_test.cpp` | 취소, pipeline 오류, 커밋 응답 유실, 재시작, 역압에서 중복 효과·유실·혼합 세대 0건과 미해결 건수 대사를 증명한다. |
| P4. 추천 | `cmake/Database.cmake`, `cmake/Inference.cmake`, 신규 `include/axon/db/inference.hpp`, `src/db/path_profile.cpp`, `python/axon_db_path.py`, `tests/db_inference_test.cpp` | DB 단독·추론 단독 설치 호환성, 이전 프로파일 읽기, 부적격 거절, 별도 검증 자료와 선택 근거 재현을 확인한다. |
| P5. 조건부 실험 | `src/fabric_transport.cpp`, `src/shm_slots.cpp`, `src/array_transfer.inc`, `benchmarks/db/` | 앞 단계에서 호스트·전송 대기가 확인된 조건만 비교한다. 최종 소비 지표가 개선되지 않으면 도입하지 않는다. |

모든 단계의 첫 결과물은 재현 가능한 합성 대조군과 실패 사례다. 서비스 연결, 운영 설정 변경, 모델 교체, 원격 전송 허용은 이 계획에 포함하지 않는다.
