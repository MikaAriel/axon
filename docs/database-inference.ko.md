# DB 입력부터 추론 결과 확인까지

연결을 유지한 채 같은 조회를 반복하려면 `Reader`를 사용한다. 결과를 다시 읽고 소비 여부까지 추적해야 한다면 `InferencePipeline`을 사용한다. 모델 실행은 기존 [Session](inference-session.ko.md)이 담당한다. DB 모듈만 빌드해도 읽기, 증분 창, 결과 원장과 프로파일 API를 쓸 수 있다.

[측정 결과](../benchmarks/db/20261230/README.md) · [실험 명세](../benchmarks/db/README.md) · [설계와 적용 한계](database-transfer-plan.ko.md) · [드라이버 설정](database.ko.md)

## 1. 먼저 합성 입력으로 실행하기

C++23, CMake, SQLite 3.37 이상, OpenSSL 개발 패키지를 사용한다. PostgreSQL도 시험할 때는 `-DAXON_WITH_POSTGRESQL=ON`과 libpq 개발 패키지를 추가한다. 프로파일러는 별도 모델, DSN, 사용자 DB 파일을 받지 않는다.

```sh
cmake -S . -B build/db -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_SQLITE=ON -DAXON_WITH_INFERENCE=ON
cmake --build build/db -j2
ctest --test-dir build/db -R '^db' --output-on-failure

build/db/axon_db_path_profile compare --baseline prepared --route direct \
  --rows 1024 --arrivals 48 --period-us 20000 --deadline-us 50000 \
  --slots 4 --pairs 2 > runs.jsonl
python3 -I -B python/axon_db_path.py verify runs.jsonl --paired --details
```

Python은 저장된 측정값을 다시 검사할 때만 사용한다. C++ 실행기에는 Python이나 torch가 필요 없다. 설치한 SDK는 다음과 같이 연결한다.

```cmake
find_package(axon CONFIG REQUIRED COMPONENTS db_inference)
target_link_libraries(app PRIVATE axon::db_inference)
```

## 2. 조회한 값을 FP32 입력에 넣기

[Reader](../include/axon/db/reader.hpp)는 생성할 때 풀 슬롯 한 개를 빌리고 준비문을 만든다. 한 작업자에서 반복 사용한다. 쿼리별로 연결을 열거나 반납하지 않는다. 신뢰할 수 있는 고정 SELECT 또는 VALUES와 읽기 전용 권한을 사용한다. SQL 첫 단어 검사만으로 사용자 정의 함수의 부수 효과를 막을 수 없다.

```cpp
#include <axon/db/reader.hpp>
#include <array>

void read_example(axon::db::Pool& pool) {
    using namespace axon::db;
    Reader reader(pool, "SELECT k,rev,a,b FROM samples WHERE k>=:lo AND k<:hi ORDER BY k");
    std::array<float, 4> input{};
    const std::int64_t keys[]{17,3,18,7};
    const std::string_view names[]{"k","rev","a","b"};
    reader.read_into({input, 2, 2, 0, keys, names},
                     {{"lo",std::int64_t{17}}, {"hi",std::int64_t{19}}});
    // Use the packed input only after successful return.
}
```

- [BatchView](../include/axon/db/batch_view.hpp)의 stride는 float 개수다. 0은 밀집 배치다. `expected_keys`는 선두 정수 열들의 정확한 행별 기대값이다. `names`는 키를 포함한 전체 열 순서를 검사한다. 둘을 생략하면 같은 크기의 다른 키·열 순서를 판별할 수 없다.
- PostgreSQL은 비차단 libpq와 단일 행 binary 결과를 사용한다. 키는 int2/4/8, 특징은 여기에 float4/8을 허용한다. SQLite는 정수 키와 정수·실수 특징을 받는다. NULL, 비유한 값, FP32 범위 초과, 부족하거나 넘치는 행, 잘못된 길이·타입을 거부한다. 특징에 넣은 큰 정수는 FP32로 반올림될 수 있다. 실패한 출력은 전부 폐기한다.
- PostgreSQL 배열 바인딩은 `{"ids", pg_int8_array(ids)}`와 `WHERE k=ANY(CAST(:ids AS bigint[]))`를 함께 쓴다. ANY는 요청 순서와 중복을 복원하지 않는다. 원래 순서가 필요하면 ordinality와 명시적 정렬을 사용한다.
- `Statement::read_into`도 지원한다. 트랜잭션에서 여러 문장이 한 관측점을 요구하면 원래 격리 계약을 확인한다. 풀 대기는 슬롯 확보만 제한한다. 드라이버 내부 버퍼와 전송, 변환 비용은 남는다.

### 정정과 증분 읽기

[SnapshotWindow](../include/axon/db/window.hpp)는 정렬된 전체 `RowVersion{key,revision}`과 변환 세대, 동일한 입력 형상을 받는다. `refresh(epoch, manifest, output, load)`가 일치하는 행을 복사하고 변경 구간을 덮는 연속 범위 한 개만 `load(begin,end,span)`로 읽는다. 반환값은 요청한 행 수다. 한 칸 밀리는 창의 끝에 한 행이 생기면 그 행만 읽을 수 있다. 변경이 양쪽 끝에 있으면 전부 읽는다. 콜백은 모든 값을 채우고 실패 시 예외를 던져야 한다. 실패한 버퍼를 공개하지 않는다.

앱은 동일한 불변 관측점의 완전한 키 목록을 공급한다. revision에는 정정, 삭제, 이월과 롤링 특징의 의존 관계도 반영한다. 세대가 바뀌거나 `invalidate()`를 호출하면 전부 다시 읽는다. 변경 증거가 없으면 전체 조회를 유지한다. 이 경로에는 manifest 검증과 호스트 복사가 추가된다.

## 3. 결과를 저장하고 확인하기

[ReceiptStore](../include/axon/db/receipt.hpp)는 SQLite 또는 PostgreSQL 슬롯 한 개를 유지한다. 전용 테이블 `axon_result_receipts_v1`은 배포자가 관리한다. `ReceiptStore::create_schema(pool)`은 새 테스트 DB에서 한 번 명시적으로 호출할 수 있다. 기존 테이블이 있으면 실패하며 준비나 추론 중에 DDL을 실행하지 않는다. 공개 인터페이스로 기존 원장을 자동 이전하지 않는다.

| 동작 | 의미 |
|---|---|
| `insert_once(record)` | ID, snapshot, 바이트를 확인한다. 새로 기록한 경우에만 inserted가 참이다. |
| `record(record)`, `record_batch(records)` | 단건 자동 커밋 또는 독립 레코드 한 묶음의 원자적 커밋이다. 기본 상한은 64건·논리 1 MiB다. 기존 같은 ID의 다른 내용은 충돌이다. |
| `lookup(id)`, `reconcile(record)` | 원본 저장소에서 기존 내용과 소비 상태를 대조한다. missing은 관측 시점의 부재를 뜻한다. |
| `acknowledge(record)` | 정확히 일치하는 레코드의 단일 논리 소비자 확인을 기록한다. |

`unknown`이면 재연결해서 대사한다. 미확인 효과를 다시 실행하지 않는다. 이미 커밋한 미확인 레코드를 파이프라인에 재제출해도 소비자를 다시 호출하지 않는다. 앱이 복구 절차에서 권위 있는 소비 상태를 확인한다. 별도 서비스와 계좌 등 외부 DB에 대한 원자성은 이 테이블의 보장 범위 밖이다. 원래 상태 변경과 결과 저장을 한 트랜잭션으로 묶어야 하면 해당 앱의 기존 트랜잭션을 유지한다.

### 큰 묶음의 별도 경로

[PgCopyWriter](../include/axon/db/pg_copy.hpp)는 전용 연결 하나에서 기존 관계의 `sensor_id bigint, sample_ns bigint, revision bigint, value double precision` 열에만 binary COPY FROM STDIN을 한다. SQL 식별자·OID·행 수를 검사한다. 한 호출이 한 트랜잭션이고 오류로 끊긴 writer는 폐기한다. 별도 SELECT와 INSERT 권한이 필요하다. 자동 DDL, upsert, 결과별 상태 매핑, staging 병합, COPY OUT은 지원하지 않는다. 작은 커밋에는 먼저 준비문을 비교한다.

## 4. 한 주기의 코드와 상태

[전체 동작 예제](../tests/db_inference_test.cpp)와 [합성 실행기](../tools/db_path_profile.cpp)에 SQLite 초기화, AXIR 생성, 읽기, 출력 직렬화, 중복·마감 처리 코드가 있다. 다음 함수는 앱이 만든 `PipelineSpec`을 받는 최소 호출부다.

```cpp
#include <axon/db/inference.hpp>
#include <thread>

auto run_one(axon::db::PipelineSpec spec, axon::db::Cycle cycle,
             axon::clock::time_point arrival, axon::clock::time_point due) {
    auto app = axon::db::InferencePipeline::prepare_fixed(std::move(spec), {.slots=2});
    auto ticket = app.try_submit_at(arrival, {due}, cycle);
    if (!ticket) throw std::runtime_error("request refused");
    for (;;) {
        if (auto completed = app.try_take()) return *completed;
        else if (completed.error() != axon::status::busy)
            throw std::runtime_error("worker unavailable");
        std::this_thread::yield();
    }
}
```

반복 호출할 때는 준비를 루프 앞으로 옮긴다. 단일 생산자가 작은 `Cycle{id,snapshot,state}`를 제출한다. 모두 0이 아닌 불투명 ID다. 부하가 허용된 일반 스레드 한 개에서 DB 작업과 Session 호출이 순서대로 실행된다. 슬롯은 완료 회수 전까지 점유한다. 슬롯 수와 동시 쿼리 수는 다르다.

1. `load`가 사전 할당 FP32 버퍼를 채우고 `current`가 버전과 상태를 확인한다. 미기록 셀을 검출한다.
2. Session으로 추론한다. 비동기 Session은 외부 절대 기한을 받으며 완료까지 회수한다. `encode`가 결과를 검증하고 모델·버전·상태까지 반영한 불변 `ResultRecord`를 만든다.
3. 저장 직전과 소비 직전에 `current`를 다시 검사한다. 이 콜백은 동시 데이터 변경에 대한 트랜잭션 잠금 역할을 하지 않는다. 변경 가능한 상태에는 앱의 원자적 비교·갱신이나 불변 snapshot이 필요하다.
4. 저장한 결과 전량을 재조회하고 `consume`으로 실제 확인한 뒤 ACK를 기록한다. 순수 검증 또는 멱등 소비자만 연결한다. 콜백 내 비동기 접근은 반환 전에 끝낸다. 이미 성공한 소비는 기한이 지나도 ACK 기록을 시도한다.

생산자는 `try_submit_at` 거절과 `try_take`의 미완료를 구분한다. `cancel`은 대기 중인 요청에서만 성공할 수 있다. 받은 티켓은 반드시 회수한다. 완료 시 먼저 `outcome`을 확인한 뒤 `state`, `committed`, `acknowledged`, `late`와 상위 슬롯의 `late`를 함께 확인한다. 늦은 커밋, ACK 이전 만료, 불명 응답은 각각 따로 처리한다. `uncertain` 또는 기존 미확인 레코드는 재발행하지 않는다.

## 5. 측정한 경로만 재사용하기

1. `prepare_fixed`로 명시한 후보를 격리 검증한다. `session_key()`와 `session_route()`를 기록해 `PathKey.model = session_binding(key, route)`로 묶는다. `PathKey.batch`에는 기존 DB 빌드와 서버·저장소 조건을 사용한다. 쿼리·스키마·보안·토폴로지·워크로드·자원 한도는 앱이 공급하는 비밀 없는 식별자다. 실제 접속 설정과 경합 조건이 바뀌면 앱에서 식별자를 갱신해야 한다.
2. [PathProfile](../include/axon/db/path_profile.hpp)에 별도 튜닝과 검증 실행을 기록한다. 동일 시각표, 순서를 교차한 6쌍 이상, 기본 실행당 10,000건, 후보 전량 기한 내 소비와 배경 하한을 요구한다. 지연 목표는 매 쌍 p99 비악화와 비율 중앙값 0.90 이하, 처리량 목표는 전달량 비율 중앙값 1.10 이상이다. `verified`는 앱이 정확성, 자원, 권한, 전체 도착을 대조한 뒤에만 설정한다. 호출자가 제공한 요약의 진실성을 SDK가 인증하지 않는다.
3. 소유자 전용 0700 디렉터리에 `save_path_profile`로 저장하고 `load_path_profile` 후 `recommend(key, profiles, now_seconds, policy)`를 호출한다. `plan.explain()`과 `plan.require_qualified()`로 선택 근거와 후보 ID를 얻는다. 기본 TTL은 24시간이다. 검증된 후보가 없으면 경로를 몰래 전환하지 않는다.
4. 앱이 ID에 해당하는 콜백과 `spec.candidate_id`, `spec.goal.require_key`, `spec.goal.require_route`, `expected_calls`를 설정한다. `InferencePipeline::prepare(spec, plan, key, policy, {.slots=key.concurrency})`는 준비 전후에 키와 유효기간을 확인한다. 제출 시 유효기간과 주기·burst를 검사하고, 같은 burst에는 동일한 예정 시각을 사용한다. 마감은 외부 기한과 예정 시각에 검증 기한을 더한 값 중 이른 시각이다.

[trace::Scope](../include/axon/db/trace.hpp)는 현재 스레드에만 적용된다. 원래 Session 내부 순번과 외부 cycle을 `session_sequence`로 연결한다. `query`는 API 호출 단위다. 직접 읽기에서는 decode가 query에 포함된다. 행별 디코딩 계측 비용이 있고 풀·드라이버·커널 내부 복사와 서버 잠금 시간은 분리할 수 없는 경우가 있다. PostgreSQL 비차단 읽기, DML pipeline poll, COPY와 SQLite VM 진행 검사는 기한을 참조한다. DNS, 연결 초기화, 준비문 생성, SQLite busy 대기, 동기 커밋과 사용자 콜백은 이 검사만으로 중단할 수 없다. 관측한 최댓값은 WCET 증명이 아니다.
