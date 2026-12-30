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
    auto batch = BatchView::dense(input, 2, keys, names);
    reader.read_into(batch, {{"lo", 17}, {"hi", 19}});
    // Use the packed input only after successful return.
}
```

- `BatchView::dense(input, 2)`에서 2는 특징 열 수다. 행 수는 버퍼 길이에서 계산한다. 예제의 float 4개는 2행이 된다. 빈 버퍼, 0열, 열 수로 나누어떨어지지 않는 길이는 거부한다. 뷰가 참조하는 입력·키·이름의 수명은 호출자가 유지한다.
- 패딩이 있으면 [BatchView](../include/axon/db/batch_view.hpp)의 필드를 직접 지정한다. stride는 float 개수다. 0은 밀집 배치다. `expected_keys`는 선두 정수 열들의 정확한 행별 기대값이다. `names`는 키를 포함한 전체 열 순서를 검사한다. 둘을 생략하면 같은 크기의 다른 키·열 순서를 판별할 수 없다.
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

## 4. 모델 준비는 한 번, 요청은 한 건씩

`PipelineSpec`에는 결과를 기록할 풀, 모델 파일, 입력 로더, 버전 검사, 출력 인코더와 소비 확인 함수를 설정한다. [작동 예제](../tests/db_inference_test.cpp)의 `App::spec()`에서 전체 설정을 확인할 수 있다. 전용 읽기 연결과 결과 기록 연결을 같은 풀에서 빌린다면 둘 다 들어갈 만큼 용량을 확보한다.

```cpp
#include <axon/db/inference.hpp>
using namespace std::chrono_literals;

void process(axon::db::PipelineSpec spec, std::span<const axon::db::Cycle> requests) {
    auto app = axon::db::InferencePipeline::prepare_fixed(std::move(spec));
    for (auto cycle : requests) {
        auto result = app.run(cycle, 50ms);
        if (!result) {
            // Inspect result.error().reason and result.error().sent before recovery.
            return;
        }
        if (!result->on_time()) {
            // Inspect state, committed, acknowledged and late. Do not auto-retry.
            return;
        }
    }
}
```

| 필요한 동작 | 호출 |
|---|---|
| 지금 시작하고 완료까지 대기 | `app.run(cycle, 50ms)` |
| 이미 정해 둔 도착과 마감 유지 | `app.run_at(arrival, {due}, cycle)` |
| 제출한 뒤 다른 일을 처리 | `app.try_submit_at(arrival, {due}, cycle)` 후 `app.try_take()` |

`run`과 `run_at`은 제출에 성공하면 마감이 지나도 최종 결과를 회수할 때까지 기다린다. 50ms는 예시로 둔 처리 기한이며 함수 반환 시간의 상한은 아니다. 먼저 제출한 비동기 티켓이 남아 있으면 `busy`를 반환한다. 완료한 티켓도 직접 회수해야 한다. `on_time()`은 이번 요청이 새로 소비되고 저장·소비 확인을 마친 뒤 지각도 없을 때만 참이다. 이미 소비된 중복 요청은 거짓이다.

단일 생산자가 `Cycle{id,snapshot,state}`를 제출한다. 모두 0이 아닌 불투명 ID다. 일반 스레드 한 개에서 DB 작업과 Session 호출이 순서대로 실행된다. 슬롯은 완료 회수 전까지 점유한다. 슬롯 수와 동시 쿼리 수는 다르다.

1. `load`가 사전 할당 FP32 버퍼를 채우고 `current`가 버전과 상태를 확인한다. 미기록 셀을 검출한다.
2. Session으로 추론한다. 비동기 Session은 외부 절대 기한을 받으며 완료까지 회수한다. `encode`가 결과를 검증하고 모델·버전·상태까지 반영한 불변 `ResultRecord`를 만든다.
3. 저장 직전과 소비 직전에 `current`를 다시 검사한다. 이 콜백은 동시 데이터 변경에 대한 트랜잭션 잠금 역할을 하지 않는다. 변경 가능한 상태에는 앱의 원자적 비교·갱신이나 불변 snapshot이 필요하다.
4. 저장한 결과 전량을 재조회하고 `consume`으로 실제 확인한 뒤 ACK를 기록한다. 순수 검증 또는 멱등 소비자만 연결한다. 콜백 내 비동기 접근은 반환 전에 끝낸다. 이미 성공한 소비는 기한이 지나도 ACK 기록을 시도한다.

비동기 호출의 생산자는 `try_submit_at` 거절과 `try_take`의 미완료를 구분한다. `cancel`은 대기 중인 요청에서만 성공할 수 있다. 받은 티켓은 반드시 회수한다. 비동기 완료의 성공 조건은 `done.outcome && done.outcome->on_time() && !done.late`다. 늦은 커밋, ACK 이전 만료, 불명 응답은 각각 따로 처리한다. `uncertain` 또는 기존 미확인 레코드는 재발행하지 않는다.

## 5. 자동으로 검증된 경로 불러오기

[`AutomaticProfiles`](../include/axon/db/automatic.hpp)는 [기본 전용 디렉터리](profile-cache.ko.md)를 사용한다. 앱에서 이미 관리하는 0700 디렉터리는 `AutomaticProfiles profiles(directory)`로 지정한다. [합성 테스트](../tests/db_automatic_test.cpp)는 독립 검증 결과를 모의해 선택과 거절을 검사한다. 이 테스트 데이터로 실제 경로를 승인하지 않는다.

**앱 시작 시** 검증 당시의 `PathKey`와 `PipelineSpec`을 현재 설정으로 구성한다. 단일 후보는 아래처럼 준비한다.

```cpp
#include <axon/db/automatic.hpp>

axon::db::InferencePipeline start_pipeline(axon::db::PipelineSpec spec,
                                           const axon::db::PathKey& key) {
    axon::db::AutomaticProfiles profiles;
    return profiles.prepare(std::move(spec), key);
}
```

- 여러 후보는 앱이 등록한 `std::uint64_t` ID 배열과 해당 ID로 `PipelineSpec`을 만드는 함수로 `profiles.prepare(key, ids, make_spec)`을 호출한다. 앱은 각 ID에 연결된 SQL과 콜백의 의미를 유지해야 한다. 설정이 달라지면 해당 키나 ID를 갱신한다. 검증된 후보가 없으면 팩터리를 호출하기 전에 예외를 던진다.
- `profiles.recommend(key, ids).explain()`은 DB 조회 없이 저장 기록을 검사한다. 기록이 없거나 읽을 수 없으면 `not_qualified`, 기한이 지난 기록만 있으면 `stale`, 필수 식별자가 누락되면 `unsupported`다. 승인된 경로만 `InferencePipeline::prepare`에 넘긴다. 준비 중 검증에 실패하면 다른 경로를 자동으로 열지 않는다.
- 추론 준비는 `Profiling::automatic`으로 실행한다. 앱이 지정한 `goal.profiles`를 유지하고 비어 있을 때만 DB와 같은 프로파일 디렉터리를 쓴다. 추론 주기와 마감이 모두 설정된 경우 해당 세션의 별도 검증 기록이 있어야 한다. DB 결과 확인까지의 주기와 마감은 외부 `PathKey`에서 별도로 검사한다. 프로파일 선택에는 운영 DB 질의나 성능 시험이 필요 없다. 승인 후에는 실제 작업자의 연결과 준비문 초기화가 필요하다.

앱은 `spec.goal.guard`에 감시 구간과 배경 작업량 범위를 지정할 수 있다. `app.performance()`는 DB 경로의 소비 확인 지연, 거절, 실패와 재측정 요청을 보고한다. 선택적인 배경 작업을 시작하기 전에 `app.try_background_credit()`를 확인한다. 크레딧이 고갈되어도 필수 결과 기록이나 소비 확인은 생략하지 않는다. [부하 감시](performance-guard.ko.md)의 변경 조건을 검토하고 배경 처리량 하한과 충돌하지 않게 설정한다.

**격리된 검증 환경에서** 긴 시험을 수행한다. 앱 시작 경로에서 다음 단계를 반복하지 않는다.

1. 앱과 동일한 실행 파일에서 `profiles.qualify_session(spec, key)`를 호출하고 반환한 추론 보고서를 확인한다. 고정 주기는 전체 예비 측정과 독립 재생을 수행한다. 일반 추론 모드는 짧은 후보 측정에 한정한다. DB에 접속하지 않는다. `spec.goal.require_key`, `spec.goal.require_route`, `key.model`, `key.expected_calls`에 설정된 값을 다음 단계와 앱 시작 시에도 유지한다.
2. 같은 추론 조건을 유지한 채 `InferencePipeline::prepare_fixed(spec, {.slots = key.concurrency})`로 DB 후보별 시각표를 검증한다. 아래의 `PathProfile` 조건을 따르고 마감 실패와 배경 부하도 기록한다.
3. `auto plan = profiles.publish(key, evidence);`로 검증 요약을 저장한 뒤 `plan.explain()`을 확인한다. 키와 후보별 게시자는 하나로 제한하고 새 검증의 종료 시각은 이전 기록보다 뒤여야 한다. 동일 키의 더 최근 검증에서 마감을 넘기면 실패 기록이 앞선 성공을 대체하므로 다음 준비에서 해당 후보가 제외된다. 이미 실행 중인 작업자는 새 파일을 자동으로 적용하지 않는다. 설정 변경은 기존 요청을 회수하고 미확인 쓰기를 대사한 뒤에 한다. 기본 정책을 바꾸면 게시·추천·준비에 같은 `PathPolicy`를 전달한다.

격리된 DB에서 이미 실행기를 갖고 있다면 `profiles.qualify_path(key, candidate_id, tuning_run_id, replay)`로 기본 6쌍을 검증한다. `replay(pair_index, route)`가 `AutomaticProfiles::Route::baseline` 또는 `candidate`를 받고 실행마다 고유한 `PathRun`을 반환한다. 같은 쌍은 같은 전경·배경 시간표와 입력을 써야 한다. 순서는 쌍마다 뒤집는다. 실행기가 실제 건수, 소비 시각, 내용 일치, 장애 복구, 권한과 내구성까지 확인하고 `verified`를 지정한다. 도구가 만든 표본을 그대로 실서비스 승인에 쓸 수 없다. 함수는 완료된 검증을 `publish`로 저장한다. 측정 중 예외로 캠페인이 중단되면 새 기록을 게시하지 않는다. 동일 키와 경로의 DB 게시자는 하나로 제한한다.

**쓰기 배치만 선택할 때** `auto batch = profiles.configure(options, batch_key);`로 `PoolOptions`에 전송 한도를 적용한 다음 풀을 만든다. 앱이 `batch.rows`를 참조해 트랜잭션 단위와 쓰기 순서를 결정한다. 저장 장치와 내구성 식별자를 포함한 [기존 배치 프로파일](database.ko.md#db-프로파일-만들기)을 재사용한다. 일치하는 측정이 없으면 `batch.measured == false`이고 지연 제한이 없을 때만 한 행씩 순차 실행한다. `BatchPolicy::max_p95_ns`를 지정했는데 유효한 표본이 없거나 조건에 맞는 배치가 없으면 옵션을 변경하지 않고 거절한다. 배치 표본에는 경로 검증의 TTL이 없으므로 저장 조건이나 부하가 달라지면 키를 갱신하고 다시 측정한다.

## 6. 검증 조건과 하위 API

1. `prepare_fixed`로 명시한 후보를 격리 검증한다. `session_key()`와 `session_route()`를 기록해 `PathKey.model = session_binding(key, route)`로 묶는다. `PathKey.batch`에는 기존 DB 빌드와 서버·저장소 조건을 사용한다. 쿼리·스키마·보안·토폴로지·워크로드·자원 한도는 앱이 공급하는 비밀 없는 식별자다. 실제 접속 설정과 경합 조건이 바뀌면 앱에서 식별자를 갱신해야 한다.
2. [PathProfile](../include/axon/db/path_profile.hpp)에 별도 튜닝과 검증 실행을 기록한다. 동일 시각표, 순서를 교차한 6쌍 이상, 기본 실행당 10,000건, 후보 전량 기한 내 소비와 배경 하한을 요구한다. 지연 목표는 매 쌍 p99 비악화와 비율 중앙값 0.90 이하, 처리량 목표는 전달량 비율 중앙값 1.10 이상이다. `verified`는 앱이 정확성, 자원, 권한, 전체 도착을 대조한 뒤에만 설정한다. 호출자가 제공한 요약의 진실성을 SDK가 인증하지 않는다.
3. 소유자 전용 0700 디렉터리에 `save_path_profile`로 저장하고 `load_path_profile` 후 `recommend(key, profiles, now_seconds, policy)`를 호출한다. `plan.explain()`과 `plan.require_qualified()`로 선택 근거와 후보 ID를 얻는다. 기본 TTL은 24시간이다. 검증된 후보가 없으면 경로를 몰래 전환하지 않는다.
4. 앱이 ID에 해당하는 콜백과 `spec.candidate_id`, `spec.goal.require_key`, `spec.goal.require_route`, `expected_calls`를 설정한다. `InferencePipeline::prepare(spec, plan, key, policy)`는 준비 전후에 키와 유효기간을 확인하고 슬롯 수에 `key.concurrency`를 적용한다. 별도로 지정한 슬롯 수가 다르면 준비를 거부한다. 제출 시 유효기간과 주기·burst를 검사하고, 같은 burst에는 동일한 예정 시각을 사용한다. 마감은 외부 기한과 예정 시각에 검증 기한을 더한 값 중 이른 시각이다.

[trace::Scope](../include/axon/db/trace.hpp)는 현재 스레드에만 적용된다. 원래 Session 내부 순번과 외부 cycle을 `session_sequence`로 연결한다. `query`는 API 호출 단위다. 직접 읽기에서는 decode가 query에 포함된다. 행별 디코딩 계측 비용이 있고 풀·드라이버·커널 내부 복사와 서버 잠금 시간은 분리할 수 없는 경우가 있다. PostgreSQL 비차단 읽기, DML pipeline poll, COPY와 SQLite VM 진행 검사는 기한을 참조한다. DNS, 연결 초기화, 준비문 생성, SQLite busy 대기, 동기 커밋과 사용자 콜백은 이 검사만으로 중단할 수 없다. 관측한 최댓값은 WCET 증명이 아니다.
