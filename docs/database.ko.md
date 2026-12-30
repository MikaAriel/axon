# AXON 데이터베이스 사용법

[공용 API](../include/axon/db.hpp)에서 연결 대여, 트랜잭션, 준비문과 결과를 관리한다. 각 풀은 설정한 저장소 한 곳에만 접근한다. SQL 방언, 스키마와 내구성은 애플리케이션이 정한다.

[DB 입력과 추론 사용법](database-inference.ko.md)에서 `Reader`, `SnapshotWindow`, `ReceiptStore`, `PgCopyWriter`, `InferencePipeline`의 사용 범위와 예제를 확인한다. [실측과 재현](../benchmarks/db/20261230/README.md) 및 [후속 설계](database-transfer-plan.ko.md)를 함께 제공한다.

## 1. SQLite에서 바로 시작하기

애플리케이션의 CMake에서 사용하는 드라이버만 켠다. 다음 예제는 앱 타깃 이름이 `sensor`이고 소스 디렉터리가 `axon`일 때의 설정이다.

```cmake
set(AXON_WITH_BULK OFF)
set(AXON_WITH_SQLITE ON)
add_subdirectory(axon)
target_link_libraries(sensor PRIVATE axon::db)
```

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

`Pool::sqlite("samples.db")`는 파일을 사용한다. PostgreSQL을 켠 빌드에서는 `Pool::postgresql(dsn, 4)`로 최대 4개 연결을 사용한다. 두 팩터리 모두 기본값은 1개이고 처음 대여할 때 실제로 연결한다. DSN은 앱의 비밀 공급자에서 가져온다. 예제 테이블 생성은 빈 테스트 DB에서만 실행한다.

- `db.execute(sql, bindings)`는 호출 중에만 연결을 빌린다. 결과는 반납 후에도 유효하다. 값은 `:id`처럼 이름으로 바인딩한다.
- `scalar<T>()`는 정확히 한 행 한 열을 기대한다. 빈 결과·여러 행·여러 열·NULL·잘못된 형변환은 예외로 알린다. 결측이 정상이라면 `rows()`를 확인하고 `get(row, column)`으로 선택적 문자열을 받는다.
- `db.execute_batch(sql, rows)`는 한 묶음을 한 트랜잭션으로 기록한다. 행의 값은 SQL에 등장하는 자리 순서대로 지정한다. 작은 묶음에는 중괄호를 쓰고 이미 보유한 `std::vector<Row>`나 `std::array<Row, N>`도 그대로 전달할 수 있다.

## 2. 한 번에 확정하거나 되돌리기

```cpp
auto tx = db.transaction();
tx.execute("UPDATE samples SET value = :v WHERE id = :id", {{"v", 23.0}, {"id", 2}});
tx.execute("INSERT INTO samples VALUES (:id, :v)", {{"id", 3}, {"v", 24.0}});
tx.commit();
```

커밋 전에 예외가 발생해 스코프를 벗어나면 롤백한다. 트랜잭션 안에서는 `tx.execute()`를 사용한다. `db.execute()`는 별도 연결을 빌리므로 같은 트랜잭션에 포함되지 않는다.

## 3. 같은 조회를 반복할 때

```cpp
auto conn = db.acquire();
auto read = conn.prepare("SELECT value FROM samples WHERE id = :id");
for (int id : {1, 2}) {
    auto value = read.execute({{"id", id}}).scalar<double>();
    // Use value here.
}
```

2단계와 3단계는 각각 1단계의 `return` 앞에 넣거나 순서대로 넣어 실행할 수 있다. 반복 구간에서는 연결과 준비문을 한 번만 만든다. `db.execute()`를 매번 호출하면 매번 반납·정리 비용이 든다. 연결·준비문·커서가 살아 있는 동안 대여가 유지된다. 전용 `Reader`와 `ReceiptStore`도 각각 슬롯 하나를 점유한다. 슬롯이 1개인 `:memory:` 풀에서 둘을 동시에 열면 두 번째 대여가 시간 초과된다. 같은 저장소를 공유해야 하면 파일 DB에 충분한 슬롯을 지정한다.

## 드라이버와 고급 설정

WAL, 잠금 대기, pipeline 상한 등 세부 설정은 기존 `PoolOptions`를 사용한다.

| CMake 옵션 | `Driver` | 연결 설정과 동작 |
|---|---|---|
| `AXON_WITH_SQLITE` | `sqlite` | SQLite 3.37 이상. `database`에 파일 경로나 `:memory:`를 지정한다. URI는 허용하지 않는다. 파일의 WAL 모드는 `sqlite_wal=true`로 선택한다. |
| `AXON_WITH_POSTGRESQL` | `postgresql` | `dsn`에 libpq 접속 설정을 전달한다. libpq 14 이상에서 파이프라인을 사용할 수 있다. |
| `AXON_WITH_MYSQL` | `mysql`, `mariadb` | MariaDB Connector/C를 사용한다. `database`, `user`, `password`와 함께 `host`·`port` 또는 `socket`을 지정한다. 원자적 배치에는 InnoDB처럼 트랜잭션을 지원하는 테이블이 필요하다. |
| `AXON_WITH_DUCKDB` | `duckdb` | DuckDB C API의 인스턴스 캐시를 사용한다. `database`에 파일이나 `:memory:`를 지정한다. |
| `AXON_WITH_ODBC` | `odbc` | `dsn`에 SQLDriverConnect 연결 문자열을 전달한다. |
| `AXON_WITH_ADBC` | `adbc` | Arrow ADBC 헤더가 필요하다. `library`에 신뢰하는 드라이버의 절대 경로, `dsn`에 데이터베이스 URI를 지정한다. 드라이버는 `AdbcDriverInit`을 내보내야 한다. |
| `AXON_WITH_DB` | `custom` | [Session](../include/axon/db/driver.hpp)을 구현하고 `PoolOptions::factory`에 세션 생성 함수를 전달한다. 내장 드라이버 없이 사용 가능하다. |

`available(Driver)`로 빌드 지원 여부를, `conn.capabilities()`로 연결별 준비문·일괄 처리·스트리밍 지원 방식을 확인한다. `emulated`는 반복 실행 또는 결과 전체를 담아 두는 방식이다. MySQL·MariaDB, DuckDB, ODBC 커서는 결과를 먼저 메모리에 담는다. PostgreSQL, SQLite, ADBC 커서는 순차적으로 읽는다.

## 기존 연결 API와 배치 규칙

- 기존 PostgreSQL `Pool(dsn, capacity)`, `query("SELECT $1::text", {"value"})`, 문자열을 반환하는 `get(row, column)`을 계속 쓸 수 있다. C++ 라이브러리를 교체할 때 애플리케이션도 같은 헤더로 다시 빌드한다.
- `execute`와 `prepare`는 `:name`을 사용한다. 값은 네이티브 바인딩으로 전달한다. 이름이 같은 자리는 같은 값으로 채운다. `execute_batch`의 각 행에는 등장 순서대로 중복된 자리까지 채운다. NULL은 `std::monostate{}`, 바이너리는 `Blob`으로 표현한다.
- 한 번에 SQL 한 문장을 보낸다. 트랜잭션은 `auto tx = c.transaction()`으로 시작하고 `tx.commit()`으로 확정한다. 미완료 상태에서 소멸하면 롤백한다. `tx.prepare()`로 만든 문장은 트랜잭션이 끝나면 무효가 된다. `c.prepare()`로 만든 문장은 연결 대여를 유지한다.
- 연결의 `execute_batch`는 묶음을 한 트랜잭션으로 처리한다. 트랜잭션 안에서 실행하면 해당 트랜잭션에 포함된다. 배치 도중 오류가 발생하면 롤백한다. 확정 응답이 유실된 쓰기는 `ErrorCode::unknown`을 반환할 수 있다. 재전송 전에 중복 방지 키로 실제 저장 여부를 확인한다.
- `Result`는 연결 반환 후에도 유효하다. 영향을 받은 행 수를 드라이버가 제공하지 않을 때 `affected()`가 0일 수 있다. 특히 ADBC로 기록한 결과를 확인할 때는 재조회한다.
- `capacity`는 동시에 대여할 수 있는 연결 수다. `:memory:`는 1만 허용한다. SQLite는 연결마다 외래 키를 활성화하고 애플리케이션의 PRAGMA, ATTACH와 임시 테이블 생성을 제한한다. ODBC·ADBC는 반납 시 물리 연결을 폐기하므로 지속되는 저장소를 사용한다.
- 풀의 대기 시간은 빈 슬롯을 기다리는 시간이다. 접속과 쿼리는 별도 대기 시간이 발생한다. PostgreSQL 접속·실행 제한은 libpq와 서버 설정으로, SQLite 잠금 대기는 `busy_timeout`으로 정한다. `pipeline_rows`와 `pipeline_bytes`는 PostgreSQL 전송 묶음의 행 수와 추정 바이트 한도다. 하나라도 0이면 순차 실행한다.

## 풀 버퍼와 배열

`c.cursor("SELECT ...")`로 조회하고 `next(row)`로 순회한다. 커서는 SELECT와 VALUES로 시작하는 문장을 받는다. 읽기 전용 권한은 DB에서 설정한다. 같은 연결로 다음 작업을 하기 전에 마지막 행까지 읽거나 `close()`를 호출한다. 중간 결과 이후에도 서버 오류가 발생할 수 있다.

`cursor.query_into(output, columns, validity)`는 호출자가 확보한 행 우선 `double` 배열을 채운다. `validity`는 셀당 1바이트이며 NULL은 0, 유효한 값은 1이다. 생략하면 NULL을 만났을 때 예외가 발생한다. 출력이 부족하면 다음 행을 보존하고 `more`를 반환한다.

`axon::db_array`와 [db/array.hpp](../include/axon/db/array.hpp)를 사용하면 `query_array(cursor, arrays, pool, rows, columns)`가 메모리 풀에서 얻은 블록을 읽기 전용 FP64 배열로 넘긴다. 배열과 읽기 리스가 살아 있는 동안 블록은 반납되지 않는다. 풀 고갈 시 행을 읽기 전에 `status::busy`를 반환한다. 외부 드라이버의 디코딩 메모리와 GPU 전송 비용은 별도로 발생한다.

## 주기 작업에서 기록하기

`axon::db_worker`와 [db/worker.hpp](../include/axon/db/worker.hpp)를 사용한다. 아래 예시의 `pool`은 앞서 만든 테이블에 연결되며 동기 대여가 모두 끝난 상태다.

```cpp
struct Sample { int id; double value; };
axon::db::Worker<Sample> writer(
    pool, "INSERT INTO samples VALUES (:id, :value)",
    [](Sample s) { return axon::db::Row{s.id, s.value}; },
    {.slots = 128});
auto ticket = writer.try_submit(
    axon::context::for_timeout(std::chrono::milliseconds(10)), {3, 22.5});
```

생성할 때 전용 스레드가 연결 하나를 대여하고 문장을 준비한다. 주기 스레드는 작은 값이나 미리 확보한 버퍼의 인덱스를 넘긴다. 한 생산자가 생성·제출·회수를 담당한다. 슬롯이 가득 차면 제출은 즉시 실패한다. 인코더는 DB 작업자에서 실행되며 한 행이나 여러 행의 묶음을 반환할 수 있다.

다음 주기에도 `try_take()`로 완료를 회수한다. `outcome`과 `WriteState`로 실행 전 만료, 취소, 커밋 확인, 거절, 결과 불명을 구분한다. `late`는 시간 초과를 표시하며 이미 커밋된 쓰기에도 설정될 수 있다. 취소한 요청도 완료를 회수한 뒤 버퍼를 재사용한다. 종료 시에는 주기 구간 밖에서 `close()`를 호출하고 완료 큐를 비운 뒤 작업자를 소멸시킨다.

## DB 프로파일 만들기

```bash
cmake -S . -B build-db -DCMAKE_BUILD_TYPE=Release \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_SQLITE=ON -DAXON_WITH_POSTGRESQL=ON
cmake --build build-db --target axon_db_profile
cache="$HOME/.cache/axon"
mkdir -p -m 700 "$cache"
build-db/axon_db_profile --driver sqlite --profile embedded --cache-dir "$cache"
bash tests/db.sh build-db/axon_db_profile --profile throughput --cache-dir "$cache"
```

각 드라이버를 독립적으로 켤 수 있다. SQLite는 임시 파일을 사용한다. PostgreSQL은 일반 사용자 계정과 `pg_config --bindir`의 서버 도구로 Unix 소켓 전용 임시 클러스터를 만든다. 두 명령은 합성 정수 두 열을 기록하고 다시 읽은 뒤 임시 저장소를 삭제한다.

캐시는 소유자 전용 디렉터리의 `axon-db-<key>.profile`에 저장한다. `--retune`은 새로 측정하고 `--cache-only`는 기록이 없을 때 측정을 생략한다. JSON 출력은 장비별로 `benchmarks/db/<target>/<UTC>.json`에 따로 보관할 수 있다. `--max-rows`, `--budget-bytes`, `--p95-us`, `--row-interval-us`로 묶음 크기와 처음 도착한 행의 대기 시간을 제한한다.

[프로파일 API](../include/axon/db/profile.hpp)의 `load_batch_profile`과 `configure_batch`를 초기화 시 호출한다. 적용 대상과 같은 조건의 키를 사용한다. 반환된 `rows`는 권장 행 수이고 0이면 조건을 충족한 후보가 없다. 자동 설정은 PostgreSQL 파이프라인 한도만 바꾼다. 저장 대상, 내구성과 트랜잭션 경계는 애플리케이션이 지정한다.
