#include <axon/db.hpp>

#include <cstdio>
#include <source_location>
#include <stdexcept>

using namespace axon::db;

namespace {
void check(bool ok, std::source_location location = std::source_location::current()) {
    if (!ok)
        throw std::runtime_error("extra driver test assertion failed at " + std::to_string(location.line()));
}

void exercise(PoolOptions options) {
    const std::string payload = "';--" + std::string(8193, 'q');
    Blob binary(8193, std::byte{0xaa});
    binary[2] = std::byte{0};
    Pool pool(options);
    std::optional<Result> saved;
    {
        auto c = pool.acquire();
        c.query("CREATE TABLE readings(id BIGINT PRIMARY KEY, label TEXT, val DOUBLE, raw BLOB)");
        constexpr auto insert = "INSERT INTO readings VALUES (:id, :label, :val, :raw)";
        {
            auto tx = c.transaction();
            auto s = tx.prepare(insert);
            s.execute({{"id", 1}, {"label", payload}, {"val", 2.25}, {"raw", binary}});
            s.execute({{"id", 2}, {"label", std::string{}}, {"val", std::monostate{}}, {"raw", Blob{}}});
            tx.commit();
        }
        {
            auto tx = c.transaction();
            tx.query("DELETE FROM readings");
            tx.rollback();
        }
        {
            auto tx = c.transaction();
            tx.query("DELETE FROM readings");
        }
        auto r =
            c.execute("SELECT id, label, val, raw FROM readings WHERE id >= :min ORDER BY id", {{"min", 1}});
        check(r.rows() == 2 && r.columns() == 4);
        check(r.get<int>(0, 0) == 1 && r.get<std::string>(0, 1) == payload);
        check(r.get<double>(0, 2) == 2.25 && r.get<Blob>(0, 3) == binary);
        check(r.get<int>(1, 0) == 2 && r.get(1, 1) == "" && !r.get(1, 2) && r.get<Blob>(1, 3).empty());
        saved = std::move(r);
        auto cur = c.cursor("SELECT id FROM readings WHERE id >= :id ORDER BY id", {{"id", 1}});
        Row row;
        check(cur.next(row) && row.size() == 1);
        cur.close();
        check(c.query("SELECT COUNT(*) FROM readings").get<int>(0, 0) == 2);
        {
            auto failed = c.prepare(insert);
            const Row rows[] = {{3, payload, 4., binary}, {2, payload, 5., binary}};
            try {
                failed.execute_batch(rows);
                throw std::runtime_error("duplicate key unexpectedly succeeded");
            } catch (const Error& error) {
                check(std::string_view(error.what()).find(payload) == std::string_view::npos);
            }
            check(c.query("SELECT COUNT(*) FROM readings").get<int>(0, 0) == 2);
        }
        const Row rows[] = {{3, payload, 4., binary}, {4, payload, 5., binary}};
        auto count = c.prepare(insert).execute_batch(rows);
        if (options.driver != Driver::adbc) check(count == 2);
        check(c.query("SELECT COUNT(*) FROM readings").get<int>(0, 0) == 4);
        if (options.driver == Driver::mysql || options.driver == Driver::mariadb) {
            auto tx = c.transaction();
            tx.query("DELETE FROM readings");
            try {
                tx.query("/* implicit commit */ CREATE TABLE bad_tx(id INT)");
                throw std::runtime_error("accepted implicit commit");
            } catch (const Error& error) {
                check(error.code == ErrorCode::unsupported);
            }
            tx.rollback();
            check(c.query("SELECT COUNT(*) FROM readings").get<int>(0, 0) == 4);
        }
        if (options.driver == Driver::duckdb) {
            auto chunks = c.query("SELECT i, i * 2 FROM range(8195) AS t(i) ORDER BY i");
            check(chunks.rows() == 8195);
            for (int i = 0; i < chunks.rows(); ++i)
                check(chunks.get<int>(i, 0) == i && chunks.get<int>(i, 1) == 2 * i);
        }
    }
    check(saved->get<Blob>(0, 3) == binary);
    check(pool.stats().checked_out == 0);
    check(pool.acquire().query("SELECT COUNT(*) FROM readings").get<int>(0, 0) == 4);
}

} // namespace

int main(int argc, char** argv) try {
    check(argc >= 3);
    const std::string driver = argv[1], dir = argv[2];
    PoolOptions o;
    if (driver == "duckdb") {
        o.driver = Driver::duckdb;
        o.database = dir + "/readings.duckdb";
        exercise(o);
        o.database = ":memory:";
    } else if (driver == "odbc") {
        check(argc == 4);
        o.driver = Driver::odbc;
        o.dsn = "Driver=" + std::string(argv[3]) + ";Database=" + dir + "/readings.odbc;";
    } else if (driver == "adbc") {
        check(argc == 4);
        o.driver = Driver::adbc;
        o.library = argv[3];
        o.dsn = "file:" + dir + "/readings.adbc";
    } else {
        check(driver == "mysql" || driver == "mariadb");
        o.driver = driver == "mysql" ? Driver::mysql : Driver::mariadb;
        o.socket = dir + "/server.sock";
        o.user = "root";
        o.database = "axon_test";
    }
    exercise(o);
} catch (const Error& e) {
    std::fprintf(stderr, "%s state=%s code=%d\n", e.what(), e.sqlstate.c_str(), e.native_code);
    return 1;
}
