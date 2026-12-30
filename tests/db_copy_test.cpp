#include "../tools/db_pg_fixture.hpp"
#include <axon/db/pg_copy.hpp>
#include <axon/db/trace.hpp>

#include <array>
#include <limits>
#include <source_location>

using namespace axon::db;
using namespace std::chrono_literals;

namespace {
void check(bool ok, std::source_location loc = std::source_location::current()) {
    if (!ok) throw std::runtime_error("COPY check failed at " + std::to_string(loc.line()));
}

template <class F> void fails(ErrorCode expected, F&& action) {
    try {
        action();
    } catch (const Error& error) {
        check(error.code == expected);
        check(!std::string_view(error.what()).contains("do-not-log"));
        return;
    }
    throw std::runtime_error("expected COPY rejection");
}
auto deadline() { return trace::Clock::now() + 5s; }
} // namespace

int main(int argc, char** argv) {
    check(argc == 2);
    auto opts = fixture::pg_options(argv[1]);
    Pool pool(opts);
    auto db = pool.acquire();
    db.query("CREATE TABLE observations(sensor_id BIGINT PRIMARY KEY,sample_ns BIGINT,"
             "revision BIGINT,value DOUBLE PRECISION)");
    auto count = [&] { return db.query("SELECT COUNT(*) FROM observations").get<int>(0, 0); };

    std::vector<PgObservation> data;
    for (int i = 0; i < 4096; ++i)
        data.push_back({i, INT64_MIN + i, INT64_MAX - i, (i - 2048) * 0.125});
    const std::array<PgObservation, 1> extra{{{-1, -2, 4, 0.03125}}};
    {
        trace::Sample sample;
        trace::Scope scope(sample);
        PgCopyWriter writer(opts, "public", "observations", deadline());
        fails(ErrorCode::timeout, [&] {
            trace::Scope nested(sample, trace::Clock::now() - 1ms);
            (void)writer.write(data, deadline());
        });
        auto result = writer.write(data, deadline());
        check(result.rows == data.size() && result.bytes == 21 + 50 * data.size());
        check(writer.write(extra, deadline()).rows == 1);
        check(sample.rows_submitted == data.size() + 1 && sample[trace::Stage::connect].calls == 1 &&
              sample[trace::Stage::commit].calls == 2);
    }
    auto saved = db.query("SELECT sensor_id,sample_ns,revision,value FROM observations "
                          "WHERE sensor_id>=0 ORDER BY sensor_id");
    check(saved.rows() == 4096);
    for (int i = 0; i < saved.rows(); ++i) {
        check(saved.get<std::int64_t>(i, 0) == data[i].sensor_id);
        check(saved.get<std::int64_t>(i, 1) == data[i].sample_ns);
        check(saved.get<std::int64_t>(i, 2) == data[i].revision);
        check(saved.get<double>(i, 3) == data[i].value);
    }
    check(count() == 4097);
    {
        PgCopyWriter writer(opts, "public", "observations", deadline());
        for (auto& row : data) row.sensor_id += 5000;
        data.back().sensor_id = 0;
        fails(ErrorCode::constraint, [&] { (void)writer.write(data, deadline()); });
        fails(ErrorCode::connection, [&] { (void)writer.write(data, deadline()); });
        check(count() == 4097);
    }
    {
        PgCopyWriter writer(opts, "public", "observations", deadline());
        data.back().sensor_id = 10000;
        data.back().value = std::numeric_limits<double>::infinity();
        fails(ErrorCode::invalid, [&] { (void)writer.write(data, deadline()); });
        check(count() == 4097);
    }
    {
        // Same width, wrong type. Never reinterpret floating-point bits as int8.
        db.query("CREATE TABLE wrong(sensor_id BIGINT,sample_ns BIGINT,revision BIGINT,value BIGINT)");
        PgCopyWriter writer(opts, "public", "wrong", deadline());
        fails(ErrorCode::invalid, [&] { (void)writer.write(extra, deadline()); });
        check(db.query("SELECT COUNT(*) FROM wrong").get<int>(0, 0) == 0);
    }
    {
        auto tx = db.transaction();
        tx.query("LOCK TABLE observations IN ACCESS EXCLUSIVE MODE");
        PgCopyWriter writer(opts, "public", "observations", deadline());
        fails(ErrorCode::timeout, [&] { (void)writer.write(extra, trace::Clock::now() + 50ms); });
        tx.rollback();
        check(count() == 4097);
    }
    {
        // A deferred FK is checked at COMMIT. A server rejection is known,
        // while a client deadline during that same operation is ambiguous.
        db.query("CREATE TABLE sources(sensor_id BIGINT PRIMARY KEY)");
        db.query("CREATE TABLE deferred_items(sensor_id BIGINT PRIMARY KEY REFERENCES sources "
                 "DEFERRABLE INITIALLY DEFERRED,sample_ns BIGINT,revision BIGINT,value FLOAT8)");
        PgCopyWriter refused(opts, "public", "deferred_items", deadline());
        fails(ErrorCode::constraint, [&] { (void)refused.write(extra, deadline()); });
        check(db.query("SELECT COUNT(*) FROM deferred_items").get<int>(0, 0) == 0);
        db.query("INSERT INTO sources VALUES (-1)");
        auto tx = db.transaction();
        tx.query("SELECT * FROM sources FOR UPDATE");
        PgCopyWriter pending(opts, "public", "deferred_items", deadline());
        trace::Sample sample;
        {
            trace::Scope scope(sample);
            fails(ErrorCode::unknown, [&] { (void)pending.write(extra, trace::Clock::now() + 250ms); });
        }
        check(sample[trace::Stage::commit].calls == 1);
        tx.rollback();
        fails(ErrorCode::connection, [&] { (void)pending.write(extra, deadline()); });
    }
    {
        auto invalid = opts;
        invalid.dsn += " dbname=absent password=do-not-log";
        fails(ErrorCode::connection, [&] { PgCopyWriter w(invalid, "public", "observations", deadline()); });
        fails(ErrorCode::timeout, [&] { PgCopyWriter w(opts, "public", "observations", trace::Clock::now()); });
        try {
            PgCopyWriter w(opts, "public", "x; DROP TABLE observations", deadline());
            check(false);
        } catch (const std::invalid_argument&) {}
        check(count() == 4097);
    }
}
