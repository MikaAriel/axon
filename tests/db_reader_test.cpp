#include <axon/db/reader.hpp>
#include "../tools/db_pg_fixture.hpp"
#include <axon/db/trace.hpp>

#include <array>
#include <cmath>
#include <source_location>

using namespace axon::db;
using namespace std::chrono_literals;

namespace {
void check(bool ok, std::source_location loc = std::source_location::current()) {
    if (!ok) throw std::runtime_error("reader check failed at " + std::to_string(loc.line()));
}
template <class E, class F> void fails(F f, std::source_location loc = std::source_location::current()) {
    try {
        f();
    } catch (const E&) {
        return;
    }
    throw std::runtime_error("missing reader rejection at " + std::to_string(loc.line()));
}

void shape() {
    std::array<float, 6> values{};
    const std::int64_t keys[]{1, 2, 3};
    const std::string_view names[]{"one"};
    auto bad = [](BatchView out) { fails<std::invalid_argument>([&] { out.validate(); }); };
    bad({values, 0, 1});
    bad({values, 1, 0});
    bad({values, 2, 3, 2});
    bad({values, 2, 3, 4});
    bad({values, 2, 1, SIZE_MAX});
    bad({values, SIZE_MAX, 1});
    bad({values, 1, SIZE_MAX});
    bad({values, 2, 1, 0, keys});
    bad({values, 3, 1, 0, keys, names});
    values[0] = 0.1f; // nonzero bytes on IEC 60559 FP32
    const std::string_view alias[]{{reinterpret_cast<const char*>(values.data()), sizeof(float)}};
    bad({values, 1, 1, 0, {}, alias});
    BatchView{values, 3, 2}.validate();
    BatchView{values, 2, 2, 4}.validate();
}

struct NoBatch final : Session {
    Result query(std::string_view, std::span<const Value>) override {
        throw std::runtime_error("unexpected textual fallback");
    }
    void begin() override {}
    void commit() override {}
    void rollback() override {}
    bool reset() noexcept override { return true; }
    Capabilities capabilities() const noexcept override { return {}; }
};

void unsupported() {
    Pool pool({.driver = Driver::custom,
               .factory = [](const PoolOptions&) -> std::unique_ptr<Session> {
                   return std::make_unique<NoBatch>();
               }});
    try {
        Reader reader(pool, "SELECT 1");
        check(false);
    } catch (const Error& e) {
        check(e.code == ErrorCode::unsupported);
    }
    check(!pool.stats().checked_out);
}

void sqlite_deadline(Pool& pool) {
    auto c = pool.acquire();
    auto scan = c.prepare("SELECT SUM(i) FROM (WITH RECURSIVE n(i) AS "
                          "(VALUES(1) UNION ALL SELECT i+1 FROM n WHERE i<2000000) SELECT i FROM n)");
    float value[1]{};
    {
        trace::Sample sample;
        trace::Scope scope(sample, trace::Clock::now() + 2ms);
        try {
            scan.read_into({value, 1, 1});
            check(false);
        } catch (const Error& e) {
            check(e.code == ErrorCode::timeout);
        }
    }
    c.prepare("SELECT 42").read_into({value, 1, 1});
    check(value[0] == 42);
}

void read(Pool& pool) {
    {
        auto c = pool.acquire();
        c.query("CREATE TABLE src (k BIGINT, rev INTEGER, a DOUBLE PRECISION, b SMALLINT)");
        c.query("INSERT INTO src VALUES (9007199254740992,7,1.25,-9),"
                "(9007199254740993,7,-2.75,10),(9007199254740994,8,NULL,11)");
    }
    std::array<float, 6> values{-1, -1, -1, -1, -1, -1};
    std::int64_t keys[]{9007199254740992, 7, 9007199254740993, 7};
    std::string_view names[]{"k", "rev", "a", "b"};
    BatchView out{values, 2, 2, 3, keys, names};
    const Bindings args{{"rev", 7}};
    trace::Sample sample;
    {
        trace::Scope scope(sample);
        Reader reader(pool, "SELECT k,rev,a,b FROM src WHERE rev=:rev ORDER BY k");
        fails<PoolTimeout>([&] { pool.acquire(0ms); });
        reader.read_into(out, args);
        reader.read_into(out, args);
        check((values == std::array<float, 6>{1.25f, -9, -1, -2.75f, 10, -1}));
        check(sample[trace::Stage::prepare].calls == 1 && sample[trace::Stage::query].calls == 2);
        check(sample[trace::Stage::decode].calls == 4);
        {
            trace::Sample expired;
            trace::Scope earlier(expired, trace::Clock::now() - 1s);
            try {
                reader.read_into(out, args);
                check(false);
            } catch (const Error& e) {
                check(e.code == ErrorCode::timeout);
            }
            check(!expired[trace::Stage::query].calls);
        }
        fails<std::invalid_argument>([&] { reader.read_into(out); });
        fails<std::invalid_argument>([&] { reader.read_into(out, {{"rev", 7}, {"rev", 8}}); });
        keys[2] = keys[0]; // a 1-tick difference beyond exact FP64 integer range
        fails<Error>([&] { reader.read_into(out, args); });
        ++keys[2];
        names[2] = "b";
        fails<Error>([&] { reader.read_into(out, args); });
        names[2] = "a";
        fails<Error>([&] { reader.read_into(out, {{"rev", 9}}); });
        reader.read_into(out, args);
    }
    check(!pool.stats().checked_out && sample[trace::Stage::reset].calls == 1);
    {
        Reader shifted(pool.acquire(), "SELECT a,b FROM src ORDER BY k");
        fails<Error>([&] { shifted.read_into({values, 1, 2}); });
        fails<Error>([&] { shifted.read_into({values, 3, 2}); }); // late NULL
        fails<Error>([&] { shifted.read_into({values, 2, 1}); });
    }
    fails<std::invalid_argument>([&] { Reader dml(pool, "DELETE FROM src RETURNING k"); });
    {
        auto c = pool.acquire();
        auto bound = c.prepare("SELECT CAST(:v AS INTEGER)");
        bound.bind("v", 42).read_into({values, 1, 1});
        check(values[0] == 42);
        auto s = c.prepare("SELECT a,b FROM src WHERE rev=7 ORDER BY k");
        fails<Error>([&] { s.read_into({values, 3, 2}); });
        s.read_into({values, 2, 2});
        check(values[2] == -2.75f);
        auto tx = c.transaction();
        auto stale = tx.prepare("SELECT 1");
        stale.read_into({values, 1, 1});
        tx.commit();
        fails<std::logic_error>([&] { stale.read_into({values, 1, 1}); });
        auto dml = c.prepare("DELETE FROM src RETURNING k");
        fails<std::invalid_argument>([&] { dml.read_into({values, 3, 1}); });
        check(c.query("SELECT count(*) FROM src").get<int>(0, 0) == 3);
        for (auto sql : {"SELECT CAST(NULL AS INTEGER)", "SELECT '3.14'",
                         "SELECT CAST(1e100 AS DOUBLE PRECISION)"}) {
            auto invalid = c.prepare(sql);
            fails<Error>([&] { invalid.read_into({values, 1, 1}); });
        }
        auto bad_key = c.prepare("SELECT CAST(1 AS DOUBLE PRECISION),2");
        const std::int64_t id[]{1};
        fails<Error>([&] { bad_key.read_into({values, 1, 1, 0, id}); });
        check(c.query("SELECT 1").rows() == 1);
    }
}

void postgres(Pool& pool) {
    float values[5]{};
    const std::int64_t keys[]{INT64_MIN, -15, INT64_MAX, 0, -15};
    {
        Reader r(pool, "SELECT id,CAST(-0.5 AS REAL) FROM unnest(:ids::bigint[]) "
                       "WITH ORDINALITY t(id,ord) ORDER BY ord");
        r.read_into({values, 5, 1, 0, keys}, {{"ids", pg_int8_array(keys)}});
        for (float v : values)
            check(v == -0.5f);
    }
    {
        auto c = pool.acquire();
        // All binary widths, mixed key types, signed limits and a padded
        // destination. Odd field lengths can misalign subsequent values.
        const std::int64_t ids[]{-32768, INT32_MAX, INT64_MIN, 32767, INT32_MIN, INT64_MAX};
        auto mixed = c.prepare(
            "SELECT * FROM (VALUES "
            "('-32768'::int2,2147483647::int4,'-9223372036854775808'::int8,"
            "'-0'::real,-7.125::float8,-123::int2,42::int4,-1234567890123::int8),"
            "(32767::int2,'-2147483648'::int4,9223372036854775807::int8,"
            "0.5::real,0.25::float8,99::int2,-9::int4,1234567890123::int8)"
            ") src ORDER BY 1");
        std::array<float, 14> padded{};
        padded.fill(79);
        mixed.read_into({padded, 2, 5, 7, ids});
        check(padded[0] == 0 && std::signbit(padded[0]) && padded[1] == -7.125f);
        check(padded[2] == -123 && padded[3] == 42 && padded[4] == float(-1234567890123LL));
        check(padded[7] == .5f && padded[8] == .25f && padded[9] == 99 && padded[10] == -9);
        check(padded[11] == float(1234567890123LL));
        for (int i : {5, 6, 12, 13}) check(padded[i] == 79);
        auto empty = c.prepare("SELECT cardinality(:ids::bigint[])");
        empty.read_into({values, 1, 1}, {{"ids", pg_int8_array({})}});
        check(values[0] == 0);
        for (auto sql : {"SELECT 'NaN'::real", "SELECT 'Infinity'::float8", "SELECT 1::numeric",
                         "SELECT NULL::int2", "SELECT NULL::int4", "SELECT NULL::int8",
                         "SELECT NULL::real", "SELECT NULL::float8", "SELECT 1e80::float8",
                         "SELECT 10/(3-i) FROM generate_series(1,3) i"}) {
            auto invalid = c.prepare(sql);
            fails<Error>([&] { invalid.read_into({values, 1, 1}); });
            check(c.query("SELECT 1").rows() == 1);
        }
    }
    {
        Reader slow(pool, "SELECT 1 FROM pg_sleep(0.15)");
        trace::Sample sample;
        trace::Scope scope(sample, trace::Clock::now() + 20ms);
        try {
            slow.read_into({values, 1, 1});
            check(false);
        } catch (const Error& e) {
            check(e.code == ErrorCode::timeout);
        }
    }
    check(pool.stats().idle == 0);
    check(pool.acquire().query("SELECT 1").rows() == 1);
}
} // namespace

int main(int argc, char** argv) {
    shape();
    unsupported();
    if (argc == 2) {
        Pool pool(fixture::pg_options(argv[1]));
        read(pool);
        postgres(pool);
    } else {
        Pool pool({.driver = Driver::sqlite, .database = ":memory:"});
        read(pool);
        sqlite_deadline(pool);
    }
}
