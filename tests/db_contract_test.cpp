#include <axon/db/array.hpp>
#include <axon/db/worker.hpp>

#include <atomic>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <semaphore>
#include <source_location>

using namespace axon::db;
using namespace std::chrono_literals;
namespace {
thread_local bool counting = false;
thread_local unsigned allocations = 0;
void check(bool ok, std::source_location loc = std::source_location::current()) {
    if (!ok) throw std::runtime_error("database contract failed at " + std::to_string(loc.line()));
}
template <class E, class F> void fails(F f) {
    try {
        f();
    } catch (const E&) {
        return;
    }
    throw std::runtime_error("expected rejection");
}
struct Item {
    int id;
    double value;
};
void worker(Pool pool) {
    auto budget = std::make_shared<axon::memory::MemoryBudget>(128 * 1024);
    {
        std::binary_semaphore start{0}, release{0};
        Worker<Item> service(pool, "INSERT INTO measured VALUES (:id,:v)",
                             [&](Item item) -> Row {
                                 if (item.id == 90 && item.value == 1.25) {
                                     start.release();
                                     release.acquire();
                                 }
                                 return {item.id, item.value};
                             },
                             {.slots = 2, .budget = budget});
        check(service.reserved_bytes() > 0);
        fails<PoolTimeout>([&] { pool.acquire(0ms); });
        auto take = [&] {
            for (;;) {
                auto r = service.try_take();
                if (r) return *r;
                check(r.error() == axon::status::busy);
                std::this_thread::yield();
            }
        };
        auto ctx = axon::context::for_timeout(5s);
        auto one = service.try_submit(ctx, {90, 1.25});
        check(one.has_value());
        start.acquire();
        counting = true;
        auto two = service.try_submit(ctx, {91, 2.25});
        check(two && service.cancel(*two));
        auto three = service.try_submit(ctx, {92, 3.25});
        check(!three && three.error().reason == axon::status::busy);
        release.release();
        auto a = take(), b = take();
        check(a.ticket == *one && a.outcome && a.outcome->state == WriteState::committed);
        check(b.ticket == *two && !b.outcome && b.outcome.error().reason == axon::status::cancelled);
        check(service.try_submit(ctx, {90, 1}).has_value());
        auto err = take();
        check(err.outcome && err.outcome->state == WriteState::rejected &&
              err.outcome->error == ErrorCode::constraint);
        check(service.try_submit(ctx, {93, 3}).has_value());
        check(service.close().has_value());
        check(take().outcome->state == WriteState::committed);
        check(service.try_take().error() == axon::status::closed);
        counting = false;
        check(!allocations);
    }
    check(!budget->stats().reserved_bytes && !pool.stats().checked_out);
    check(pool.acquire().query("SELECT COUNT(*) FROM measured WHERE id>=90").get<int>(0, 0) == 2);
}

void run(PoolOptions options) {
    const bool pg = options.driver == Driver::postgresql;
    Pool pool(options);
    std::optional<Result> saved;
    {
        auto c = pool.acquire();
        check(c.capabilities().streaming == Support::native);
        c.query("CREATE TABLE measured(id INTEGER PRIMARY KEY, v DOUBLE PRECISION)");
        c.query(pg ? "CREATE TABLE payloads(label TEXT, data BYTEA)"
                   : "CREATE TABLE payloads(label TEXT, data BLOB)");
        const Blob bytes{std::byte{0}, std::byte{255}, std::byte{42}};
        const std::string quote = "a':id; --";
        auto text = c.prepare("INSERT INTO payloads VALUES (:label,:data)");
        text.bind("label", quote).bind("data", bytes).execute();
        saved = c.query("SELECT label,data FROM payloads");
        check(saved->get(0, 0) == quote && saved->get<Blob>(0, 1) == bytes);
        text.execute({{"label", std::monostate{}}, {"data", Blob{}}});
        auto empty = c.query("SELECT label,data FROM payloads WHERE label IS NULL");
        check(!empty.get(0, 0) && empty.get<Blob>(0, 1).empty());
        auto args = Bindings{{"x", 7}};
        auto r = c.execute("SELECT CAST(:x AS INTEGER)+CAST(:x AS INTEGER), ':x;' /* :y */ -- :z", args);
        check(r.get<int>(0, 0) == 14 && r.get(0, 1) == ":x;");
        if (pg) check(c.execute("SELECT :x::int, $q$:unbound$q$", args).get(0, 1) == ":unbound");
        fails<std::invalid_argument>([&] { c.execute("SELECT :x"); });
        fails<std::invalid_argument>([&] { c.execute("SELECT :x", {{"x", 1}, {"x", 2}}); });
        fails<std::invalid_argument>([&] { c.query("SELECT 1; DELETE FROM measured"); });
        fails<std::invalid_argument>([&] { c.query("/* */ COMMIT"); });
        fails<std::invalid_argument>([&] { c.cursor("INSERT INTO measured VALUES (21,7)"); });
        if (pg)
            fails<std::invalid_argument>([&] { c.query("COPY measured TO STDOUT"); });
        else {
            auto tx = c.transaction();
            tx.query("INSERT INTO measured VALUES (40,10)");
            fails<std::invalid_argument>([&] { tx.query("--\rSELECT 1\nCOMMIT"); });
            tx.rollback();
        }
        auto stmt = c.prepare("INSERT INTO measured VALUES (:id,:v)");
        std::vector<Row> rows{{1, 1.25}, {2, 2.5}, {3, 3.75}, {4, std::monostate{}}};
        check(stmt.execute_batch(rows) == 4);
        const std::vector<Row> bad{{5, 1.25}, {6, 4.5}, {2, 0}, {8, 2}};
        try {
            stmt.execute_batch(bad);
            check(false);
        } catch (const Error& e) {
            check(e.code == ErrorCode::constraint);
        }
        check(c.query("SELECT COUNT(*) FROM measured").get<int>(0, 0) == 4);
        std::optional<Statement> stale;
        {
            auto tx = c.transaction();
            stale.emplace(tx.prepare("INSERT INTO measured VALUES (:id,:v)"));
            fails<Error>([&] { stale->execute_batch(bad); });
            fails<Error>([&] { tx.commit(); });
            tx.rollback();
        }
        {
            auto tx = c.transaction();
            fails<std::logic_error>([&] { stale->execute({{"id", 8}, {"v", 2}}); });
        }
        auto cur = c.cursor("SELECT id,v FROM measured ORDER BY id");
        fails<std::logic_error>([&] { c.query("SELECT 1"); });
        double data[4]{};
        std::uint8_t valid[4]{};
        auto tiny = cur.query_into(std::span(data, 1), 2);
        check(!tiny.rows && tiny.more && tiny.required_columns == 2);
        auto first = cur.query_into(data, 2);
        check(first.rows == 2 && first.more && data[1] == 1.25 && data[3] == 2.5);
        auto last = cur.query_into(data, 2, valid);
        check(last.rows == 2 && !last.more && data[0] == 3 && valid[2] && !valid[3]);
        auto early = c.cursor("SELECT id FROM measured");
        Row row;
        check(early.next(row));
        early.close();
        check(c.query("SELECT 1").get<int>(0, 0) == 1);
        if (pg) {
            auto late = c.cursor("SELECT 10/(3-i) FROM generate_series(1,3) i");
            check(late.next(row));
            check(late.next(row));
            fails<Error>([&] { late.next(row); });
            check(c.query("SELECT 42").get<int>(0, 0) == 42);
        } else {
            fails<Error>([&] { c.query("PRAGMA foreign_keys=OFF"); });
            fails<Error>([&] { c.query("CREATE TEMP TABLE leaked(id INT)"); });
        }
        axon::Runtime rt({.optimization = axon::Optimization::manual, .backend = axon::Parallel::serial});
        rt.initialize();
        axon::ArrayContext arrays(rt, {.device = axon::ArrayOptions::cpu});
        axon::memory::Pool blocks({{64, 1, 1}});
        auto nums = c.cursor("SELECT id,v FROM measured WHERE v IS NOT NULL ORDER BY id");
        {
            auto batch = query_array(nums, arrays, blocks, 2, 2);
            check(batch && batch->more && batch->data.descriptor().rows == 2);
            auto hold = batch->data.try_read();
            batch->data = {}; // release array while read lease owns the pooled storage
            check(hold && hold.bytes().size() == 32);
            check(query_array(nums, arrays, blocks, 2, 2).error() == axon::status::busy);
        }
        auto tail = query_array(nums, arrays, blocks, 2, 2);
        check(tail && !tail->more && tail->data.descriptor().rows == 1);
    }
    check(saved->get<Blob>(0, 1).size() == 3 && pool.stats().idle == 1);
    if (!pg) check(pool.acquire().query("SELECT last_insert_rowid()").get<int>(0,0)==0);
    {
        auto tx = pool.acquire().transaction();
        auto invalid = tx.prepare("SELECT 1");
        tx.commit();
        fails<std::logic_error>([&] { invalid.execute(); });
        check(pool.acquire(0ms).query("SELECT 1").rows() == 1);
    }
    worker(pool);
    check(pool.acquire().query("SELECT COUNT(*) FROM measured").get<int>(0, 0) == 6);
}
} // namespace
void* operator new(std::size_t bytes) {
    if (counting) ++allocations;
    if (auto* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept {
    std::free(p);
}
void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

int main(int argc, char** argv) try {
    if (argc == 2) {
        run({.driver = Driver::postgresql,
             .dsn = "host=" + std::string(argv[1]) + " port=55439 dbname=postgres",
             .pipeline_rows = 2});
    } else {
        fails<std::invalid_argument>(
            [] { Pool p({.driver = Driver::sqlite, .database = ":memory:", .capacity = 2}); });
        fails<std::invalid_argument>(
            [] { Pool p({.driver = Driver::sqlite, .database = "file:x?mode=memory"}); });
        run({.driver = Driver::sqlite, .database = ":memory:"});
        char path[] = "/tmp/axon-contract-XXXXXXXX";
        check(mkdtemp(path));
        struct Cleanup {
            const char* path;
            ~Cleanup() { std::filesystem::remove_all(path); }
        } cleanup{path};
        PoolOptions o{.driver = Driver::sqlite,
                      .database = std::string(path) + "/events.db",
                      .capacity = 2,
                      .busy_timeout = 0ms,
                      .sqlite_wal = true};
        Pool p(o);
        auto first = p.acquire(), second = p.acquire();
        first.query("CREATE TABLE t(x INTEGER)");
        auto tx = first.transaction();
        tx.query("INSERT INTO t VALUES (1)");
        try {
            second.query("INSERT INTO t VALUES (2)");
            check(false);
        } catch (const Error& e) {
            check(e.code == ErrorCode::busy);
        }
        tx.rollback();
        second.query("INSERT INTO t VALUES (3)");
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
