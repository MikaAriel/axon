#include "../tools/db_pg_fixture.hpp"
#include <axon/db/receipt.hpp>
#include <axon/db/trace.hpp>

#include <array>
#include <cstdlib>
#include <filesystem>
#include <source_location>

using namespace axon::db;
using enum axon::db::ReceiptState;
using namespace std::chrono_literals;

namespace {
void check(bool ok, std::source_location loc = std::source_location::current()) {
    if (!ok) throw std::runtime_error("receipt check failed at " + std::to_string(loc.line()));
}
template <class Exception, class F> void fails(F&& f) {
    try {
        f();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("expected receipt failure");
}

const ResultRecord a{"a':id; --", "input/v1", {std::byte{0}, std::byte{255}, std::byte{42}}};
const ResultRecord b{"b", "input/v2", {}};
const ResultRecord c{"c", "input/v3", {std::byte{7}}};

// Discard the reply after the simulated server has performed the operation.
// A fresh session may only inspect state. No hidden write retries.
struct LostReply final : Session {
    inline static int opened{}, inserts{}, acks{};
    LostReply() { ++opened; }
    Result query(std::string_view sql, std::span<const Value> args) override {
        if (sql.starts_with("SELECT")) {
            check(args.size() == 1 && std::get<std::string>(args[0]) == a.request_id);
            if (!inserts) return Result(3, {});
            return Result(3, {a.snapshot, a.payload, acks});
        }
        check(args.size() == 3);
        if (sql.starts_with("INSERT")) ++inserts;
        else if (sql.starts_with("UPDATE")) ++acks;
        else check(false);
        throw Error("reply lost", {}, ErrorCode::unknown);
    }
    void begin() override { check(false); }
    void commit() override { check(false); }
    void rollback() override { check(false); }
    bool reset() noexcept override { return true; }
    Capabilities capabilities() const noexcept override { return {}; }
};
void lost_reply() {
    Pool pool({.driver = Driver::custom, .factory = [](const PoolOptions&) -> std::unique_ptr<Session> {
                   return std::make_unique<LostReply>();
               }});
    fails<Error>([&] { ReceiptStore::create_schema(pool); });
    ReceiptStore store(pool);
    check(store.reconcile(a) == missing);
    check(store.record(a) == unknown);
    check(pool.stats().checked_out == 0 && pool.stats().idle == 0);
    check(store.reconcile(a) == committed && LostReply::opened == 2);
    check(store.acknowledge(a) == unknown);
    check(store.reconcile(a) == consumed && LostReply::opened == 3);
    check(LostReply::inserts == 1 && LostReply::acks == 1);
}

void interrupted_pipeline(Pool& pool) {
    auto blocker = pool.acquire();
    if (blocker.capabilities().batch != Support::native) return;
    auto lock = blocker.transaction();
    lock.execute("UPDATE axon_result_receipts_v1 SET consumed=consumed WHERE request_id='b'");
    {
        auto worker = pool.acquire();
        auto stmt = worker.prepare(
            "UPDATE axon_result_receipts_v1 SET consumed=1 WHERE request_id=:id");
        const std::array<Row, 2> rows{Row{b.request_id}, Row{c.request_id}};
        trace::Sample expired;
        {
            trace::Scope scope(expired, trace::Clock::now() - 1s);
            try {
                stmt.execute_batch(rows);
                check(false);
            } catch (const Error& e) {
                check(e.code == ErrorCode::timeout);
            }
        }
        check(expired.pipeline_syncs == 0 && expired[trace::Stage::rollback].calls == 1);
        check(worker.query("SELECT 1").rows() == 1);
        // A separate transaction holds the row lock past the real deadline.
        trace::Sample waiting;
        {
            trace::Scope scope(waiting, trace::Clock::now() + 150ms);
            try {
                stmt.execute_batch(rows);
                check(false);
            } catch (const Error& e) {
                check(e.code == ErrorCode::unknown);
            }
        }
        check(waiting.pipeline_syncs == 1);
        fails<Error>([&] { worker.query("SELECT 1"); });
    }
    check(pool.stats().checked_out == 1 && pool.stats().idle == 0);
    lock.rollback();
    auto fresh = pool.acquire();
    check(fresh.query("SELECT SUM(consumed) FROM axon_result_receipts_v1").get<int>(0, 0) == 1);
}

void recovery(const PoolOptions& options) {
    auto other_snapshot = a;
    other_snapshot.snapshot += "/different";
    auto other_output = a;
    other_output.payload[1] = std::byte{0};
    {
        Pool pool(options);
        ReceiptStore::create_schema(pool);
        fails<Error>([&] { ReceiptStore::create_schema(pool); });
        ReceiptStore writer(pool);
        check(!writer.lookup(a.request_id));
        check(writer.acknowledge(a) == missing);
        check(writer.record(a) == committed);
        check(writer.record(a) == committed);
        check(writer.reconcile(a) == committed);
        check(writer.record(other_snapshot) == conflict);
        check(writer.record(other_output) == conflict);
        check(writer.acknowledge(other_output) == conflict);
        check(writer.acknowledge(other_snapshot) == conflict);
        check(writer.lookup(a.request_id) == a);

        check(writer.record_batch(std::array{b, c, other_output}) == conflict);
        check(!writer.lookup(b.request_id) && !writer.lookup(c.request_id));
        check(writer.record_batch(std::array{b, c, a}) == committed);
        check(writer.record_batch(std::array{a, a, c}) == committed);
        check(writer.reconcile(b) == committed);
        check(writer.lookup(b.request_id) == b);
        check(writer.acknowledge(a) == consumed);
        check(writer.acknowledge(a) == consumed);
        check(writer.record(a) == consumed);
        check(writer.record_batch(std::array{a, b, c}) == committed);
        check(writer.reconcile(a) == consumed);
        check(writer.reconcile(other_output) == conflict);
        check(writer.reconcile(other_snapshot) == conflict);
        check(writer.record(other_output) == conflict);
        check(pool.stats().checked_out == 1);

        if (options.driver == Driver::sqlite) {
            auto tx = pool.acquire(0ms).transaction();
            tx.execute("UPDATE axon_result_receipts_v1 SET consumed=1 WHERE request_id='b'");
            try {
                (void)writer.acknowledge(b);
                check(false);
            } catch (const Error& e) {
                check(e.code == ErrorCode::busy);
            }
            tx.rollback();
            check(writer.reconcile(b) == committed);
        }
    }
    {
        // Reopen even the physical connections. A committed row with a lost
        // reply remains recoverable and a consumed row stays consumed.
        Pool pool(options);
        if (options.driver == Driver::postgresql) interrupted_pipeline(pool);
        ReceiptStore restarted(pool);
        check(restarted.reconcile(a) == consumed);
        check(restarted.reconcile(b) == committed);
        check(restarted.lookup(c.request_id) == c);
        check(restarted.acknowledge(c) == consumed);
        auto count = pool.acquire().query("SELECT COUNT(*),SUM(consumed) FROM axon_result_receipts_v1");
        check(count.get<int>(0, 0) == 3 && count.get<int>(0, 1) == 2);
    }
    {
        Pool pool(options);
        fails<std::invalid_argument>([&] { ReceiptStore invalid(pool, {.rows = 0}); });
        ReceiptStore bounded(pool, {.rows = 2, .bytes = 16});
        fails<std::invalid_argument>([&] { (void)bounded.record_batch({}); });
        fails<std::invalid_argument>([&] { (void)bounded.record_batch(std::array{b, b, b}); });
        fails<std::invalid_argument>([&] { (void)bounded.record({"", "v", {}}); });
        fails<std::invalid_argument>([&] { (void)bounded.record({"k", "", {}}); });
        fails<std::invalid_argument>([&] { (void)bounded.lookup(std::string(257, 'x')); });
        fails<std::invalid_argument>([&] { (void)bounded.record({std::string("k\0", 2), "v", {}}); });
        fails<std::invalid_argument>([&] { (void)bounded.record({"k", std::string("v\0", 2), {}}); });
        fails<std::length_error>([&] { (void)bounded.record({"k", "v", Blob(15)}); });
        fails<std::length_error>([&] { (void)bounded.record_batch(std::array{b, b}); });
        check(bounded.record({"k", "v", Blob(14)}) == committed);
    }
}
} // namespace

int main(int argc, char** argv) {
    lost_reply();
    if (argc == 2) {
        auto options = fixture::pg_options(argv[1]);
        options.capacity = 2;
        options.pipeline_rows = 2;
        recovery(options);
    } else {
        check(argc == 1);
        char path[] = "/tmp/axon-recovery-XXXXXXXX";
        check(mkdtemp(path));
        struct Cleanup {
            const char* path;
            ~Cleanup() { std::filesystem::remove_all(path); }
        } cleanup{path};
        recovery({.driver = Driver::sqlite,
                  .database = std::string(path) + "/receipts.db",
                  .capacity = 2,
                  .busy_timeout = 0ms,
                  .sqlite_wal = true});
    }
}
