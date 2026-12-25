#include <axon/db.hpp>

#include <future>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
void require(bool passed) {
    if (!passed) throw std::runtime_error("PostgreSQL test assertion failed");
}

template<class Expected, class F> void fails(F&& action) {
    try { action(); }
    catch (const Expected&) { return; }
    throw std::runtime_error("expected failure was not raised");
}
}  // namespace

int main(int argc, char** argv) {
    using namespace axon::db;
    using namespace std::chrono_literals;
    static_assert(!std::is_copy_constructible_v<Connection>);
    static_assert(!std::is_copy_constructible_v<Transaction>);
    require(argc == 2);
    const auto dsn = "host=" + std::string(argv[1]) + " port=55439 dbname=postgres";
    fails<std::invalid_argument>([&]{ Pool invalid(dsn, 0); });
    Pool bad(dsn + " dbname=absent password=do-not-log-this", 1);
    try {
        bad.acquire();
        throw std::logic_error("invalid connection succeeded");
    } catch (const Error& e) {
        require(std::string_view(e.what()).find("do-not-log-this") == std::string_view::npos);
    }
    require(!bad.stats().checked_out && !bad.stats().idle);

    Pool pool(dsn, 1);
    std::optional<Result> saved;
    std::optional<std::string> backend;
    const std::string text = "'; DROP TABLE events; --";
    {
        auto c = pool.acquire();
        backend = c.query("SELECT pg_backend_pid()").get(0,0);
        require(c.query("SELECT inet_server_addr()").get(0,0) == std::nullopt);
        c.query("CREATE TABLE events (payload text unique)");
        c.query("CREATE TEMP TABLE session_only (n int)");
        fails<PoolTimeout>([&]{ pool.acquire(15ms); });
        fails<std::invalid_argument>([&]{ c.query("SELECT $1::text", {std::string("a\0b", 3)}); });
        {
            auto tx = c.transaction();
            fails<std::logic_error>([&]{ c.transaction(); });
            fails<std::logic_error>([&]{ c.query("SELECT 1"); });
            tx.query("INSERT INTO events VALUES ('discarded')");
        }
        require(c.query("SELECT COUNT(*) FROM events").get(0,0) == "0");
        {
            auto tx = c.transaction();
            require(tx.query("INSERT INTO events VALUES ($1)", {text}).affected() == 1);
            tx.commit();
            fails<std::logic_error>([&]{ tx.commit(); });
        }
        {
            auto tx = c.transaction();
            try {
                tx.query("INSERT INTO events VALUES ($1)", {text});
                throw std::logic_error("unique constraint unexpectedly succeeded");
            } catch (const Error& error) {
                require(error.sqlstate == "23505");
            }
            fails<Error>([&]{ tx.commit(); });
            tx.rollback();
        }
        saved = c.query("SELECT payload, $1::text, '' FROM events", {std::nullopt});
        require(saved->rows() == 1 && saved->columns() == 3);
    }
    require(saved->get(0,0) == text && !saved->get(0,1) && saved->get(0,2) == "");
    fails<std::out_of_range>([&]{ saved->get(1,0); });
    require(pool.stats().timeouts == 1 && pool.stats().idle == 1);
    {
        auto c = pool.acquire();
        auto state = c.query("SELECT pg_backend_pid(),to_regclass('session_only')");
        require(state.get(0,0) == backend && !state.get(0,1));
    }
    {
        // The temporary Connection goes away first. The transaction must
        // still own the only slot until it rolls back.
        auto tx = pool.acquire().transaction();
        tx.query("DELETE FROM events");
        auto waiter = std::async(std::launch::async, [&] {
            return pool.acquire(2s).query("SELECT COUNT(*) FROM events").get(0,0);
        });
        require(waiter.wait_for(20ms) == std::future_status::timeout);
        tx.rollback();
        require(waiter.get() == "1");
    }
    {
        auto c = pool.acquire();
        // A broken session must be discarded, never reconnected mid-query.
        fails<Error>([&] { c.query("SELECT pg_terminate_backend(pg_backend_pid())"); });
    }
    require(pool.stats().idle == 0 && pool.stats().checked_out == 0);
    require(pool.acquire().query("SELECT pg_backend_pid()").get(0,0) != backend);
}
