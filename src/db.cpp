#include <axon/db.hpp>
#include <axon/db/trace.hpp>
#include "db/decode.hpp"
#include "db/sql.hpp"

#include <condition_variable>
#include <mutex>

namespace axon::db {
namespace {
using Handle = std::unique_ptr<Session>;
}
#ifdef AXON_WITH_POSTGRESQL
Handle open_postgresql(const PoolOptions&);
#endif
#ifdef AXON_WITH_SQLITE
Handle open_sqlite(const PoolOptions&);
#endif
#ifdef AXON_WITH_MYSQL
Handle open_mysql(const PoolOptions&);
#endif
#ifdef AXON_WITH_DUCKDB
Handle open_duckdb(const PoolOptions&);
#endif
#ifdef AXON_WITH_ODBC
Handle open_odbc(const PoolOptions&);
#endif
#ifdef AXON_WITH_ADBC
Handle open_adbc(const PoolOptions&);
#endif
namespace {
SessionFactory factory_for(Driver d) noexcept {
    switch (d) {
#ifdef AXON_WITH_POSTGRESQL
    case Driver::postgresql:
        return open_postgresql;
#endif
#ifdef AXON_WITH_SQLITE
    case Driver::sqlite:
        return open_sqlite;
#endif
#ifdef AXON_WITH_MYSQL
    case Driver::mysql:
    case Driver::mariadb:
        return open_mysql;
#endif
#ifdef AXON_WITH_DUCKDB
    case Driver::duckdb:
        return open_duckdb;
#endif
#ifdef AXON_WITH_ODBC
    case Driver::odbc:
        return open_odbc;
#endif
#ifdef AXON_WITH_ADBC
    case Driver::adbc:
        return open_adbc;
#endif
    default:
        return nullptr;
    }
}
} // namespace
bool available(Driver d) noexcept {
    return d == Driver::custom || factory_for(d);
}

namespace detail {
struct State {
    PoolOptions options;
    SessionFactory factory;
    std::mutex mutex;
    std::condition_variable ready;
    PoolStats counters;
    std::vector<Handle> idle;
    bool memory{}, lost{};
    explicit State(PoolOptions o)
        : options(std::move(o)),
          factory(options.driver == Driver::custom ? options.factory : factory_for(options.driver)) {
        if (!factory) throw Error("database driver unavailable", {}, ErrorCode::unsupported);
        for (const auto* value : {&options.dsn, &options.database, &options.host, &options.user,
                                  &options.password, &options.socket, &options.library})
            if (value->contains('\0')) throw std::invalid_argument("embedded NUL in database options");
        if (!options.capacity || options.busy_timeout.count() < 0 ||
            options.busy_timeout.count() > INT32_MAX ||
            (options.driver == Driver::postgresql && options.dsn.empty()) ||
            (options.driver == Driver::sqlite &&
             (options.database.empty() || options.database.starts_with("file:"))))
            throw std::invalid_argument("invalid database options");
        memory = (options.driver == Driver::sqlite || options.driver == Driver::duckdb) &&
                 options.database == ":memory:";
        if (memory && (options.capacity != 1 || options.sqlite_wal))
            throw std::invalid_argument("memory database requires one persistent connection");
        counters.capacity = options.capacity;
        idle.reserve(options.capacity);
    }
};

struct Lease {
    std::shared_ptr<State> pool;
    Handle conn;
    bool reserved{}, transaction{}, failed{}, poisoned{};
    // Prepared handles refer back to this session. Invalidate them before
    // letting the next checkout use a completed transaction's connection.
    std::vector<StatementData*> scoped;
    void invalidate() noexcept;
    std::weak_ptr<CursorData> cursor;
    explicit Lease(std::shared_ptr<State> p) : pool(std::move(p)) {}
    ~Lease() {
        if (!reserved) return;
        bool lost = poisoned;
        if (conn && !lost) {
            trace::Timer timer(trace::Stage::reset);
            lost = !conn->reset();
        }
        if (lost) conn.reset();
        {
            std::lock_guard lock(pool->mutex);
            if (lost && pool->memory) pool->lost = true;
            if (conn) pool->idle.push_back(std::move(conn));
            --pool->counters.checked_out;
        }
        if (lost && pool->memory)
            pool->ready.notify_all();
        else
            pool->ready.notify_one();
    }
    void check(bool tx) const {
        if (poisoned) throw Error("database session unusable", {}, ErrorCode::connection);
        if (transaction != tx || !cursor.expired()) throw std::logic_error("database session is busy");
        if (failed) throw Error("transaction requires rollback");
    }
    template <class F> auto run(F&& f) {
        try {
            return f();
        } catch (const Error& e) {
            if (transaction) failed = true;
            if (e.code == ErrorCode::unknown || e.code == ErrorCode::connection) poisoned = true;
            throw;
        } catch (...) {
            if (transaction) failed = true;
            throw;
        }
    }
    void begin() {
        check(false);
        trace::Timer timer(trace::Stage::begin);
        run([&] { conn->begin(); });
        transaction = true;
    }
    void commit() {
        check(true);
        trace::Timer timer(trace::Stage::commit);
        run([&] { conn->commit(); });
        transaction = false;
        invalidate();
    }
    void rollback();
    void abandon() noexcept {
        try {
            rollback();
        } catch (...) {
            poisoned = true;
        }
    }
    Sql sql(std::string_view s, bool named = true) const { return parse(s, pool->options.driver, named); }
};

static Lease& checked(const std::shared_ptr<Lease>& lease, bool tx) {
    if (!lease) throw std::logic_error("inactive database handle");
    lease->check(tx);
    return *lease;
}

struct CursorData {
    std::shared_ptr<Lease> lease;
    std::unique_ptr<RowStream> stream;
    Row pending;
    bool buffered{};
    void close() noexcept {
        stream.reset();
        if (lease) lease->cursor.reset();
        lease.reset();
    }
    ~CursorData() { close(); }
    bool fetch() {
        if (!stream) return false;
        if (buffered) return true;
        try {
            trace::Timer timer(trace::Stage::decode);
            buffered = lease->run([&] { return stream->next(pending); });
        } catch (...) {
            close();
            throw;
        }
        if (!buffered) close();
        return buffered;
    }
};
void Lease::rollback() {
    if (auto active = cursor.lock()) active->close();
    failed = transaction = false;
    invalidate();
    if (poisoned) throw Error("cannot confirm rollback", {}, ErrorCode::unknown);
    try {
        trace::Timer timer(trace::Stage::rollback);
        conn->rollback();
    } catch (...) {
        poisoned = true;
        throw;
    }
}
static auto open_cursor(const std::shared_ptr<Lease>& owner, bool tx, std::string_view sql,
                        const Bindings& args) {
    auto& lease = checked(owner, tx);
    auto parsed = lease.sql(sql);
    if (parsed.verb != "SELECT" && parsed.verb != "VALUES")
        throw std::invalid_argument("cursor requires SELECT or VALUES");
    auto values = parsed.resolve(args);
    auto data = std::make_shared<CursorData>();
    data->lease = owner;
    data->stream = lease.run([&] {
        trace::Timer timer(trace::Stage::query);
        auto stream = lease.conn->stream(parsed.text, values);
        if (!stream) throw Error("driver has no cursor", {}, ErrorCode::unsupported);
        return stream;
    });
    lease.cursor = data;
    return data;
}

struct StatementData {
    std::shared_ptr<Lease> lease;
    bool tx;
    Sql sql;
    Bindings args;
    std::unique_ptr<Prepared> prepared;
    StatementData(std::shared_ptr<Lease> l, bool t, std::string_view s)
        : lease(std::move(l)), tx(t), sql(checked(lease, tx).sql(s)), prepared(lease->run([&] {
              trace::Timer timer(trace::Stage::prepare);
              auto stmt = lease->conn->prepare(sql.text);
              if (!stmt) throw Error("driver cannot prepare statement", {}, ErrorCode::unsupported);
              return stmt;
          })) {
        if (tx) lease->scoped.push_back(this);
    }
    ~StatementData() {
        if (tx && lease) std::erase(lease->scoped, this);
    }
    void check() const { checked(lease, tx); }
};
void Lease::invalidate() noexcept {
    for (auto* s : scoped) {
        s->prepared.reset();
        s->lease.reset();
    }
    scoped.clear();
}

static Result execute(const std::shared_ptr<Lease>& owner, bool tx, std::string_view sql,
                      const Bindings& bindings) {
    auto& lease = checked(owner, tx);
    auto parsed = lease.sql(sql);
    auto args = parsed.resolve(bindings);
    trace::Timer timer(trace::Stage::query);
    return lease.run([&] { return lease.conn->query(parsed.text, args); });
}

static Result query(const std::shared_ptr<Lease>& owner, bool tx, std::string_view sql,
                    const Params& params) {
    auto& lease = checked(owner, tx);
    auto parsed = lease.sql(sql, false);
    Row args;
    args.reserve(params.size());
    for (const auto& s : params)
        args.emplace_back(s ? Value{*s} : Value{});
    trace::Timer timer(trace::Stage::query);
    return lease.run([&] { return lease.conn->query(parsed.text, args); });
}
} // namespace detail

Pool::Pool(std::string dsn, std::size_t capacity)
    : Pool(PoolOptions{.dsn = std::move(dsn), .capacity = capacity}) {}
Pool::Pool(PoolOptions options) : state_(std::make_shared<detail::State>(std::move(options))) {}
Pool Pool::sqlite(std::string database, std::size_t capacity) {
    return Pool(PoolOptions{.driver = Driver::sqlite, .database = std::move(database), .capacity = capacity});
}
Pool Pool::postgresql(std::string dsn, std::size_t capacity) {
    return Pool(std::move(dsn), capacity);
}
Result Pool::execute(std::string_view sql, const Bindings& values) const {
    return acquire().execute(sql, values);
}
std::uint64_t Pool::execute_batch(std::string_view sql, std::span<const Row> rows) const {
    return acquire().prepare(sql).execute_batch(rows);
}
Transaction Pool::transaction() const {
    return acquire().transaction();
}
Driver Pool::driver() const noexcept {
    return state_->options.driver;
}

Connection Pool::acquire(std::chrono::milliseconds wait) const {
    if (wait.count() < 0) throw std::invalid_argument("negative database pool timeout");
    auto lease = std::make_shared<detail::Lease>(state_);
    auto& state = *state_;
    {
        trace::Timer timer(trace::Stage::pool_wait);
        std::unique_lock lock(state.mutex);
        if (!state.ready.wait_for(lock, wait,
                                  [&] { return state.counters.checked_out < state.counters.capacity; })) {
            ++state.counters.timeouts;
            throw PoolTimeout();
        }
        if (state.lost) throw Error("in-memory database lost", {}, ErrorCode::connection);
        ++state.counters.checked_out;
        lease->reserved = true;
        if (!state.idle.empty()) {
            lease->conn = std::move(state.idle.back());
            state.idle.pop_back();
        }
    }
    if (!lease->conn) {
        trace::Timer timer(trace::Stage::connect);
        lease->conn = state.factory(state.options);
    }
    if (!lease->conn) throw Error("database connection failed", {}, ErrorCode::connection);
    {
        std::lock_guard lock(state.mutex);
        ++state.counters.acquisitions;
    }
    return Connection(std::move(lease));
}

PoolStats Pool::stats() const {
    std::lock_guard lock(state_->mutex);
    auto out = state_->counters;
    out.idle = state_->idle.size();
    return out;
}

Capabilities Connection::capabilities() const {
    return detail::checked(lease_, false).conn->capabilities();
}
Result Connection::query(std::string_view s, const Params& p) {
    return detail::query(lease_, false, s, p);
}
Result Connection::execute(std::string_view s, const Bindings& p) {
    return detail::execute(lease_, false, s, p);
}
Statement Connection::prepare(std::string_view s) {
    return Statement(lease_, false, s);
}
Cursor Connection::cursor(std::string_view s, const Bindings& p) {
    return Cursor(detail::open_cursor(lease_, false, s, p));
}
Transaction Connection::transaction() {
    return Transaction(lease_);
}
Transaction::Transaction(std::shared_ptr<detail::Lease> l) : lease_(std::move(l)) {
    detail::checked(lease_, false).begin();
}
Transaction::~Transaction() {
    if (lease_) lease_->abandon();
}
Result Transaction::query(std::string_view s, const Params& p) {
    return detail::query(lease_, true, s, p);
}
Result Transaction::execute(std::string_view s, const Bindings& p) {
    return detail::execute(lease_, true, s, p);
}
Statement Transaction::prepare(std::string_view s) {
    return Statement(lease_, true, s);
}
Cursor Transaction::cursor(std::string_view s, const Bindings& p) {
    return Cursor(detail::open_cursor(lease_, true, s, p));
}
void Transaction::commit() {
    detail::checked(lease_, true).commit();
    lease_.reset();
}
void Transaction::rollback() {
    if (!lease_) throw std::logic_error("inactive database transaction");
    auto owner = std::move(lease_);
    owner->rollback();
}

Statement::Statement(std::shared_ptr<detail::Lease> l, bool tx, std::string_view s)
    : data_(std::make_unique<detail::StatementData>(std::move(l), tx, s)) {}
Statement::Statement(Statement&&) noexcept = default;
Statement& Statement::operator=(Statement&&) noexcept = default;
Statement::~Statement() = default;
Statement& Statement::bind(std::string_view key, Value value) {
    if (!data_) throw std::logic_error("empty statement");
    data_->check();
    for (auto& [k, v] : data_->args)
        if (k == key) {
            v = std::move(value);
            return *this;
        }
    data_->args.emplace_back(key, std::move(value));
    return *this;
}
Result Statement::execute() {
    if (!data_) throw std::logic_error("empty statement");
    return execute(data_->args);
}
Result Statement::execute(const Bindings& bindings) {
    if (!data_) throw std::logic_error("empty statement");
    data_->check();
    auto args = data_->sql.resolve(bindings);
    trace::Timer timer(trace::Stage::query);
    return data_->lease->run([&] { return data_->prepared->execute(args); });
}
BatchPrepared& Statement::batch_reader() const {
    if (!data_) throw std::logic_error("empty statement");
    data_->check();
    if (data_->sql.verb != "SELECT" && data_->sql.verb != "VALUES")
        throw std::invalid_argument("batch read requires SELECT or VALUES");
    auto* native = dynamic_cast<BatchPrepared*>(data_->prepared.get());
    if (!native) throw Error("driver has no native FP32 reader", {}, ErrorCode::unsupported);
    return *native;
}
void Statement::read_into(const BatchView& out) {
    if (!data_) throw std::logic_error("empty statement");
    read_into(out, data_->args);
}
void Statement::read_into(const BatchView& out, const Bindings& bindings) {
    auto& native = batch_reader();
    out.validate();
    auto args = data_->sql.resolve(bindings);
    detail::check_read_deadline();
    data_->lease->run([&] {
        trace::Timer elapsed(trace::Stage::query);
        native.read_into(args, out);
        detail::check_read_deadline();
    });
}
std::uint64_t Statement::execute_batch(std::span<const Row> rows) {
    if (!data_) throw std::logic_error("empty statement");
    data_->check();
    if (rows.empty()) return 0;
    auto& lease = *data_->lease;
    if (!data_->tx) lease.begin();
    try {
        auto n = lease.run([&] {
            for (auto& row : rows)
                if (row.size() != data_->sql.names.size())
                    throw std::invalid_argument("invalid batch parameter count");
            trace::Timer timer(trace::Stage::query);
            if (auto* sample = trace::detail::current) sample->rows_submitted += rows.size();
            return data_->prepared->batch(rows);
        });
        if (!data_->tx) lease.commit();
        return n;
    } catch (...) {
        if (!data_->tx) lease.abandon();
        throw;
    }
}

Cursor::Cursor(std::shared_ptr<detail::CursorData> d) : data_(std::move(d)) {}
bool Cursor::next(Row& row) {
    if (!data_ || !data_->fetch()) return false;
    row.swap(data_->pending);
    data_->buffered = false;
    return true;
}
ReadCount Cursor::query_into(std::span<double> out, std::size_t columns, std::span<std::uint8_t> valid) {
    if (!columns || (!valid.empty() && valid.size() < out.size()))
        throw std::invalid_argument("invalid database output span");
    ReadCount result;
    while (data_ && data_->fetch()) {
        auto& row = data_->pending;
        if (row.size() != columns) throw std::invalid_argument("database column count mismatch");
        if (result.rows == out.size() / columns) {
            result.more = true;
            result.required_columns = columns;
            break;
        }
        for (std::size_t j = 0; j < columns; ++j) {
            const auto idx = result.rows * columns + j;
            const bool present = !std::holds_alternative<std::monostate>(row[j]);
            if (!valid.empty()) valid[idx] = present;
            out[idx] = present || valid.empty() ? detail::convert<double>(row[j]) : 0;
        }
        ++result.rows;
        data_->buffered = false;
    }
    return result;
}
void Cursor::close() noexcept {
    data_.reset();
}
} // namespace axon::db
