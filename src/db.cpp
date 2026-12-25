#include <axon/db.hpp>
#include <libpq-fe.h>

#include <charconv>
#include <condition_variable>
#include <mutex>

namespace axon::db {
namespace {
using PgConnection = std::unique_ptr<PGconn, decltype(&PQfinish)>;
using PgResult = std::unique_ptr<PGresult, decltype(&PQclear)>;

void text_only(std::string_view value) {
    if (value.find('\0') != std::string_view::npos)
        throw std::invalid_argument("embedded NUL in PostgreSQL text");
}

bool command(PGconn* conn, const char* sql) noexcept {
    PgResult result(PQexec(conn, sql), PQclear);
    return result && PQresultStatus(result.get()) == PGRES_COMMAND_OK;
}

bool reset(PGconn* conn) noexcept {
    if (PQstatus(conn) != CONNECTION_OK) return false;
    switch (PQtransactionStatus(conn)) {
    case PQTRANS_INERROR:
    case PQTRANS_INTRANS:
        if (!command(conn, "ROLLBACK")) return false;
        break;
    case PQTRANS_IDLE: break;
    default: return false;
    }
    // Also clear search_path, prepared statements, temporary objects,
    // LISTEN and session locks. Never pass a dirty session to the next user.
    return command(conn, "DISCARD ALL") && PQtransactionStatus(conn) == PQTRANS_IDLE;
}
}  // namespace

struct Result::Data {
    PgResult raw{nullptr, PQclear};
};

int Result::rows() const noexcept { return PQntuples(data_->raw.get()); }
int Result::columns() const noexcept { return PQnfields(data_->raw.get()); }

std::optional<std::string> Result::get(int row, int column) const {
    if (row < 0 || column < 0 || row >= rows() || column >= columns())
        throw std::out_of_range("PostgreSQL result index");
    if (PQgetisnull(data_->raw.get(), row, column)) return std::nullopt;
    return std::string(PQgetvalue(data_->raw.get(), row, column),
                       PQgetlength(data_->raw.get(), row, column));
}

std::uint64_t Result::affected() const {
    const std::string_view text(PQcmdTuples(data_->raw.get()));
    if (text.empty()) return 0;
    std::uint64_t value{};
    auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc{} || end != text.data() + text.size())
        throw Error("invalid PostgreSQL row count");
    return value;
}

namespace detail {
struct State {
    State(std::string uri, std::size_t size) : dsn(std::move(uri)) {
        text_only(dsn);
        if (dsn.empty() || !size) throw std::invalid_argument("missing PostgreSQL DSN or capacity");
        counters.capacity = size;
        idle.reserve(size);
    }

    std::string dsn;
    std::mutex mutex;
    std::condition_variable ready;
    PoolStats counters;
    std::vector<PgConnection> idle;
};

struct Lease {
    explicit Lease(std::shared_ptr<State> owner) : pool(std::move(owner)) {}

    std::shared_ptr<State> pool;
    PgConnection conn{nullptr, PQfinish};
    bool reserved = false;
    bool transaction = false;

    ~Lease() {
        if (!reserved) return;
        // No libpq operation may hold the mutex shared with other checkouts.
        if (conn && !reset(conn.get())) conn.reset();
        {
            std::lock_guard lock(pool->mutex);
            if (conn) pool->idle.push_back(std::move(conn));
            --pool->counters.checked_out;
        }
        pool->ready.notify_one();
    }

    void check(bool in_transaction) const {
        if (!conn || PQstatus(conn.get()) != CONNECTION_OK)
            throw Error("PostgreSQL connection unavailable");
        if (transaction != in_transaction)
            throw std::logic_error("use the current PostgreSQL transaction");
    }

    Result query(std::string_view stmt, const Params& params, bool in_transaction) {
        check(in_transaction);
        text_only(stmt);
        if (params.size() > 65535) throw std::invalid_argument("too many PostgreSQL parameters");
        std::vector<const char*> values;
        values.reserve(params.size());
        for (const auto& param : params) {
            if (param) text_only(*param);
            values.push_back(param ? param->c_str() : nullptr);
        }
        auto data = std::make_shared<Result::Data>();
        data->raw.reset(PQexecParams(conn.get(), std::string(stmt).c_str(),
            static_cast<int>(values.size()), nullptr, values.data(), nullptr, nullptr, 0));
        auto* result = data->raw.get();
        if (!result) {
            conn.reset();
            throw Error("PostgreSQL query outcome unknown");
        }
        auto status = PQresultStatus(result);
        if (status != PGRES_COMMAND_OK && status != PGRES_TUPLES_OK) {
            auto* code = PQresultErrorField(result, PG_DIAG_SQLSTATE);
            // Streaming COPY requires its own protocol, never recycle such a session.
            if (status != PGRES_FATAL_ERROR || PQstatus(conn.get()) != CONNECTION_OK)
                conn.reset();
            throw Error("PostgreSQL query failed", code ? code : "");
        }
        if (PQtransactionStatus(conn.get()) != (in_transaction ? PQTRANS_INTRANS : PQTRANS_IDLE)) {
            conn.reset();
            throw Error("unexpected transaction state, use the transaction API");
        }
        return Result(std::move(data));
    }
};
}  // namespace detail

Pool::Pool(std::string dsn, std::size_t size)
    : state_(std::make_shared<detail::State>(std::move(dsn), size)) {}

Connection Pool::acquire(std::chrono::milliseconds wait) const {
    if (wait.count() < 0) throw std::invalid_argument("negative PostgreSQL pool timeout");
    auto lease = std::make_shared<detail::Lease>(state_);
    auto& state = *state_;
    {
        std::unique_lock lock(state.mutex);
        if (!state.ready.wait_for(lock, wait, [&] {
            return state.counters.checked_out < state.counters.capacity;
        })) {
            ++state.counters.timeouts;
            throw PoolTimeout();
        }
        ++state.counters.checked_out;
        lease->reserved = true;
        if (!state.idle.empty()) {
            lease->conn = std::move(state.idle.back());
            state.idle.pop_back();
        }
    }
    if (!lease->conn) {
        const char* keys[] = {"connect_timeout", "dbname", nullptr};
        const char* values[] = {"5", state.dsn.c_str(), nullptr};
        lease->conn.reset(PQconnectdbParams(keys, values, 1));
        if (!lease->conn || PQstatus(lease->conn.get()) != CONNECTION_OK)
            throw Error("PostgreSQL connection failed");
    }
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

Result Connection::query(std::string_view sql, const Params& params) {
    if (!lease_) throw std::logic_error("empty PostgreSQL connection");
    return lease_->query(sql, params, false);
}

Transaction Connection::transaction() { return Transaction(lease_); }

Transaction::Transaction(std::shared_ptr<detail::Lease> lease) : lease_(std::move(lease)) {
    if (!lease_) throw std::logic_error("empty PostgreSQL connection");
    lease_->check(false);
    if (!command(lease_->conn.get(), "BEGIN")) {
        lease_->conn.reset();
        throw Error("PostgreSQL transaction start failed");
    }
    lease_->transaction = true;
}

Transaction::~Transaction() {
    if (lease_) {
        if (lease_->conn && !command(lease_->conn.get(), "ROLLBACK")) lease_->conn.reset();
        lease_->transaction = false;
    }
}

Result Transaction::query(std::string_view sql, const Params& params) {
    if (!lease_) throw std::logic_error("finished PostgreSQL transaction");
    return lease_->query(sql, params, true);
}

void Transaction::commit() {
    if (!lease_) throw std::logic_error("finished PostgreSQL transaction");
    lease_->check(true);
    // COMMIT on an aborted transaction otherwise returns a successful
    // ROLLBACK command tag. Never report that as a committed write.
    if (PQtransactionStatus(lease_->conn.get()) != PQTRANS_INTRANS)
        throw Error("cannot commit an aborted PostgreSQL transaction");
    auto lease = std::move(lease_);
    lease->transaction = false;
    PgResult result(PQexec(lease->conn.get(), "COMMIT"), PQclear);
    if (!result || PQresultStatus(result.get()) != PGRES_COMMAND_OK ||
        std::string_view(PQcmdStatus(result.get())) != "COMMIT") {
        lease->conn.reset();
        throw Error("PostgreSQL commit failed or outcome unknown");
    }
}

void Transaction::rollback() {
    if (!lease_) throw std::logic_error("finished PostgreSQL transaction");
    auto lease = std::move(lease_);
    lease->transaction = false;
    if (!lease->conn || !command(lease->conn.get(), "ROLLBACK")) {
        lease->conn.reset();
        throw Error("PostgreSQL rollback failed");
    }
}
}  // namespace axon::db
