#include "../decode.hpp"
#include <sqlite3.h>
#include <climits>

namespace axon::db {
namespace {
using DB = std::unique_ptr<sqlite3, decltype(&sqlite3_close_v2)>;
using Stmt = std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)>;

[[noreturn]] void fail(int rc) {
    auto code = ErrorCode::query;
    switch (rc & 255) {
    case SQLITE_BUSY:
    case SQLITE_LOCKED:
        code = ErrorCode::busy;
        break;
    case SQLITE_CONSTRAINT:
        code = ErrorCode::constraint;
        break;
    case SQLITE_CANTOPEN:
    case SQLITE_CORRUPT:
        code = ErrorCode::connection;
        break;
    case SQLITE_IOERR:
        code = ErrorCode::unknown;
        break;
    }
    throw Error("SQLite operation failed", {}, code, rc);
}
void check(int rc) {
    if (rc != SQLITE_OK) fail(rc);
}
void command(sqlite3* db, const char* sql) {
    check(sqlite3_exec(db, sql, nullptr, nullptr, nullptr));
}

// Do not carry connection-local SQL configuration or temp objects between checkouts.
int authorize(void* internal, int action, const char*, const char*, const char*, const char*) {
    switch (action) {
    case SQLITE_TRANSACTION:
    case SQLITE_SAVEPOINT:
        return *static_cast<bool*>(internal) ? SQLITE_OK : SQLITE_DENY;
    case SQLITE_ATTACH:
    case SQLITE_DETACH:
    case SQLITE_PRAGMA:
    case SQLITE_CREATE_TEMP_INDEX:
    case SQLITE_CREATE_TEMP_TABLE:
    case SQLITE_CREATE_TEMP_TRIGGER:
    case SQLITE_CREATE_TEMP_VIEW:
        return SQLITE_DENY;
    default:
        return SQLITE_OK;
    }
}
Stmt prepare_one(sqlite3* db, std::string_view sql) {
    if (sql.size() > INT_MAX) throw std::length_error("SQL too long");
    sqlite3_stmt* raw = nullptr;
    const char* tail = nullptr;
    check(sqlite3_prepare_v2(db, sql.data(), static_cast<int>(sql.size()), &raw, &tail));
    Stmt p(raw, sqlite3_finalize);
    if (!p) throw std::invalid_argument("empty SQLite statement");
    // Verify the unused tail with SQLite's own parser as well.
    auto end = sql.data() + sql.size();
    while (tail < end) {
        sqlite3_stmt* extra = nullptr;
        const char* next = nullptr;
        check(sqlite3_prepare_v2(db, tail, static_cast<int>(end - tail), &extra, &next));
        Stmt more(extra, sqlite3_finalize);
        if (more || next <= tail) throw std::invalid_argument("multiple SQLite statements");
        tail = next;
    }
    return p;
}
void bind_all(sqlite3_stmt* st, std::span<const Value> values) {
    if (values.size() != static_cast<std::size_t>(sqlite3_bind_parameter_count(st)))
        throw std::invalid_argument("incorrect SQLite parameter count");
    int i = 0;
    for (const auto& value : values) {
        ++i;
        if (auto p = std::get_if<std::int64_t>(&value))
            check(sqlite3_bind_int64(st, i, *p));
        else if (auto p = std::get_if<double>(&value))
            check(sqlite3_bind_double(st, i, *p));
        else if (auto p = std::get_if<std::string>(&value))
            check(sqlite3_bind_text64(st, i, p->data(), p->size(), SQLITE_TRANSIENT, SQLITE_UTF8));
        else if (auto p = std::get_if<Blob>(&value)) {
            if (p->empty())
                check(sqlite3_bind_zeroblob(st, i, 0));
            else
                check(sqlite3_bind_blob64(st, i, p->data(), p->size(), SQLITE_TRANSIENT));
        } else
            check(sqlite3_bind_null(st, i));
    }
}
Value column(sqlite3_stmt* st, int col) {
    switch (sqlite3_column_type(st, col)) {
    case SQLITE_INTEGER:
        return std::int64_t(sqlite3_column_int64(st, col));
    case SQLITE_FLOAT:
        return sqlite3_column_double(st, col);
    case SQLITE_TEXT: {
        auto p = sqlite3_column_text(st, col);
        if (!p) fail(SQLITE_NOMEM);
        return std::string(reinterpret_cast<const char*>(p), sqlite3_column_bytes(st, col));
    }
    case SQLITE_BLOB: {
        auto p = static_cast<const std::byte*>(sqlite3_column_blob(st, col));
        int length = sqlite3_column_bytes(st, col);
        if (!p && sqlite3_errcode(sqlite3_db_handle(st)) == SQLITE_NOMEM) fail(SQLITE_NOMEM);
        return length ? Blob(p, p + length) : Blob{};
    }
    default:
        return std::monostate{};
    }
}

class SQLiteStatement final : public BatchPrepared {
    Stmt stmt_;

    void read_into(std::span<const Value> args, const BatchView& out) override {
        auto st = stmt_.get();
        if (!sqlite3_stmt_readonly(st)) throw Error("batch requires a read-only statement");
        auto db = sqlite3_db_handle(st);
        const auto keys = out.key_columns();
        const auto width = keys + out.columns;
        const bool timed = trace::deadline() != std::chrono::steady_clock::time_point::max();
        if (timed) {
            // Interrupt long scans/sorts even if they produce no rows.
            // SQLite's separate busy timeout can still delay a lock wait.
            sqlite3_progress_handler(db, 256, [](void*) -> int {
                return std::chrono::steady_clock::now() >= trace::deadline();
            }, nullptr);
        }
        try {
            bind_all(st, args);
            std::size_t row = 0;
            for (;;) {
                const auto rc = sqlite3_step(st);
                if (timed) detail::check_read_deadline();
                if (rc == SQLITE_DONE) break;
                if (rc != SQLITE_ROW) fail(rc);
                trace::Timer decode(trace::Stage::decode);
                if (row >= out.rows) detail::invalid_batch("too many SQLite rows");
                if (!row) {
                    // Check after the first step, which can reprepare the SQL.
                    if (sqlite3_column_count(st) != static_cast<int>(width))
                        detail::invalid_batch("SQLite batch column count mismatch");
                    for (std::size_t j = 0; j < out.names.size(); ++j) {
                        auto name = sqlite3_column_name(st, static_cast<int>(j));
                        if (!name) fail(SQLITE_NOMEM);
                        if (out.names[j] != name) detail::invalid_batch("SQLite column name mismatch");
                    }
                }
                for (std::size_t j = 0; j < keys; ++j) {
                    const int k = static_cast<int>(j);
                    if (sqlite3_column_type(st, k) != SQLITE_INTEGER ||
                        sqlite3_column_int64(st, k) != out.expected_keys[row * keys + j])
                        detail::invalid_batch("SQLite batch key mismatch");
                }
                auto dst = out.values.data() + row * out.pitch();
                for (std::size_t j = 0; j < out.columns; ++j) {
                    const int k = static_cast<int>(keys + j);
                    switch (sqlite3_column_type(st, k)) {
                    case SQLITE_INTEGER:
                        dst[j] = static_cast<float>(sqlite3_column_int64(st, k));
                        break;
                    case SQLITE_FLOAT:
                        dst[j] = detail::feature(sqlite3_column_double(st, k));
                        break;
                    default:
                        detail::invalid_batch("SQLite batch requires a numeric non-NULL value");
                    }
                }
                ++row;
            }
            if (row != out.rows) detail::invalid_batch("too few SQLite rows");
            if (timed) sqlite3_progress_handler(db, 0, nullptr, nullptr);
            check(sqlite3_reset(st));
            check(sqlite3_clear_bindings(st));
        } catch (...) {
            if (timed) sqlite3_progress_handler(db, 0, nullptr, nullptr);
            sqlite3_reset(st);
            sqlite3_clear_bindings(st);
            throw;
        }
    }

public:
    explicit SQLiteStatement(Stmt s) : stmt_(std::move(s)) {}
    Result execute(std::span<const Value> args) override {
        auto st = stmt_.get();
        auto db = sqlite3_db_handle(st);
        const auto before = sqlite3_total_changes64(db);
        int cols = sqlite3_column_count(st);
        Row cells;
        try {
            bind_all(st, args);
            int rc;
            while ((rc = sqlite3_step(st)) == SQLITE_ROW) {
                cols = sqlite3_column_count(st);
                for (int i = 0; i < cols; ++i)
                    cells.push_back(column(st, i));
            }
            if (rc != SQLITE_DONE) fail(rc);
            check(sqlite3_reset(st));
            check(sqlite3_clear_bindings(st));
        } catch (...) {
            sqlite3_reset(st);
            sqlite3_clear_bindings(st);
            throw;
        }
        return Result(cols, std::move(cells),
                      before == sqlite3_total_changes64(db) ? 0 : sqlite3_changes64(db));
    }
};

class SQLiteStream final : public RowStream {
    Stmt stmt_;

public:
    SQLiteStream(Stmt s, std::span<const Value> args) : stmt_(std::move(s)) {
        if (!sqlite3_stmt_readonly(stmt_.get())) throw Error("cursor requires a read-only statement");
        bind_all(stmt_.get(), args);
    }
    bool next(Row& row) override {
        auto st = stmt_.get();
        int rc = sqlite3_step(st);
        if (rc == SQLITE_DONE) return false;
        if (rc != SQLITE_ROW) fail(rc);
        row.clear();
        for (int i = 0; i < sqlite3_column_count(st); ++i)
            row.push_back(column(st, i));
        return true;
    }
};

class SQLite final : public Session {
    bool internal_{};
    DB db_{nullptr, sqlite3_close_v2};
    void control(const char* sql) {
        internal_ = true;
        const int rc = sqlite3_exec(db_.get(), sql, nullptr, nullptr, nullptr);
        internal_ = false;
        check(rc);
    }

public:
    explicit SQLite(const PoolOptions& options) {
        sqlite3* p = nullptr;
        int rc = sqlite3_open_v2(options.database.c_str(), &p,
                                 SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX |
                                     SQLITE_OPEN_PRIVATECACHE,
                                 nullptr);
        db_.reset(p);
        check(rc);
        check(sqlite3_extended_result_codes(p, 1));
        check(sqlite3_busy_timeout(p, static_cast<int>(options.busy_timeout.count())));
        command(p, "PRAGMA foreign_keys=ON");
        if (query("PRAGMA foreign_keys", {}).get<int>(0, 0) != 1)
            throw Error("foreign keys unavailable", {}, ErrorCode::unsupported);
        if (options.sqlite_wal && query("PRAGMA journal_mode=WAL", {}).get(0, 0) != "wal")
            throw Error("WAL unavailable", {}, ErrorCode::unsupported);
        check(sqlite3_set_authorizer(p, authorize, &internal_));
    }
    Result query(std::string_view sql, std::span<const Value> args) override {
        return SQLiteStatement(prepare_one(db_.get(), sql)).execute(args);
    }
    std::unique_ptr<Prepared> prepare(std::string_view sql) override {
        return std::make_unique<SQLiteStatement>(prepare_one(db_.get(), sql));
    }
    std::unique_ptr<RowStream> stream(std::string_view sql, std::span<const Value> args) override {
        return std::make_unique<SQLiteStream>(prepare_one(db_.get(), sql), args);
    }
    void begin() override { control("BEGIN"); }
    void commit() override { control("COMMIT"); }
    void rollback() override {
        if (!sqlite3_get_autocommit(db_.get())) control("ROLLBACK");
    }
    bool reset() noexcept override {
        try {
            rollback();
            sqlite3_set_last_insert_rowid(db_.get(), 0);
            return sqlite3_next_stmt(db_.get(), nullptr) == nullptr;
        } catch (...) {
            return false;
        }
    }
    Capabilities capabilities() const noexcept override {
        return {Support::native, Support::emulated, Support::native};
    }
};
} // namespace
std::unique_ptr<Session> open_sqlite(const PoolOptions& options) {
    return std::make_unique<SQLite>(options);
}
} // namespace axon::db
