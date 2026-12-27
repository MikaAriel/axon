#include <axon/db/driver.hpp>
#include <duckdb.h>

#include <limits>
#include <mutex>

namespace axon::db {
namespace {

struct InstanceCache {
    std::mutex lock;
    duckdb_instance_cache cache{duckdb_create_instance_cache()};
    ~InstanceCache() { duckdb_destroy_instance_cache(&cache); }
};

struct Database {
    duckdb_database db{};
    duckdb_connection con{};
    ~Database() {
        if (con) duckdb_disconnect(&con);
        if (db) duckdb_close(&db);
    }
};

struct Output {
    duckdb_result result{};
    ~Output() { duckdb_destroy_result(&result); }
    [[noreturn]] void fail(ErrorCode fallback = ErrorCode::query) {
        const auto native = duckdb_result_error_type(&result);
        throw Error("DuckDB operation failed", {},
                    native == DUCKDB_ERROR_CONSTRAINT ? ErrorCode::constraint : fallback, native);
    }
};

struct Chunk {
    duckdb_data_chunk chunk;
    ~Chunk() {
        if (chunk) duckdb_destroy_data_chunk(&chunk);
    }
};

// Decode an entire vector at a time. Never keep DuckDB's pointers beyond the chunk.
void extract(duckdb_type type, duckdb_vector vector, idx_t count, std::span<Value> out, std::size_t columns) {
    auto data = duckdb_vector_get_data(vector);
    auto validity = duckdb_vector_get_validity(vector);
    auto copy = [&]<class T, class F>(F convert) {
        auto values = static_cast<T*>(data);
        for (idx_t i = 0; i < count; ++i)
            if (!validity || duckdb_validity_row_is_valid(validity, i)) out[i * columns] = convert(values[i]);
    };
    auto integral = [](auto n) -> std::int64_t { return n; };
    switch (type) {
    case DUCKDB_TYPE_SQLNULL:
        break;
    case DUCKDB_TYPE_BOOLEAN:
        copy.operator()<bool>(integral);
        break;
    case DUCKDB_TYPE_TINYINT:
        copy.operator()<std::int8_t>(integral);
        break;
    case DUCKDB_TYPE_SMALLINT:
        copy.operator()<std::int16_t>(integral);
        break;
    case DUCKDB_TYPE_INTEGER:
        copy.operator()<std::int32_t>(integral);
        break;
    case DUCKDB_TYPE_BIGINT:
        copy.operator()<std::int64_t>(integral);
        break;
    case DUCKDB_TYPE_UTINYINT:
        copy.operator()<std::uint8_t>(integral);
        break;
    case DUCKDB_TYPE_USMALLINT:
        copy.operator()<std::uint16_t>(integral);
        break;
    case DUCKDB_TYPE_UINTEGER:
        copy.operator()<std::uint32_t>(integral);
        break;
    case DUCKDB_TYPE_UBIGINT:
        copy.operator()<std::uint64_t>([](std::uint64_t n) {
            if (n > INT64_MAX) throw std::out_of_range("DuckDB integer out of range");
            return static_cast<std::int64_t>(n);
        });
        break;
    case DUCKDB_TYPE_FLOAT:
        copy.operator()<float>([](float x) { return double(x); });
        break;
    case DUCKDB_TYPE_DOUBLE:
        copy.operator()<double>([](double x) { return x; });
        break;
    case DUCKDB_TYPE_VARCHAR:
        copy.operator()<duckdb_string_t>([](duckdb_string_t& s) {
            return std::string(duckdb_string_t_data(&s), duckdb_string_t_length(s));
        });
        break;
    case DUCKDB_TYPE_BLOB:
        copy.operator()<duckdb_string_t>([](duckdb_string_t& s) {
            auto bytes = reinterpret_cast<const std::byte*>(duckdb_string_t_data(&s));
            return Blob(bytes, bytes + duckdb_string_t_length(s));
        });
        break;
    default:
        throw Error("unsupported DuckDB result type", {}, ErrorCode::unsupported);
    }
}

struct StatementHandle {
    duckdb_prepared_statement handle{};
    ~StatementHandle() {
        if (handle) duckdb_destroy_prepare(&handle);
    }
};

class DuckPrepared final : public Prepared {
    StatementHandle stmt_;

public:
    DuckPrepared(duckdb_connection c, std::string_view sql) {
        if (duckdb_prepare(c, std::string(sql).c_str(), &stmt_.handle) != DuckDBSuccess)
            throw Error("DuckDB statement preparation failed");
        if (duckdb_prepared_statement_type(stmt_.handle) == DUCKDB_STATEMENT_TYPE_TRANSACTION)
            throw Error("use the transaction API", {}, ErrorCode::invalid);
    }
    Result execute(std::span<const Value> input) override {
        auto st = stmt_.handle;
        if (input.size() != duckdb_nparams(st))
            throw Error("DuckDB parameter count mismatch", {}, ErrorCode::invalid);
        if (duckdb_clear_bindings(st) != DuckDBSuccess) throw Error("DuckDB parameter reset failed");
        idx_t i = 0;
        for (const auto& v : input) {
            ++i;
            const auto code = std::visit(
                [&](const auto& x) {
                    using T = std::decay_t<decltype(x)>;
                    if constexpr (std::is_same_v<T, std::monostate>)
                        return duckdb_bind_null(st, i);
                    else if constexpr (std::is_same_v<T, std::int64_t>)
                        return duckdb_bind_int64(st, i, x);
                    else if constexpr (std::is_same_v<T, double>)
                        return duckdb_bind_double(st, i, x);
                    else if constexpr (std::is_same_v<T, std::string>)
                        return duckdb_bind_varchar_length(st, i, x.data(), x.size());
                    else
                        return duckdb_bind_blob(st, i, x.empty() ? static_cast<const void*>("") : x.data(),
                                                x.size());
                },
                v);
            if (code != DuckDBSuccess) throw Error("DuckDB parameter binding failed");
        }
        Output out;
        if (duckdb_execute_prepared(st, &out.result) != DuckDBSuccess) out.fail();
        if (duckdb_result_return_type(out.result) != DUCKDB_RESULT_TYPE_QUERY_RESULT)
            return Result(0, {}, duckdb_rows_changed(&out.result));

        const auto cols = duckdb_column_count(&out.result);
        if (!cols || !std::in_range<int>(cols)) throw Error("invalid DuckDB column count");
        Row values;
        for (;;) {
            Chunk chunk{duckdb_fetch_chunk(out.result)};
            if (!chunk.chunk) break;
            auto n = duckdb_data_chunk_get_size(chunk.chunk);
            if (!n) continue;
            const auto base = values.size();
            if (n > (values.max_size() - base) / cols) throw Error("DuckDB result too large");
            values.resize(base + n * cols);
            for (idx_t col = 0; col < cols; ++col)
                extract(duckdb_column_type(&out.result, col), duckdb_data_chunk_get_vector(chunk.chunk, col),
                        n, std::span(values).subspan(base + col), cols);
        }
        if (duckdb_result_error(&out.result)) out.fail();
        return Result(static_cast<int>(cols), std::move(values));
    }
};

class DuckSession final : public Session {
    Database db_;
    void command(const char* sql, ErrorCode code = ErrorCode::query) {
        Output out;
        if (duckdb_query(db_.con, sql, &out.result) != DuckDBSuccess) out.fail(code);
    }

public:
    explicit DuckSession(const PoolOptions& opts) {
        const auto& name = opts.database;
        if (name.empty() || name.find('\0') != std::string::npos ||
            (name == ":memory:" && opts.capacity != 1))
            throw std::invalid_argument("DuckDB requires a file, or :memory: with one connection");
        duckdb_state status;
        if (name == ":memory:")
            status = duckdb_open(nullptr, &db_.db);
        else {
            static InstanceCache shared;
            std::lock_guard guard(shared.lock);
            if (!shared.cache) throw Error("DuckDB cache unavailable", {}, ErrorCode::connection);
            status = duckdb_get_or_create_from_cache(shared.cache, name.c_str(), &db_.db, nullptr, nullptr);
        }
        if (status != DuckDBSuccess || duckdb_connect(db_.db, &db_.con) != DuckDBSuccess)
            throw Error("DuckDB connection failed", {}, ErrorCode::connection);
    }
    std::unique_ptr<Prepared> prepare(std::string_view sql) override {
        return std::make_unique<DuckPrepared>(db_.con, sql);
    }
    Result query(std::string_view sql, std::span<const Value> args) override {
        return prepare(sql)->execute(args);
    }
    void begin() override { command("BEGIN"); }
    void commit() override { command("COMMIT", ErrorCode::unknown); }
    void rollback() override { command("ROLLBACK"); }
    bool reset() noexcept override {
        // Drop temporary objects and connection-local settings without losing :memory:.
        duckdb_disconnect(&db_.con);
        return duckdb_connect(db_.db, &db_.con) == DuckDBSuccess;
    }
    Capabilities capabilities() const noexcept override {
        return {Support::native, Support::emulated, Support::emulated};
    }
};
} // namespace

std::unique_ptr<Session> open_duckdb(const PoolOptions& opts) {
    return std::make_unique<DuckSession>(opts);
}
} // namespace axon::db
