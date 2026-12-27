#include <axon/db/driver.hpp>
#include <arrow-adbc/adbc.h>
#include <dlfcn.h>

#include <array>
#include <cstring>

namespace axon::db {
namespace {
struct Diagnostic {
    AdbcError error{};
    ~Diagnostic() {
        if (error.release) error.release(&error);
    }
};

template <class Fn, class... Args> void call(Fn fn, Args... args) {
    if (!fn) throw Error("missing ADBC driver operation", {}, ErrorCode::unsupported);
    Diagnostic diag;
    auto rc = fn(args..., &diag.error);
    if (rc == ADBC_STATUS_OK) return;
    auto code = ErrorCode::query;
    if (rc == ADBC_STATUS_NOT_IMPLEMENTED) code = ErrorCode::unsupported;
    if (rc == ADBC_STATUS_INTEGRITY) code = ErrorCode::constraint;
    if (rc == ADBC_STATUS_TIMEOUT) code = ErrorCode::timeout;
    if (rc == ADBC_STATUS_IO) code = ErrorCode::unknown;
    std::string state;
    if (diag.error.sqlstate[0]) state.assign(diag.error.sqlstate, 5);
    throw Error("ADBC operation failed", std::move(state), code, rc);
}

struct Loaded {
    void* lib{};
    AdbcDriver api{};
    AdbcDatabase db{};
    AdbcConnection conn{};
    ~Loaded() {
        if (conn.private_data) api.ConnectionRelease(&conn, nullptr);
        if (db.private_data) api.DatabaseRelease(&db, nullptr);
        if (api.release) api.release(&api, nullptr);
        if (lib) dlclose(lib);
    }
};

template <class T> struct ArrowHandle {
    T value{};
    ~ArrowHandle() { clear(); }
    void clear() {
        if (value.release) value.release(&value);
        value = {};
    }
};

// Bind a struct containing one row. Both the backing storage and its input
// values outlive the statement. Drivers may defer their release until close.
struct Field {
    ArrowArray array{};
    ArrowSchema schema{};
    const void* data[3]{};
    std::int32_t offsets[2]{};
    std::int64_t zero{};
    void bind(const Value& v) {
        array.length = 1;
        array.buffers = data;
        array.n_buffers = 2;
        schema.flags = ARROW_FLAG_NULLABLE;
        schema.name = "";
        schema.release = [](ArrowSchema* s) { s->release = nullptr; };
        array.release = [](ArrowArray* a) { a->release = nullptr; };
        if (auto n = std::get_if<std::int64_t>(&v)) {
            schema.format = "l";
            data[1] = n;
        } else if (auto real = std::get_if<double>(&v)) {
            schema.format = "g";
            data[1] = real;
        } else if (std::holds_alternative<std::monostate>(v)) {
            schema.format = "l";
            array.null_count = 1;
            data[0] = data[1] = &zero;
        } else {
            std::size_t length;
            if (auto str = std::get_if<std::string>(&v)) {
                schema.format = "u";
                length = str->size();
                data[2] = str->data();
            } else {
                const auto& bytes = std::get<Blob>(v);
                schema.format = "z";
                length = bytes.size();
                data[2] = bytes.empty() ? static_cast<const void*>("") : bytes.data();
            }
            if (!std::in_range<std::int32_t>(length)) throw Error("ADBC parameter too large");
            array.n_buffers = 3;
            offsets[1] = length;
            data[1] = offsets;
        }
    }
};
struct Parameters {
    std::vector<Field> fields;
    std::vector<ArrowArray*> arrays;
    std::vector<ArrowSchema*> schemas;
    ArrowArray row{};
    ArrowSchema schema{};
    const void* validity{};
    explicit Parameters(std::span<const Value> values)
        : fields(values.size()), arrays(values.size()), schemas(values.size()) {
        for (std::size_t i = 0; i < values.size(); ++i) {
            fields[i].bind(values[i]);
            arrays[i] = &fields[i].array;
            schemas[i] = &fields[i].schema;
        }
        row.length = 1;
        row.n_buffers = 1;
        row.buffers = &validity;
        row.n_children = schema.n_children = values.size();
        row.children = arrays.data();
        row.release = [](ArrowArray* a) { a->release = nullptr; };
        schema.format = "+s";
        schema.name = "";
        schema.children = schemas.data();
        schema.release = [](ArrowSchema* s) { s->release = nullptr; };
    }
};

bool bit(const void* bytes, std::int64_t pos) {
    return static_cast<const std::uint8_t*>(bytes)[pos / 8] & (1u << (pos % 8));
}

Value read(const ArrowSchema& schema, const ArrowArray& array, std::int64_t row) {
    if (schema.dictionary || !schema.format || row < 0 || row >= array.length || array.offset < 0 ||
        array.offset > INT64_MAX - row)
        throw Error("unsupported ADBC column layout", {}, ErrorCode::unsupported);
    std::string_view format = schema.format;
    if (format == "n") return {};
    const auto pos = array.offset + row;
    if (array.n_buffers < 2 || !array.buffers) throw Error("malformed ADBC column");
    const auto b = array.buffers;
    if (b[0] && !bit(b[0], pos)) return {};
    if (!b[1]) throw Error("missing ADBC values");
    if (format == "b") return std::int64_t(bit(b[1], pos));
    if (format == "c") return std::int64_t(static_cast<const std::int8_t*>(b[1])[pos]);
    if (format == "s") return std::int64_t(static_cast<const std::int16_t*>(b[1])[pos]);
    if (format == "i") return std::int64_t(static_cast<const std::int32_t*>(b[1])[pos]);
    if (format == "l") return static_cast<const std::int64_t*>(b[1])[pos];
    if (format == "f") return double(static_cast<const float*>(b[1])[pos]);
    if (format == "g") return static_cast<const double*>(b[1])[pos];
    if (format == "u" || format == "U" || format == "z" || format == "Z") {
        auto offset = [&](std::int64_t n) -> std::int64_t {
            if (format == "u" || format == "z") return static_cast<const std::int32_t*>(b[1])[n];
            return static_cast<const std::int64_t*>(b[1])[n];
        };
        const auto begin = offset(pos), end = offset(pos + 1);
        if (array.n_buffers != 3 || begin < 0 || end < begin || end > PTRDIFF_MAX || (end && !b[2]))
            throw Error("invalid ADBC variable-width column");
        auto data = static_cast<const char*>(b[2] ? b[2] : "");
        if (format == "u" || format == "U") return std::string(data + begin, end - begin);
        auto raw = reinterpret_cast<const std::byte*>(data);
        return Blob(raw + begin, raw + end);
    }
    throw Error("unsupported ADBC result type", {}, ErrorCode::unsupported);
}

struct StatementHandle {
    AdbcDriver& api;
    AdbcStatement st{};
    ~StatementHandle() {
        if (st.private_data) api.StatementRelease(&st, nullptr);
    }
};

class AdbcRows final : public RowStream {
    // Own the inputs while the driver retains their Arrow views.
    Row values_;
    Parameters params_;
    StatementHandle stmt_;
    ArrowHandle<ArrowArrayStream> stream_;
    ArrowHandle<ArrowSchema> schema_;
    ArrowHandle<ArrowArray> chunk_;
    std::int64_t row_{};
    bool ended_{};

public:
    std::int64_t affected{-1};
    int columns{};
    AdbcRows(Loaded& db, std::string_view sql, std::span<const Value> input)
        : values_(input.begin(), input.end()), params_(values_), stmt_{db.api} {
        auto& api = db.api;
        auto st = &stmt_.st;
        call(api.StatementNew, &db.conn, st);
        call(api.StatementSetSqlQuery, st, std::string(sql).c_str());
        if (!input.empty()) {
            call(api.StatementPrepare, st);
            call(api.StatementBind, st, &params_.row, &params_.schema);
        }
        auto& stream = stream_.value;
        call(api.StatementExecuteQuery, st, &stream, &affected);
        if (!stream.release) {
            ended_ = true;
            return;
        }
        auto& s = schema_.value;
        if (!stream.get_schema || !stream.get_next || stream.get_schema(&stream, &s) || !s.format ||
            std::string_view(s.format) != "+s" || s.n_children < 0 || !std::in_range<int>(s.n_children) ||
            (s.n_children && !s.children))
            throw Error("invalid ADBC result schema");
        columns = s.n_children;
    }
    bool next(Row& row) override {
        if (ended_) return false;
        auto& batch = chunk_.value;
        auto& stream = stream_.value;
        while (row_ >= batch.length) {
            chunk_.clear();
            if (stream.get_next(&stream, &batch)) throw Error("ADBC result read failed");
            if (!batch.release) {
                ended_ = true;
                return false;
            }
            if (batch.n_children != columns || batch.length < 0 || batch.offset < 0 ||
                batch.offset > INT64_MAX - batch.length || (columns && !batch.children))
                throw Error("invalid ADBC batch");
            row_ = 0;
            if (!columns) row_ = batch.length;
        }
        row.clear();
        for (int c = 0; c < columns; ++c) {
            if (!schema_.value.children[c] || !batch.children[c]) throw Error("missing ADBC column");
            row.push_back(read(*schema_.value.children[c], *batch.children[c], row_ + batch.offset));
        }
        ++row_;
        return true;
    }
};

class AdbcSession final : public Session {
    Loaded db_;
    void autocommit(bool on) {
        call(db_.api.ConnectionSetOption, &db_.conn, ADBC_CONNECTION_OPTION_AUTOCOMMIT,
             on ? ADBC_OPTION_VALUE_ENABLED : ADBC_OPTION_VALUE_DISABLED);
    }

public:
    explicit AdbcSession(const PoolOptions& opts) {
        if (!opts.library.starts_with('/') || opts.library.contains('\0') || opts.dsn.empty() ||
            opts.dsn.contains('\0'))
            throw std::invalid_argument("ADBC requires an absolute driver path and a URI");
        db_.lib = dlopen(opts.library.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!db_.lib) throw Error("ADBC loading failed", {}, ErrorCode::connection);
        auto init = reinterpret_cast<AdbcDriverInitFunc>(dlsym(db_.lib, "AdbcDriverInit"));
        auto& api = db_.api;
        call(init, ADBC_VERSION_1_0_0, &api);
        if (!api.DatabaseRelease || !api.ConnectionRelease || !api.StatementRelease)
            throw Error("incomplete ADBC driver", {}, ErrorCode::unsupported);
        call(api.DatabaseNew, &db_.db);
        call(api.DatabaseSetOption, &db_.db, ADBC_OPTION_URI, opts.dsn.c_str());
        call(api.DatabaseInit, &db_.db);
        call(api.ConnectionNew, &db_.conn);
        call(api.ConnectionInit, &db_.conn, &db_.db);
    }
    std::unique_ptr<RowStream> stream(std::string_view sql, std::span<const Value> args) override {
        return std::make_unique<AdbcRows>(db_, sql, args);
    }
    Result query(std::string_view sql, std::span<const Value> args) override {
        AdbcRows rows(db_, sql, args);
        Row out, row;
        while (rows.next(row)) {
            for (auto& value : row)
                out.push_back(std::move(value));
        }
        return Result(rows.columns, std::move(out), rows.affected > 0 ? rows.affected : 0);
    }
    void begin() override {
        if (!db_.api.ConnectionCommit || !db_.api.ConnectionRollback)
            throw Error("ADBC transactions unsupported", {}, ErrorCode::unsupported);
        autocommit(false);
    }
    void commit() override {
        try {
            call(db_.api.ConnectionCommit, &db_.conn);
            autocommit(true);
        } catch (const Error& e) {
            throw Error("ADBC commit outcome unknown", e.sqlstate, ErrorCode::unknown, e.native_code);
        }
    }
    void rollback() override {
        call(db_.api.ConnectionRollback, &db_.conn);
        autocommit(true);
    }
    // The ADBC contract has no generic session-reset operation.
    bool reset() noexcept override { return false; }
    Capabilities capabilities() const noexcept override {
        return {Support::emulated, Support::emulated, Support::native};
    }
};
} // namespace
std::unique_ptr<Session> open_adbc(const PoolOptions& opts) {
    return std::make_unique<AdbcSession>(opts);
}
} // namespace axon::db
