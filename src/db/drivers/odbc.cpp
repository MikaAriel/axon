#include <axon/db/driver.hpp>
#include <sql.h>
#include <sqlext.h>

#include <algorithm>
#include <array>
#include <cstring>

namespace axon::db {
namespace {
struct Diagnostic {
    SQLCHAR state[6]{};
    SQLINTEGER native{};
    Diagnostic(SQLSMALLINT kind, SQLHANDLE handle) {
        SQLCHAR text[2]{};
        if (!SQL_SUCCEEDED(SQLGetDiagRec(kind, handle, 1, state, &native, text, sizeof(text), nullptr)))
            state[0] = 0;
    }
    std::string_view sqlstate() const { return reinterpret_cast<const char*>(state); }
};

template <SQLSMALLINT Kind> struct Handle {
    SQLHANDLE value{};
    explicit Handle(SQLHANDLE parent) {
        if (!SQL_SUCCEEDED(SQLAllocHandle(Kind, parent, &value)))
            throw Error("ODBC allocation failed", {}, ErrorCode::connection);
    }
    Handle(const Handle&) = delete;
    ~Handle() { SQLFreeHandle(Kind, value); }
    void check(SQLRETURN rc, ErrorCode code = ErrorCode::query) const {
        if (SQL_SUCCEEDED(rc)) return;
        Diagnostic diag(Kind, value);
        auto state = diag.sqlstate();
        if (code == ErrorCode::query) {
            if (state.starts_with("23"))
                code = ErrorCode::constraint;
            else if (state.starts_with("08"))
                code = ErrorCode::unknown;
            else if (state == "HYT00" || state == "HYT01")
                code = ErrorCode::timeout;
            else if (state == "HYC00" || state == "IM001")
                code = ErrorCode::unsupported;
        }
        throw Error("ODBC operation failed", std::string(state), code, diag.native);
    }
};
using Stmt = Handle<SQL_HANDLE_STMT>;

void bind(const Stmt& stmt, SQLUSMALLINT index, const Value& v, SQLLEN& len) {
    SQLSMALLINT native = SQL_C_CHAR, target = SQL_VARCHAR;
    SQLULEN size = 1;
    const void* data = "";
    if (auto i = std::get_if<std::int64_t>(&v)) {
        native = SQL_C_SBIGINT;
        target = SQL_BIGINT;
        size = 19;
        data = i;
        len = sizeof(*i);
    } else if (auto f = std::get_if<double>(&v)) {
        native = SQL_C_DOUBLE;
        target = SQL_DOUBLE;
        size = 15;
        data = f;
        len = sizeof(*f);
    } else if (auto text = std::get_if<std::string>(&v)) {
        if (!std::in_range<SQLLEN>(text->size())) throw Error("ODBC parameter too large");
        data = text->c_str();
        len = text->size();
        size = std::max<SQLULEN>(1, text->size());
        if (size > 4000) target = SQL_LONGVARCHAR;
    } else if (auto bytes = std::get_if<Blob>(&v)) {
        if (!std::in_range<SQLLEN>(bytes->size())) throw Error("ODBC parameter too large");
        native = SQL_C_BINARY;
        target = bytes->size() > 4000 ? SQL_LONGVARBINARY : SQL_VARBINARY;
        size = std::max<SQLULEN>(1, bytes->size());
        if (!bytes->empty()) data = bytes->data();
        len = bytes->size();
    } else
        len = SQL_NULL_DATA;
    stmt.check(SQLBindParameter(stmt.value, index, SQL_PARAM_INPUT, native, target, size, 0,
                                const_cast<void*>(data), len < 0 ? 0 : len, &len));
}

Value read(const Stmt& stmt, SQLUSMALLINT i, SQLSMALLINT type) {
    SQLLEN length{};
    auto number = [&](auto& x, SQLSMALLINT kind) -> Value {
        auto rc = SQLGetData(stmt.value, i, kind, &x, sizeof(x), &length);
        stmt.check(rc);
        if (rc == SQL_SUCCESS_WITH_INFO) throw Error("ODBC numeric conversion warning");
        if (length == SQL_NULL_DATA) return {};
        return x;
    };
    switch (type) {
    case SQL_BIT:
    case SQL_TINYINT:
    case SQL_SMALLINT:
    case SQL_INTEGER:
    case SQL_BIGINT: {
        std::int64_t x{};
        return number(x, SQL_C_SBIGINT);
    }
    case SQL_REAL:
    case SQL_FLOAT:
    case SQL_DOUBLE: {
        double x{};
        return number(x, SQL_C_DOUBLE);
    }
    }
    const bool binary = type == SQL_BINARY || type == SQL_VARBINARY || type == SQL_LONGVARBINARY;
    std::array<char, 4096> buf;
    const auto cap = buf.size() - (binary ? 0 : 1);
    std::string text;
    Blob bytes;
    for (;;) {
        auto rc =
            SQLGetData(stmt.value, i, binary ? SQL_C_BINARY : SQL_C_CHAR, buf.data(), buf.size(), &length);
        if (rc == SQL_NO_DATA) break;
        stmt.check(rc);
        if (length == SQL_NULL_DATA) return {};
        const bool more =
            rc == SQL_SUCCESS_WITH_INFO && Diagnostic(SQL_HANDLE_STMT, stmt.value).sqlstate() == "01004";
        if (!more && (length < 0 || static_cast<std::size_t>(length) > cap))
            throw Error("ODBC result size unavailable");
        const auto n = more ? cap : static_cast<std::size_t>(length);
        if (binary) {
            auto b = reinterpret_cast<const std::byte*>(buf.data());
            bytes.insert(bytes.end(), b, b + n);
        } else
            text.append(buf.data(), n);
        if (!more) break;
    }
    return binary ? Value(std::move(bytes)) : Value(std::move(text));
}

class OdbcPrepared final : public Prepared {
    Stmt stmt_;
    SQLSMALLINT count_{};

public:
    OdbcPrepared(SQLHDBC c, std::string_view sql) : stmt_(c) {
        if (!std::in_range<SQLINTEGER>(sql.size())) throw Error("ODBC statement too large");
        stmt_.check(
            SQLPrepare(stmt_.value, reinterpret_cast<SQLCHAR*>(const_cast<char*>(sql.data())), sql.size()));
        stmt_.check(SQLNumParams(stmt_.value, &count_));
    }
    Result execute(std::span<const Value> values) override {
        if (values.size() != static_cast<std::size_t>(count_))
            throw Error("ODBC parameter count mismatch", {}, ErrorCode::invalid);
        auto st = stmt_.value;
        std::vector<SQLLEN> lens(values.size());
        struct Reset {
            SQLHSTMT st;
            ~Reset() {
                SQLFreeStmt(st, SQL_CLOSE);
                SQLFreeStmt(st, SQL_RESET_PARAMS);
            }
        } reset{st};
        for (std::size_t i = 0; i < values.size(); ++i)
            bind(stmt_, i + 1, values[i], lens[i]);
        const auto rc = SQLExecute(st);
        if (rc == SQL_NO_DATA) return Result(0, Row{});
        stmt_.check(rc);
        SQLSMALLINT cols{};
        stmt_.check(SQLNumResultCols(st, &cols));
        if (!cols) {
            SQLLEN n{};
            stmt_.check(SQLRowCount(st, &n));
            return Result(0, {}, n > 0 ? static_cast<std::uint64_t>(n) : 0);
        }
        std::vector<SQLSMALLINT> types(cols);
        for (SQLUSMALLINT i = 1; i <= cols; ++i) {
            SQLCHAR name[256];
            stmt_.check(
                SQLDescribeCol(st, i, name, sizeof(name), nullptr, &types[i - 1], nullptr, nullptr, nullptr));
        }
        Row out;
        for (;;) {
            auto status = SQLFetch(st);
            if (status == SQL_NO_DATA) break;
            stmt_.check(status);
            for (SQLUSMALLINT i = 1; i <= cols; ++i)
                out.push_back(read(stmt_, i, types[i - 1]));
        }
        return Result(cols, std::move(out));
    }
};

class OdbcSession final : public Session {
    Handle<SQL_HANDLE_ENV> env_{SQL_NULL_HANDLE};
    Handle<SQL_HANDLE_DBC> dbc_;
    bool tx_{};
    SQLHANDLE environment() {
        env_.check(
            SQLSetEnvAttr(env_.value, SQL_ATTR_ODBC_VERSION, reinterpret_cast<SQLPOINTER>(SQL_OV_ODBC3), 0),
            ErrorCode::connection);
        return env_.value;
    }
    void finish(SQLSMALLINT how) {
        dbc_.check(SQLEndTran(SQL_HANDLE_DBC, dbc_.value, how), ErrorCode::unknown);
        tx_ = false;
        dbc_.check(SQLSetConnectAttr(dbc_.value, SQL_ATTR_AUTOCOMMIT,
                                     reinterpret_cast<SQLPOINTER>(SQL_AUTOCOMMIT_ON), 0),
                   ErrorCode::unknown);
    }

public:
    explicit OdbcSession(const PoolOptions& opts) : dbc_(environment()) {
        const auto& s = opts.dsn;
        if (s.empty() || s.find('\0') != std::string::npos || !std::in_range<SQLSMALLINT>(s.size()))
            throw std::invalid_argument("invalid ODBC connection string");
        auto dsn = reinterpret_cast<SQLCHAR*>(const_cast<char*>(s.c_str()));
        dbc_.check(
            SQLDriverConnect(dbc_.value, nullptr, dsn, s.size(), nullptr, 0, nullptr, SQL_DRIVER_NOPROMPT),
            ErrorCode::connection);
    }
    ~OdbcSession() override {
        if (tx_) SQLEndTran(SQL_HANDLE_DBC, dbc_.value, SQL_ROLLBACK);
        SQLDisconnect(dbc_.value);
    }
    std::unique_ptr<Prepared> prepare(std::string_view sql) override {
        return std::make_unique<OdbcPrepared>(dbc_.value, sql);
    }
    Result query(std::string_view sql, std::span<const Value> args) override {
        return prepare(sql)->execute(args);
    }
    void begin() override {
        dbc_.check(SQLSetConnectAttr(dbc_.value, SQL_ATTR_AUTOCOMMIT,
                                     reinterpret_cast<SQLPOINTER>(SQL_AUTOCOMMIT_OFF), 0));
        tx_ = true;
    }
    void commit() override { finish(SQL_COMMIT); }
    void rollback() override { finish(SQL_ROLLBACK); }
    // ODBC has no portable session-wide reset. Discard on return.
    bool reset() noexcept override { return false; }
    Capabilities capabilities() const noexcept override {
        return {Support::native, Support::emulated, Support::emulated};
    }
};
} // namespace
std::unique_ptr<Session> open_odbc(const PoolOptions& opts) {
    return std::make_unique<OdbcSession>(opts);
}
} // namespace axon::db
