#include "../sql.hpp"
#include <mysql.h>

#include <array>
#include <cstring>

namespace axon::db {
namespace {
using Client = std::unique_ptr<MYSQL, decltype(&mysql_close)>;
using Handle = std::unique_ptr<MYSQL_STMT, decltype(&mysql_stmt_close)>;

[[noreturn]] void fail(const char* state, unsigned native) {
    const std::string_view sqlstate = state ? state : "";
    ErrorCode code = ErrorCode::query;
    if (sqlstate.starts_with("23"))
        code = ErrorCode::constraint;
    else if (sqlstate.starts_with("08") || native == 2006 || native == 2013 || native == 2055)
        code = ErrorCode::unknown;
    else if (native == 1205 || native == 1213)
        code = ErrorCode::busy;
    throw Error("MySQL operation failed", std::string(sqlstate), code, static_cast<int>(native));
}

MYSQL_BIND parameter(const Value& v) {
    MYSQL_BIND b{};
    if (auto p = std::get_if<std::int64_t>(&v)) {
        b.buffer_type = MYSQL_TYPE_LONGLONG;
        b.buffer = const_cast<std::int64_t*>(p);
    } else if (auto p = std::get_if<double>(&v)) {
        b.buffer_type = MYSQL_TYPE_DOUBLE;
        b.buffer = const_cast<double*>(p);
    } else if (auto p = std::get_if<std::string>(&v)) {
        b.buffer_type = MYSQL_TYPE_STRING;
        b.buffer = const_cast<char*>(p->data());
        b.buffer_length = p->size();
    } else if (auto p = std::get_if<Blob>(&v)) {
        b.buffer_type = MYSQL_TYPE_BLOB;
        b.buffer = p->empty() ? static_cast<void*>(const_cast<char*>("")) : const_cast<std::byte*>(p->data());
        b.buffer_length = p->size();
    } else
        b.buffer_type = MYSQL_TYPE_NULL;
    return b;
}

struct Cell {
    unsigned long length{};
    my_bool null{}, err{};
    std::array<char, 256> small{};
    std::int64_t integer{};
    std::uint64_t positive{};
    double real{};
    MYSQL_BIND output(const MYSQL_FIELD& field) {
        MYSQL_BIND b{};
        b.length = &length;
        b.is_null = &null;
        b.error = &err;
        switch (field.type) {
        case MYSQL_TYPE_TINY:
        case MYSQL_TYPE_SHORT:
        case MYSQL_TYPE_INT24:
        case MYSQL_TYPE_LONG:
        case MYSQL_TYPE_LONGLONG:
            b.buffer_type = MYSQL_TYPE_LONGLONG;
            b.is_unsigned = (field.flags & UNSIGNED_FLAG) != 0;
            b.buffer = b.is_unsigned ? static_cast<void*>(&positive) : &integer;
            break;
        case MYSQL_TYPE_FLOAT:
        case MYSQL_TYPE_DOUBLE:
            b.buffer_type = MYSQL_TYPE_DOUBLE;
            b.buffer = &real;
            break;
        default:
            // Binary strings and text share the protocol's BLOB type.
            b.buffer_type = field.charsetnr == 63 &&
                                    (field.type == MYSQL_TYPE_STRING || field.type == MYSQL_TYPE_VAR_STRING ||
                                     (field.type >= MYSQL_TYPE_TINY_BLOB && field.type <= MYSQL_TYPE_BLOB))
                                ? MYSQL_TYPE_BLOB
                                : MYSQL_TYPE_STRING;
            b.buffer = small.data();
            b.buffer_length = small.size();
        }
        return b;
    }
    Value read(MYSQL_STMT* stmt, MYSQL_BIND b, unsigned i) {
        if (null) return {};
        if (b.buffer_type == MYSQL_TYPE_LONGLONG) {
            if (err || (b.is_unsigned && positive > INT64_MAX))
                throw std::out_of_range("MySQL integer overflow");
            return b.is_unsigned ? static_cast<std::int64_t>(positive) : integer;
        }
        if (b.buffer_type == MYSQL_TYPE_DOUBLE) {
            if (err) throw std::out_of_range("MySQL numeric overflow");
            return real;
        }
        auto fill = [&](auto& out) {
            if (length <= small.size()) {
                if (length) std::memcpy(out.data(), small.data(), length);
            } else {
                b.buffer = out.data();
                b.buffer_length = length;
                err = false;
                if (mysql_stmt_fetch_column(stmt, &b, i, 0) || err || length != out.size())
                    throw Error("MySQL column retrieval failed");
            }
        };
        if (b.buffer_type == MYSQL_TYPE_BLOB) {
            Blob out(length);
            fill(out);
            return out;
        }
        std::string out(length, '\0');
        fill(out);
        return out;
    }
};

class MyPrepared final : public Prepared {
    Handle stmt_;
    MYSQL* client_;
    const bool& tx_;
    bool transaction_safe_{};
    [[noreturn]] void error() const { fail(mysql_stmt_sqlstate(stmt_.get()), mysql_stmt_errno(stmt_.get())); }

public:
    MyPrepared(MYSQL* client, std::string_view sql, const bool& tx)
        : stmt_(mysql_stmt_init(client), mysql_stmt_close), client_(client), tx_(tx) {
        if (!stmt_) throw Error("MySQL statement allocation failed");
        // Do not allow implicit-commit commands to invalidate the outer
        // transaction. A batch can begin after the statement was prepared.
        const auto verb = detail::parse(sql, Driver::mysql, false).verb;
        transaction_safe_ = verb == "INSERT" || verb == "SELECT" || verb == "DELETE" || verb == "UPDATE" ||
                            verb == "REPLACE" || verb == "WITH";
        if (mysql_stmt_prepare(stmt_.get(), sql.data(), sql.size())) error();
    }
    Result execute(std::span<const Value> input) override {
        if (tx_ && !transaction_safe_)
            throw Error("MySQL transaction requires DML or SELECT", {}, ErrorCode::unsupported);
        auto st = stmt_.get();
        if (input.size() != mysql_stmt_param_count(st))
            throw Error("MySQL parameter count mismatch", {}, ErrorCode::invalid);
        std::vector<MYSQL_BIND> parameters;
        parameters.reserve(input.size());
        for (const auto& value : input)
            parameters.push_back(parameter(value));
        if (!parameters.empty() && mysql_stmt_bind_param(st, parameters.data())) error();
        if (mysql_stmt_execute(st)) error();
        struct Cleanup {
            MYSQL_STMT* stmt;
            ~Cleanup() { mysql_stmt_free_result(stmt); }
        } cleanup{st};
        if (bool(client_->server_status & SERVER_STATUS_IN_TRANS) != tx_)
            throw Error("unexpected MySQL transaction state", {}, ErrorCode::unknown);

        const auto cols = mysql_stmt_field_count(st);
        if (!cols) return Result(0, {}, mysql_stmt_affected_rows(st));
        std::unique_ptr<MYSQL_RES, decltype(&mysql_free_result)> metadata(mysql_stmt_result_metadata(st),
                                                                          mysql_free_result);
        if (!metadata) error();
        auto fields = mysql_fetch_fields(metadata.get());
        std::vector<Cell> cells(cols);
        std::vector<MYSQL_BIND> bindings(cols);
        for (unsigned i = 0; i < cols; ++i)
            bindings[i] = cells[i].output(fields[i]);
        if (mysql_stmt_bind_result(st, bindings.data())) error();
        Row values;
        for (;;) {
            const auto status = mysql_stmt_fetch(st);
            if (status == MYSQL_NO_DATA) break;
            if (status != 0 && status != MYSQL_DATA_TRUNCATED) error();
            for (unsigned i = 0; i < cols; ++i)
                values.push_back(cells[i].read(st, bindings[i], i));
        }
        if (mysql_stmt_more_results(st))
            throw Error("multiple MySQL result sets unsupported", {}, ErrorCode::unknown);
        return Result(static_cast<int>(cols), std::move(values));
    }
};

class MySession final : public Session {
    Client client_{mysql_init(nullptr), mysql_close};
    std::string database_;
    bool tx_{};

public:
    explicit MySession(const PoolOptions& opts) : database_(opts.database) {
        if (opts.database.empty() || !opts.dsn.empty() || opts.port > 65535 ||
            (!opts.socket.empty() && (!opts.host.empty() || opts.port)))
            throw std::invalid_argument("specify MySQL database and either host/port or socket");
        auto con = client_.get();
        unsigned disable{};
        my_bool reconnect = false;
        unsigned timeout = 5;
        const unsigned protocol =
            opts.port || !opts.host.empty() ? MYSQL_PROTOCOL_TCP : MYSQL_PROTOCOL_SOCKET;
        if (!con || mysql_options(con, MYSQL_OPT_RECONNECT, &reconnect) ||
            mysql_options(con, MYSQL_OPT_PROTOCOL, &protocol) ||
            mysql_options(con, MYSQL_OPT_LOCAL_INFILE, &disable) ||
            mysql_options(con, MYSQL_OPT_CONNECT_TIMEOUT, &timeout) ||
            mysql_options(con, MYSQL_SET_CHARSET_NAME, "utf8mb4") ||
            !mysql_real_connect(con, opts.host.empty() ? "localhost" : opts.host.c_str(), opts.user.c_str(),
                                opts.password.c_str(), opts.database.c_str(), opts.port,
                                opts.socket.empty() ? nullptr : opts.socket.c_str(), 0))
            throw Error("MySQL connection failed", con ? mysql_sqlstate(con) : "", ErrorCode::connection,
                        con ? static_cast<int>(mysql_errno(con)) : 0);
    }
    std::unique_ptr<Prepared> prepare(std::string_view sql) override {
        return std::make_unique<MyPrepared>(client_.get(), sql, tx_);
    }
    Result query(std::string_view sql, std::span<const Value> args) override {
        return prepare(sql)->execute(args);
    }
    void begin() override {
        auto c = client_.get();
        if (mysql_query(c, "START TRANSACTION")) fail(mysql_sqlstate(c), mysql_errno(c));
        tx_ = true;
    }
    void commit() override {
        auto c = client_.get();
        if (!(c->server_status & SERVER_STATUS_IN_TRANS) || mysql_commit(c))
            throw Error("MySQL commit outcome unknown", {}, ErrorCode::unknown);
        tx_ = false;
    }
    void rollback() override {
        if (mysql_rollback(client_.get())) throw Error("MySQL rollback failed", {}, ErrorCode::connection);
        tx_ = false;
    }
    bool reset() noexcept override {
        return !tx_ && !mysql_reset_connection(client_.get()) &&
               !mysql_select_db(client_.get(), database_.c_str()) &&
               !mysql_set_character_set(client_.get(), "utf8mb4");
    }
    Capabilities capabilities() const noexcept override {
        return {Support::native, Support::emulated, Support::emulated};
    }
};
} // namespace

std::unique_ptr<Session> open_mysql(const PoolOptions& opts) {
    return std::make_unique<MySession>(opts);
}
} // namespace axon::db
