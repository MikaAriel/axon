#include <axon/db/trace.hpp>
#include "../decode.hpp"
#include <libpq-fe.h>

#include <bit>
#include <cstring>
#include <cerrno>
#include <exception>
#include <climits>
#include <poll.h>

namespace axon::db {
namespace {
using Conn = std::unique_ptr<PGconn, decltype(&PQfinish)>;
using Reply = std::unique_ptr<PGresult, decltype(&PQclear)>;
Reply own(PGresult* r) {
    return {r, PQclear};
}

Error failure(PGresult* r) {
    const char* code = r ? PQresultErrorField(r, PG_DIAG_SQLSTATE) : nullptr;
    if (!code) return Error("PostgreSQL outcome unknown", {}, ErrorCode::unknown);
    std::string_view s(code);
    return Error("PostgreSQL operation failed", code,
                 s.starts_with("23")   ? ErrorCode::constraint
                 : s.starts_with("08") ? ErrorCode::unknown
                 : s == "57014"        ? ErrorCode::timeout
                 : s == "55P03"        ? ErrorCode::busy
                                       : ErrorCode::query);
}
std::uint64_t affected(PGresult* r) {
    const std::string_view text(PQcmdTuples(r));
    if (text.empty()) return 0;
    std::uint64_t n{};
    auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), n);
    if (ec != std::errc{} || end != text.data() + text.size()) throw Error("invalid PostgreSQL row count");
    return n;
}

Value column(PGresult* r, int i, int j) {
    if (PQgetisnull(r, i, j)) return std::monostate{};
    auto p = PQgetvalue(r, i, j);
    if (PQftype(r, j) == 17) { // bytea, in either supported text encoding
        std::size_t length = 0;
        std::unique_ptr<unsigned char, decltype(&PQfreemem)> decoded(
            PQunescapeBytea(reinterpret_cast<unsigned char*>(p), &length), PQfreemem);
        if (!decoded) throw std::bad_alloc();
        auto bytes = reinterpret_cast<const std::byte*>(decoded.get());
        return Blob(bytes, bytes + length);
    }
    return std::string(p, PQgetlength(r, i, j));
}
class PgRows final : public detail::Rows {
    Reply result_;

public:
    explicit PgRows(Reply r) : result_(std::move(r)) {}
    int rows() const noexcept override { return PQntuples(result_.get()); }
    int columns() const noexcept override { return PQnfields(result_.get()); }
    Value value(int i, int j) const override { return column(result_.get(), i, j); }
    std::optional<std::string> text(int i, int j) const override {
        if (PQgetisnull(result_.get(), i, j)) return std::nullopt;
        return std::string(PQgetvalue(result_.get(), i, j), PQgetlength(result_.get(), i, j));
    }
};

struct Arguments {
    std::vector<std::string> numbers;
    std::vector<const char*> values;
    std::vector<int> lengths, formats;
    int count;
    explicit Arguments(std::span<const Value> args) {
        if (args.size() > 65535) throw std::invalid_argument("too many PostgreSQL parameters");
        count = static_cast<int>(args.size());
        numbers.reserve(count);
        values.resize(count);
        lengths.resize(count);
        formats.resize(count);
        for (int i = 0; i < count; ++i) {
            auto& a = args[i];
            if (auto b = std::get_if<Blob>(&a)) {
                if (b->size() > INT_MAX) throw std::length_error("PostgreSQL BLOB too large");
                values[i] = b->empty() ? "" : reinterpret_cast<const char*>(b->data());
                lengths[i] = static_cast<int>(b->size());
                formats[i] = 1;
            } else if (auto p = std::get_if<std::string>(&a)) {
                if (p->contains('\0')) throw std::invalid_argument("embedded NUL in PostgreSQL text");
                if (p->size() > INT_MAX) throw std::length_error("PostgreSQL text too large");
                values[i] = p->c_str();
            } else if (auto n = std::get_if<std::int64_t>(&a))
                values[i] = numbers.emplace_back(std::to_string(*n)).c_str();
            else if (auto d = std::get_if<double>(&a)) {
                char buf[64];
                auto e = std::to_chars(buf, buf + sizeof(buf), *d);
                if (e.ec != std::errc{}) throw Error("numeric parameter conversion failed");
                values[i] = numbers.emplace_back(buf, e.ptr).c_str();
            }
        }
    }
};

class Pg final : public Session {
    Conn conn_{nullptr, PQfinish};

public:
    bool tx{}, streaming{}, dead{};
    std::size_t max_rows, max_bytes;
    std::uint64_t counter{};
    explicit Pg(const PoolOptions& o) : max_rows(o.pipeline_rows), max_bytes(o.pipeline_bytes) {
        const char* keys[] = {"connect_timeout", "dbname", nullptr};
        const char* values[] = {"5", o.dsn.c_str(), nullptr};
        conn_.reset(PQconnectdbParams(keys, values, 1));
        if (!conn_ || PQstatus(conn_.get()) != CONNECTION_OK)
            throw Error("PostgreSQL connection failed", {}, ErrorCode::connection);
    }
    void discard() noexcept {
        dead = true;
        conn_.reset();
    }
    PGconn* db() const {
        if (dead || PQstatus(conn_.get()) != CONNECTION_OK)
            throw Error("PostgreSQL connection unavailable", {}, ErrorCode::connection);
        return conn_.get();
    }
    void status() {
        if (PQtransactionStatus(db()) != (tx ? PQTRANS_INTRANS : PQTRANS_IDLE)) {
            dead = true;
            throw Error("unexpected PostgreSQL transaction status", {}, ErrorCode::unknown);
        }
    }
    Result finish(Reply r) {
        if (!r ||
            (PQresultStatus(r.get()) != PGRES_TUPLES_OK && PQresultStatus(r.get()) != PGRES_COMMAND_OK)) {
            if (!r || PQresultStatus(r.get()) != PGRES_FATAL_ERROR || PQstatus(conn_.get()) != CONNECTION_OK)
                dead = true;
            throw failure(r.get());
        }
        status();
        auto n = affected(r.get());
        return Result(std::make_shared<PgRows>(std::move(r)), n);
    }
    Result query(std::string_view sql, std::span<const Value> args) override {
        Arguments p(args);
        return finish(own(PQexecParams(db(), std::string(sql).c_str(), p.count, nullptr, p.values.data(),
                                       p.lengths.data(), p.formats.data(), 0)));
    }
    std::unique_ptr<Prepared> prepare(std::string_view sql) override;
    std::unique_ptr<RowStream> stream(std::string_view sql, std::span<const Value> args) override;
    void command(const char* sql) {
        auto r = own(PQexec(db(), sql));
        if (!r || PQresultStatus(r.get()) != PGRES_COMMAND_OK) throw failure(r.get());
    }
    void begin() override {
        command("BEGIN");
        tx = true;
        status();
    }
    void commit() override {
        if (PQtransactionStatus(db()) != PQTRANS_INTRANS) throw Error("aborted PostgreSQL transaction");
        auto r = own(PQexec(db(), "COMMIT"));
        if (!r || PQresultStatus(r.get()) != PGRES_COMMAND_OK) throw failure(r.get());
        if (std::string_view(PQcmdStatus(r.get())) != "COMMIT")
            throw Error("PostgreSQL transaction rolled back");
        tx = false;
        status();
    }
    void rollback() override {
        if (PQtransactionStatus(db()) != PQTRANS_IDLE) command("ROLLBACK");
        tx = false;
        status();
    }
    bool reset() noexcept override {
        try {
            if (streaming || dead) return false;
            rollback();
            command("DISCARD ALL");
            return PQtransactionStatus(db()) == PQTRANS_IDLE;
        } catch (...) {
            return false;
        }
    }
    Capabilities capabilities() const noexcept override {
#ifdef LIBPQ_HAS_PIPELINING
        if (max_rows && max_bytes) return {Support::native, Support::native, Support::native};
#endif
        return {Support::native, Support::emulated, Support::native};
    }
};

// Unaligned binary fields use network byte order. Accept only the declared
// wire widths of int2, int4, int8, float4 and float8. Never parse text cells.
template <class T> T binary(PGresult* r, int column) {
    if (PQgetlength(r, 0, column) != static_cast<int>(sizeof(T)))
        detail::invalid_batch("NULL or invalid PostgreSQL binary field length");
    auto p = reinterpret_cast<const unsigned char*>(PQgetvalue(r, 0, column));
    using Word = std::conditional_t<sizeof(T) == 8, std::uint64_t,
                    std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint16_t>>;
    Word bits{};
    // PQgetvalue may point at any byte boundary. A fixed-size memcpy
    // allows a single unaligned load on targets that support it.
    static_assert(sizeof(Word) == sizeof(T));
#if defined(AXON_WITH_PG_BYTESWAP) && AXON_WITH_PG_BYTESWAP
    if constexpr (std::endian::native == std::endian::big) {
        std::memcpy(&bits, p, sizeof bits);
#if defined(__cpp_lib_byteswap) && __cpp_lib_byteswap >= 202110L
    } else if constexpr (std::endian::native == std::endian::little) {
        std::memcpy(&bits, p, sizeof bits);
        bits = std::byteswap(bits);
#endif
    } else
#endif
    {
        for (std::size_t i = 0; i < sizeof(T); ++i)
            bits = static_cast<Word>((bits << 8) | p[i]);
    }
    return std::bit_cast<T>(bits);
}

std::int64_t integer(PGresult* r, int column, Oid type) {
    switch (type) {
    case 21: return binary<std::int16_t>(r, column);
    case 23: return binary<std::int32_t>(r, column);
    case 20: return binary<std::int64_t>(r, column);
    default: detail::invalid_batch("PostgreSQL batch requires integer keys and numeric features");
    }
}

void decode_row(PGresult* r, const BatchView& out, std::size_t row) {
    trace::Timer decode(trace::Stage::decode);
    const auto keys = out.key_columns();
    if (row >= out.rows) detail::invalid_batch("too many PostgreSQL rows");
    if (PQntuples(r) != 1 || PQnfields(r) != static_cast<int>(keys + out.columns))
        detail::invalid_batch("PostgreSQL batch column count mismatch");
    if (!row) {
        for (int j = 0; j < PQnfields(r); ++j) {
            if (PQfformat(r, j) != 1) detail::invalid_batch("expected PostgreSQL binary results");
            if (!out.names.empty() && (!PQfname(r, j) || out.names[j] != PQfname(r, j)))
                detail::invalid_batch("PostgreSQL column name mismatch");
        }
    }
    for (std::size_t j = 0; j < keys; ++j) {
        const int k = static_cast<int>(j);
        if (integer(r, k, PQftype(r, k)) != out.expected_keys[row * keys + j])
            detail::invalid_batch("PostgreSQL batch key mismatch");
    }
    auto dst = out.values.data() + row * out.pitch();
    for (std::size_t j = 0; j < out.columns; ++j) {
        const int k = static_cast<int>(keys + j);
        const auto type = PQftype(r, k);
        if (type == 700)
            dst[j] = detail::feature(binary<float>(r, k));
        else if (type == 701)
            dst[j] = detail::feature(binary<double>(r, k));
        else
            dst[j] = static_cast<float>(integer(r, k, type));
    }
}

// Flush and consume together, also when the server sends a reply before
// the request is fully flushed. Only libpq touches its (possibly TLS) socket.
Reply next_reply(PGconn* c) {
    for (;;) {
        int timeout = trace::poll_timeout_ms();
        if (timeout == 0) throw Error("PostgreSQL read deadline expired", {}, ErrorCode::timeout);
        const int flush = PQflush(c);
        if (flush < 0) throw Error("PostgreSQL flush failed", {}, ErrorCode::connection);
        if (!flush && !PQisBusy(c)) return own(PQgetResult(c));
        pollfd fd{PQsocket(c), static_cast<short>(POLLIN | (flush ? POLLOUT : 0)), 0};
        if (fd.fd < 0) throw Error("PostgreSQL socket unavailable", {}, ErrorCode::connection);
        const int rc = ::poll(&fd, 1, timeout);
        if (rc == 0 || (rc < 0 && errno == EINTR)) continue;
        if (rc < 0 || (fd.revents & POLLNVAL))
            throw Error("PostgreSQL poll failed", {}, ErrorCode::connection);
        if ((fd.revents & (POLLIN | POLLERR | POLLHUP)) && !PQconsumeInput(c))
            throw Error("PostgreSQL receive failed", {}, ErrorCode::connection);
    }
}

class PgStatement final : public BatchPrepared {
    Pg& session;
    std::string name, drop;

    void read_into(std::span<const Value> args, const BatchView& out) override {
        Arguments p(args);
        auto c = session.db();
        std::size_t rows = 0;
        std::exception_ptr invalid;
        std::optional<Error> error;
        bool complete = false;
        detail::check_read_deadline();
        try {
            if (PQsetnonblocking(c, 1) != 0 ||
                !PQsendQueryPrepared(c, name.c_str(), p.count, p.values.data(),
                                     p.lengths.data(), p.formats.data(), 1) ||
                !PQsetSingleRowMode(c))
                throw Error("PostgreSQL binary stream unavailable", {}, ErrorCode::connection);
            while (auto r = next_reply(c)) {
                if (complete || error)
                    throw Error("unexpected PostgreSQL result", {}, ErrorCode::connection);
                switch (PQresultStatus(r.get())) {
                case PGRES_SINGLE_TUPLE:
                    // Even a client-side validation error must drain the
                    // remaining replies before this lease can be reused.
                    if (!invalid) {
                        try {
                            decode_row(r.get(), out, rows);
                            ++rows;
                        } catch (...) {
                            invalid = std::current_exception();
                        }
                    }
                    break;
                case PGRES_TUPLES_OK:
                    complete = true;
                    break;
                case PGRES_FATAL_ERROR:
                    error = failure(r.get());
                    break;
                default:
                    throw Error("invalid PostgreSQL stream status", {}, ErrorCode::connection);
                }
            }
            if ((!complete && !error) || PQstatus(c) != CONNECTION_OK || PQsetnonblocking(c, 0) != 0)
                throw Error("incomplete PostgreSQL binary stream", {}, ErrorCode::connection);
        } catch (...) {
            // Includes an in-flight timeout. Closing the transport cannot
            // certify cancellation on the server. Never pool this session.
            session.discard();
            throw;
        }
        if (error) throw *error;
        session.status();
        if (invalid) std::rethrow_exception(invalid);
        if (rows != out.rows) detail::invalid_batch("too few PostgreSQL rows");
    }

public:
    PgStatement(Pg& owner, std::string_view sql)
        : session(owner), name("axon_" + std::to_string(++owner.counter)), drop("DEALLOCATE " + name) {
        session.finish(own(PQprepare(session.db(), name.c_str(), std::string(sql).c_str(), 0, nullptr)));
    }
    ~PgStatement() override {
        // DISCARD ALL reclaims names deferred during a stream or an aborted transaction.
        try {
            if (!session.streaming && PQtransactionStatus(session.db()) != PQTRANS_INERROR)
                session.command(drop.c_str());
        } catch (...) {
            session.dead = true;
        }
    }
    Result execute(std::span<const Value> args) override {
        Arguments p(args);
        return session.finish(own(PQexecPrepared(session.db(), name.c_str(), p.count, p.values.data(),
                                                 p.lengths.data(), p.formats.data(), 0)));
    }
#ifdef LIBPQ_HAS_PIPELINING
    std::uint64_t batch(std::span<const Row> rows) override {
        if (!session.max_rows || !session.max_bytes || rows.size() < 2) return Prepared::batch(rows);
        // Keep the transaction open across flush boundaries. A failed command
        // must still be followed through PIPELINE_SYNC before rollback.
        auto c = session.db();
        std::uint64_t n = 0;
        std::size_t start = 0;
        while (start < rows.size()) {
            std::size_t end = start, remaining = session.max_bytes;
            while (end < rows.size() && end - start < session.max_rows) {
                std::size_t bytes = 128;
                for (const auto& v : rows[end]) {
                    bytes += 32;
                    if (auto p = std::get_if<std::string>(&v)) bytes += p->size();
                    if (auto p = std::get_if<Blob>(&v)) bytes += p->size();
                    if (bytes > remaining) break;
                }
                if (bytes > remaining) break;
                remaining -= bytes;
                ++end;
            }
            if (end == start) throw std::length_error("row exceeds PostgreSQL pipeline byte budget");
            std::optional<Error> error;
            auto require = [](bool ok) {
                if (!ok) throw Error("PostgreSQL pipeline interrupted", {}, ErrorCode::unknown);
            };
            if (trace::poll_timeout_ms() == 0)
                throw Error("pipeline expired before send", {}, ErrorCode::timeout);
            try {
                std::size_t replies = end - start;
                bool separator = false;
                require(PQsetnonblocking(c, 1) == 0 && PQenterPipelineMode(c));
                for (; start < end; ++start) {
                    Arguments p(rows[start]);
                    require(PQsendQueryPrepared(c, name.c_str(), p.count, p.values.data(), p.lengths.data(),
                                                p.formats.data(), 0));
                }
                require(PQpipelineSync(c));
                if (auto* sample = trace::detail::current) ++sample->pipeline_syncs;
                for (;;) {
                    require(trace::poll_timeout_ms() != 0);
                    const int flush = PQflush(c);
                    require(flush >= 0);
                    if (flush || PQisBusy(c)) {
                        pollfd fd{PQsocket(c), static_cast<short>(POLLIN | (flush ? POLLOUT : 0)), 0};
                        require(fd.fd >= 0);
                        int rc;
                        do {
                            const int timeout = trace::poll_timeout_ms();
                            require(timeout != 0);
                            rc = ::poll(&fd, 1, timeout);
                        } while (rc < 0 && errno == EINTR);
                        require(rc > 0 && !(fd.revents & POLLNVAL));
                        if (fd.revents & (POLLIN | POLLERR | POLLHUP)) require(PQconsumeInput(c));
                        continue;
                    }
                    auto r = own(PQgetResult(c));
                    if (!r) {
                        require(separator && PQstatus(c) == CONNECTION_OK);
                        separator = false;
                        continue;
                    }
                    auto status = PQresultStatus(r.get());
                    if (status == PGRES_PIPELINE_SYNC) {
                        require(replies == 0);
                        break;
                    }
                    require(replies && status != PGRES_COPY_IN && status != PGRES_COPY_OUT &&
                            status != PGRES_COPY_BOTH);
                    --replies;
                    separator = true;
                    if (status == PGRES_COMMAND_OK || status == PGRES_TUPLES_OK) {
                        auto count = affected(r.get());
                        require(count <= UINT64_MAX - n);
                        n += count;
                    } else if (!error)
                        error = failure(r.get());
                }
                require(PQexitPipelineMode(c) && PQsetnonblocking(c, 0) == 0);
            } catch (...) {
                session.dead = true;
                throw;
            }
            if (error) throw *error;
            session.status();
        }
        return n;
    }
#endif
};

class PgStream final : public RowStream {
    Pg& session;
    bool complete{};

public:
    PgStream(Pg& pg, std::string_view sql, std::span<const Value> args) : session(pg) {
        Arguments p(args);
        auto c = pg.db();
        if (!PQsendQueryParams(c, std::string(sql).c_str(), p.count, nullptr, p.values.data(),
                               p.lengths.data(), p.formats.data(), 0) ||
            !PQsetSingleRowMode(c)) {
            pg.dead = true;
            throw Error("PostgreSQL stream unavailable", {}, ErrorCode::unknown);
        }
        pg.streaming = true;
    }
    ~PgStream() override {
        try {
            while (!session.dead) {
                auto r = own(PQgetResult(session.db()));
                if (!r) break;
                if (PQresultStatus(r.get()) != PGRES_SINGLE_TUPLE &&
                    PQresultStatus(r.get()) != PGRES_TUPLES_OK) {
                    session.dead = true;
                    break;
                }
            }
        } catch (...) {
            session.dead = true;
        }
        session.streaming = false;
    }
    bool next(Row& row) override {
        while (auto r = own(PQgetResult(session.db()))) {
            auto status = PQresultStatus(r.get());
            if (status == PGRES_TUPLES_OK) {
                complete = true;
                continue;
            }
            if (status != PGRES_SINGLE_TUPLE) {
                if (status != PGRES_FATAL_ERROR) session.dead = true;
                throw failure(r.get());
            }
            row.clear();
            for (int i = 0; i < PQnfields(r.get()); ++i)
                row.push_back(column(r.get(), 0, i));
            return true;
        }
        if (!complete) throw Error("incomplete PostgreSQL stream", {}, ErrorCode::unknown);
        session.status();
        return false;
    }
};

std::unique_ptr<Prepared> Pg::prepare(std::string_view sql) {
    return std::make_unique<PgStatement>(*this, sql);
}
std::unique_ptr<RowStream> Pg::stream(std::string_view sql, std::span<const Value> args) {
    return std::make_unique<PgStream>(*this, sql, args);
}
} // namespace
std::unique_ptr<Session> open_postgresql(const PoolOptions& options) {
    return std::make_unique<Pg>(options);
}
} // namespace axon::db
