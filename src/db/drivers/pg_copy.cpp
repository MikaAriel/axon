#include <axon/db/pg_copy.hpp>
#include <axon/db/trace.hpp>
#include <libpq-fe.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <poll.h>

namespace axon::db {
namespace {
using Reply = std::unique_ptr<PGresult, decltype(&PQclear)>;
using Deadline = PgCopyWriter::Deadline;

std::string identifier(std::string_view id) {
    // No truncation, interpolation of syntax, or dependence on search_path.
    if (id.empty() || id.size() > 63 ||
        id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") != id.npos)
        throw std::invalid_argument("invalid COPY identifier");
    return "\"" + std::string(id) + "\"";
}

int remaining(Deadline due) {
    const auto now = trace::Clock::now();
    if (due <= now) throw Error("COPY deadline expired", {}, ErrorCode::timeout);
    auto ms = std::chrono::ceil<std::chrono::milliseconds>(due - now).count();
    return ms > INT_MAX ? INT_MAX : static_cast<int>(ms);
}
void require(bool ok) {
    if (!ok) throw Error("PostgreSQL COPY connection failed", {}, ErrorCode::connection);
}

short wait(PGconn* c, short events, Deadline due) {
    pollfd fd{PQsocket(c), events, 0};
    require(fd.fd >= 0);
    for (;;) {
        int rc = ::poll(&fd, 1, remaining(due));
        if (!rc || (rc < 0 && errno == EINTR)) continue;
        require(rc > 0 && (fd.revents & events));
        return fd.revents;
    }
}
} // namespace

struct PgCopyWriter::Impl {
    std::unique_ptr<PGconn, decltype(&PQfinish)> conn{nullptr, PQfinish};
    std::string inspect, copy;
    std::array<char, 65536> buffer;
    std::size_t used{};

    Impl(const PoolOptions& options, std::string_view schema, std::string_view table, Deadline due) {
        if (options.driver != Driver::postgresql || options.dsn.empty() || options.dsn.contains('\0'))
            throw std::invalid_argument("invalid PostgreSQL COPY options");
        const auto target = identifier(schema) + "." + identifier(table);
        const std::string columns = "sensor_id,sample_ns,revision,value";
        inspect = "SELECT " + columns + " FROM " + target + " LIMIT 0";
        copy = "COPY " + target + "(" + columns + ") FROM STDIN (FORMAT binary)";
        trace::Timer timer(trace::Stage::connect);
        remaining(due);
        const char* keys[]{"dbname", nullptr};
        const char* values[]{options.dsn.c_str(), nullptr};
        conn.reset(PQconnectStartParams(keys, values, 1));
        require(conn && PQstatus(conn.get()) != CONNECTION_BAD);
        PQsetNoticeProcessor(conn.get(), [](void*, const char*) {}, nullptr);
        auto status = PGRES_POLLING_WRITING;
        while (status != PGRES_POLLING_OK) {
            require(status == PGRES_POLLING_WRITING || status == PGRES_POLLING_READING);
            wait(conn.get(), status == PGRES_POLLING_WRITING ? POLLOUT : POLLIN, due);
            remaining(due);
            status = PQconnectPoll(conn.get());
        }
        require(PQsetnonblocking(conn.get(), 1) == 0);
        remaining(due);
    }

    void flush(Deadline due) {
        for (;;) {
            remaining(due);
            int pending = PQflush(conn.get());
            require(pending >= 0);
            if (!pending) return;
            if (wait(conn.get(), POLLIN | POLLOUT, due) & POLLIN) require(PQconsumeInput(conn.get()));
        }
    }
    Reply next(Deadline due) {
        remaining(due);
        while (PQisBusy(conn.get())) {
            wait(conn.get(), POLLIN, due);
            require(PQconsumeInput(conn.get()));
        }
        return {PQgetResult(conn.get()), PQclear};
    }

    Reply command(const char* sql, ExecStatusType expected, Deadline due) {
        remaining(due);
        if (sql) require(PQsendQuery(conn.get(), sql));
        flush(due);
        auto reply = next(due);
        require(reply != nullptr);
        if (PQresultStatus(reply.get()) != expected) {
            auto code = PQresultErrorField(reply.get(), PG_DIAG_SQLSTATE);
            std::string state = code ? code : "";
            throw Error("PostgreSQL COPY command failed", state,
                        state.starts_with("23") ? ErrorCode::constraint : ErrorCode::query);
        }
        if (expected != PGRES_COPY_IN) require(!next(due));
        return reply;
    }

    // Bound queued output to one application chunk plus libpq's own buffers.
    void send(Deadline due) {
        for (;;) {
            remaining(due);
            const int rc = used ? PQputCopyData(conn.get(), buffer.data(), static_cast<int>(used))
                                : PQputCopyEnd(conn.get(), nullptr);
            require(rc >= 0);
            flush(due);
            if (rc) break;
        }
        used = 0;
    }
    template <class T> void put(T value) {
        if constexpr (std::endian::native == std::endian::little) value = std::byteswap(value);
        std::memcpy(buffer.data() + used, &value, sizeof(value));
        used += sizeof(value);
    }
    void field(std::uint64_t bits) {
        put(std::uint32_t{8});
        put(bits);
    }

    void transfer(std::span<const PgObservation> rows, Deadline due) {
        trace::Timer timer(trace::Stage::query);
        // Check OIDs before binary transfer. An equal-width type mismatch
        // could otherwise silently reinterpret the bits. The transaction's
        // relation lock spans this check through the final COPY.
        auto schema = command(inspect.c_str(), PGRES_TUPLES_OK, due);
        if (PQnfields(schema.get()) != 4 || PQftype(schema.get(), 0) != 20 ||
            PQftype(schema.get(), 1) != 20 || PQftype(schema.get(), 2) != 20 ||
            PQftype(schema.get(), 3) != 701)
            throw Error("COPY requires int8,int8,int8,float8", {}, ErrorCode::invalid);
        auto ready = command(copy.c_str(), PGRES_COPY_IN, due);
        require(PQbinaryTuples(ready.get()) && PQnfields(ready.get()) == 4);
        static_assert(std::endian::native == std::endian::little || std::endian::native == std::endian::big);
        static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
        constexpr char header[19] = "PGCOPY\n\xff\r\n"; // NUL, zero flags and extension length
        std::memcpy(buffer.data(), header, sizeof(header));
        used = sizeof(header);
        for (const auto& row : rows) {
            if (used + 50 + 2 > buffer.size()) send(due);
            if (!std::isfinite(row.value)) throw Error("nonfinite COPY value", {}, ErrorCode::invalid);
            put(std::uint16_t{4});
            field(row.sensor_id);
            field(row.sample_ns);
            field(row.revision);
            field(std::bit_cast<std::uint64_t>(row.value));
        }
        put(std::uint16_t{0xffff});
        send(due);
        send(due); // Empty buffer denotes CopyDone.
        auto done = command(nullptr, PGRES_COMMAND_OK, due);
        const std::string_view count = PQcmdTuples(done.get());
        if (count != std::to_string(rows.size()) || PQtransactionStatus(conn.get()) != PQTRANS_INTRANS)
            throw Error("unexpected COPY count or transaction state");
    }
};

PgCopyWriter::PgCopyWriter(const PoolOptions& options, std::string_view schema,
                           std::string_view table, Deadline due)
    : impl_(std::make_unique<Impl>(options, schema, table, std::min(due, trace::deadline()))) {}
PgCopyWriter::~PgCopyWriter() = default;
PgCopyWriter::PgCopyWriter(PgCopyWriter&&) noexcept = default;
PgCopyWriter& PgCopyWriter::operator=(PgCopyWriter&&) noexcept = default;

PgCopyResult PgCopyWriter::write(std::span<const PgObservation> rows, Deadline due) {
    if (!impl_) throw Error("inactive COPY writer", {}, ErrorCode::connection);
    if (rows.empty() || rows.size() > (UINT64_MAX - 21) / 50)
        throw std::invalid_argument("invalid COPY row count");
    due = std::min(due, trace::deadline());
    remaining(due);
    bool committing = false;
    try {
        {
            trace::Timer timer(trace::Stage::begin);
            impl_->command("BEGIN", PGRES_COMMAND_OK, due);
        }
        if (auto* sample = trace::detail::current) sample->rows_submitted += rows.size();
        impl_->transfer(rows, due);
        trace::Timer timer(trace::Stage::commit);
        remaining(due);
        committing = true;
        auto reply = [&] {
            try {
                return impl_->command("COMMIT", PGRES_COMMAND_OK, due);
            } catch (const Error& e) {
                // A deferred constraint rejection is a definite server response.
                if (e.code == ErrorCode::constraint) committing = false;
                throw;
            }
        }();
        require(std::string_view(PQcmdStatus(reply.get())) == "COMMIT" &&
                PQtransactionStatus(impl_->conn.get()) == PQTRANS_IDLE);
        return {rows.size(), 21 + 50 * std::uint64_t(rows.size())};
    } catch (...) {
        impl_.reset(); // Closing rolls back an unfinished transaction, also mid-COPY.
        if (committing) throw Error("COPY commit outcome unknown", {}, ErrorCode::unknown);
        throw;
    }
}
} // namespace axon::db
