#pragma once

#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace axon::db {

enum class Driver { postgresql, sqlite, mysql, mariadb, duckdb, odbc, adbc, custom };
enum class Support { unsupported, emulated, native };
struct Capabilities {
    Support prepared{}, batch{}, streaming{};
};

enum class ErrorCode { connection, query, constraint, busy, unsupported, unknown, timeout, invalid };
struct Error : std::runtime_error {
    explicit Error(const char* message, std::string state = {}, ErrorCode category = ErrorCode::query,
                   int native = 0)
        : std::runtime_error(message), sqlstate(std::move(state)), code(category), native_code(native) {}
    std::string sqlstate;
    ErrorCode code;
    int native_code;
};
struct PoolTimeout : Error {
    PoolTimeout() : Error("database pool wait timed out", {}, ErrorCode::timeout) {}
};

using Blob = std::vector<std::byte>;
using Value = std::variant<std::monostate, std::int64_t, double, std::string, Blob>;
using Row = std::vector<Value>;
using Params = std::vector<std::optional<std::string>>;

struct PoolOptions;
class Session;
using SessionFactory = std::unique_ptr<Session> (*)(const PoolOptions&);
struct PoolOptions {
    Driver driver{Driver::postgresql};
    std::string dsn{}, database{};
    std::size_t capacity{1};
    std::chrono::milliseconds busy_timeout{1000};
    std::string host{}, user{}, password{}, library{}, socket{};
    unsigned port{};
    bool sqlite_wal{};
    SessionFactory factory{};
    std::size_t pipeline_bytes{1024 * 1024};
    std::size_t pipeline_rows{64};
};

namespace detail {
struct Rows {
    virtual ~Rows() = default;
    virtual int rows() const noexcept = 0;
    virtual int columns() const noexcept = 0;
    virtual Value value(int row, int column) const = 0;
    virtual std::optional<std::string> text(int row, int column) const;
};

template <class T> T convert(const Value& v) {
    if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, Blob>) {
        if (auto p = std::get_if<T>(&v)) return *p;
    } else if constexpr (std::is_arithmetic_v<T> && !std::is_same_v<T, bool>) {
        if (auto p = std::get_if<std::int64_t>(&v)) {
            if constexpr (std::is_integral_v<T>) {
                if (!std::in_range<T>(*p)) throw std::out_of_range("integer out of range");
            }
            return static_cast<T>(*p);
        }
        if constexpr (std::is_floating_point_v<T>) {
            if (auto p = std::get_if<double>(&v)) return static_cast<T>(*p);
        }
        if (auto p = std::get_if<std::string>(&v)) {
            T number{};
            const auto end = p->data() + p->size();
            const auto parsed = std::from_chars(p->data(), end, number);
            if (parsed.ec == std::errc{} && parsed.ptr == end) return number;
        }
    }
    throw Error("invalid column type or NULL", {}, ErrorCode::invalid);
}
} // namespace detail

class Result {
public:
    Result(int columns, std::vector<Value> values, std::uint64_t affected = 0);
    Result(std::shared_ptr<const detail::Rows>, std::uint64_t affected);
    int rows() const noexcept;
    int columns() const noexcept;
    std::optional<std::string> get(int row, int column) const;
    Value value(int row, int column) const;
    template <class T> T get(int row, int column) const { return detail::convert<T>(value(row, column)); }
    // A scalar query must produce exactly one non-NULL cell. Never discard
    // extra results or substitute a default for a missing value.
    template <class T> [[nodiscard]] T scalar() const {
        if (rows() != 1 || columns() != 1)
            throw Error("scalar query requires exactly one row and one column", {}, ErrorCode::invalid);
        return get<T>(0, 0);
    }
    std::uint64_t affected() const;

private:
    void check(int row, int column) const;
    std::shared_ptr<const detail::Rows> data_;
    std::uint64_t affected_{};
};

// Drivers receive positional SQL. They must bind values through their native API.
// A stream owns its driver's result and must drain it or invalidate the session on close.
class RowStream {
public:
    virtual ~RowStream() = default;
    virtual bool next(Row&) = 0;
};
class Prepared {
public:
    virtual ~Prepared() = default;
    virtual Result execute(std::span<const Value>) = 0;
    virtual std::uint64_t batch(std::span<const Row>);
};
class Session {
public:
    virtual ~Session() = default;
    virtual Result query(std::string_view sql, std::span<const Value>) = 0;
    virtual std::unique_ptr<Prepared> prepare(std::string_view sql);
    virtual std::unique_ptr<RowStream> stream(std::string_view sql, std::span<const Value>);
    virtual void begin() = 0;
    virtual void commit() = 0;
    virtual void rollback() = 0;
    virtual bool reset() noexcept = 0;
    virtual Capabilities capabilities() const noexcept = 0;
};

} // namespace axon::db
