#pragma once

#include "db/batch_view.hpp"
#include <initializer_list>

namespace axon::db {

namespace detail {
struct State;
struct Lease;
struct StatementData;
struct CursorData;
} // namespace detail

using Bindings = std::vector<std::pair<std::string, Value>>;

[[nodiscard]] bool available(Driver driver) noexcept;

struct ReadCount {
    std::size_t rows{};
    bool more{};
    std::size_t required_columns{};
};

// A live cursor excludes other operations on this checkout. next() returns
// false only at a clean end of stream. Late server errors are exceptions.
class Cursor {
    std::shared_ptr<detail::CursorData> data_;
    explicit Cursor(std::shared_ptr<detail::CursorData>);
    friend class Connection;
    friend class Transaction;

public:
    Cursor(Cursor&&) noexcept = default;
    Cursor& operator=(Cursor&&) noexcept = default;
    bool next(Row& row);
    // Row-major, fixed-width output. Nulls require a validity byte per cell.
    // On error discard this call's output. The cursor never drops a pending row.
    ReadCount query_into(std::span<double> output, std::size_t columns,
                         std::span<std::uint8_t> validity = {});
    void close() noexcept;
};

class Statement {
    std::unique_ptr<detail::StatementData> data_;
    explicit Statement(std::shared_ptr<detail::Lease>, bool, std::string_view);
    BatchPrepared& batch_reader() const;
    friend class Reader;
    friend class Connection;
    friend class Transaction;

public:
    Statement(Statement&&) noexcept;
    Statement& operator=(Statement&&) noexcept;
    ~Statement();
    Statement& bind(std::string_view name, Value value);
    Result execute();
    Result execute(const Bindings&);
    // Native, fixed-shape SELECT/VALUES only. See db/reader.hpp.
    // Discard the entire staging buffer if this call throws.
    void read_into(const BatchView& out);
    void read_into(const BatchView& out, const Bindings& bindings);
    // Rows use placeholder order, including repeated names.
    std::uint64_t execute_batch(std::span<const Row> rows);
};

class Transaction;
class Connection {
public:
    Connection(Connection&&) noexcept = default;
    Connection& operator=(Connection&&) noexcept = default;
    // Compatibility path for native positional parameters, including PostgreSQL $1.
    Result query(std::string_view statement, const Params& params = {});
    Result execute(std::string_view sql, const Bindings& values = {});
    Statement prepare(std::string_view sql);
    Cursor cursor(std::string_view sql, const Bindings& values = {});
    Transaction transaction();
    Capabilities capabilities() const;

private:
    friend class Pool;
    explicit Connection(std::shared_ptr<detail::Lease> lease) : lease_(std::move(lease)) {}
    std::shared_ptr<detail::Lease> lease_;
};

class Transaction {
public:
    Transaction(const Transaction&) = delete;
    Transaction& operator=(const Transaction&) = delete;
    ~Transaction();
    Result query(std::string_view statement, const Params& params = {});
    Result execute(std::string_view sql, const Bindings& values = {});
    Statement prepare(std::string_view sql);
    Cursor cursor(std::string_view sql, const Bindings& values = {});
    void commit();
    void rollback();

private:
    friend class Connection;
    explicit Transaction(std::shared_ptr<detail::Lease> lease);
    std::shared_ptr<detail::Lease> lease_;
};

struct PoolStats {
    std::size_t capacity{}, checked_out{}, idle{};
    std::uint64_t acquisitions{}, timeouts{};
};

// Thread-safe. Each checkout is exclusive. The timeout only covers waiting
// for a slot. Opening and resetting a physical connection can block.
class Pool {
public:
    Pool(std::string dsn, std::size_t capacity);
    explicit Pool(PoolOptions options);
    // Lazy factories. Explicitly pass ":memory:" for a single-slot SQLite database.
    [[nodiscard]] static Pool sqlite(std::string database, std::size_t capacity = 1);
    [[nodiscard]] static Pool postgresql(std::string dsn, std::size_t capacity = 1);

    // Short operations lease one connection for the call. A transaction holds
    // it through commit or rollback. Use acquire() for repeated prepared work.
    Result execute(std::string_view sql, const Bindings& values = {}) const;
    std::uint64_t execute_batch(std::string_view sql, std::span<const Row> rows) const;
    std::uint64_t execute_batch(std::string_view sql, std::initializer_list<Row> rows) const {
        return execute_batch(sql, std::span<const Row>(rows));
    }
    [[nodiscard]] Transaction transaction() const;
    Connection acquire(std::chrono::milliseconds wait = std::chrono::seconds(5)) const;
    PoolStats stats() const;
    Driver driver() const noexcept;

private:
    std::shared_ptr<detail::State> state_;
};

} // namespace axon::db
