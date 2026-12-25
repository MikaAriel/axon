#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace axon::db {

namespace detail {
struct State;
struct Lease;
}

using Params = std::vector<std::optional<std::string>>;

// Expose SQLSTATE without disclosing the connection string, SQL or parameters.
struct Error : std::runtime_error {
    explicit Error(const char* message, std::string code = {})
        : std::runtime_error(message), sqlstate(std::move(code)) {}
    std::string sqlstate;
};
struct PoolTimeout : Error {
    PoolTimeout() : Error("PostgreSQL pool wait timed out") {}
};

class Result {
public:
    int rows() const noexcept;
    int columns() const noexcept;
    std::optional<std::string> get(int row, int column) const;
    std::uint64_t affected() const;

private:
    friend struct detail::Lease;
    struct Data;
    explicit Result(std::shared_ptr<Data> data) : data_(std::move(data)) {}
    std::shared_ptr<Data> data_;
};

class Transaction;

// A checkout is exclusive. Neither a connection nor its transaction may be
// used concurrently. A transaction retains the checkout until it finishes.
class Connection {
public:
    Connection(Connection&&) noexcept = default;
    Connection& operator=(Connection&&) noexcept = default;
    Result query(std::string_view statement, const Params& params = {});
    Transaction transaction();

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

// Thread-safe, lazily connected and bounded. The timeout covers waiting
// for a free slot. Use libpq connect_timeout and server query timeouts too.
class Pool {
public:
    Pool(std::string dsn, std::size_t capacity);
    Connection acquire(std::chrono::milliseconds wait = std::chrono::seconds(5)) const;
    PoolStats stats() const;

private:
    std::shared_ptr<detail::State> state_;
};

}  // namespace axon::db
