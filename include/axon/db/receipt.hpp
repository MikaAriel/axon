#pragma once

#include "../db.hpp"

namespace axon::db {

// The application supplies a stable request identity and a canonical snapshot
// identity covering the input versions, state, model and output encoding.
struct ResultRecord {
    std::string request_id, snapshot;
    Blob payload;
    bool operator==(const ResultRecord&) const = default;
};

enum class ReceiptState { committed, consumed, missing, conflict, unknown };

struct InsertReceipt {
    ReceiptState state{ReceiptState::unknown};
    bool inserted{}; // confirmed new record, not a pre-existing unacknowledged result
};

struct ReceiptLimits {
    std::size_t rows{64};
    std::size_t bytes{1024 * 1024}; // Aggregate field bytes, excluding driver and wire overhead.
    std::chrono::milliseconds pool_wait{5000};
};

// Single-owner DB worker, one checkout per store. Use a trusted, stable
// schema with immutable records. Only the consumed flag may change.
// The flag records the application's acknowledgement for one logical
// consumer. It cannot make a separate external effect exactly-once.
class ReceiptStore {
    struct Lease;
    Pool pool_;
    ReceiptLimits limits_;
    std::unique_ptr<Lease> lease_;
    Lease& checkout();
    void validate(std::span<const ResultRecord>) const;
    template <class F> ReceiptState write(F&&);

public:
    // Explicit setup only. Fails if the table exists. No automatic DDL at runtime.
    static void create_schema(const Pool&);
    explicit ReceiptStore(Pool, ReceiptLimits = {});
    ReceiptStore(ReceiptStore&&) noexcept;
    ReceiptStore& operator=(ReceiptStore&&) noexcept;
    ~ReceiptStore();

    // A single prepared autocommit write. An exact duplicate preserves its
    // previous state, a different snapshot or payload returns conflict.
    [[nodiscard]] InsertReceipt insert_once(const ResultRecord&);
    [[nodiscard]] ReceiptState record(const ResultRecord&);
    // One atomic unit. committed means all exact records exist. Check each
    // item's consumption separately. Any conflict rolls back all new rows.
    [[nodiscard]] ReceiptState record_batch(std::span<const ResultRecord>);

    // After unknown, explicitly reconcile on the authoritative database.
    // missing is an observation, not a rollback certificate or permission
    // to reissue external work. No implicit write replay.
    [[nodiscard]] ReceiptState reconcile(const ResultRecord&);
    // Reads committed or previously consumed data. This is not a dequeue.
    [[nodiscard]] std::optional<ResultRecord> lookup(std::string_view request_id);
    [[nodiscard]] ReceiptState acknowledge(const ResultRecord&);
};

} // namespace axon::db
