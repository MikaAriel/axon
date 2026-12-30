#include <axon/db/receipt.hpp>

namespace axon::db {
namespace {
constexpr auto insert_sql =
    "INSERT INTO axon_result_receipts_v1(request_id,snapshot,payload) "
    "VALUES(:id,:snapshot,:payload) ON CONFLICT(request_id) DO NOTHING";
constexpr auto lookup_sql =
    "SELECT snapshot,payload,consumed FROM axon_result_receipts_v1 WHERE request_id=:id";
constexpr auto ack_sql =
    "UPDATE axon_result_receipts_v1 SET consumed=1 "
    "WHERE request_id=:id AND snapshot=:snapshot AND payload=:payload AND consumed=0";

void check_id(std::string_view id) {
    if (id.empty() || id.size() > 256 || id.contains('\0'))
        throw std::invalid_argument("invalid receipt request id");
}

Bindings bindings(const ResultRecord& record) {
    return {{"id", record.request_id}, {"snapshot", record.snapshot}, {"payload", record.payload}};
}

struct Stored {
    std::optional<ResultRecord> record;
    ReceiptState state{ReceiptState::missing};

    ReceiptState compare(const ResultRecord& expected) const {
        return record && *record != expected ? ReceiptState::conflict : state;
    }
};

Stored read(Statement& lookup, std::string_view id) {
    auto rows = lookup.execute({{"id", std::string(id)}});
    if (rows.columns() != 3 || rows.rows() > 1) throw Error("invalid receipt shape");
    if (!rows.rows()) return {};
    const int consumed = rows.get<int>(0, 2);
    if (consumed != 0 && consumed != 1) throw Error("invalid receipt state");
    ResultRecord record{std::string(id), rows.get<std::string>(0, 0), rows.get<Blob>(0, 1)};
    return {std::move(record), consumed ? ReceiptState::consumed : ReceiptState::committed};
}

bool uncertain(const Error& error) {
    return error.code == ErrorCode::unknown || error.code == ErrorCode::connection ||
           error.code == ErrorCode::timeout;
}
} // namespace

struct ReceiptStore::Lease {
    Connection connection;
    Statement insert, lookup, ack;
    explicit Lease(Connection c)
        : connection(std::move(c)), insert(connection.prepare(insert_sql)),
          lookup(connection.prepare(lookup_sql)), ack(connection.prepare(ack_sql)) {}
};

void ReceiptStore::create_schema(const Pool& pool) {
    // PostgreSQL uses bytewise collation for identities even with a custom
    // database default. SQLite's default BINARY collation is bytewise.
    const char* ddl;
    if (pool.driver() == Driver::postgresql)
        ddl = "CREATE TABLE axon_result_receipts_v1("
              "request_id TEXT COLLATE \"C\" PRIMARY KEY,snapshot TEXT COLLATE \"C\" NOT NULL,"
              "payload BYTEA NOT NULL,consumed INTEGER NOT NULL DEFAULT 0 CHECK(consumed IN (0,1)))";
    else if (pool.driver() == Driver::sqlite)
        ddl = "CREATE TABLE axon_result_receipts_v1("
              "request_id TEXT PRIMARY KEY,snapshot TEXT NOT NULL,"
              "payload BLOB NOT NULL,consumed INTEGER NOT NULL DEFAULT 0 CHECK(consumed IN (0,1))) STRICT";
    else
        throw Error("unsupported receipt schema", {}, ErrorCode::unsupported);
    pool.acquire().execute(ddl);
}

ReceiptStore::ReceiptStore(Pool pool, ReceiptLimits limits)
    : pool_(std::move(pool)), limits_(limits) {
    if (!limits.rows || !limits.bytes || limits.pool_wait.count() < 0)
        throw std::invalid_argument("invalid receipt limits");
    if (pool_.driver() != Driver::postgresql && pool_.driver() != Driver::sqlite &&
        pool_.driver() != Driver::custom)
        throw Error("unsupported receipt driver", {}, ErrorCode::unsupported);
    checkout();
}
ReceiptStore::ReceiptStore(ReceiptStore&&) noexcept = default;
ReceiptStore& ReceiptStore::operator=(ReceiptStore&&) noexcept = default;
ReceiptStore::~ReceiptStore() = default;

ReceiptStore::Lease& ReceiptStore::checkout() {
    if (!lease_) lease_ = std::make_unique<Lease>(pool_.acquire(limits_.pool_wait));
    return *lease_;
}

void ReceiptStore::validate(std::span<const ResultRecord> records) const {
    if (records.empty() || records.size() > limits_.rows)
        throw std::invalid_argument("invalid receipt row count");
    auto remaining = limits_.bytes;
    for (const auto& r : records) {
        check_id(r.request_id);
        if (r.snapshot.empty() || r.snapshot.contains('\0'))
            throw std::invalid_argument("invalid snapshot identity");
        for (auto bytes : {r.request_id.size(), r.snapshot.size(), r.payload.size()}) {
            if (bytes > remaining) throw std::length_error("receipt byte limit exceeded");
            remaining -= bytes;
        }
    }
}

template <class F> ReceiptState ReceiptStore::write(F&& operation) {
    auto& lease = checkout();
    try {
        return operation(lease);
    } catch (const Error& error) {
        if (!uncertain(error)) throw;
    } catch (...) {
        // Even decoding a reply can fail after an autocommit statement.
    }
    lease_.reset();
    return ReceiptState::unknown;
}

ReceiptState ReceiptStore::record(const ResultRecord& record) {
    return insert_once(record).state;
}

InsertReceipt ReceiptStore::insert_once(const ResultRecord& record) {
    validate({&record, 1});
    bool inserted = false;
    const auto state = write([&](Lease& lease) {
        const auto added = lease.insert.execute(bindings(record)).affected();
        if (added == 1) {
            inserted = true;
            return ReceiptState::committed;
        }
        if (added != 0) return ReceiptState::unknown;
        return read(lease.lookup, record.request_id).compare(record);
    });
    return {state, inserted};
}

ReceiptState ReceiptStore::record_batch(std::span<const ResultRecord> records) {
    validate(records);
    std::vector<Row> rows;
    rows.reserve(records.size());
    for (const auto& r : records) rows.push_back({r.request_id, r.snapshot, r.payload});
    return write([&](Lease& lease) {
        auto tx = lease.connection.transaction();
        auto insert = tx.prepare(insert_sql);
        const auto added = insert.execute_batch(rows);
        if (added > rows.size()) throw Error("invalid receipt insert count");
        // The common, all-new case has no readbacks. Only duplicates
        // require byte-for-byte verification before committing this batch.
        if (added < rows.size()) {
            auto lookup = tx.prepare(lookup_sql);
            for (const auto& r : records) {
                const auto state = read(lookup, r.request_id).compare(r);
                if (state == ReceiptState::conflict || state == ReceiptState::missing) {
                    tx.rollback();
                    return state;
                }
            }
        }
        tx.commit();
        return ReceiptState::committed;
    });
}

std::optional<ResultRecord> ReceiptStore::lookup(std::string_view id) {
    check_id(id);
    try {
        return read(checkout().lookup, id).record;
    } catch (...) {
        lease_.reset();
        throw;
    }
}

ReceiptState ReceiptStore::reconcile(const ResultRecord& record) {
    validate({&record, 1});
    try {
        return read(checkout().lookup, record.request_id).compare(record);
    } catch (const Error& error) {
        if (!uncertain(error)) throw;
        lease_.reset();
        return ReceiptState::unknown;
    }
}

ReceiptState ReceiptStore::acknowledge(const ResultRecord& record) {
    validate({&record, 1});
    return write([&](Lease& lease) {
        const auto changed = lease.ack.execute(bindings(record)).affected();
        if (changed == 1) return ReceiptState::consumed;
        if (changed != 0) return ReceiptState::unknown;
        return read(lease.lookup, record.request_id).compare(record);
    });
}
} // namespace axon::db
