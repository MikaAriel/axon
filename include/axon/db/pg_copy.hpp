#pragma once

#include "driver.hpp"

namespace axon::db {

struct PgObservation {
    std::int64_t sensor_id, sample_ns, revision;
    double value;
};

struct PgCopyResult {
    std::uint64_t rows, bytes; // Binary COPY payload, excluding protocol/TLS overhead.
};

// Single owner, one additional PostgreSQL connection using PoolOptions::dsn.
// Use only with a trusted, pre-created relation and SELECT + INSERT rights.
// No DDL, merge, retry or per-row acknowledgement. Each write commits one
// batch. On error after BEGIN the connection is discarded. ErrorCode::unknown
// at COMMIT requires reconciliation on the authoritative database.
// Deadlines bound socket polls. DNS and libpq itself can still block.
class PgCopyWriter {
    struct Impl;
    std::unique_ptr<Impl> impl_;

public:
    using Deadline = std::chrono::steady_clock::time_point;
    PgCopyWriter(const PoolOptions&, std::string_view schema, std::string_view table, Deadline);
    ~PgCopyWriter();
    PgCopyWriter(PgCopyWriter&&) noexcept;
    PgCopyWriter& operator=(PgCopyWriter&&) noexcept;
    [[nodiscard]] PgCopyResult write(std::span<const PgObservation>, Deadline);
};

} // namespace axon::db
