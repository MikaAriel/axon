#pragma once

#include "driver.hpp"
#include "../core/profile.hpp"
#include <filesystem>

namespace axon {

namespace db {

// Supply non-secret environment identifiers. Include the storage device and
// durability policy. Never use a connection string or a database path as a key.
struct BatchProfileKey {
    Driver driver{};
    std::uint64_t client_version{}, server_version{}, storage{}, durability{};
    std::uint32_t row_bytes{}, clients{1}, rtt_bucket_us{}; // 0 for a local fixture
    bool pipeline{};
    std::size_t pipeline_bytes{};
};

struct BatchSample {
    std::size_t rows{};
    bool pipeline{};
    // One transaction per entry, measured through commit acknowledgement.
    std::vector<std::uint64_t> elapsed_ns;
};

struct BatchPolicy {
    Profile profile{}; // axon::Profile defaults to balanced
    std::size_t max_rows{256}, max_payload_bytes{SIZE_MAX};
    std::uint64_t max_p95_ns{}, row_interval_ns{}; // 0 disables each constraint
};

struct BatchPlan {
    // Zero means no admissible choice. A missing profile uses the conservative
    // one-row path only when there is no unverified latency requirement.
    std::size_t rows{};
    bool pipeline{}, measured{};
    // Latency includes the estimated fill delay. Throughput uses service time.
    std::uint64_t median_ns{}, p95_ns{}, rows_per_second{};
};

// Select at setup. Payload limits apply to logical input, excluding driver
// allocations. The latency estimate includes waiting for the first row's peers.
[[nodiscard]] BatchPlan select_batch(const BatchProfileKey&, std::span<const BatchSample>, BatchPolicy = {});
// Only sets the pipeline limit. The caller owns transaction boundaries and
// decides whether to group independent records according to plan.rows.
[[nodiscard]] BatchPlan configure_batch(PoolOptions&, const BatchProfileKey&, std::span<const BatchSample>,
                                        BatchPolicy = {});

// Opaque identifier derived from the build, local hardware and workload.
[[nodiscard]] std::string batch_profile_id(const BatchProfileKey&);

// The cache directory must exist, be private and belong to the calling user.
// Missing, corrupt, incompatible and untrusted files return no samples.
[[nodiscard]] std::vector<BatchSample> load_batch_profile(const std::filesystem::path& directory,
                                                          const BatchProfileKey&);
[[nodiscard]] bool save_batch_profile(const std::filesystem::path& directory, const BatchProfileKey&,
                                      std::span<const BatchSample>);
} // namespace db
} // namespace axon
