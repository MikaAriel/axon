#pragma once

#include "profile.hpp"

namespace axon::db {

// Bind opaque, non-secret identities at setup. Include parameter types in
// query, schema/index/statistics generation in schema, auth/TLS/pool mode and
// isolation in security, device/driver in topology and input layout, weights
// and inference plan in model. Workload includes offered traces and load class.
struct PathKey {
    BatchProfileKey batch;
    std::uint64_t query{}, schema{}, security{}, topology{}, workload{}, model{}, limits{};
    std::uint64_t period_ns{}, deadline_ns{}, expected_calls{};
    std::uint32_t concurrency{1}, burst{1}; // maximum simultaneous releases per period
};

struct PathPolicy {
    Profile objective{Profile::latency}; // latency or throughput
    std::uint64_t min_arrivals{10'000}, min_background_per_second{}, max_age_seconds{86'400};
};

// One independent replay. Count all scheduled arrivals, including rejected
// requests. consumed counts successful on-time consumer acknowledgements.
// p99 and max cover all successful consumptions including late completions.
// The caller sets verified only after checking complete traces, data and
// output equivalence, permissions, durability and resource limits.
struct PathRun {
    std::uint64_t run_id{}, trace_id{}, offered{}, consumed{}, p99_ns{}, max_ns{};
    std::uint64_t background_offered{}, background_consumed{}, interval_ns{};
    bool verified{};
};

struct PathPair {
    PathRun baseline, candidate;
    bool candidate_first{};
};

struct PathProfile {
    std::string key; // path_profile_id(key, policy)
    std::uint64_t candidate_id{}, tuned_run_id{}, measured_at{}; // Unix seconds at end of validation
    std::vector<PathPair> validation;
};

enum class PathStatus { qualified, not_qualified, stale, unsupported };

struct PathPlan {
    PathStatus status{PathStatus::not_qualified};
    std::uint64_t candidate_id{};
    [[nodiscard]] std::string explain() const;
    [[nodiscard]] std::uint64_t measured_at() const noexcept { return measured_at_; }
    [[nodiscard]] std::uint64_t require_qualified() const;
    // Use this overload if prepare and recommendation are separate steps.
    [[nodiscard]] std::uint64_t require_qualified(const PathKey&, std::uint64_t now_epoch_seconds,
                                                   PathPolicy = {}) const;

private:
    std::string key_, reason_;
    std::uint64_t measured_at_{}, selected_{};
    friend PathPlan recommend(const PathKey&, std::span<const PathProfile>, std::uint64_t, PathPolicy);
};

// Setup only. No database queries, automatic retuning or unverified fallback.
[[nodiscard]] std::string path_profile_id(const PathKey&, PathPolicy = {});
[[nodiscard]] PathPlan recommend(const PathKey&, std::span<const PathProfile>,
                                 std::uint64_t now_epoch_seconds, PathPolicy = {});

// Persist replay summaries, never credentials or the recommendation. Use a
// private directory owned by this user. Recheck qualification after loading.
[[nodiscard]] bool save_path_profile(const std::filesystem::path& directory, const PathKey&,
                                      const PathProfile&, PathPolicy = {});
[[nodiscard]] std::optional<PathProfile> load_path_profile(const std::filesystem::path& directory,
                                                           const PathKey&, std::uint64_t candidate_id,
                                                           PathPolicy = {});
} // namespace axon::db
