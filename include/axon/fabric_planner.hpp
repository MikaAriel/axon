#pragma once

#include "shard_planner.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>

namespace axon::fabric {

using Count = std::uint64_t;
inline constexpr std::size_t max_profiles = 16, max_workers = 4;

struct Time {
    double p50_ns{}, p99_ns{};
    bool operator==(const Time&) const = default;
};

enum class Device { local_cpu, local_gpu, remote_cpu, remote_gpu };

// A worker identifies a scheduling resource. Alternative thread counts,
// kernels or devices sharing it are mutually exclusive within a plan.
struct Identity {
    Count worker{}, device{}, version{}, link{};
    bool operator==(const Identity&) const = default;
};

struct Profile {
    Device kind{};
    bool trusted{}, ready{};
    unsigned threads{};
    Identity measured{}, current{};
    Count measured_at_ns{}, ttl_ns{};
    Time setup{}, compute_per_row{}, queue{}, rtt{};
    double bytes_per_second{}, tail_bytes_per_second{};
    // Count only payload crossing the profiled boundary. Staging is once
    // per plan, fixed traffic (e.g. a broadcast input) once per worker/call.
    Count stage_bytes_per_row{}, call_bytes_per_row{}, fixed_bytes_per_call{};
    bool operator==(const Profile&) const = default;
};

struct Request {
    // The descriptor identifies one immutable input and contiguous result range.
    // Logical input/output sizes need not equal traffic at a device boundary.
    shard::Descriptor data{};
    Count repeats{}, now_ns{};
    std::size_t worker_limit{max_workers};
    Time merge{}; // final assembly of a multi-worker result, once per call
};

struct Part {
    std::size_t index{};
    Profile profile{};
    Count first_row{}, rows{}, stage_bytes{}, call_bytes{};
    Time setup{}, call{};
    bool operator==(const Part&) const = default;
};

struct Plan {
    shard::Descriptor data{};
    Count repeats{};
    std::array<Part, max_workers> parts{};
    std::size_t count{};
    Count stage_bytes{}, call_bytes{};
    Time setup{}, call{}, amortized{};
    bool operator==(const Plan&) const = default;
};

struct Metrics {
    double throughput{};
    Time latency{};
};

// Keep the exact plans from the calibration decision with each paired
// measurement. The owner verifies output equality and identical workloads.
struct Holdout {
    Plan baseline{}, candidate{};
    Metrics local{}, fabric{};
    bool matched_and_correct{};
};

enum class Exclusion {
    none, untrusted, unavailable, expired, changed_device, changed_version, changed_link, invalid
};
enum class Reason {
    no_candidate, missing_holdout, unmatched_holdout, missed_goal, worse_tail, accepted
};
struct Decision {
    Plan baseline{}, selected{};
    std::optional<Plan> candidate{};
    std::optional<Count> break_even_calls{};
    std::array<Exclusion, max_profiles> exclusions{};
    Reason reason{Reason::no_candidate};
};

class FabricPlanner {
public:
    [[nodiscard]] static Exclusion exclude(const Profile&, Count now_ns) noexcept;
    // Pure planning. No connection, upload, dispatch or automatic resubmission.
    [[nodiscard]] static result<Decision> choose(const Request&, std::span<const Profile>,
                                                 const Holdout* = nullptr) noexcept;
    // Re-evaluate the local alternatives after a transient preflight rejection.
    // Even one started shard rules out redelivery of the complete operation.
    [[nodiscard]] static result<Plan> fallback(const Request&, std::span<const Profile>,
                                              std::size_t failed, std::size_t started,
                                              failure) noexcept;
};

// Optional screening of one dependent token boundary. Independent sequences
// can run separately. Neither classification authorizes a model deployment.
enum class Link { lan, wan };
enum class LanguageWork { unavailable, independent_only, pipeline_candidate };
[[nodiscard]] LanguageWork classify(const Profile&, Count now_ns, Link, Count bytes_per_token,
                                    double saved_compute_p99_ns) noexcept;

}  // namespace axon::fabric
