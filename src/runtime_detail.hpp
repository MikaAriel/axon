#pragma once

#include <axon/runtime.hpp>

#include <iosfwd>
#include <string_view>

namespace axon::detail {
std::shared_ptr<BatchWorkspace> prepare_batch_workspace(const RuntimeOptions&, std::size_t);

// Exercise the same preflight used for dispatch without relying on timing in CI.
enum class BatchPath { invalid, ordered, bitmap, indexed };
struct BatchCheck {
    int status;
    BatchPath path{BatchPath::invalid};
};
BatchCheck check_numeric_batch(const NumericPlan&, std::span<const NumericJob>,
                               const RuntimeOptions&, BatchWorkspace*);
BatchCheck check_math_batch(std::span<const MathJob>, const RuntimeOptions&, BatchWorkspace*);

namespace cache {
// Only store measurements. Verify the identity, sample invariants and
// canonical encoding before allowing a cached sample to reach the tuner.
std::uint64_t checksum(std::string_view);
std::string identity(const RuntimeOptions&, const RuntimePlan&, bool numeric = false);
std::string load(const RuntimeOptions&, std::string_view key, std::size_t capacity);
bool save(const RuntimeOptions&, std::string_view key, std::string_view text);
void write_sample(std::ostream&, const benchmark::Samples&);
bool parse(std::istream&, benchmark::Samples&, bool expected);
}  // namespace cache

bool load_samples(const RuntimeOptions&, RuntimePlan&);
bool save_samples(const RuntimeOptions&, const RuntimePlan&);
std::shared_ptr<Executor> prepare_shapes(const RuntimeOptions&, RuntimePlan&);
void configure_shapes(const RuntimeOptions&, RuntimePlan&);
void tune_shapes(const RuntimeOptions&, RuntimePlan&, Executor*, bool cached);
math::Kernel select_kernel(const RuntimePlan&, const axon_i64_view&, bool seeded) noexcept;
bulk::Config thread_config(const RuntimeOptions&, const RuntimePlan&, std::string target);

#ifdef AXON_RUNTIME_PEER
enum class PeerTrial { frames, requests, affinity };
benchmark::Samples measure_peer(const RuntimeOptions&, const RuntimePlan&, PeerTrial);
#endif
}  // namespace axon::detail
