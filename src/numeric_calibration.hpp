#pragma once

#include "numeric_kernel.hpp"
#include <axon/runtime.hpp>

#include <array>
#include <string>
#include <iosfwd>

namespace axon::detail {

struct TuningDecision {
    const char* skipped{};
    std::optional<std::int64_t> estimated_net_ns;
    std::optional<std::uint64_t> break_even_calls;
    void report(std::ostream&) const;
};
TuningDecision tuning_decision(const TuningCosts&, std::uint64_t calls, bool device,
                               std::uint64_t budget_us);

struct NumericCandidate {
    void* context{};
    int (*run)(void*, bool validate, const void* a, const void* b, void* out) noexcept{};
    std::string fingerprint;  // identifies the actual implementation and its dependencies
    std::size_t extra_bytes{};  // known provider storage, for ties only
    std::uint64_t prepare_ns{};
};

// Provider IDs remain 1..3. Internal challengers are never used as
// provider IDs. Their order and fingerprints are part of the cache key.
inline constexpr unsigned internal_kernel = 4;
inline constexpr unsigned numeric_slots = internal_kernel + KernelTrials::capacity;
using NumericCandidates = std::array<NumericCandidate, numeric_slots>;
bool same_numeric_hardware(const hardware::Profile&, const hardware::Profile&) noexcept;
struct NumericCalibration {
    std::array<benchmark::Samples, numeric_slots> compute{}, dispatch{};
    std::array<std::string, numeric_slots> reasons{};
    std::size_t peak_bytes{};
    CacheStatus cache{};
    unsigned selected{1};
    std::string skipped;
};

// Shape must be normalized and validated by the caller. Includes the AXON
// twiddle table, regenerated in-place input, and independent reference.
std::size_t numeric_calibration_bytes(const axon_numeric_options&, NumericAlignment = {}) noexcept;
bool fits_numeric_budget(const RuntimeOptions&, const RuntimePlan&,
                         const axon_numeric_options&, NumericAlignment = {}) noexcept;
// A hint can avoid loading modules on a miss. Never use it to execute or
// trust cached timings before rechecking the actual module fingerprints.
unsigned cached_providers(const RuntimeOptions&, const RuntimePlan&,
    const axon_numeric_options&, const NumericCandidate&, NumericAlignment = {});
void remember_providers(const RuntimeOptions&, const RuntimePlan&,
    const axon_numeric_options&, const NumericCandidates&, NumericAlignment = {});
NumericCalibration calibrate_numeric(const RuntimeOptions&, const RuntimePlan&,
    const axon_numeric_options&, const NumericCandidates&, NumericAlignment = {});

}  // namespace axon::detail
