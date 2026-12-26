#pragma once

#include <axon/numeric.h>
#include <axon/runtime.hpp>

#include <array>
#include <string>

namespace axon::detail {

struct NumericCandidate {
    void* context{};
    int (*run)(void*, bool validate, const void* a, const void* b, void* out) noexcept{};
    std::string fingerprint;  // identifies the actual implementation and its dependencies
    std::size_t extra_bytes{};  // known provider storage, for ties only
    std::uint64_t prepare_ns{};
};

// Provider IDs remain 1..3. A separate baseline trial uses slot zero
// exclusively, never a vendor slot or provider index.
inline constexpr unsigned internal_baseline = 0;
bool same_numeric_hardware(const hardware::Profile&, const hardware::Profile&) noexcept;
struct NumericCalibration {
    std::array<benchmark::Samples, 4> compute{}, dispatch{};
    std::array<std::string, 4> reasons{};
    std::size_t peak_bytes{};
    CacheStatus cache{};
    unsigned selected{1};
    std::string skipped;
};

// Shape must be normalized and validated by the caller. Includes the AXON
// twiddle table, regenerated in-place input, and independent reference.
std::size_t numeric_calibration_bytes(const axon_numeric_options_v1&, NumericAlignment = {}) noexcept;
bool fits_numeric_budget(const RuntimeOptions&, const RuntimePlan&,
                         const axon_numeric_options_v1&, NumericAlignment = {}) noexcept;
// A hint can avoid loading modules on a miss. Never use it to execute or
// trust cached timings before rechecking the actual module fingerprints.
unsigned cached_providers(const RuntimeOptions&, const RuntimePlan&,
    const axon_numeric_options_v1&, const NumericCandidate&, NumericAlignment = {});
void remember_providers(const RuntimeOptions&, const RuntimePlan&,
    const axon_numeric_options_v1&, const std::array<NumericCandidate, 4>&, NumericAlignment = {});
NumericCalibration calibrate_numeric(const RuntimeOptions&, const RuntimePlan&,
    const axon_numeric_options_v1&, const std::array<NumericCandidate, 4>&, NumericAlignment = {});

}  // namespace axon::detail
