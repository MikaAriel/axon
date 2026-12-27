#pragma once

#include "numeric.h"
#include "math/numeric.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace axon {
struct RuntimeOptions;
struct RuntimePlan;
namespace detail { struct NumericFiles; struct TuningDecision; }

// Per-layout estimates for a single preparation. fixed_ns includes the search.
// transfer_ns and repack_ns are extra costs per call, outside candidate_ns.
struct TuningCosts {
    std::optional<std::uint64_t> baseline_ns{}, candidate_ns{}, fixed_ns{};
    std::optional<std::uint64_t> transfer_ns{}; // required for CPU/CUDA comparisons
    std::uint64_t repack_ns{};
};

using NumericOptions = axon_numeric_options;
[[nodiscard]] constexpr NumericOptions numeric_options(std::uint32_t op,
        std::uint32_t precision, std::uint64_t n) noexcept {
    NumericOptions o = AXON_NUMERIC_OPTIONS_INIT;
    o.op = op;
    o.precision = precision;
    o.n = n;
    return o;
}

class NumericError : public std::runtime_error {
public:
    const int status;
    NumericError(int code, const std::string& message)
        : std::runtime_error(message), status(code) {}
};

// Optional byte offsets modulo a 64-byte boundary for synthetic trials.
// 64 means unspecified. Execution is safe with a different scalar-aligned address.
struct NumericAlignment {
    unsigned a{64}, b{64}, out{64};
};

// Counts use real scalars, including interleaved complex data. Execution
// scratch excludes inputs, output, plan storage and opaque vendor allocations.
struct NumericRequirements {
    std::size_t a_count{}, b_count{}, output_count{}, output_bytes{};
    std::size_t execution_scratch_bytes{}, calibration_bytes{}, table_bytes{};
};

// Optional preparation metadata for applications caching unbound plans.
// Recheck these dependencies before reuse, including non-winning providers.
// The caller also needs matching CPU, FP environment and layout.
struct NumericSelection {
    bool reusable{};
    std::vector<std::string> dependencies;
};

// Copies share an immutable selection and precommitted FFT slots. The plan
// outlives its Runtime. Caller-supplied twiddles must outlive every copy.
class NumericPlan {
    struct Impl;
    std::shared_ptr<const Impl> impl_;
    friend class Runtime;
    [[nodiscard]] bool belongs_to(const RuntimePlan&) const noexcept;
    [[nodiscard]] std::string batch_fingerprint(detail::NumericFiles&) const;
    NumericPlan(const RuntimeOptions&, const RuntimePlan&, NumericOptions, detail::NumericFiles*,
                NumericAlignment = {}, NumericSelection* = nullptr, const detail::TuningDecision* = nullptr);
public:
    [[nodiscard]] std::uint32_t provider() const noexcept;
    [[nodiscard]] const char* kernel_name() const noexcept;
    [[nodiscard]] const NumericOptions& options() const noexcept;
    [[nodiscard]] const std::string& module_path() const noexcept;
    [[nodiscard]] const std::string& library_path() const noexcept;
    [[nodiscard]] const std::string& diagnostics() const noexcept;
    [[nodiscard]] NumericRequirements requirements() const noexcept;
    // Check layout and aliasing without acquiring slots or touching user data.
    [[nodiscard]] int validate(const void* a, std::uint64_t a_count,
        const void* b, std::uint64_t b_count, void* out, std::uint64_t out_count) const noexcept;
    [[nodiscard]] int execute(const void* a, std::uint64_t a_count,
        const void* b, std::uint64_t b_count, void* out, std::uint64_t out_count) const noexcept;
    // An empty result means no FFT descriptor or CPU slots are free. No input was
    // consumed and no output was written. Direct execute keeps its wait policy.
    [[nodiscard]] std::optional<int> try_execute(const void* a, std::uint64_t a_count,
        const void* b, std::uint64_t b_count, void* out, std::uint64_t out_count) const noexcept;

    template<math::Real T>
    [[nodiscard]] bool matches_layout(math::MatrixView<T> a, math::MatrixView<T> b) const noexcept {
        const auto& o = options();
        return o.op == AXON_NUMERIC_MATMUL && o.precision == 8 * sizeof(T) &&
               a.rows == o.m && a.cols == o.k && a.stride == o.lda &&
               b.rows == o.k && b.cols == o.n && b.stride == o.ldb;
    }
    template<math::Real T>
    [[nodiscard]] int execute(math::MatrixView<T> a, math::MatrixView<T> b,
                              std::type_identity_t<std::span<T>> out) const noexcept {
        if (!matches_layout(a, b)) return AXON_BAD_LAYOUT;
        return execute(a.data.data(), a.data.size(), b.data.data(), b.data.size(),
                       out.data(), out.size());
    }
    template<math::Real T>
    [[nodiscard]] int execute(math::MatrixView<T> a, std::type_identity_t<std::span<const T>> x,
                              std::type_identity_t<std::span<T>> y) const noexcept {
        return execute(a, math::MatrixView<T>{x, x.size(), 1}, y);
    }
    template<math::Real T>
    [[nodiscard]] int execute(std::span<const T> in, std::type_identity_t<std::span<T>> out) const noexcept {
        if (options().op == AXON_NUMERIC_MATMUL || options().precision != 8 * sizeof(T))
            return AXON_BAD_LAYOUT;
        return execute(in.data(), in.size(), nullptr, 0, out.data(), out.size());
    }
};
} // namespace axon
