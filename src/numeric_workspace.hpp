#pragma once

#include "numeric_validation.hpp"
#include <axon/memory/budget.hpp>
#include <axon/numeric.hpp>
#include <new>

namespace axon::detail {
// After shape validation these counts fit ptrdiff_t, including 32-bit ARM.
struct NumericExtents {
    std::size_t a{}, b{}, out{};

    explicit NumericExtents(const NumericOptions& s) noexcept {
        if (s.op == AXON_NUMERIC_MATMUL) {
            a = validation::matrix_span(s.m, s.k, s.lda);
            b = validation::matrix_span(s.k, s.n, s.ldb);
            out = s.m * s.n;
        } else {
            const auto n = static_cast<std::size_t>(s.n);
            const auto spectrum = 2 * (n / 2 + 1);
            a = s.op == AXON_NUMERIC_RFFT ? n : s.op == AXON_NUMERIC_IRFFT ? spectrum : 2 * n;
            out = s.op == AXON_NUMERIC_IRFFT ? n : s.op == AXON_NUMERIC_RFFT ? spectrum : 2 * n;
        }
    }
};

inline bool valid_alignment(const NumericOptions& s, NumericAlignment alignment) noexcept {
    const auto unit = s.precision / 8;
    for (auto pos : {alignment.a, alignment.b, alignment.out})
        if (!unit || pos > 64 || pos % unit) return false;
    if (s.op != AXON_NUMERIC_MATMUL && alignment.b != 64) return false;
    return !s.inplace || alignment.a == 64 || alignment.out == 64 || alignment.a == alignment.out;
}

// Return SIZE_MAX for invalid or unrepresentable layouts, including on
// 32-bit ARM. Charge row padding up to the last accessible scalar.
struct WorkspaceLayout {
    std::size_t a{}, b{}, out{}, scratch_bytes{}, bytes{SIZE_MAX};
    std::size_t a_offset{}, b_offset{}, out_offset{};

    template<class T>
    static bool invalid(const axon_numeric_options_v1& s) {
        if (s.op == AXON_NUMERIC_MATMUL)
            return s.inplace || validation::product_shape<T>(s.m, s.n, s.k, s.lda, s.ldb) != AXON_OK;
        return validation::length_status<T>(s.n) || s.op < AXON_NUMERIC_FFT || s.op > AXON_NUMERIC_IRFFT ||
               (s.inplace && s.op >= AXON_NUMERIC_RFFT);
    }

    explicit WorkspaceLayout(const NumericOptions& s, NumericAlignment alignment = {}) {
        if (s.precision != 32 && s.precision != 64) return;
        if (s.precision == 32 ? invalid<float>(s) : invalid<double>(s)) return;
        if (!valid_alignment(s, alignment)) return;
        const NumericExtents lengths(s);
        a = s.inplace ? 0 : lengths.a;
        b = lengths.b;
        out = lengths.out;
        if (s.inplace && alignment.out == 64) alignment.out = alignment.a;
        const std::size_t table = s.op == AXON_NUMERIC_MATMUL ? 0 : s.n;
        const auto unit = s.precision / 8;
        const std::size_t limit = PTRDIFF_MAX / unit;
        std::size_t count = 0;
        auto append = [&](std::size_t size, unsigned mod, std::size_t& offset) {
            const auto skip = mod == 64 ? 0 : (mod + 64 - count * unit % 64) % 64 / unit;
            if (skip > limit - count || size > limit - count - skip) return false;
            offset = count + skip;
            count = offset + size;
            return true;
        };
        if (!append(a, s.inplace ? 64 : alignment.a, a_offset) ||
            !append(b, alignment.b, b_offset) || !append(out, alignment.out, out_offset) ||
            out > limit - count || table > limit - count - out) return;
        count += out + table; // independent reference and plan-owned table
        bytes = unit * count;
        scratch_bytes = bytes - unit * table;
    }
};

// One aligned allocation per calibration, separate from the plan-owned
// table. Subspans retain scalar alignment even for padded matrices.
class NumericStorage {
    memory::Reservation reservation_;
    void* ptr_;
public:
    NumericStorage(std::size_t bytes, const std::shared_ptr<memory::MemoryBudget>& budget)
        : reservation_(budget ? budget->reserve(bytes) : memory::Reservation{}),
          ptr_(::operator new(bytes, std::align_val_t{64})) {}
    NumericStorage(const NumericStorage&) = delete;
    ~NumericStorage() { ::operator delete(ptr_, std::align_val_t{64}); }
    void* data() noexcept { return ptr_; }
};
} // namespace axon::detail
