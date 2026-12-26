#pragma once

#include "../math.h"

#include <bit>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string_view>
#include <type_traits>

namespace axon::math {

template<class T>
concept Real = std::same_as<T, float> || std::same_as<T, double>;

enum class NumericKernel : std::uint32_t {
    automatic = AXON_MATH_KERNEL_AUTO, baseline = AXON_MATH_KERNEL_BASELINE,
    avx2 = AXON_MATH_KERNEL_AVX2, neon = AXON_MATH_KERNEL_NEON
};

// Row stride and storage extent count elements, including row padding.
template<Real T>
struct MatrixView {
    std::span<const T> data;
    std::size_t rows, cols;
    std::size_t stride = cols;
};

template<Real T>
[[nodiscard]] std::int32_t matmul(MatrixView<T> a, MatrixView<T> b, std::span<T> out,
                                  NumericKernel kernel = NumericKernel::automatic) noexcept {
    if (a.cols != b.rows) return AXON_BAD_LAYOUT;
    constexpr auto multiply = [] {
        if constexpr (std::same_as<T, float>) return axon_math_matmul_f32_v1;
        else return axon_math_matmul_f64_v1;
    }();
    return multiply(a.rows, b.cols, a.cols, a.data.data(), a.data.size(), a.stride,
                    b.data.data(), b.data.size(), b.stride, out.data(), out.size(),
                    static_cast<std::uint32_t>(kernel));
}

template<Real T>
[[nodiscard]] std::int32_t gemv(MatrixView<T> a, std::type_identity_t<std::span<const T>> x,
                               std::type_identity_t<std::span<T>> y,
                               NumericKernel kernel = NumericKernel::automatic) noexcept {
    return matmul<T>(a, {x, x.size(), 1}, y, kernel);
}

template<Real T>
[[nodiscard]] const char* matmul_path(std::size_t m, std::size_t n, std::size_t k,
                                     NumericKernel kernel = NumericKernel::automatic) noexcept {
    constexpr auto query = std::same_as<T, float> ? axon_math_matmul_path_f32_v1 :
                                                  axon_math_matmul_path_f64_v1;
    return query(m, n, k, static_cast<std::uint32_t>(kernel));
}

template<Real T>
[[nodiscard]] const char* matmul_path(MatrixView<T> a, MatrixView<T> b,
                                     NumericKernel kernel = NumericKernel::automatic) noexcept {
    if (a.cols != b.rows) return "invalid";
    constexpr auto query = std::same_as<T, float> ? axon_math_matmul_path_f32_v2 :
                                                  axon_math_matmul_path_f64_v2;
    return query(a.rows, b.cols, a.cols, a.stride, b.stride, static_cast<std::uint32_t>(kernel));
}

// A non-owning view. Prepare once and keep the table alive and unmodified
// until the last transform finishes. Concurrent calls need disjoint data.
template<Real T>
class FftPlan {
    std::span<const T> table_;
    std::uint32_t kernel_;
    static constexpr auto query = std::same_as<T, float> ? axon_math_fft_path_f32_v1 :
                                                            axon_math_fft_path_f64_v1;
    static constexpr auto real_transform = [] {
        if constexpr (std::same_as<T, float>) return axon_math_rfft_f32_v1;
        else return axon_math_rfft_f64_v1;
    }();
    FftPlan(std::span<const T> table, std::uint32_t kernel) noexcept : table_(table), kernel_(kernel) {}

    std::int32_t execute(std::span<std::complex<T>> data, bool inverse) const noexcept {
        if (data.size() != size()) return AXON_BAD_LAYOUT;
        // The array representation of std::complex<T> is interleaved T pairs.
        auto* pairs = reinterpret_cast<T*>(data.data());
        constexpr auto transform = [] {
            if constexpr (std::same_as<T, float>) return axon_math_fft_f32_v1;
            else return axon_math_fft_f64_v1;
        }();
        return transform(size(), table_.data(), size(), pairs, 2ULL * size(), inverse, kernel_);
    }

public:
    [[nodiscard]] static std::expected<FftPlan, std::int32_t> prepare(
        std::span<T> table, NumericKernel kernel = NumericKernel::automatic) noexcept {
        const auto id = static_cast<std::uint32_t>(kernel);
        if (!std::has_single_bit(table.size())) return std::unexpected(AXON_BAD_LAYOUT);
        if (table.size() > PTRDIFF_MAX / (2 * sizeof(T))) return std::unexpected(AXON_OVERFLOW);
        if (std::string_view(query(table.size(), id)) == "invalid")
            return std::unexpected(AXON_INTERNAL);
        constexpr auto init = [] {
            if constexpr (std::same_as<T, float>) return axon_math_fft_prepare_f32_v1;
            else return axon_math_fft_prepare_f64_v1;
        }();
        const auto rc = init(table.size(), table.data(), table.size());
        if (rc != AXON_OK) return std::unexpected(rc);
        return FftPlan(table, id);
    }

    [[nodiscard]] std::size_t size() const noexcept { return table_.size(); }
    [[nodiscard]] std::size_t workspace_bytes() const noexcept { return table_.size_bytes(); }
    [[nodiscard]] const char* path() const noexcept { return query(size(), kernel_); }
    [[nodiscard]] std::int32_t fft(std::span<std::complex<T>> data) const noexcept {
        return execute(data, false);
    }
    [[nodiscard]] std::int32_t ifft(std::span<std::complex<T>> data) const noexcept {
        return execute(data, true);
    }
    [[nodiscard]] const char* real_path() const noexcept {
        constexpr auto real_query = std::same_as<T, float> ? axon_math_rfft_path_f32_v1 :
                                                              axon_math_rfft_path_f64_v1;
        return real_query(size(), kernel_);
    }
    [[nodiscard]] std::size_t bins() const noexcept { return size() / 2 + 1; }
    [[nodiscard]] std::int32_t rfft(std::span<const T> input,
                                    std::span<std::complex<T>> spectrum) const noexcept {
        if (input.size() != size() || spectrum.size() != bins()) return AXON_BAD_LAYOUT;
        return real_transform(size(), table_.data(), size(), input.data(), size(),
                              reinterpret_cast<T*>(spectrum.data()), 2ULL * bins(), 0, kernel_);
    }
    [[nodiscard]] std::int32_t irfft(std::span<const std::complex<T>> spectrum,
                                     std::span<T> output) const noexcept {
        if (output.size() != size() || spectrum.size() != bins()) return AXON_BAD_LAYOUT;
        return real_transform(size(), table_.data(), size(), reinterpret_cast<const T*>(spectrum.data()),
                              2ULL * bins(), output.data(), size(), 1, kernel_);
    }
};

}  // namespace axon::math
