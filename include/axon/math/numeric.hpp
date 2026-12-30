#pragma once

#include "../math.h"

#include <bit>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <ranges>
#include <span>
#include <stdexcept>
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

// Accept lvalue containers and borrowed views such as std::span. An owning
// temporary would leave the returned matrix or array pointing to freed data.
template<class R>
concept RealBuffer = std::ranges::contiguous_range<R> && std::ranges::sized_range<R> &&
                     std::ranges::borrowed_range<R> && Real<std::ranges::range_value_t<R>> &&
                     !std::is_volatile_v<std::remove_reference_t<std::ranges::range_reference_t<R>>>;

// A packed, non-owning matrix. Use MatrixView directly for padded rows.
template<RealBuffer R>
[[nodiscard]] constexpr auto matrix(R&& data, std::size_t columns) {
    using T = std::ranges::range_value_t<R>;
    const std::span<const T> values{data};
    if (!columns || values.empty() || values.size() % columns)
        throw std::invalid_argument("expected a nonempty whole number of matrix rows");
    return MatrixView<T>{values, values.size() / columns, columns};
}

template<Real T>
[[nodiscard]] std::int32_t matmul(MatrixView<T> a, MatrixView<T> b, std::span<T> out,
                                  NumericKernel kernel = NumericKernel::automatic) noexcept {
    if (a.cols != b.rows) return AXON_BAD_LAYOUT;
    constexpr auto multiply = [] {
        if constexpr (std::same_as<T, float>) return axon_math_matmul_f32;
        else return axon_math_matmul_f64;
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
    constexpr auto query = std::same_as<T, float> ? axon_math_matmul_packed_path_f32 :
                                                  axon_math_matmul_packed_path_f64;
    return query(m, n, k, static_cast<std::uint32_t>(kernel));
}

template<Real T>
[[nodiscard]] const char* matmul_path(MatrixView<T> a, MatrixView<T> b,
                                     NumericKernel kernel = NumericKernel::automatic) noexcept {
    if (a.cols != b.rows) return "invalid";
    constexpr auto query = std::same_as<T, float> ? axon_math_matmul_path_f32 :
                                                  axon_math_matmul_path_f64;
    return query(a.rows, b.cols, a.cols, a.stride, b.stride, static_cast<std::uint32_t>(kernel));
}

// A non-owning view. Prepare once and keep the table alive and unmodified
// until the last transform finishes. Concurrent calls need disjoint data.
template<Real T>
class FftPlan {
    std::span<const T> table_;
    std::uint32_t kernel_;
    static constexpr auto query = std::same_as<T, float> ? axon_math_fft_path_f32 :
                                                            axon_math_fft_path_f64;
    static constexpr auto real_transform = [] {
        if constexpr (std::same_as<T, float>) return axon_math_rfft_f32;
        else return axon_math_rfft_f64;
    }();
    FftPlan(std::span<const T> table, std::uint32_t kernel) noexcept : table_(table), kernel_(kernel) {}

    std::int32_t execute(std::span<std::complex<T>> data, bool inverse) const noexcept {
        if (data.size() != size()) return AXON_BAD_LAYOUT;
        // The array representation of std::complex<T> is interleaved T pairs.
        auto* pairs = reinterpret_cast<T*>(data.data());
        constexpr auto transform = [] {
            if constexpr (std::same_as<T, float>) return axon_math_fft_f32;
            else return axon_math_fft_f64;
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
            if constexpr (std::same_as<T, float>) return axon_math_fft_prepare_f32;
            else return axon_math_fft_prepare_f64;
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
        constexpr auto real_query = std::same_as<T, float> ? axon_math_rfft_path_f32 :
                                                              axon_math_rfft_path_f64;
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
