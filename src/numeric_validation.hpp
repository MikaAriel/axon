#pragma once
#include <axon/math.h>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace axon::detail::validation {
using std::uint64_t;

template<class T>
constexpr uint64_t max_elements = PTRDIFF_MAX / sizeof(T);

template<class T>
int dimensions(uint64_t m, uint64_t n, uint64_t k) noexcept {
    if (!m || !n || !k) return AXON_BAD_LAYOUT;
    if (m > max_elements<T> / n || m > max_elements<T> / k || k > max_elements<T> / n)
        return AXON_OVERFLOW;
    return AXON_OK;
}

template<class T>
bool fits(const T* data, uint64_t count) noexcept {
    return count <= max_elements<T> &&
           count * sizeof(T) <= UINTPTR_MAX - reinterpret_cast<std::uintptr_t>(data);
}

template<class T>
bool overlaps(const T* p, uint64_t count, const T* q, uint64_t other_count) noexcept {
    const auto a = reinterpret_cast<std::uintptr_t>(p);
    const auto b = reinterpret_cast<std::uintptr_t>(q);
    return a < b + other_count * sizeof(T) && b < a + count * sizeof(T);
}

template<class T>
int length_status(uint64_t n) noexcept {
    if (!std::has_single_bit(n)) return AXON_BAD_LAYOUT;
    if (n > PTRDIFF_MAX / (2 * sizeof(T))) return AXON_OVERFLOW;
    return AXON_OK;
}

template<class T>
int buffer_status(const T* p, uint64_t count, uint64_t expected) noexcept {
    const auto address = reinterpret_cast<std::uintptr_t>(p);
    if (!p || address % alignof(T) || count != expected) return AXON_BAD_LAYOUT;
    if (expected * sizeof(T) > UINTPTR_MAX - address) return AXON_OVERFLOW;
    return AXON_OK;
}

template<class T>
int product_shape(uint64_t m, uint64_t n, uint64_t k, uint64_t as, uint64_t bs) noexcept {
    if (const int status = dimensions<T>(m, n, k)) return status;
    if (as < k || bs < n) return AXON_BAD_LAYOUT;
    if (as > max_elements<T> || bs > max_elements<T> ||
        m - 1 > (max_elements<T> - k) / as || k - 1 > (max_elements<T> - n) / bs)
        return AXON_OVERFLOW;
    return AXON_OK;
}

// product_shape must succeed first. Padding after the last row is optional.
constexpr uint64_t matrix_span(uint64_t rows, uint64_t cols, uint64_t stride) noexcept {
    return (rows - 1) * stride + cols;
}

template<class T>
int product(uint64_t m, uint64_t n, uint64_t k, const T* a, uint64_t ac, uint64_t as,
            const T* b, uint64_t bc, uint64_t bs, T* out, uint64_t oc) noexcept {
    if (const int status = product_shape<T>(m, n, k, as, bs)) return status;
    if (!a || !b || !out || reinterpret_cast<std::uintptr_t>(a) % alignof(T) ||
        reinterpret_cast<std::uintptr_t>(b) % alignof(T) ||
        reinterpret_cast<std::uintptr_t>(out) % alignof(T) || oc != m * n)
        return AXON_BAD_LAYOUT;
    if (!fits(a, ac) || !fits(b, bc) || !fits(out, oc)) return AXON_OVERFLOW;
    const auto a_span = matrix_span(m, k, as), b_span = matrix_span(k, n, bs);
    if (ac < a_span || bc < b_span) return AXON_BAD_LAYOUT;
    if (overlaps(a, a_span, out, oc) || overlaps(b, b_span, out, oc)) return AXON_ALIAS;
    return AXON_OK;
}
} // namespace axon::detail::validation
