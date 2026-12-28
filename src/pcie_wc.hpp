#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#include <immintrin.h>
#endif

namespace axon::detail::pcie {
enum class Store { library, avx2, avx512, movdir64b };

namespace wc {
constexpr std::size_t line = 64;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
struct Features {
    bool avx2;
    bool avx512;
    bool movdir64b;
};

constexpr unsigned avx_context = bit_XSAVE | bit_OSXSAVE | bit_AVX;

constexpr Features decode(unsigned ecx1, unsigned ebx7, unsigned ecx7, unsigned xcr0) noexcept {
    const bool ymm = (ecx1 & avx_context) == avx_context && (xcr0 & 0x06) == 0x06;
    const bool avx2 = ymm && (ebx7 & bit_AVX2);
    // AVX-512 also needs opmask, high ZMM halves and ZMM16-31. MOVDIR64B
    // is a general-purpose instruction with no extended register state.
    return {avx2, avx2 && (ebx7 & bit_AVX512F) && (xcr0 & 0xe6) == 0xe6,
            (ecx7 & bit_MOVDIR64B) != 0};
}

inline Features detect() noexcept {
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return {};
    const unsigned ecx1 = c;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return {};
    unsigned xcr0 = 0;
    if ((ecx1 & avx_context) == avx_context) {
        asm volatile("xgetbv" : "=a"(xcr0), "=d"(d) : "c"(0));
    }
    return decode(ecx1, b, c, xcr0);
}

[[gnu::target("avx2"), gnu::noinline]]
inline void copy_avx2(std::byte* dst, const std::byte* src, std::size_t bytes) noexcept {
    for (std::size_t i = 0; i < bytes; i += 32) {
        const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(src + i));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
}

[[gnu::target("avx512f"), gnu::noinline]]
inline void copy_avx512(std::byte* dst, const std::byte* src, std::size_t bytes) noexcept {
    for (std::size_t i = 0; i < bytes; i += line) {
        const auto v = _mm512_loadu_si512(src + i);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), v);
    }
}

[[gnu::target("movdir64b"), gnu::noinline]]
inline void copy_movdir64b(std::byte* dst, const std::byte* src, std::size_t bytes) noexcept {
    for (std::size_t i = 0; i < bytes; i += line) _movdir64b(dst + i, src + i);
}
#endif
} // namespace wc

// Only advertises the streaming kernels. The caller owns the library path.
inline bool supported(Store store) noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const auto features = wc::detect();
    switch (store) {
        case Store::avx2: return features.avx2;
        case Store::avx512: return features.avx512;
        case Store::movdir64b: return features.movdir64b;
        default: return false;
    }
#else
    (void)store;
    return false;
#endif
}

// The owner must first verify that dst is a live, sufficiently large
// GDRCopy WC mapping and src is ordinary readable, disjoint host memory.
// Reject the entire transfer if a partial line or any overlap is present.
inline bool can_stream(Store store, const void* dst, const void* src, std::size_t bytes) noexcept {
    if (!dst || !src || !bytes || bytes % wc::line) return false;
    const auto d = reinterpret_cast<std::uintptr_t>(dst);
    const auto s = reinterpret_cast<std::uintptr_t>(src);
    constexpr auto max = std::numeric_limits<std::uintptr_t>::max();
    if (d % wc::line || bytes > max - d || bytes > max - s) return false;
    return (d + bytes <= s || s + bytes <= d) && supported(store);
}

// A false result is always pre-write. SFENCE orders CPU WC stores. GPU
// visibility still requires the owning CUDA submission/synchronization.
inline bool stream(Store store, void* dst, const void* src, std::size_t bytes) noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (!can_stream(store, dst, src, bytes)) return false;
    auto* d = static_cast<std::byte*>(dst);
    auto* s = static_cast<const std::byte*>(src);
    switch (store) {
        case Store::avx2: wc::copy_avx2(d, s, bytes); break;
        case Store::avx512: wc::copy_avx512(d, s, bytes); break;
        case Store::movdir64b: wc::copy_movdir64b(d, s, bytes); break;
        default: return false;
    }
    _mm_sfence();
    return true;
#else
    (void)store;
    (void)dst;
    (void)src;
    (void)bytes;
    return false;
#endif
}
} // namespace axon::detail::pcie
