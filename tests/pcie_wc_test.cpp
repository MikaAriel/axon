#include "../src/pcie_wc.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <source_location>
#include <stdexcept>
#include <string>

#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {
using namespace axon::detail::pcie;

void check(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok) throw std::runtime_error("pcie WC test, line " + std::to_string(at.line()));
}

void feature_gates() {
    check(!supported(Store::library));
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    constexpr auto flags = bit_AVX2 | bit_AVX512F;
    static_assert(!wc::decode(0, flags, 0, 0xe6).avx2);
    static_assert(!wc::decode(wc::avx_context & ~bit_OSXSAVE, flags, 0, 0xe6).avx2);
    static_assert(!wc::decode(wc::avx_context, flags, 0, 0x02).avx2);
    static_assert(wc::decode(wc::avx_context, flags, 0, 0x06).avx2);
    static_assert(!wc::decode(wc::avx_context, flags, 0, 0x66).avx512);
    static_assert(!wc::decode(wc::avx_context, bit_AVX2, 0, 0xe6).avx512);
    static_assert(wc::decode(wc::avx_context, flags, 0, 0xe6).avx512);
    static_assert(wc::decode(0, 0, bit_MOVDIR64B, 0).movdir64b);
    static_assert(!wc::decode(wc::avx_context, flags, 0, 0xe6).movdir64b);
    check(supported(Store::avx2) == bool(__builtin_cpu_supports("avx2")));
    check(supported(Store::avx512) ==
          (supported(Store::avx2) && __builtin_cpu_supports("avx512f")));
#else
    check(!supported(Store::avx2) && !supported(Store::avx512) && !supported(Store::movdir64b));
#endif
}

// Host-only unit fixture. Checks instruction dispatch and byte boundaries.
// The CUDA integration owns mapping, visibility and performance tests.
void boundaries(Store store) {
    alignas(64) std::array<unsigned char, 512> buffer;
    for (std::size_t i = 0; i < buffer.size(); ++i) buffer[i] = static_cast<unsigned char>(i * 37);
    const auto original = buffer;
    auto* dst = buffer.data();
    auto* src = dst + 192;
    auto reject = [&](void* d, const void* s, std::size_t bytes) {
        check(!can_stream(store, d, s, bytes));
        check(!stream(store, d, s, bytes));
        check(buffer == original);
    };
    reject(nullptr, src, 64);
    reject(dst, nullptr, 64);
    reject(dst, src, 0);
    reject(dst, dst, 64);
    reject(dst, dst + 64, 128);
    reject(dst + 64, dst, 128);
    reject(dst, dst + 127, 128);
    for (std::size_t i = 1; i < 64; ++i) {
        reject(dst + i, src, 64);
        reject(dst, src, i);
        reject(dst, src, 128 + i);
    }
    constexpr auto last = std::numeric_limits<std::uintptr_t>::max() - 63;
    check(!can_stream(store, reinterpret_cast<void*>(last), src, 64));
    check(!can_stream(store, dst, reinterpret_cast<void*>(last), 64));
    if (!supported(store)) {
        reject(dst, src, 192);
        return;
    }
    for (std::size_t offset = 0; offset < 64; ++offset) {
        buffer = original;
        auto expected = original;
        std::memcpy(expected.data(), src + offset, 192);
        check(can_stream(store, dst, src + offset, 192));
        check(stream(store, dst, src + offset, 192));
        check(buffer == expected);
    }
}

#ifdef __linux__
void page_edges(Store store) {
    if (!supported(store)) return;
    const long size = sysconf(_SC_PAGESIZE);
    check(size >= 64 && size % 64 == 0);
    const auto page = static_cast<std::size_t>(size);
    auto* base = static_cast<unsigned char*>(
        mmap(nullptr, page * 5, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    check(base != MAP_FAILED);
    auto* src = base + page;
    auto* dst = base + page * 3;
    check(mprotect(src, page, PROT_READ | PROT_WRITE) == 0);
    check(mprotect(dst, page, PROT_READ | PROT_WRITE) == 0);
    for (std::size_t i = 0; i < page; ++i) src[i] = static_cast<unsigned char>(13 * i + 1);
    check(mprotect(src, page, PROT_READ) == 0);
    check(stream(store, dst, src, page));
    check(std::memcmp(dst, src, page) == 0);
    // A rejected tail must not even read a cache line of inaccessible input.
    check(!stream(store, dst, src + page, 65));
    check(munmap(base, page * 5) == 0);
}
#endif
} // namespace

int main() {
    feature_gates();
    for (auto store : {Store::library, Store::avx2, Store::avx512, Store::movdir64b}) {
        boundaries(store);
#ifdef __linux__
        page_edges(store);
#endif
    }
    std::printf("Host fixture stores executed avx2=%d avx512=%d movdir64b=%d\n",
                supported(Store::avx2), supported(Store::avx512), supported(Store::movdir64b));
}
