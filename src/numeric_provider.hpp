#pragma once
#include <cstdint>

// Internal module ABI. Return AXON_OK or a math.h error. lp64 dimensions
// have already been checked by the runtime. The v1 entry always uses one
// thread. The optional separate entry accepts an explicit per-call limit.
namespace axon::detail {
struct NumericProvider {
    std::uint32_t struct_size, abi_version, provider, integer_bits, threads;
    const char *version;
    const char *library;  // dladdr path of actual CBLAS implementation
    int (*matmul)(std::uint32_t precision, int m, int n, int k, const void* a,
                  int lda, const void* b, int ldb, void* out) noexcept;
    int (*create_fft)(std::uint32_t precision, int n, bool real, bool inverse,
                      bool inplace, void** state) noexcept;
    int (*fft)(void* state, const void* input, void* output) noexcept;
    void (*destroy_fft)(void* state) noexcept;
};
} // namespace axon::detail
extern "C" __attribute__((visibility("default")))
const axon::detail::NumericProvider* axon_numeric_provider_v1() noexcept;
extern "C" __attribute__((visibility("default")))
int axon_numeric_matmul_threads_v2(unsigned threads, std::uint32_t precision,
    int m, int n, int k, const void* a, int lda, const void* b, int ldb, void* out) noexcept;
