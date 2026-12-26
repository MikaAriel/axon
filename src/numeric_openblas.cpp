#include <sched.h>
#include <cblas.h>
#include "numeric_blas.hpp"
#include <cstring>
#if defined(__arm__) && defined(OPENBLAS_HAVE_NEON)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

static_assert(sizeof(blasint) == 4);

namespace {
bool supported() noexcept {
#if defined(__x86_64__) || defined(__i386__)
#ifdef OPENBLAS_HAVE_AVX
    if (!__builtin_cpu_supports("avx")) return false;
#endif
#ifdef OPENBLAS_HAVE_AVX2
    if (!__builtin_cpu_supports("avx2")) return false;
#endif
#ifdef OPENBLAS_HAVE_FMA3
    if (!__builtin_cpu_supports("fma")) return false;
#endif
#ifdef OPENBLAS_HAVE_AVX512VL
    if (!__builtin_cpu_supports("avx512vl")) return false;
#endif
#elif defined(__arm__) && defined(OPENBLAS_HAVE_NEON)
    if (!(getauxval(AT_HWCAP) & HWCAP_NEON)) return false;
#endif
    return true;
}
} // namespace

extern "C" const axon::detail::NumericProvider* axon_numeric_provider_v1() noexcept {
    using namespace axon::detail;
    // The private archive and all its entry points must reside in this module.
    static const NumericProvider provider = []() noexcept -> NumericProvider {
        const char* library = same_library(axon_ob_cblas_sgemm, axon_ob_cblas_dgemm,
            axon_ob_cblas_sgemv, axon_ob_cblas_dgemv, axon_ob_openblas_get_config, axon_ob_openblas_get_parallel, &supported);
        if (!library || !supported() ||
            axon_ob_openblas_get_parallel() != OPENBLAS_SEQUENTIAL) return {};
        // OpenBLAS uses a shared scratch string here. Query it exactly once.
        const char* version = axon_ob_openblas_get_config();
        if (!version || !std::strstr(version, " USE_LOCKING ") ||
            std::strstr(version, " USE64BITINT ")) return {};
        return {sizeof(NumericProvider), 1, AXON_NUMERIC_OPENBLAS, 32, 1,
                version, library, gemm<axon_ob_cblas_sgemm, axon_ob_cblas_dgemm,
                                       axon_ob_cblas_sgemv, axon_ob_cblas_dgemv>,
                nullptr, nullptr, nullptr};
    }();
    return provider.library ? &provider : nullptr;
}
