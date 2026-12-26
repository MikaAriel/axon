#include <mkl_cblas.h>
#include <mkl_dfti.h>
#include <mkl_service.h>
#include <mkl_version.h>

#include "numeric_blas.hpp"
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <link.h>
#include <new>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

static_assert(sizeof(MKL_INT) == 4);

namespace {
struct Transform {
    DFTI_DESCRIPTOR_HANDLE handle{};
    bool inverse, inplace;
    ~Transform() { if (handle) DftiFreeDescriptor(&handle); }
};

int create_fft(std::uint32_t precision, int n, bool real, bool inverse, bool inplace,
               void** state) noexcept {
    *state = nullptr;
    if ((precision != 32 && precision != 64) || (real && inplace)) return AXON_BAD_LAYOUT;
    auto* t = new(std::nothrow) Transform{{}, inverse, inplace};
    if (!t) return AXON_INTERNAL;
    auto& h = t->handle;
    // Use the public generic entry point, including for the origin check below.
    if ((DftiCreateDescriptor)(&h, precision == 32 ? DFTI_SINGLE : DFTI_DOUBLE,
                              real ? DFTI_REAL : DFTI_COMPLEX, 1, static_cast<MKL_LONG>(n)) ||
        DftiSetValue(h, DFTI_PLACEMENT, inplace ? DFTI_INPLACE : DFTI_NOT_INPLACE) ||
        (!inplace && DftiSetValue(h, DFTI_DESTROY_INPUT, DFTI_AVOID)) ||
        (real && DftiSetValue(h, DFTI_CONJUGATE_EVEN_STORAGE, DFTI_COMPLEX_COMPLEX)) ||
        (inverse && DftiSetValue(h, DFTI_BACKWARD_SCALE, 1.0 / n)) ||
        DftiCommitDescriptor(h)) {
        delete t;
        return AXON_INTERNAL;
    }
    *state = t;
    return AXON_OK;
}

int fft(void* state, const void* input, void* output) noexcept {
    const auto* t = static_cast<Transform*>(state);
    const auto compute = t->inverse ? DftiComputeBackward : DftiComputeForward;
    // DFTI takes void* even when DFTI_DESTROY_INPUT is disabled.
    const auto status = t->inplace ? compute(t->handle, output)
        : compute(t->handle, const_cast<void*>(input), output);
    return status ? AXON_INTERNAL : AXON_OK;
}

void destroy_fft(void* state) noexcept { delete static_cast<Transform*>(state); }

using Path = std::string_view;
Path directory(Path file) noexcept { return file.substr(0, file.rfind('/')); }

// All three dynamic layers must resolve to one location. Reject another
// interface/threading layer (including mkl_rt) even if it was loaded locally.
struct Layers {
    Path root;
    unsigned found{};
};
int inspect(dl_phdr_info* info, std::size_t, void* context) noexcept {
    auto& check = *static_cast<Layers*>(context);
    Path path = info->dlpi_name;
    const auto name = path.substr(path.rfind('/') + 1);
    if (!name.starts_with("libmkl_")) return 0;
    char file[PATH_MAX];
    if (!realpath(info->dlpi_name, file) || directory(file) != check.root) return 1;
    unsigned flag = 0;
    if (name.starts_with("libmkl_intel_lp64.so")) flag = 1;
    else if (name.starts_with("libmkl_sequential.so")) flag = 2;
    else if (name.starts_with("libmkl_core.so")) flag = 4;
    else if (name.starts_with("libmkl_avx") || name.starts_with("libmkl_def.") ||
             name.starts_with("libmkl_mc") || name.starts_with("libmkl_vml_")) return 0;
    else return 1;
    if (check.found & flag) return 1;
    check.found |= flag;
    return 0;
}

bool compatible(const char* library) noexcept {
    char file[PATH_MAX], module[PATH_MAX];
    Dl_info owner{};
    if (!realpath(library, file) ||
        !dladdr(reinterpret_cast<const void*>(&compatible), &owner) ||
        !realpath(owner.dli_fname, module)) return false;
    Layers layers{directory(file)};
    if (layers.root != directory(module) && layers.root != AXON_MKL_LIBDIR) return false;
    if (!Path(file).substr(layers.root.size() + 1).starts_with("libmkl_intel_lp64.so") ||
        dl_iterate_phdr(inspect, &layers) || layers.found != 7) return false;
    // A missing CPU-specific DSO can otherwise terminate the application
    // inside MKL on first use, before an error can be returned to AXON.
    for (const char* name : {"def", "mc3", "avx2", "avx512", "vml_def", "vml_mc3",
                             "vml_avx2", "vml_avx512", "vml_cmpt"}) {
        char kernel[PATH_MAX], resolved[PATH_MAX];
        struct stat info{};
        const int len = std::snprintf(kernel, sizeof(kernel), "%.*s/libmkl_%s.so.2",
                                      int(layers.root.size()), file, name);
        if (len <= 0 || len >= PATH_MAX || !realpath(kernel, resolved) ||
            directory(resolved) != layers.root || stat(resolved, &info) ||
            !S_ISREG(info.st_mode) || access(resolved, R_OK)) return false;
    }
    return true;
}
} // namespace

extern "C" const axon::detail::NumericProvider* axon_numeric_provider_v1() noexcept {
    using namespace axon::detail;
    const char* library = same_library(cblas_sgemm, cblas_dgemm, cblas_sgemv, cblas_dgemv,
        MKL_Get_Max_Threads,
        MKL_Get_Version, MKL_Get_Version_String, DftiCreateDescriptor, DftiSetValue,
        DftiCommitDescriptor, DftiComputeForward, DftiComputeBackward, DftiFreeDescriptor);
    if (!library || !compatible(library) || MKL_Get_Max_Threads() != 1) return nullptr;
    static const NumericProvider provider = [library]() noexcept -> NumericProvider {
        MKLVersion v{};
        MKL_Get_Version(&v);
        if (v.MajorVersion != __INTEL_MKL__ || v.MinorVersion != __INTEL_MKL_MINOR__ ||
            v.UpdateVersion != __INTEL_MKL_UPDATE__) return {};
        static char version[256]{};
        MKL_Get_Version_String(version, sizeof(version));
        return {sizeof(NumericProvider), 1, AXON_NUMERIC_ONEMKL, 32, 1, version,
                library, gemm<cblas_sgemm, cblas_dgemm, cblas_sgemv, cblas_dgemv>,
                create_fft, fft, destroy_fft};
    }();
    return provider.library ? &provider : nullptr;
}
