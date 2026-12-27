#pragma once

#include <axon/math.h>
#include <dlfcn.h>
#include <filesystem>

namespace axon::detail {

// The build ID string lives in the loaded math DSO. A function pointer
// taken by its caller can instead refer to the caller's PLT on ARM32.
inline std::filesystem::path math_origin() {
    Dl_info info{};
    if (!dladdr(axon_math_build_id(), &info) || !info.dli_fname) return {};
    std::error_code error;
    return std::filesystem::canonical(info.dli_fname, error);
}

} // namespace axon::detail
