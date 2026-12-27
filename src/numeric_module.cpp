#include "numeric_module.hpp"
#include "math_origin.hpp"
#include "paired.hpp"
#include <axon/numeric.h>

#include <algorithm>
#include <array>
#include <dlfcn.h>
#include <fstream>
#include <sys/stat.h>
#include <cstring>

namespace axon::detail {
namespace fs = std::filesystem;
namespace {
#ifdef AXON_ONEMKL_THREADED
constexpr const char* threading_layer = "gnu_thread";
#else
constexpr const char* threading_layer = "sequential";
#endif
constexpr std::array mkl_files{"core", "intel_lp64", threading_layer, "def", "mc3", "avx2", "avx512",
                               "vml_def", "vml_mc3", "vml_avx2", "vml_avx512", "vml_cmpt"};
const char* filename(unsigned id) {
    switch (id) {
#ifdef AXON_OPENBLAS_MODULE
        case AXON_NUMERIC_OPENBLAS: return AXON_OPENBLAS_MODULE;
#endif
#ifdef AXON_ONEMKL_MODULE
        case AXON_NUMERIC_ONEMKL: return AXON_ONEMKL_MODULE;
#endif
        default: return nullptr;
    }
}

fs::path origin(void* symbol) {
    Dl_info info{};
    if (!symbol || !dladdr(symbol, &info) || !info.dli_fname) return {};
    return fs::canonical(info.dli_fname);
}

// Non-secret identity for measurement reuse only. Distribution integrity
// and the list of approved binaries are verified by the image installer.
std::string stamp(const fs::path& file) {
    struct stat s{};
    if (stat(file.c_str(), &s) || !S_ISREG(s.st_mode))
        throw std::runtime_error("missing numeric library");
    return std::to_string(s.st_dev) + "/" + std::to_string(s.st_ino) + "/" +
           std::to_string(s.st_size) + "/" + std::to_string(s.st_mtim.tv_sec) + "/" +
           std::to_string(s.st_mtim.tv_nsec) + "/" + std::to_string(s.st_ctim.tv_sec) +
           "/" + std::to_string(s.st_ctim.tv_nsec);
}
} // namespace

std::string NumericFiles::identify(const fs::path& file) {
    std::lock_guard lock(mutex);
    const auto before = stamp(file);
    auto& [saved, digest] = hashes[file];
    if (saved == before) return digest;
    std::ifstream stream(file, std::ios::binary);
    std::uint64_t value = 14695981039346656037ULL;
    std::array<char, 16384> buffer;
    while (stream) {
        benchmark::detail::TrialWindow::check();
        stream.read(buffer.data(), buffer.size());
        const auto size = stream.gcount();
        std::streamsize i = 0;
        for (; i + 8 <= size; i += 8) {
            std::uint64_t word;
            std::memcpy(&word, buffer.data() + i, 8);
            value = (value ^ word) * 1099511628211ULL;
        }
        for (; i < size; ++i)
            value = (value ^ static_cast<unsigned char>(buffer[i])) * 1099511628211ULL;
    }
    if (!stream.eof() || stream.bad()) throw std::runtime_error("cannot read numeric module");
    if (stamp(file) != before) throw std::runtime_error("numeric library changed");
    digest = file.string() + "=" + std::to_string(fs::file_size(file)) + "-" + std::to_string(value);
    saved = before;
    return digest;
}

NumericModule::~NumericModule() {
    if (handle) dlclose(handle);
}

std::string NumericModule::load(unsigned provider) try {
    const char* name = filename(provider);
    if (!name) return "not_built";
    const auto math = math_origin();
    if (math.empty()) return "unknown_math_location";
    const auto requested = math.parent_path() / name;
    path = requested.string();
    if (!fs::is_regular_file(requested) || fs::canonical(requested) != requested)
        return "missing_or_redirected";
    int flags = RTLD_NOW | RTLD_LOCAL;
#ifdef RTLD_NODELETE
    // Keep oneMKL's own lazily initialized kernel and TLS state valid.
    if (provider == AXON_NUMERIC_ONEMKL) flags |= RTLD_NODELETE;
#endif
    handle = dlopen(path.c_str(), flags);
    if (!handle) return "load_failed";
    void* symbol = dlsym(handle, "axon_numeric_provider_v1");
    if (origin(symbol) != requested) return "wrong_origin";
    const auto* p = reinterpret_cast<decltype(&axon_numeric_provider_v1)>(symbol)();
    if (!p) return "incompatible_provider";
    if (p->struct_size != sizeof(*p) || p->abi_version != 1 || p->provider != provider ||
        !p->version || !p->library || p->integer_bits != 32 || p->threads != 1 ||
        origin(reinterpret_cast<void*>(p->matmul)) != requested) return "incompatible_abi";
    if (provider == AXON_NUMERIC_ONEMKL &&
        (origin(reinterpret_cast<void*>(p->create_fft)) != requested ||
         origin(reinterpret_cast<void*>(p->fft)) != requested ||
         origin(reinterpret_cast<void*>(p->destroy_fft)) != requested)) return "incompatible_dfti";
    library = fs::canonical(p->library).string();
    if (provider == AXON_NUMERIC_OPENBLAS && library != path) return "wrong_blas";
    binary_bytes = fs::file_size(path);
    if (provider == AXON_NUMERIC_ONEMKL) {
        void* threaded = dlsym(handle, "axon_numeric_matmul_threads_v2");
#ifdef AXON_ONEMKL_THREADED
        if (!threaded || origin(threaded) != requested) return "missing_threaded_matmul";
        const auto omp = origin(dlsym(handle, "omp_get_thread_limit"));
        if (!omp.filename().string().starts_with("libgomp.so.")) return "incompatible_openmp";
        threading_library = omp.string();
        binary_bytes += fs::file_size(omp);
        threaded_matmul = reinterpret_cast<decltype(threaded_matmul)>(threaded);
#else
        if (threaded) return "unexpected_threading_layer";
#endif
        const auto dir = fs::path(library).parent_path();
        for (std::string name : mkl_files)
            binary_bytes += fs::file_size(dir / ("libmkl_" + name + ".so.2"));
    }
    version = p->version;
    api = p;
    return {};
} catch (const fs::filesystem_error&) { return "unresolved_path"; }

void NumericModule::dependencies(std::vector<std::string>& paths) const {
    if (!api) return;
    paths.push_back(path);
    if (api->provider != AXON_NUMERIC_ONEMKL) return;
    if (!threading_library.empty()) paths.push_back(threading_library);
    // Include the dynamic CPU kernels in addition to the three linked layers.
    const auto dir = fs::path(library).parent_path();
    for (std::string name : mkl_files)
        paths.push_back((dir / ("libmkl_" + name + ".so.2")).string());
}

std::string NumericModule::fingerprint(NumericFiles& cache) const try {
    std::vector<std::string> paths;
    dependencies(paths);
    std::string key = version + "|lp64|" + cache.identify(paths.front());
    if (api->provider == AXON_NUMERIC_ONEMKL) {
        key += "|" + std::string(threading_layer);
        for (std::size_t i = 1; i < paths.size(); ++i)
            key += "|" + cache.identify(paths[i]);
    }
    return key;
} catch (const std::exception&) { return {}; }
} // namespace axon::detail
