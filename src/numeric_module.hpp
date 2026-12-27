#pragma once
#include "numeric_provider.hpp"
#include <filesystem>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace axon::detail {
// Saved within one Runtime, only when disk caching was requested. The
// stat key is checked again at each preparation, never during execution.
struct NumericFiles {
    std::mutex mutex;
    std::map<std::filesystem::path, std::pair<std::string, std::string>> hashes;
    std::string identify(const std::filesystem::path&);
};

// One held handle per prepared provider. Do not resolve symbols from the
// process global namespace, including on hosts already using other BLASes.
struct NumericModule {
    void* handle{};
    const NumericProvider* api{};
    decltype(&axon_numeric_matmul_threads_v2) threaded_matmul{};
    std::string path, library, version, threading_library;
    std::uintmax_t binary_bytes{}; // file footprint, not RSS

    NumericModule() = default;
    NumericModule(const NumericModule&) = delete;
    NumericModule& operator=(const NumericModule&) = delete;
    ~NumericModule();
    std::string load(unsigned provider);
    void dependencies(std::vector<std::string>& paths) const;
    [[nodiscard]] std::string fingerprint(NumericFiles&) const;
};
} // namespace axon::detail
