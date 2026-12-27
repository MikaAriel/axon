#pragma once

#include <cstdlib>
#include <string>
#include <sys/stat.h>

namespace axon::detail {
// Check all loaded candidates, including the libraries that lost the comparison.
struct NumericFileStamp {
    std::string path;
    struct stat stamp{};
    bool current() const {
        struct stat s{};
        return !stat(path.c_str(), &s) && s.st_dev == stamp.st_dev && s.st_ino == stamp.st_ino &&
               s.st_size == stamp.st_size && s.st_mtim.tv_sec == stamp.st_mtim.tv_sec &&
               s.st_mtim.tv_nsec == stamp.st_mtim.tv_nsec && s.st_ctim.tv_sec == stamp.st_ctim.tv_sec &&
               s.st_ctim.tv_nsec == stamp.st_ctim.tv_nsec;
    }
};

inline std::string numeric_environment() {
    std::string result;
    for (auto name : {"MKL_CBWR", "MKL_ENABLE_INSTRUCTIONS", "MKL_DYNAMIC", "OMP_DYNAMIC",
                     "OMP_THREAD_LIMIT", "OMP_PROC_BIND", "OMP_PLACES", "OMP_WAIT_POLICY",
                     "GOMP_SPINCOUNT", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "OPENBLAS_CORETYPE", "MKL_DOMAIN_NUM_THREADS"}) {
        if (const auto* value = std::getenv(name)) {
            result += name;
            result += '=';
            result += value;
            result += '\0';
        }
    }
    return result;
}
} // namespace axon::detail
