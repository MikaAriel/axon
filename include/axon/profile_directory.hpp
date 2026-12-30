#pragma once

#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <system_error>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace axon {

// Setup only. Resolve the current user's cache without following links,
// changing permissions on existing paths or falling back to a shared temp dir.
[[nodiscard]] inline std::filesystem::path profile_directory() {
    namespace fs = std::filesystem;
    if (::getuid() != ::geteuid() || ::getgid() != ::getegid())
        throw std::runtime_error("AXON automatic cache requires matching real and effective IDs");

    const char* xdg = std::getenv("XDG_CACHE_HOME");
    const bool use_xdg = xdg && xdg[0] == '/';
    const char* base = use_xdg ? xdg : std::getenv("HOME");
    if (!base || base[0] != '/')
        throw std::runtime_error("AXON automatic cache needs an absolute XDG_CACHE_HOME or HOME");
    const fs::path root(base);
    for (const auto& name : root)
        if (name == "..") throw std::runtime_error("AXON cache path cannot contain '..'");

    constexpr int flags = O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW;
    struct Directory {
        int fd;
        ~Directory() { if (fd >= 0) ::close(fd); }
    } dir{::open("/", flags)};
    if (dir.fd < 0) throw std::system_error(errno, std::generic_category(), "open AXON cache root");

    auto enter = [&](const fs::path& name, bool create, bool leaf = false) {
        if (name.empty() || name == ".") return;
        int fd = ::openat(dir.fd, name.c_str(), flags);
        if (fd < 0 && errno == ENOENT && create) {
            if (::mkdirat(dir.fd, name.c_str(), 0700) != 0 && errno != EEXIST)
                throw std::system_error(errno, std::generic_category(), "create AXON cache directory");
            fd = ::openat(dir.fd, name.c_str(), flags);
        }
        if (fd < 0) throw std::system_error(errno, std::generic_category(), "open AXON cache directory");
        ::close(dir.fd);
        dir.fd = fd;
        struct stat st{};
        if (::fstat(fd, &st) != 0)
            throw std::system_error(errno, std::generic_category(), "inspect AXON cache directory");
        const bool owned = st.st_uid == ::geteuid();
        if (leaf && (!owned || (st.st_mode & 07777) != 0700))
            throw std::runtime_error("AXON cache must be owned by the current user with mode 0700");
        // Other users must not be able to replace the directory after we return.
        if ((!owned && st.st_uid != 0) || ((st.st_mode & 0022) && !(st.st_mode & S_ISVTX)))
            throw std::runtime_error("unsafe AXON cache parent");
    };
    for (const auto& part : root.relative_path()) enter(part, use_xdg);
    if (!use_xdg) enter(".cache", true);
    enter("axon", true, true);
    return ((use_xdg ? root : root / ".cache") / "axon").lexically_normal();
}

} // namespace axon
