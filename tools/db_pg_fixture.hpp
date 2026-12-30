#pragma once

#include <axon/db.hpp>

#include <cstdlib>
#include <sys/stat.h>
#include <unistd.h>

namespace axon::db::fixture {
// tests/db.sh starts a disposable private cluster with no network listener.
// Reject inherited libpq endpoints, symlinks, and arbitrary command-line DSNs.
inline void check_pg_socket(std::string_view dir) {
    constexpr std::string_view prefix = "/tmp/axon-db.";
    const char* marker = std::getenv("AXON_DB_FIXTURE");
    auto owned = [](const std::string& path, unsigned type, unsigned forbidden = 0) {
        struct stat st{};
        return !lstat(path.c_str(), &st) && (st.st_mode & S_IFMT) == type &&
               st.st_uid == geteuid() && !(st.st_mode & forbidden);
    };
    const std::string path(dir);
    if (!marker || dir != marker || !dir.starts_with(prefix) || dir.size() != prefix.size() + 10 ||
        dir.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                              prefix.size()) != dir.npos ||
        std::getenv("PGHOSTADDR") || std::getenv("PGSERVICE") || std::getenv("PGOPTIONS") ||
        !owned(path, S_IFDIR, 0077) || !owned(path + "/data", S_IFDIR, 0077) ||
        !owned(path + "/data/postmaster.pid", S_IFREG) || !owned(path + "/.s.PGSQL.55439", S_IFSOCK))
        throw std::invalid_argument("PostgreSQL requires the private tests/db.sh launcher");
}

inline PoolOptions pg_options(std::string_view dir) {
    check_pg_socket(dir);
    PoolOptions opts{.driver = Driver::postgresql,
                     .dsn = "host=" + std::string(dir) + " port=55439 dbname=postgres"};
    auto info = Pool(opts).acquire().query(
        "SELECT current_setting('data_directory'),current_setting('listen_addresses'),"
        "current_setting('fsync'),current_setting('synchronous_commit'),"
        "current_setting('full_page_writes'),inet_server_addr()");
    if (info.get(0, 0) != std::string(dir) + "/data" || info.get(0, 1) != "" || info.get(0, 2) != "on" ||
        info.get(0, 3) != "on" || info.get(0, 4) != "on" || info.get(0, 5))
        throw std::runtime_error("unexpected PostgreSQL fixture or durability settings");
    return opts;
}
} // namespace axon::db::fixture
