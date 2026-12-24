#pragma once

#include "rdma.hpp"
#include "shm.hpp"
#include "bulk.grpc.pb.h"

#include <axon/net/config.hpp>
#include <axon/net/types.hpp>
#include <grpcpp/grpcpp.h>

#include <cerrno>
#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace axon::bulk::detail {
constexpr int wire_overhead = 4096;
constexpr std::size_t ticket_size = 32;
constexpr std::size_t max_pending = 32;
constexpr std::size_t pending_bytes = 64U * 1024 * 1024;

inline std::string address(const Config& config, const Credentials& tls, bool listen) {
    if (config.transport == Transport::grpc) {
        if (tls.ca.empty() || tls.certificate.empty() || tls.key.empty())
            throw std::invalid_argument("TCP requires a CA, certificate and key");
        return config.target;
    }
    if (config.transport != Transport::grpc_uds)
        throw std::invalid_argument("expected grpc or grpc_uds");
    auto dir = std::filesystem::path(config.target).parent_path();
    struct stat st{};
    if (std::filesystem::canonical(dir) != dir || ::lstat(dir.c_str(), &st) ||
        !S_ISDIR(st.st_mode) || st.st_uid != ::geteuid() || (st.st_mode & 0077))
        throw std::invalid_argument("UDS needs a private service-owned directory");
    int rc = ::lstat(config.target.c_str(), &st);
    if (listen ? (rc == 0 || errno != ENOENT)
               : (rc != 0 || !S_ISSOCK(st.st_mode) || st.st_uid != ::geteuid()))
        throw std::invalid_argument("unsafe or unavailable UDS path");
    return "unix:" + config.target;
}

inline bool strict(net::bulk_mode mode) {
    return mode == net::bulk_mode::require_shm || mode == net::bulk_mode::require_rdma;
}
}  // namespace axon::bulk::detail
