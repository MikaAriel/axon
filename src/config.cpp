#include <axon/net/config.hpp>
#include "net/constraints.hpp"

#include <arpa/inet.h>
#include <net/if.h>
#include <sys/un.h>
#include <yaml-cpp/yaml.h>

#include <charconv>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <string_view>

namespace {
void require(bool condition, const char* error) {
    if (!condition) throw std::invalid_argument(error);
}
}  // namespace

void axon::discovery::validate_service(const Service& d) {
    constexpr std::string_view prefix = "axon-bulk-";
    constexpr std::string_view suffix = "._tcp.local.";
    const std::string_view service = d.service;
    require(service.starts_with('_') && service.ends_with(suffix) &&
            service.size() > 1 + suffix.size(), "expected a local TCP mDNS service type");
    const auto label = service.substr(1, service.size() - 1 - suffix.size());
    constexpr std::string_view letters = "abcdefghijklmnopqrstuvwxyz";
    require(label.size() <= 15 && label.front() != '-' && label.back() != '-' &&
            label.find("--") == label.npos && label.find_first_of(letters) != label.npos &&
            label.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-") == label.npos,
            "invalid mDNS service label");
    require(d.name.starts_with(prefix) && d.name.size() > prefix.size() &&
            d.name.size() <= 63 && d.name.back() != '-' &&
            d.name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-") == std::string::npos,
            "expected a lowercase axon-bulk-* instance name");
    require(!d.interface.empty() && d.interface.size() < IFNAMSIZ &&
            d.interface != "." && d.interface != ".." &&
            d.interface.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                                          "0123456789._-") == std::string::npos,
            "invalid mDNS interface");
}

namespace axon::bulk {
namespace {
using net::bulk_mode;

std::string scalar(const YAML::Node& node) {
    require(node.IsScalar() && !node.Scalar().empty() &&
            node.Scalar().find('\0') == std::string::npos, "expected nonempty string");
    return node.Scalar();
}

template<class T>
T decimal(std::string_view text, T minimum = 1) {
    T number{};
    const char* end = text.data() + text.size();
    auto [ptr, ec] = std::from_chars(text.data(), end, number);
    require(ec == std::errc{} && ptr == end && number >= minimum && !text.starts_with('-'),
            minimum ? "expected positive decimal integer" : "expected nonnegative decimal integer");
    return number;
}

// Check every key before lookup. yaml-cpp permits repeated mapping keys.
void keys(const YAML::Node& fields, std::set<std::string> allowed) {
    require(fields.IsMap(), "expected a mapping");
    for (const auto& field : fields)
        require(allowed.erase(scalar(field.first)) == 1, "duplicate or unknown key");
}

Config parse(const YAML::Node& fields) {
    keys(fields, {"transport", "target", "max_bytes", "inline_bytes", "timeout_ms",
                  "bulk", "discovery", "peer_cpu", "frame_pool", "local_frame_pool",
                  "queue_slots", "request_slots", "trace_transfers", "rpc_channels", "max_inflight_bytes",
                  "rdma_pool"});
    Config c;
    auto kind = scalar(fields["transport"]);
    if (kind == "grpc") c.transport = Transport::grpc;
    else if (kind == "grpc_uds") c.transport = Transport::grpc_uds;
    else if (kind != "thread") throw std::invalid_argument("unknown transport");
    if (fields["target"]) c.target = scalar(fields["target"]);
    if (fields["peer_cpu"]) c.peer_cpu = decimal<int>(scalar(fields["peer_cpu"]), 0);
    if (fields["queue_slots"]) c.queue_slots = decimal<std::size_t>(scalar(fields["queue_slots"]));
    if (fields["rpc_channels"]) c.rpc_channels = decimal<std::size_t>(scalar(fields["rpc_channels"]));
    if (fields["max_inflight_bytes"])
        c.max_inflight_bytes = decimal<std::size_t>(scalar(fields["max_inflight_bytes"]));
    if (fields["request_slots"]) c.request_slots = decimal<std::size_t>(scalar(fields["request_slots"]), 0);
    if (fields["trace_transfers"]) {
        auto text = scalar(fields["trace_transfers"]);
        require(text == "true" || text == "false", "expected boolean trace_transfers");
        c.trace_transfers = text == "true";
    }
    if (fields["local_frame_pool"]) {
        auto text = scalar(fields["local_frame_pool"]);
        require(text == "true" || text == "false", "expected boolean local_frame_pool");
        c.local_frame_pool = text == "true";
    }
    auto read_pool = [&](const char* name, auto& classes) {
        const auto pool = fields[name];
        if (!pool) return;
        require(pool.IsSequence() && pool.size(), "pool needs a nonempty sequence");
        classes.reserve(pool.size());
        for (const auto& item : pool) {
            keys(item, {"bytes", "initial", "limit"});
            classes.push_back({decimal<std::size_t>(scalar(item["bytes"])),
                                    decimal<std::size_t>(scalar(item["initial"]), 0),
                                    decimal<std::size_t>(scalar(item["limit"]))});
        }
    };
    read_pool("frame_pool", c.frame_pool);
    read_pool("rdma_pool", c.rdma_pool);
    if (const auto d = fields["discovery"]) {
        keys(d, {"type", "service", "name", "interface"});
        require(scalar(d["type"]) == "mdns", "expected mdns discovery");
        auto& service = c.discovery.emplace();
        service.name = scalar(d["name"]);
        service.interface = scalar(d["interface"]);
        if (d["service"]) service.service = scalar(d["service"]);
    }
    if (fields["max_bytes"]) c.max_bytes = decimal<std::size_t>(scalar(fields["max_bytes"]));
    c.inline_bytes = fields["inline_bytes"]
        ? decimal<std::size_t>(scalar(fields["inline_bytes"])) : c.max_bytes;
    if (fields["timeout_ms"]) c.timeout_ms = decimal<std::uint32_t>(scalar(fields["timeout_ms"]));
    if (const auto b = fields["bulk"]) {
        keys(b, {"mode", "crossover_bytes", "rdma_ipv4", "rdma_port"});
        auto mode = scalar(b["mode"]);
        if (mode == "inline_only") c.mode = bulk_mode::inline_only;
        else if (mode == "require_shm") c.mode = bulk_mode::require_shm;
        else if (mode == "require_rdma") c.mode = bulk_mode::require_rdma;
        else if (mode != "auto") throw std::invalid_argument("unknown bulk mode");
        if (b["crossover_bytes"])
            c.crossover_bytes = decimal<std::size_t>(scalar(b["crossover_bytes"]));
        if (b["rdma_ipv4"]) c.rdma_ipv4 = scalar(b["rdma_ipv4"]);
        if (b["rdma_port"]) c.rdma_port = decimal<std::uint16_t>(scalar(b["rdma_port"]));
    }
    validate(c);
    return c;
}
}  // namespace

void validate(const Config& c) {
    detail::check_storage(c);
    require(!c.realtime, "realtime options require LocalPeer");
    if (c.discovery) {
        require(c.transport == Transport::grpc, "mDNS requires grpc");
        discovery::validate_service(*c.discovery);
    }
    require((!c.target.empty() || c.discovery) && c.target.find('\0') == std::string::npos, "invalid target");
    require(c.rdma_ipv4.empty() == (c.rdma_port == 0), "incomplete RDMA address");
    require(c.rdma_ipv4.empty() || c.transport == Transport::grpc, "RDMA requires grpc");
    switch (c.mode) {
        case bulk_mode::automatic: break;
        case bulk_mode::inline_only:
            require(c.rdma_ipv4.empty(), "inline_only cannot use RDMA");
            break;
        case bulk_mode::require_shm:
            require(c.transport == Transport::grpc_uds, "require_shm needs grpc_uds");
            break;
        case bulk_mode::require_rdma:
            require(c.rdma_port != 0, "require_rdma needs an explicit RDMA address");
            break;
        default: throw std::invalid_argument("invalid bulk mode");
    }
    switch (c.transport) {
        case Transport::thread:
            detail::check_thread(c);
            break;
        case Transport::grpc_uds: {
            const std::filesystem::path path(c.target);
            require(path.is_absolute() && path.has_filename() &&
                    path.lexically_normal().native() == c.target &&
                    c.target.find_first_of("?#%") == std::string::npos &&
                    c.target.size() + 4 < sizeof(sockaddr_un::sun_path),
                    "invalid grpc_uds socket path");
            break;
        }
        case Transport::grpc: {
            if (!c.rdma_ipv4.empty()) {
                in_addr pinned{};
                require(c.rdma_ipv4.find('\0') == std::string::npos &&
                        inet_pton(AF_INET, c.rdma_ipv4.c_str(), &pinned) == 1,
                        "invalid RDMA address");
                const auto first = ntohl(pinned.s_addr) >> 24;
                require(first && first != 127 && first < 224, "RDMA requires a unicast fabric address");
            }
            if (c.target.empty()) break;  // A discovered endpoint is validated again before connecting.
            auto colon = c.target.find(':');
            auto ip = c.target.substr(0, colon);
            in_addr address{};
            require(colon != std::string::npos && inet_pton(AF_INET, ip.c_str(), &address) == 1 &&
                    address.s_addr != INADDR_ANY && !IN_MULTICAST(ntohl(address.s_addr)) &&
                    address.s_addr != INADDR_BROADCAST, "expected unicast IPv4:port");
            decimal<std::uint16_t>(std::string_view(c.target).substr(colon + 1));
            require(c.rdma_ipv4.empty() || c.rdma_ipv4 == ip, "RDMA host must match gRPC host");
            break;
        }
        default: throw std::invalid_argument("invalid transport");
    }
}

Config load_config(const std::string& path, const std::string& connection) {
    try {
        auto docs = YAML::LoadAllFromFile(path);
        require(docs.size() == 1, "expected one YAML document");
        const auto& root = docs.front();
        keys(root, {"version", "connections"});
        require(scalar(root["version"]) == "2", "expected AXON config version 2");
        const auto connections = root["connections"];
        require(connections.IsMap(), "expected connections mapping");
        std::set<std::string> names;
        std::optional<Config> result;
        for (const auto& pair : connections) {
            auto name = scalar(pair.first);
            require(names.insert(name).second, "duplicate connection");
            auto config = parse(pair.second);
            if (name == connection) result = std::move(config);
        }
        require(result.has_value(), "unknown AXON connection");
        return std::move(*result);
    } catch (const YAML::Exception& e) {
        throw std::invalid_argument(e.what());
    }
}
}  // namespace axon::bulk
