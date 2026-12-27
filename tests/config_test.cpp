#include <axon/config.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace axon::bulk;
using axon::net::bulk_mode;

void check(bool ok) {
    if (!ok) throw std::runtime_error("config check failed");
}

struct Fixture {
    char dir[64] = "/tmp/axon-config-XXXXXX";
    Fixture() { check(mkdtemp(dir) != nullptr); }
    ~Fixture() {
        std::error_code ignored;
        std::filesystem::remove_all(dir, ignored);
    }
    Config load(const std::string& doc) const {
        std::string path = std::string(dir) + "/test.yaml";
        std::ofstream out(path);
        out << doc;
        out.close();
        check(out.good());
        return load_config(path, "peer");
    }
};
}  // namespace

int main(int argc, char** argv) {
    check(argc == 2);
    auto worker = load_config(argv[1], "worker");
    check(worker.transport == Transport::thread && worker.target == "frame-worker" &&
          !worker.peer_cpu && worker.frame_pool.empty());
    auto local = load_config(argv[1], "local");
    check(local.transport == Transport::grpc_uds && local.crossover_bytes == 262144);
    auto remote = load_config(argv[1], "remote");
    check(remote.transport == Transport::grpc && remote.mode == bulk_mode::automatic &&
          !remote.crossover_bytes && !remote.rdma_port && remote.max_bytes == 32U * 1024 * 1024 &&
          !remote.discovery);
    auto listener = load_config(argv[1], "mdns_listener");
    auto peer = load_config(argv[1], "mdns_peer");
    check(listener.discovery && listener.target == "127.0.0.1:50552" &&
          listener.discovery->service == "_axon-bulk._tcp.local.");
    check(peer.discovery && peer.target.empty() && peer.discovery->interface == "lo" &&
          peer.discovery->service == listener.discovery->service &&
          peer.discovery->name == listener.discovery->name);

    Fixture temp;
    const std::string root = "version: 2\nconnections:\n  peer: ";
    const std::string grpc = root + "{transport: grpc, target: '192.0.2.10:1234', ";
    check(temp.load(root + "{transport: thread, target: worker, peer_cpu: 0}").peer_cpu == 0);
    check(temp.load(grpc + "peer_cpu: 13}").peer_cpu == 13);
    auto parallel = temp.load(grpc + "rpc_channels: 4, max_inflight_bytes: 12345}");
    check(parallel.rpc_channels == 4 && parallel.max_inflight_bytes == 12345 && !remote.rpc_channels);
    check(!worker.trace_transfers && temp.load(grpc + "trace_transfers: true}").trace_transfers);
    const auto pooled = temp.load(grpc + "frame_pool: [{bytes: 1024, initial: 2, limit: 4}, "
                                         "{bytes: 4096, initial: 0, limit: 1}]}");
    check(pooled.frame_pool.size() == 2 && pooled.frame_pool[0].bytes == 1024 &&
          pooled.frame_pool[0].initial == 2 && pooled.frame_pool[0].limit == 4 &&
          pooled.frame_pool[1].bytes == 4096 && pooled.frame_pool[1].initial == 0);
    auto slots = temp.load(grpc + "queue_slots: 8, request_slots: 9, local_frame_pool: true, "
        "frame_pool: [{bytes: 1024, initial: 8, limit: 8}]}");
    check(slots.queue_slots == 8 && slots.request_slots == 9 && slots.local_frame_pool);
    auto rdma = temp.load(grpc +
        "bulk: {mode: require_rdma, rdma_ipv4: 192.0.2.10, rdma_port: 65535}}");
    check(rdma.rdma_port == 65535 && rdma.mode == bulk_mode::require_rdma);
    const auto fabric = grpc + "bulk: {mode: require_rdma, rdma_ipv4: 192.0.2.10, rdma_port: 9000}, ";
    auto staged = temp.load(fabric + "max_bytes: 64, rdma_pool: [{bytes: 64, initial: 2, limit: 2}]}");
    check(staged.rdma_pool.size() == 1 && staged.rdma_pool.front().limit == 2);
    auto shm = temp.load(root + "{transport: grpc_uds, target: /tmp/test/sock, "
                                "max_bytes: 42, bulk: {mode: require_shm}}");
    check(shm.max_bytes == 42 && shm.inline_bytes == 42 && shm.mode == bulk_mode::require_shm);
    auto direct = temp.load(grpc + "bulk: {mode: inline_only}}");
    check(direct.mode == bulk_mode::inline_only);
    const std::string discovery = "discovery: {type: mdns, name: axon-bulk-node, interface: enp6s18}";
    auto custom = temp.load(root + "{transport: grpc, discovery: {type: mdns, "
                                  "name: axon-bulk-node, interface: lo, service: _lab-1._tcp.local.}}");
    check(custom.discovery && custom.discovery->service == "_lab-1._tcp.local.");
    auto pinned = temp.load(root + "{transport: grpc, " + discovery +
                            ", bulk: {mode: auto, rdma_ipv4: 192.0.2.10, rdma_port: 9000}}");
    check(pinned.discovery && pinned.target.empty() && pinned.rdma_ipv4 == "192.0.2.10");
    pinned.target = "192.0.2.10:1234";
    validate(pinned);
    pinned.target = "192.0.2.11:1234";
    bool mismatch = false;
    try { validate(pinned); } catch (const std::invalid_argument&) { mismatch = true; }
    check(mismatch);

    unsigned rejected = 0;
    auto reject = [&](const std::string& doc) {
        try { (void)temp.load(doc); }
        catch (const std::invalid_argument&) { ++rejected; return; }
        throw std::runtime_error("invalid configuration accepted: " + doc);
    };
    const std::string valid = root + "{transport: thread, target: worker}\n";
    reject("version: 1\nconnections:\n  peer: {transport: thread, target: worker}");
    reject("version: 2\nconnections: {}");
    reject(valid + "---\n" + valid);
    reject("version: 2\n" + valid);
    reject("unknown: 3\n" + valid);
    reject(valid + "  peer: {transport: thread, target: second}");
    reject(valid + "  other: {transport: unsupported, target: x}");
    reject(root + "{transport: thread}");
    reject(root + "{transport: thread, target: worker, rpc_channels: 2}");
    reject(grpc + "rpc_channels: 0}");
    reject(grpc + "rpc_channels: 9}");
    reject(grpc + "rpc_channels: 4, queue_slots: 3}");
    reject(grpc + "max_inflight_bytes: 0}");
    reject(grpc + "max_inflight_bytes: 67108865}");
    reject(grpc + "max_bytes: 64, rdma_pool: [{bytes: 64, initial: 2, limit: 2}]}");
    reject(fabric + "max_bytes: 64, rdma_pool: [{bytes: 64, initial: 1, limit: 2}]}");
    reject(fabric + "max_bytes: 65, rdma_pool: [{bytes: 64, initial: 2, limit: 2}]}");
    reject(root + "{transport: thread, target: 'http://other'}");
    reject(root + "{transport: grpc_uds, target: local.sock}");
    reject(root + "{transport: grpc_uds, target: /tmp/../local.sock}");
    reject(root + "{transport: grpc_uds, target: /" + std::string(103, 'x') + "}");
    reject(root + "{transport: grpc, target: 'localhost:50051'}");
    reject(root + "{transport: grpc, target: '127.0.0.1:65536'}");
    reject(root + "{transport: grpc, target: '127.0.0.1:0'}");
    reject(root + "{transport: grpc, target: '127.0.0.1:8080', "
                  "bulk: {mode: require_rdma, rdma_ipv4: 127.0.0.1, rdma_port: 9000}}");
    reject(root + "{transport: grpc}");
    reject(root + "{transport: thread, target: worker, " + discovery + "}");
    reject(root + "{transport: grpc_uds, target: /tmp/sock, " + discovery + "}");
    reject(root + "{transport: grpc, target: '', " + discovery + "}");
    reject(root + "{transport: grpc, " + discovery +
                  ", bulk: {mode: auto, rdma_ipv4: 224.0.0.251, rdma_port: 9000}}");
    reject(root + "{transport: grpc, " + discovery +
                  ", bulk: {mode: auto, rdma_ipv4: 'bad', rdma_port: 9000}}");
    for (const auto* fields : {
         "name: axon-bulk-node, interface: lo", "type: dns, name: axon-bulk-node, interface: lo",
         "type: mdns, interface: lo", "type: mdns, name: axon-bulk-node",
         "type: mdns, name: axon-bulk-node, interface: lo, service: _other._udp.local.",
         "type: mdns, name: axon-bulk-node, interface: lo, service: _other._tcp.example.",
         "type: mdns, name: axon-bulk-node, interface: lo, service: _._tcp.local.",
         "type: mdns, name: axon-bulk-node, interface: lo, service: _bad.name._tcp.local.",
         "type: mdns, name: axon-bulk-node, interface: lo, service: _bad--name._tcp.local.",
         "type: mdns, name: axon-bulk-node, interface: lo, service: _123._tcp.local.",
         "type: mdns, name: axon-bulk-node, interface: lo, service: _abcdefghijklmnop._tcp.local.",
         "type: mdns, name: axon-bulk-node, interface: lo, type: mdns",
         "type: mdns, name: axon-bulk-node, interface: lo, extra: 1",
         "type: mdns, name: axon-bulk-node, interface: 'foo/bar'",
         "type: mdns, name: axon-bulk-node, interface: abcdefghijklmnop",
         "type: mdns, name: other-worker, interface: lo",
         "type: mdns, name: axon-bulk-node.local, interface: lo",
         "type: mdns, name: axon-bulk-, interface: lo",
         "type: mdns, name: axon-bulk-UPPER, interface: lo"})
        reject(root + "{transport: grpc, discovery: {" + fields + "}}");
    const std::string long_prefix = root + "{transport: grpc, discovery: {type: mdns, "
                                          "interface: lo, name: axon-bulk-";
    check(temp.load(long_prefix + std::string(53, 'x') + "}}").discovery->name.size() == 63);
    reject(long_prefix + std::string(54, 'x') + "}}");
    for (const auto* pool : {
         "null", "[]", "{}", "[1]", "[{bytes: 64, limit: 2}]",
         "[{bytes: 64, initial: 1}]", "[{initial: 1, limit: 2}]",
         "[{bytes: 64, initial: 0, limit: 1, extra: 1}]",
         "[{bytes: 64, bytes: 128, initial: 0, limit: 1}]",
         "[{bytes: 65, initial: 0, limit: 1}]", "[{bytes: 64, initial: -1, limit: 1}]",
         "[{bytes: 64, initial: 0, limit: 0}]", "[{bytes: 64, initial: 3, limit: 2}]",
         "[{bytes: 64, initial: 0, limit: 18446744073709551615}]",
         "[{bytes: 128, initial: 0, limit: 1}, {bytes: 64, initial: 1, limit: 1}]"})
        reject(grpc + "frame_pool: " + pool + "}");
    for (const auto* extra : {
         "trace_transfers: sometimes", "queue_slots: 0", "queue_slots: 33", "request_slots: -1", "request_slots: 65537",
         "local_frame_pool: true", "local_frame_pool: 1", "queue_slots: 1, queue_slots: 1",
         "target: worker", "extra: true", "timeout_ms: 0", "timeout_ms: 60001",
         "peer_cpu: -1", "peer_cpu: 1.5", "peer_cpu: 4294967296", "peer_cpu: [1, 2]",
         "peer_cpu: auto", "peer_cpu: 1, peer_cpu: 2",
         "max_bytes: -1", "max_bytes: 33554433", "max_bytes: 1, inline_bytes: 2",
         "inline_bytes: null", "bulk: {}", "bulk: {mode: auto, mode: require_rdma}",
         "bulk: {mode: guess}", "bulk: {mode: auto, unexpected: 4}",
         "bulk: {mode: auto, crossover_bytes: 0}", "bulk: {mode: auto, crossover_bytes: 33554433}",
         "bulk: {mode: require_shm}", "bulk: {mode: require_rdma}",
         "bulk: {mode: auto, rdma_port: 1234}",
         "bulk: {mode: require_rdma, rdma_ipv4: 192.0.2.11, rdma_port: 1}",
         "bulk: {mode: require_rdma, rdma_ipv4: 192.0.2.10, rdma_port: 65536}"})
        reject(grpc + extra + "}");
    std::cout << "PASS AXON YAML v2, all transports and modes, " << rejected
              << " rejected documents\n";
}
