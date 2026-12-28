#pragma once

#include "fabric_resident.hpp"
#include "net/peer.hpp"
#include "net/server.hpp"

#include <functional>
#include <memory>
#include <vector>

namespace axon::fabric {

// Fixed, explicitly authorized endpoint. A lease belongs to one trusted
// client namespace and one live journal. No discovery or data side channel.
struct TransportOptions {
    bulk::Config endpoint;
    std::uint64_t lease{};
    bool authorized{};
    std::size_t max_result_bytes{4096};
};

struct Ticket {
    RequestId request;
    std::uint64_t fingerprint{};
};
[[nodiscard]] Ticket ticket(RequestId, bulk::Bytes) noexcept;

class FabricServer {
    bulk::Server server_;
public:
    // May run concurrently for distinct IDs. The payload expires on return.
    using Execute = std::function<std::vector<std::byte>(context, RequestId, bulk::Bytes)>;
    FabricServer(TransportOptions, std::shared_ptr<RequestJournal>, Execute,
                 const bulk::Credentials& = {});
};

class FabricTransport {
    std::uint64_t lease_;
    std::size_t limit_;
    bulk::Peer peer_;
    enum class Command : std::uint64_t;
    friend class FabricServer;
    [[nodiscard]] result<std::uint64_t> exchange(context, Command, Ticket,
                                                 bulk::Bytes = {}, std::uint64_t offset = 0);
public:
    explicit FabricTransport(TransportOptions, const bulk::Credentials& = {});
    [[nodiscard]] result<RequestState> submit(context, Ticket, bulk::Bytes);
    // Use after a definite fast-path preflight rejection only. Never
    // transmit again after an ambiguous send. Reconcile through lookup.
    [[nodiscard]] result<RequestState> fallback(context, Ticket, bulk::Bytes, failure);
    [[nodiscard]] result<RequestState> lookup(context, Ticket);
    // Small control results only. The owner ACKs after checking the bytes.
    [[nodiscard]] result<std::vector<std::byte>> fetch(context, Ticket);
    [[nodiscard]] result<RequestState> ack(context, Ticket);
    [[nodiscard]] bulk::TransferStats diagnostics() const noexcept { return peer_.diagnostics(); }
};

}  // namespace axon::fabric
