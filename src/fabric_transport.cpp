#include <axon/fabric_transport.hpp>

#include <array>
#include <stdexcept>
#include <utility>

namespace axon::fabric {
namespace {
using Word = std::uint64_t;
constexpr Word magic = 0x41584f4e46540100ULL; // AXONFT, version 1, command
constexpr std::size_t header_size = 5 * sizeof(Word);

bulk::Config configure(const TransportOptions& opts, const bulk::Credentials& tls) {
    if (!opts.authorized || !opts.lease || !opts.max_result_bytes || opts.max_result_bytes > 4096)
        throw std::invalid_argument("invalid fabric authorization, lease or result limit");
    auto cfg = opts.endpoint;
    if (cfg.transport == bulk::Transport::grpc) {
        if (tls.ca.empty() || tls.certificate.empty() || tls.key.empty())
            throw std::invalid_argument("fabric TCP requires mutual TLS");
    } else if (cfg.transport != bulk::Transport::grpc_uds ||
               !tls.ca.empty() || !tls.certificate.empty() || !tls.key.empty()) {
        throw std::invalid_argument("expected mTLS or private UDS");
    }
    if (cfg.target.empty() || cfg.discovery || cfg.rdma_port || !cfg.rdma_ipv4.empty() ||
        cfg.inline_bytes <= header_size || (cfg.mode != net::bulk_mode::automatic &&
                                             cfg.mode != net::bulk_mode::inline_only))
        throw std::invalid_argument("expected fixed inline fabric endpoint");
    cfg.mode = net::bulk_mode::inline_only;
    return cfg;
}

// The existing Bulk API returns one uint64_t per request. Encode every
// control word, including the short last result fragment, little endian.
Word unpack(bulk::Bytes bytes) {
    Word word{};
    for (std::size_t i = 0; i < 8 && i < bytes.size(); ++i)
        word |= Word(std::to_integer<unsigned>(bytes[i])) << (8 * i);
    return word;
}

void pack(std::span<std::byte> bytes, Word word) {
    for (std::size_t i = 0; i < 8 && i < bytes.size(); ++i)
        bytes[i] = std::byte((word >> (8 * i)) & 255);
}

result<RequestState> state(result<Word> value) {
    if (!value) return std::unexpected(value.error());
    if (*value > Word(RequestState::retired) || *value == Word(RequestState::accepted))
        return std::unexpected(failure{status::invalid, delivery::uncertain});
    return static_cast<RequestState>(*value);
}
}  // namespace

enum class FabricTransport::Command : Word { submit = 1, lookup, size, checksum, read, ack };

Ticket ticket(RequestId key, bulk::Bytes bytes) noexcept { return {key, payload_checksum(bytes)}; }

FabricServer::FabricServer(TransportOptions opts, std::shared_ptr<RequestJournal> journal,
                           Execute execute, const bulk::Credentials& tls)
    : server_(configure(opts, tls), [&]() -> bulk::Handler {
        if (!journal || !execute) throw std::invalid_argument("missing fabric journal or handler");
        return [log = std::move(journal), run = std::move(execute), lease = opts.lease,
                limit = opts.max_result_bytes](context ctx, bulk::Bytes frame) -> Word {
            using Command = FabricTransport::Command;
            if (frame.size() < header_size || (unpack(frame) & ~Word(255)) != magic)
                throw std::invalid_argument("invalid fabric frame");
            const auto cmd = static_cast<Command>(unpack(frame) & 255);
            const RequestId id{unpack(frame.subspan(8)), unpack(frame.subspan(16))};
            const auto fingerprint = unpack(frame.subspan(24));
            const auto offset = unpack(frame.subspan(32));
            const auto body = frame.subspan(header_size);
            if (!id.id || id.lease != lease || (cmd != Command::read && offset))
                throw std::invalid_argument("invalid request or lease");
            if (cmd == Command::submit) {
                if (body.empty() || payload_checksum(body) != fingerprint)
                    throw std::invalid_argument("invalid fabric payload");
                const auto entry = log->begin(id, fingerprint);
                if (entry.state != RequestState::accepted) return Word(entry.state);
                try {
                    const auto result = run(ctx, id, body);
                    if (result.size() <= limit) return Word(log->complete(id, result).state);
                } catch (...) {
                    // Never grant another execution permit for a failed operation.
                }
                return Word(log->fail(id).state);
            }
            if (!body.empty()) throw std::invalid_argument("unexpected control payload");
            const auto entry = log->lookup(id);
            if (entry.state != RequestState::missing && entry.state != RequestState::retired &&
                fingerprint != entry.fingerprint) throw std::invalid_argument("wrong request fingerprint");
            if (cmd == Command::lookup) return Word(entry.state);
            if (cmd == Command::ack) {
                // A missing ID can appear between lookup and ack. Never ACK it
                // unless this lookup observed an already terminal fingerprint.
                if (entry.state != RequestState::completed && entry.state != RequestState::failed &&
                    entry.state != RequestState::acknowledged)
                    throw std::logic_error("cannot acknowledge unresolved request");
                return Word(log->ack(id).state);
            }
            if (entry.state != RequestState::completed || !entry.result || entry.result->size() > limit)
                throw std::logic_error("fabric result unavailable");
            const bulk::Bytes result = *entry.result;
            if (cmd == Command::size) return result.size();
            if (cmd == Command::checksum) return payload_checksum(result);
            if (cmd == Command::read && !(offset % 8) && offset < result.size())
                return unpack(result.subspan(offset));
            throw std::invalid_argument("invalid fabric command");
        };
    }(), tls) {}

FabricTransport::FabricTransport(TransportOptions opts, const bulk::Credentials& tls)
    : lease_(opts.lease), limit_(opts.max_result_bytes), peer_(configure(opts, tls), {}, tls) {}

result<Word> FabricTransport::exchange(context ctx, Command cmd, Ticket key,
                                       bulk::Bytes body, Word offset) {
    if (!key.request.id || key.request.lease != lease_)
        return std::unexpected(failure{status::denied, delivery::not_sent});
    std::array<std::byte, header_size> header{};
    auto dst = std::span<std::byte>(header);
    for (Word value : {magic | Word(cmd), key.request.id, key.request.lease, key.fingerprint, offset}) {
        pack(dst, value);
        dst = dst.subspan(8);
    }
    auto frame = peer_.copy_body(header, body);
    if (!frame) return std::unexpected(failure{frame.error(), delivery::not_sent});
    auto pending = peer_.ask_ordered(ctx, lease_, std::move(*frame));
    if (!pending) return std::unexpected(pending.error());
    // No delivery assumption after queue acceptance. A timed-out caller can
    // query the same journal without resubmitting the application payload.
    if (pending->wait_until(ctx.deadline) != std::future_status::ready)
        return std::unexpected(failure{status::expired, delivery::uncertain});
    auto reply = pending->get();
    if (!reply) return std::unexpected(reply.error());
    return reply->reply;
}

result<RequestState> FabricTransport::submit(context ctx, Ticket key, bulk::Bytes data) {
    if (data.empty() || payload_checksum(data) != key.fingerprint)
        return std::unexpected(failure{status::invalid, delivery::not_sent});
    return state(exchange(ctx, Command::submit, key, data));
}
result<RequestState> FabricTransport::fallback(context ctx, Ticket key, bulk::Bytes data, failure prior) {
    if (prior.sent != delivery::not_sent || (prior.reason != status::unavailable &&
        prior.reason != status::busy && prior.reason != status::closed)) return std::unexpected(prior);
    return submit(ctx, key, data);
}
result<RequestState> FabricTransport::lookup(context ctx, Ticket key) {
    return state(exchange(ctx, Command::lookup, key));
}
result<RequestState> FabricTransport::ack(context ctx, Ticket key) {
    return state(exchange(ctx, Command::ack, key));
}
result<std::vector<std::byte>> FabricTransport::fetch(context ctx, Ticket key) {
    const auto current = lookup(ctx, key);
    if (!current) return std::unexpected(current.error());
    if (*current != RequestState::completed)
        return std::unexpected(failure{*current == RequestState::submitted ? status::busy :
                                       status::unavailable, delivery::replied});
    const auto size = exchange(ctx, Command::size, key);
    if (!size) return std::unexpected(size.error());
    if (*size > limit_) return std::unexpected(failure{status::invalid, delivery::replied});
    const auto checksum = exchange(ctx, Command::checksum, key);
    if (!checksum) return std::unexpected(checksum.error());
    std::vector<std::byte> data(*size);
    for (std::size_t offset = 0; offset < data.size(); offset += 8) {
        const auto part = exchange(ctx, Command::read, key, {}, offset);
        if (!part) return std::unexpected(part.error());
        pack(std::span(data).subspan(offset), *part);
    }
    if (payload_checksum(data) != *checksum)
        return std::unexpected(failure{status::invalid, delivery::replied});
    return data;
}
}  // namespace axon::fabric
