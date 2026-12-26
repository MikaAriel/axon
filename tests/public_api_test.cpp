// A consumer should need just this one AXON header.
#include <axon/axon.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <future>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
void check_frame_pool() {
    using namespace std::chrono_literals;
    using namespace axon::bulk;
    using axon::status;
    const Config config{.target = "pooled", .frame_pool = {{64, 1, 1}}};
    std::promise<void> started, resume;
    Peer peer(config, [&](axon::context ctx, Bytes data) {
        started.set_value();
        if (resume.get_future().wait_until(ctx.deadline) != std::future_status::ready)
            throw std::runtime_error("handler timed out");
        return std::to_integer<std::uint64_t>(data.front());
    });
    const auto fill = [](auto bytes) { bytes.front() = std::byte{42}; };
    if (peer.frame_pool_stats().value().reserved_bytes != 64 ||
        peer.try_prepare(0, fill) != std::unexpected(status::invalid) ||
        peer.try_prepare(1, {}) != std::unexpected(status::invalid) ||
        peer.try_prepare(65, fill) != std::unexpected(status::invalid))
        throw std::runtime_error("invalid pool request accepted");
    try {
        (void)peer.prepare(65, fill);
        throw std::runtime_error("oversize frame accepted");
    } catch (const std::invalid_argument&) {}
    struct ProducerError {};
    try {
        (void)peer.prepare(1, [](auto) { throw ProducerError{}; });
        throw std::runtime_error("producer failure suppressed");
    } catch (const ProducerError&) {}

    auto frame = peer.try_prepare(1, fill).value();
    auto rejected = peer.ask({axon::clock::now()}, std::move(frame));
    if (rejected || rejected.error().reason != status::expired || frame.bytes().size() != 1)
        throw std::runtime_error("rejection consumed frame");
    try {
        (void)peer.prepare(1, fill);
        throw std::runtime_error("exhausted pool accepted another frame");
    } catch (const std::bad_alloc&) {}
    // A second peer has its own budget. Its outstanding frame pins that storage.
    Frame retained;
    {
        Peer other(config, [](axon::context, Bytes) { return 0; });
        retained = other.prepare(1, fill);
    }
    if (retained.bytes().size() != 1 || retained.bytes().front() != std::byte{42})
        throw std::runtime_error("frame did not outlive its peer");

    const axon::context ctx{axon::clock::now() + 5s};
    auto pending = peer.ask(ctx, std::move(frame)).value();
    if (!frame.bytes().empty() || started.get_future().wait_until(ctx.deadline) != std::future_status::ready)
        throw std::runtime_error("handler did not receive frame");
    auto busy = peer.try_prepare(1, fill);
    resume.set_value();
    if (busy != std::unexpected(status::busy) || pending.get().value().reply != 42 ||
        peer.frame_pool_stats().value().in_use_blocks || !peer.try_prepare(1, fill))
        throw std::runtime_error("frame lifetime across dispatch");
}
}  // namespace

int main() {
    using namespace std::chrono_literals;
    namespace net = axon::net;
    namespace bulk = axon::bulk;

    constexpr net::transport local{net::endpoint::in_process, true, net::sharing::unavailable, true};
    static_assert(net::select_bulk(local, {net::bulk_mode::automatic, std::nullopt, 1},
                                   {1, net::sharing::unavailable, false}) == net::route::view);
    static_assert(net::on_failure({net::semantics::read_only, 2},
                                  {axon::status::unavailable, axon::delivery::not_sent},
                                  1, false, 1s, 1ms) == net::decision::retry_read);

    const axon::discovery::Service service{"axon-bulk-test", "lo"};
    axon::discovery::validate_service(service);
    const auto cpus = axon::task::allowed_cpus();
    bulk::Config config{.transport = bulk::Transport::thread, .target = service.name, .peer_cpu = cpus.back()};
    bulk::Peer peer(config, [cpu = *config.peer_cpu](axon::context, bulk::Bytes data) {
        if (axon::task::allowed_cpus() != std::vector{cpu}) throw std::runtime_error("wrong dispatch CPU");
        return data.size() == 1 ? std::to_integer<std::uint64_t>(data.front()) : 0;
    });
    if (peer.frame_pool_stats()) throw std::runtime_error("pool unexpectedly enabled");
    check_frame_pool();

    const std::int64_t input[]{42, 0};
    std::int64_t output[2]{};
    const axon_i64_view_v1 view{sizeof(axon_i64_view_v1), 1, input, sizeof(input),
                                2, 1, sizeof(input[0]), sizeof(input[0])};
    if (axon_math_fill_forward_positive_i64_v1(&view, nullptr, 0, output, 2) != AXON_OK ||
        output[0] != 42 || output[1] != 42)
        throw std::runtime_error("forward fill failed");

    const axon::context ctx{axon::clock::now() + 5s};
    axon::task::channel<bulk::Frame> queue(1, 1);
    bulk::Frame frame(std::vector<std::byte>{static_cast<std::byte>(output[1])});
    queue.try_send(std::move(frame), 1).value();
    queue.close();
    auto pending = peer.ask(ctx, queue.receive(ctx).value()).value();
    auto drained = queue.receive(ctx);
    if (drained || drained.error() != axon::status::closed)
        throw std::runtime_error("channel did not close after draining");
    if (pending.wait_until(ctx.deadline) != std::future_status::ready)
        throw std::runtime_error("thread peer timed out");
    const auto receipt = pending.get().value();
    if (receipt.path != net::route::view || receipt.bytes != 1 || receipt.reply != 42)
        throw std::runtime_error("thread reply did not match the frame");
    config.peer_cpu = std::numeric_limits<int>::max();
    try {
        bulk::Peer invalid(config, [](axon::context, bulk::Bytes) { return 0; });
        throw std::runtime_error("invalid peer CPU was accepted");
    } catch (const std::invalid_argument&) {}
    if (axon::task::allowed_cpus() != cpus) throw std::runtime_error("changed creator affinity");
}
