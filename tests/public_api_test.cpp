// A consumer should need just this one AXON header.
#include <axon/axon.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <future>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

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
