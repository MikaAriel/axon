#include "runtime_detail.hpp"
#include "paired.hpp"

#ifdef AXON_RUNTIME_LOCAL
#include <axon/net/local.hpp>
#include "net/work_queue.hpp"
#endif
#ifdef AXON_HAS_BULK
#include <axon/net/peer.hpp>
#endif
#include <axon/task/thread.hpp>
#include <semaphore>

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef AXON_LOCAL_RUNTIME
std::size_t axon::bulk::detail::queue_storage_bytes(std::size_t slots) {
    return WorkQueue<void>::bytes(slots);
}
#endif

namespace axon::detail {
namespace {
// The two runners are never active together. The semaphore handoff also
// protects their common FFT workspace. Thread startup is outside the timer.
class Transform {
    std::binary_semaphore work_{0}, done_{0};
    bool stop_{}, valid_{}, active_{};
    std::jthread thread_;
public:
    Transform(std::span<float> data, std::optional<int> cpu)
        : thread_(task::start_thread([this, data] {
            const auto n = data.size() / 3;
            auto* values = data.data() + n;
            for (;;) {
                work_.acquire();
                if (stop_) return;
                std::fill_n(values, 2 * n, 0.f);
                values[0] = 1;
                valid_ = axon_math_fft_f32(n, data.data(), n, values, 2*n, 0, 0) == AXON_OK &&
                         values[0] == 1 && values[2*n - 2] == 1;
                done_.release();
            }
        }, cpu)) {}
    void start() { active_ = true; work_.release(); }
    void finish() {
        done_.acquire();
        active_ = false;
        if (!valid_) throw std::runtime_error("mixed FFT failed");
    }
    ~Transform() {
        if (active_) done_.acquire();
        stop_ = true;
        work_.release();
        thread_.join();
    }
};
// Change one variable at a time. Hold earlier choices fixed in both peers.
// Only local handlers are used. Never open an application endpoint.
template<class Endpoint>
benchmark::Samples compare_endpoints(const RuntimeOptions& o, const RuntimePlan& plan, PeerTrial trial) {
    using namespace bulk;
    using namespace std::chrono;
    auto config = axon::detail::thread_config(o, plan, "axon-calibration");
    auto receive = [](context, Bytes bytes) {
        return std::to_integer<std::uint64_t>(bytes.front()) * 256 +
               std::to_integer<std::uint64_t>(bytes.back());
    };

    Endpoint base(config, receive);
    switch (trial) {
        case PeerTrial::frames: {
            constexpr auto n = memory::block_alignment;
            config.frame_pool.push_back({(o.frame_bytes + n - 1) / n * n, o.simultaneous, o.simultaneous});
            config.local_frame_pool = o.local_frame_pool;
            break;
        }
        case PeerTrial::requests:
            config.request_slots = o.simultaneous + 1;
            break;
        case PeerTrial::affinity:
            config.peer_cpu = plan.hardware.cpus.back();
            break;
    }
    Endpoint candidate(config, receive);

    std::vector<float, memory::BudgetAllocator<float>> data{memory::BudgetAllocator<float>{o.managed_budget}};
    std::optional<Transform> ordinary, separated;
    if (trial == PeerTrial::affinity && o.mixed_fft_points) {
        data.resize(3 * o.mixed_fft_points);
        if (axon_math_fft_prepare_f32(o.mixed_fft_points, data.data(), o.mixed_fft_points))
            throw std::runtime_error("mixed FFT table preparation failed");
        ordinary.emplace(data, std::nullopt);
        separated.emplace(data, plan.hardware.cpus.front());
    }
    const auto bursts = std::max<std::size_t>(1, 8 / o.simultaneous);
    std::vector<Pending, memory::BudgetAllocator<Pending>> pending{
        memory::BudgetAllocator<Pending>{o.managed_budget}};
    pending.reserve(o.simultaneous);
    std::byte marker{};
    const Producer fill = [&](std::span<std::byte> out) {
        std::fill_n(out.data(), (out.size() + 1) / 2, marker);
    };
    return benchmark::detail::compare(bursts * o.simultaneous, [&](bool tuned, unsigned pair) {
        auto& peer = tuned ? candidate : base;
        auto& fft = tuned ? separated : ordinary;
        const auto start = clock::now();
        for (std::size_t b = 0; b < bursts; ++b) {
            if (fft) fft->start();
            for (std::size_t i = 0; i < o.simultaneous; ++i) {
                marker = std::byte(pair + i + 1);
                auto frame = peer.prepare(o.frame_bytes, fill);
                auto result = peer.ask({start + seconds(5)}, std::move(frame));
                if (!result && o.managed_budget && result.error().reason == status::busy)
                    throw std::bad_alloc{};
                if (!result) throw std::runtime_error("calibration submit failed");
                pending.push_back(std::move(*result));
            }
            for (std::size_t i = 0; i < pending.size(); ++i) {
                auto ack = pending[i].get();
                const auto expected = (pair + i + 1) * (o.frame_bytes == 1 ? 257 : 256);
                if (!ack || ack->path != net::route::view || ack->bytes != o.frame_bytes ||
                    ack->reply != expected) throw std::runtime_error("invalid calibration receipt");
            }
            pending.clear();
            if (fft) fft->finish();
        }
        const auto ns = duration_cast<nanoseconds>(clock::now() - start).count();
        if (auto stats = peer.frame_pool_stats(); stats &&
            (stats->in_use_blocks || stats->misses || stats->growths))
            throw std::runtime_error("calibration frame leak or pool miss");
        return static_cast<std::uint64_t>(ns);
    });
}
}  // namespace

benchmark::Samples measure_peer(const RuntimeOptions& o, const RuntimePlan& plan, PeerTrial trial) {
#ifdef AXON_RUNTIME_LOCAL
    if (plan.thread_endpoint == ThreadEndpoint::local)
        return compare_endpoints<bulk::LocalPeer>(o, plan, trial);
#endif
#ifdef AXON_HAS_BULK
    if (plan.thread_endpoint == ThreadEndpoint::peer)
        return compare_endpoints<bulk::Peer>(o, plan, trial);
#endif
    throw std::invalid_argument("unavailable thread endpoint");
}
}  // namespace axon::detail
