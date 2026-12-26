#include <axon/axon.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <future>
#include <iostream>
#include <source_location>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace axon;
using namespace axon::bulk;
using namespace std::chrono_literals;

void check(bool ok, std::source_location location = std::source_location::current()) {
    if (!ok) throw std::runtime_error("request test line " + std::to_string(location.line()));
}
context deadline() { return {axon::clock::now() + 5s}; }
void fill(std::span<std::byte> dst) { dst[0] = std::byte{42}; }
Config config(std::size_t count = 2) {
    return {.target = "requests", .frame_pool = {{64, 8, 8}}, .local_frame_pool = true,
            .queue_slots = 1, .request_slots = count};
}
void drained(const Peer& peer) {
    const auto end = deadline().deadline;
    while (peer.request_pool_stats()->in_use_blocks && axon::clock::now() < end)
        std::this_thread::yield();
    check(!peer.request_pool_stats()->in_use_blocks && !peer.frame_pool_stats()->in_use_blocks);
}

void capacity() {
    auto c = config(1);
    Pending held;
    {
        Peer p(c, [](context, Bytes b) { return b.size(); });
        check(!p.request_pool_stats()->in_use_blocks);
        check(p.request_pool_stats()->reserved_bytes == 256);
        auto frame = p.prepare(42, fill);
        auto cancelled = p.ask({axon::clock::now()}, std::move(frame));
        check(!cancelled && cancelled.error().reason == status::expired && !frame.bytes().empty());
        auto done = p.ask(deadline(), std::move(frame)).value().share();
        check(done.get()->reply == 42);
        auto copy = done;
        done = {};
        auto another = p.prepare(21, fill);
        auto full = p.ask(deadline(), std::move(another));
        check(!full && full.error().reason == status::busy &&
              full.error().sent == delivery::not_sent && another.bytes().size() == 21);
        check(p.request_pool_stats()->misses == 1);
        copy = {};
        const auto end = deadline().deadline;
        while (p.request_pool_stats()->in_use_blocks && axon::clock::now() < end)
            std::this_thread::yield();
        held = p.ask(deadline(), std::move(another)).value();
        p.close();
        auto retained = Frame(std::vector<std::byte>(3));
        auto after = p.ask(deadline(), std::move(retained));
        check(!after && after.error().reason == status::closed && retained.bytes().size() == 3);
    }
    check(held.valid() && held.get()->reply == 21);
}

void queue() {
    std::promise<void> start, resume;
    auto ready = resume.get_future();
    Peer p(config(3), [&](context ctx, Bytes b) {
        if (b.size() == 11) {
            start.set_value();
            check(ready.wait_until(ctx.deadline) == std::future_status::ready);
        }
        if (b.size() == 17) throw std::runtime_error("synthetic failure");
        return b.size();
    });
    auto first = p.ask(deadline(), p.prepare(11, fill)).value();
    check(start.get_future().wait_until(deadline().deadline) == std::future_status::ready);
    std::stop_source stop;
    auto second = p.ask({deadline().deadline, stop.get_token()}, p.prepare(12, fill)).value();
    auto frame = p.prepare(17, fill);
    auto full = p.ask(deadline(), std::move(frame));
    check(!full && full.error().reason == status::busy && frame.bytes().size() == 17);
    check(p.request_pool_stats()->in_use_blocks == 2);
    stop.request_stop();
    resume.set_value();
    check(first.get()->reply == 11);
    auto cancelled = second.get();
    check(!cancelled && cancelled.error().reason == status::cancelled);
    auto failed = p.ask(deadline(), std::move(frame)).value().get();
    check(!failed && failed.error().reason == status::internal);
    drained(p);
    std::atomic<bool> rejected = false;
    std::jthread other([&] {
        auto invalid = p.try_prepare(42, fill);
        rejected = !invalid && invalid.error() == status::invalid;
    });
    other.join();
    check(rejected && p.frame_pool_stats()->remote_returns == 3);
    auto detached = p.ask(deadline(), p.prepare(13, fill)).value();
    detached = {};
    drained(p);
}

void producers() {
    auto c = config(8);
    c.frame_pool.clear();
    c.local_frame_pool = false;
    c.queue_slots = 8;
    Peer peer(c, [](context, Bytes b) { return std::to_integer<unsigned>(b.front()); });
    std::array<std::jthread, 4> jobs;
    for (unsigned i = 0; i < jobs.size(); ++i) {
        jobs[i] = std::jthread([&, i] {
            thread_local auto local = memory::Pool::local({{64, 1, 1}});
            for (unsigned r = 0; r < 250; ++r) {
                auto frame = local.try_frame(64, [&](auto out) { out.front() = std::byte(i); }).value();
                auto answer = peer.ask(deadline(), std::move(frame)).value().get();
                check(answer && answer->reply == i);
            }
            check(local.stats().remote_returns == 250 && !local.stats().in_use_blocks);
        });
    }
    for (auto& job : jobs) job.join();
    check(peer.request_pool_stats()->hits == 1000 && !peer.request_pool_stats()->misses);
}
}  // namespace

int main() {
    capacity();
    queue();
    producers();
    std::cout << "PASS request pool lifetime, saturation, cancellation, abandonment and 4 owners\n";
}
