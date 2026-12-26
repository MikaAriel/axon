#include <axon/memory.hpp>

#include <algorithm>
#include <array>
#include <barrier>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

namespace {
using axon::bulk::Frame;
using axon::memory::Pool;
using axon::status;

void check(bool ok) {
    if (!ok) throw std::runtime_error("local pool invariant failed");
}

void ownership() {
    auto pool = Pool::local({{64, 1, 1}, {128, 0, 1}});
    auto copy = pool;
    auto frame = copy.try_frame(64, [&](auto bytes) {
        check(pool.stats().in_use_blocks == 1);
        check(pool.try_acquire(64) == std::unexpected(status::busy));
        std::ranges::fill(bytes, std::byte{42});
    }).value();
    const auto* address = frame.bytes().data();
    auto object = pool.try_make<std::array<int, 24>>().value();
    std::jthread reader([copy, frame = std::move(frame), item = std::move(object)]() mutable {
        check(copy.try_acquire(1) == std::unexpected(status::invalid));
        check(copy.try_make<int>() == std::unexpected(status::invalid));
        check(copy.try_frame(1, [](auto) { check(false); }) == std::unexpected(status::invalid));
        Frame last = frame;
        frame = {};
        check(copy.stats().in_use_blocks == 2 && last.bytes().back() == std::byte{42});
        last = {};
        (*item)[0] = 12;
    });
    reader.join();
    {
        auto slot = pool.try_acquire(64).value();
        check(slot.bytes().data() == address && slot.bytes().back() == std::byte{});
        auto big = copy.try_acquire(128).value();
        check(std::ranges::all_of(big.bytes(), [](auto b) { return b == std::byte{}; }));
        const auto s = copy.stats();
        check(s.growths == 1 && s.remote_returns == 2 && s.return_batches == 1 &&
              s.in_use_blocks == 2 && s.in_use_bytes == 192 && s.misses == 1);
    }
    struct Error {};
    try {
        (void)pool.try_frame(1, [](auto) { throw Error{}; });
        check(false);
    } catch (const Error&) {}
    check(!pool.stats().in_use_blocks);
}

void late_release() {
    Frame last, unowned;
    std::optional<Pool> retained;
    std::jthread creator([&] {
        thread_local auto pool = Pool::local({{64, 1, 1}});
        retained = pool;
        last = pool.try_frame(64, [](auto bytes) { bytes.back() = std::byte{51}; }).value();
        unowned = Pool::local({{64, 1, 1}}).try_frame(5, [](auto) {}).value();
    });
    creator.join();
    std::jthread successor([&] {
        const auto other = Pool::local({{64, 1, 1}});
        check(other.try_acquire(4).has_value());
        check(retained->try_acquire(3) == std::unexpected(status::invalid));
        check(last.bytes().back() == std::byte{51});
        last = {};
        unowned = {};
        const auto s = retained->stats();
        check(!s.in_use_blocks && s.remote_returns == 1 && s.return_batches == 1);
    });
    successor.join();
}

void many_returns() {
    constexpr unsigned workers = 4, batch = 32, rounds = 128;
    auto pool = Pool::local({{64, batch, batch}});
    std::array<Frame, batch> slots;
    std::barrier phase(workers + 1);
    std::array<std::jthread, workers> readers;
    for (unsigned w = 0; w < workers; ++w) {
        readers[w] = std::jthread([&, w] {
            for (unsigned r = 0; r < rounds; ++r) {
                phase.arrive_and_wait();
                for (unsigned i = w; i < batch; i += workers) {
                    check(slots[i].bytes()[0] == std::byte(i + 1));
                    slots[i] = {};
                }
                phase.arrive_and_wait();
            }
        });
    }
    for (unsigned r = 0; r < rounds; ++r) {
        for (unsigned i = 0; i < batch; ++i) {
            slots[i] = pool.try_frame(64, [i](auto bytes) {
                check(bytes[0] == std::byte{});
                bytes[0] = std::byte(i + 1);
            }).value();
        }
        phase.arrive_and_wait();
        if (r % 2) {
            // Collect while other threads are still publishing. The owner
            // may reuse a block immediately after the first final release.
            while (!pool.try_acquire(64)) std::this_thread::yield();
        }
        phase.arrive_and_wait();
    }
    const auto s = pool.stats();
    check(!s.in_use_bytes && !s.in_use_blocks && s.peak_bytes == batch * 64 &&
          s.remote_returns == batch * rounds && s.return_batches >= rounds &&
          s.return_batches <= rounds + rounds / 2 && s.growths == 0);
}

void local_order() {
    auto pool = Pool::local({{64, 3, 3}});
    std::array<Frame, 3> held;
    for (auto& frame : held) frame = pool.try_frame(8, [](auto) {}).value();
    const auto* last = held.back().bytes().data();
    for (auto& frame : held) frame = {};
    auto next = pool.try_acquire(64).value();
    check(next.bytes().data() == last);
    const auto s = pool.stats();
    check(s.in_use_blocks == 1 && !s.remote_returns && !s.return_batches);
}
}  // namespace

int main() {
    ownership();
    late_release();
    many_returns();
    local_order();
}
