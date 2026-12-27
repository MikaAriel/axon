#include <axon/memory.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <memory>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {
using axon::bulk::Frame;
using axon::memory::Pool;
using axon::status;

void check(bool ok) {
    if (!ok) throw std::runtime_error("local pool invariant failed");
}

void full_copy(bool local) {
    auto pool = local ? Pool::local({{64, 1, 2}}) : Pool{{64, 1, 2}};
    const std::array input{std::byte{1}, std::byte{2}, std::byte{3}};
    const std::array expected{std::byte{1}, std::byte{2}, std::byte{1}, std::byte{2}, std::byte{3}};
    check(pool.copy_body({}) == std::unexpected(status::invalid));
    check(pool.copy_body(input, std::array<std::byte, 62>{}) == std::unexpected(status::invalid));
    auto first = pool.copy_body(std::span(input).first(2), input).value();
    check(std::ranges::equal(first.bytes(), expected));
    auto second = pool.copy_body(first.bytes()).value();
    check(std::ranges::equal(second.bytes(), expected) && first.bytes().data() != second.bytes().data());
    check(pool.copy_body(input) == std::unexpected(status::busy));
    std::jthread reader([pool, local, frame = std::move(first), input]() mutable {
        if (local) check(pool.copy_body(input) == std::unexpected(status::invalid));
        frame = {};
    });
    reader.join();
    auto partial = pool.try_frame(64, [](auto bytes) { bytes.back() = std::byte{8}; }).value();
    check(std::ranges::all_of(partial.bytes().first(63), [](auto b) { return b == std::byte{}; }));
    check(std::ranges::equal(second.bytes(), expected));
    partial = {};
    auto prefix = pool.copy_body(input, {}).value();
    check(std::ranges::equal(prefix.bytes(), input));
    second = prefix = {};
    const auto s = pool.stats();
    check(!s.in_use_blocks && s.growths == 1 && s.misses == 1 && s.remote_returns == unsigned(local));
    auto retained = Pool{{64, 1, 1}}.copy_body(input).value();
    check(std::ranges::equal(retained.bytes(), input));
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

void frame_validation() {
    auto pool = Pool::local({{64, 1, 1}});
    Pool other{{64, 1, 1}};
    std::array<Frame, 2> frames{
        pool.try_frame(4, [](auto) {}).value(),
        other.try_frame(4, [](auto) {}).value()
    };
    const auto reject = [&](std::span<Frame> group, std::size_t size = 1) {
        check(pool.release_frames(group, size) == std::unexpected(status::invalid));
        check(frames[0].bytes().size() == 4 && pool.stats().in_use_blocks == 1);
    };
    reject({});
    reject(frames);
    check(frames[1].bytes().size() == 4);
    frames[1] = {};
    reject(frames);
    frames[1] = Frame(std::vector<std::byte>(16));
    reject(frames);
    check(frames[1].bytes().size() == 16);
    frames[1] = frames[0];
    reject(frames, 0);
    reject(frames, Pool::max_frame_batch + 1);
    const auto s = pool.release_frames(frames).value();
    check(s.final_releases == 1 && !s.publishes && !s.peak_batch_bytes &&
          !s.cas_retries && !pool.stats().in_use_blocks);
    check(frames[0].bytes().empty() && frames[1].bytes().empty());
}

void frame_batches(bool local) {
    auto pool = local ? Pool::local({{64, 3, 3}, {128, 1, 1}}) :
                        Pool{{64, 3, 3}, {128, 1, 1}};
    std::array<Frame, 7> group;
    const auto fill = [](auto bytes) { bytes.front() = std::byte{72}; };
    auto kept = pool.try_frame(16, fill).value();
    group[0] = group[1] = kept; // No final releases in this group.
    group[2] = group[3] = pool.try_frame(80, fill).value();
    group[4] = pool.try_frame(32, fill).value();
    group[5] = kept;
    group[6] = pool.try_frame(32, fill).value();
    const auto* last = group.back().bytes().data();
    std::jthread worker([&] {
        const auto s = pool.release_frames(group, 2).value();
        check(s.final_releases == 3 && s.publishes == (local ? 3U : 0U) &&
              s.peak_batch_bytes == (local ? 128U : 0U));
        check(std::ranges::all_of(group, [](const auto& f) { return f.bytes().empty(); }));
        const auto after = pool.stats();
        check(after.remote_returns == (local ? 3U : 0U) &&
              after.return_batches == (local ? 1U : 0U) && after.in_use_blocks == 1);
    });
    worker.join();
    check(kept.bytes().front() == std::byte{72});
    auto latest = pool.try_acquire(32).value();
    check(latest.bytes().data() == last && latest.bytes().front() == std::byte{});
    auto next = pool.try_acquire(32).value();
    check(pool.try_acquire(1) == std::unexpected(status::busy));
    kept = {};
    check(pool.try_acquire(64).has_value());
}

void late_frame_batch() {
    auto budget = std::make_shared<axon::memory::MemoryBudget>(8192);
    std::optional<Pool> pool;
    std::array<Frame, 5> frames;
    std::jthread([&] {
        pool = Pool::local({{64, 5, 5}}, budget);
        for (auto& frame : frames) frame = pool->try_frame(1, [](auto) {}).value();
    }).join();
    auto full = budget->reserve(budget->stats().limit_bytes - budget->stats().reserved_bytes);
    const auto s = pool->release_frames(frames, 3).value();
    check(s.final_releases == 5 && s.publishes == 2 && s.peak_batch_bytes == 3 * 64);
    pool.reset(); // Neither the owner nor a stats reader will collect the pending list.
    full.reset();
    check(!budget->stats().reserved_bytes && !budget->stats().failures);
}

void concurrent_frame_batches() {
    constexpr std::size_t consumers = 4, count = 67, rounds = 64;
    auto pool = Pool::local({{64, count, count}});
    std::array<std::array<Frame, count>, consumers> groups;
    std::barrier phase(consumers + 1);
    std::atomic<std::size_t> final_count{};
    std::array<std::jthread, consumers> threads;
    for (std::size_t t = 0; t < consumers; ++t)
        threads[t] = std::jthread([&, t] {
            for (std::size_t round = 0; round < rounds; ++round) {
                phase.arrive_and_wait();
                const auto s = pool.release_frames(groups[t]).value();
                check(s.publishes <= 3 && s.peak_batch_bytes <= 32 * 64);
                final_count.fetch_add(s.final_releases, std::memory_order_relaxed);
                phase.arrive_and_wait();
            }
        });
    for (std::size_t round = 0; round < rounds; ++round) {
        for (std::size_t i = 0; i < count; ++i) {
            auto frame = pool.try_frame(64, [](auto) {}).value();
            for (auto& group : groups) group[i] = frame;
        }
        phase.arrive_and_wait();
        while (!pool.try_acquire(64)) std::this_thread::yield();
        phase.arrive_and_wait();
        const auto s = pool.stats();
        check(!s.in_use_bytes && !s.in_use_blocks && !s.growths &&
              s.remote_returns == count * (round + 1) && s.remote_returns == final_count.load());
    }
}
}  // namespace

int main() {
    full_copy(false);
    full_copy(true);
    ownership();
    late_release();
    many_returns();
    local_order();
    frame_validation();
    frame_batches(false);
    frame_batches(true);
    late_frame_batch();
    concurrent_frame_batches();
}
