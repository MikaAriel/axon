#include <axon/memory.hpp>

#include <algorithm>
#include <array>
#include <barrier>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <source_location>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace axon::memory;
using axon::status;
using Slot = std::optional<Buffer>;

void check(bool value, std::source_location at = std::source_location::current()) {
    if (!value) throw std::runtime_error("budget test, line " + std::to_string(at.line()));
}

template<class F>
void exhausted(F&& f) {
    try {
        f();
        check(false);
    } catch (const std::bad_alloc&) {}
}

void reservations() {
    static_assert(!std::is_copy_constructible_v<Reservation>);
    auto domain = std::make_shared<MemoryBudget>(100);
    auto alias = *domain;
    check(&alias.calibration_mutex() == &domain->calibration_mutex());
    Reservation a = domain->reserve(60);
    Reservation b = alias.reserve(40);
    exhausted([&] { (void)domain->reserve(1); });
    auto stats = alias.stats();
    check(stats.limit_bytes == 100 && stats.reserved_bytes == 100 && stats.peak_bytes == 100 &&
          stats.failures == 1 && stats.last_shortfall_bytes == 1);
    a = std::move(b);
    check(!b.bytes() && a.bytes() == 40 && domain->stats().reserved_bytes == 40);
    a.reset();
    a.reset();
    check(!alias.stats().reserved_bytes);
    auto detached = MemoryBudget(64).reserve(64);
    check(detached.bytes() == 64);
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    MemoryBudget large(max);
    auto all = large.reserve(max);
    exhausted([&] { (void)large.reserve(max); });
    check(large.stats().last_shortfall_bytes == max);
    exhausted([&] { (void)MemoryBudget(0).reserve(1); });
    BudgetAllocator<unsigned char> allocator(domain);
    auto* storage = allocator.allocate(2);
    auto rebased = std::move(allocator);
    check(allocator == rebased && domain->stats().reserved_bytes == 2);
    allocator.deallocate(storage, 2);
    {
        std::vector<unsigned char, BudgetAllocator<unsigned char>> v{BudgetAllocator<unsigned char>(domain)};
        v.resize(99);
        exhausted([&] { v.reserve(100); }); // cannot overlap capacity while reallocating
        check(v.size() == 99 && alias.stats().reserved_bytes == 99);
    }
    check(!domain->stats().reserved_bytes);
}

void simultaneous() {
    MemoryBudget domain(4*512);
    std::barrier phase(8);
    std::array<std::jthread, 8> workers;
    for (auto& w : workers) w = std::jthread([&] {
        Reservation lease;
        phase.arrive_and_wait();
        try {
            lease = domain.reserve(512);
        } catch (const std::bad_alloc&) {}
        phase.arrive_and_wait();
        const auto s = domain.stats();
        check(s.reserved_bytes == 2048 && s.peak_bytes == 2048 && s.failures == 4);
        phase.arrive_and_wait();
    });
    for (auto& w : workers) w.join();
    check(!domain.stats().reserved_bytes);
}

void accounting() {
    constexpr SizeClass fixed{256, 4, 4};
    auto budget = std::make_shared<MemoryBudget>(1U << 20);
    axon::bulk::Frame retained;
    std::size_t required{};
    {
        Pool pool({fixed}, budget);
        required = budget->stats().reserved_bytes;
        check(required > pool.stats().reserved_bytes && pool.stats().reserved_bytes == 1024);
        auto alias = pool;
        auto write = alias.try_acquire(128).value();
        write.bytes().front() = std::byte{11};
        auto frame = std::move(write).freeze();
        retained = frame;
        check(budget->stats().reserved_bytes == required);
    }
    check(retained.bytes().front() == std::byte{11} && budget->stats().reserved_bytes == required);
    std::jthread([f=std::move(retained)]() mutable { f = {}; }).join();
    check(!budget->stats().reserved_bytes);
    auto low = std::make_shared<MemoryBudget>(required-1);
    exhausted([&] { Pool rejected({fixed}, low); });
    check(!low->stats().reserved_bytes && low->stats().last_shortfall_bytes == 1);
    auto exact = std::make_shared<MemoryBudget>(required);
    {
        Pool p({fixed}, exact);
        check(exact->stats().reserved_bytes == required);
        exhausted([&] { Pool rejected({fixed}, exact); });
    }
    check(!exact->stats().reserved_bytes);
    {
        Pool pool({{64,0,4}},budget);
        auto occupied = budget->reserve(budget->stats().limit_bytes-budget->stats().reserved_bytes);
        std::array<Slot,4> slots;
        check(pool.try_acquire_batch(64,slots) == std::unexpected(status::internal));
        check(!pool.stats().reserved_bytes && !pool.stats().growths && !pool.stats().in_use_blocks);
        check(std::ranges::none_of(slots, [](const auto& p) { return p.has_value(); }));
        occupied.reset();
        auto before = budget->stats().reserved_bytes;
        check(pool.try_acquire_batch(64,slots).has_value());
        auto after = budget->stats().reserved_bytes;
        check(after > before + 256 && pool.stats().reserved_bytes == 256);
        check(pool.release_batch(slots).has_value());
        check(budget->stats().reserved_bytes == after);
    }
    check(!budget->stats().reserved_bytes);
}

void batches(bool local) {
    auto pool = local ? Pool::local({{64,2,4},{128,1,1}}) : Pool{{64,2,4},{128,1,1}};
    std::array<Slot,5> slots;
    const auto group = std::span(slots).first(4);
    check(pool.try_acquire_batch(64,slots) == std::unexpected(status::busy));
    check(!pool.stats().growths && !pool.stats().in_use_blocks);
    check(pool.try_acquire_batch(64,{}) == std::unexpected(status::invalid));
    check(pool.try_acquire_batch(0,group) == std::unexpected(status::invalid));
    check(pool.try_acquire_batch(64,group).has_value());
    check(pool.try_acquire_batch(64,group) == std::unexpected(status::invalid));
    for (auto& b : group) {
        check(b && b->bytes().size() == 64);
        std::ranges::fill(b->bytes(), std::byte{18});
    }
    auto* last = group.back()->bytes().data();
    Pool other{{64,1,1}};
    slots.back().emplace(other.try_acquire(1).value());
    check(pool.release_batch(slots) == std::unexpected(status::invalid));
    check(pool.stats().in_use_blocks == 4 && other.stats().in_use_blocks == 1);
    slots.back().reset();
    std::jthread worker([&] {
        if (local) check(pool.try_acquire_batch(64,slots) == std::unexpected(status::invalid));
        check(pool.release_batch(group).has_value());
        auto stats = pool.stats();
        check(!stats.in_use_blocks && !stats.in_use_bytes);
        check(stats.remote_returns == (local ? 4U : 0U) && stats.return_batches == (local ? 1U : 0U));
    });
    worker.join();
    check(pool.release_batch(group) == std::unexpected(status::invalid));
    check(pool.try_acquire_batch(64,group).has_value());
    check(group.front()->bytes().data() == last);
    for (auto& b : group)
        check(std::ranges::all_of(b->bytes(), [](auto x) { return x == std::byte{}; }));
    slots.back().emplace(pool.try_acquire(79).value());
    check(pool.release_batch(slots).has_value());
    check(!pool.stats().in_use_blocks && !pool.stats().in_use_bytes);
}

void interleaved_returns() {
    auto pool = Pool::local({{64, 4, 4}});
    std::array<Slot, 4> group;
    check(pool.try_acquire_batch(1, group).has_value());
    std::array<const std::byte*, 4> addresses;
    for (std::size_t i = 0; i < group.size(); ++i) addresses[i] = group[i]->bytes().data();
    std::jthread([&] { group[0].reset(); }).join();
    group[1].reset();  // Preserve LIFO behind a pending remote return.
    std::jthread([&] {
        check(pool.stats().in_use_blocks == 2);
        group[2].reset();
        check(pool.stats().in_use_blocks == 1);
    }).join();
    group[3].reset();  // The remote observer accounted for the first three.
    const auto stats = pool.stats();
    check(!stats.in_use_blocks && stats.remote_returns == 2 && stats.return_batches == 2);
    check(pool.try_acquire_batch(1, group).has_value());
    for (std::size_t i = 0; i < group.size(); ++i)
        check(group[i]->bytes().data() == addresses[group.size() - 1 - i]);
}

void caches() {
    Pool pool{{64,16,16}};
    for (std::size_t cap : {0U,4U,8U,16U}) {
        const auto initial = pool.stats();
        std::barrier phase(2);
        std::jthread worker([&] {
            WorkerCache cache(pool,64,cap);
            for (int i=0; i<4; ++i) check(pool.try_acquire(1).has_value());
            phase.arrive_and_wait();
            phase.arrive_and_wait();
            check(pool.try_acquire(1).has_value());
            cache.flush();
            check(!pool.stats().cached_blocks);
            check(pool.try_acquire(1).has_value());
        });
        phase.arrive_and_wait();
        const auto saved = pool.stats();
        check(saved.cached_blocks <= cap && !saved.in_use_blocks);
        if (cap) check(saved.cache_hits > initial.cache_hits && saved.cached_blocks);
        std::array<Slot,16> leases;
        check(pool.try_acquire_batch(1,leases).has_value());
        check(!pool.stats().cached_blocks && pool.stats().in_use_blocks == 16);
        check(pool.stats().cache_reclaims == initial.cache_reclaims + saved.cached_blocks);
        check(pool.try_acquire(1) == std::unexpected(status::busy));
        check(pool.release_batch(leases).has_value());
        phase.arrive_and_wait();
        worker.join();
        check(!pool.stats().cached_blocks && !pool.stats().in_use_blocks);
    }
    try {
        WorkerCache invalid(pool,64,17);
        check(false);
    } catch (const std::invalid_argument&) {}
    WorkerCache one(pool,64,4);
    try {
        WorkerCache duplicate(pool,1,4);
        check(false);
    } catch (const std::invalid_argument&) {}
    std::array<std::jthread,4> workers;
    for (auto& worker : workers) worker = std::jthread([&] {
        WorkerCache mine(pool,64,8);
        for (int i=0;i<2000;++i) {
            std::array<Slot,4> leases;
            check(pool.try_acquire_batch(4,leases).has_value());
            for (auto& lease : leases) {
                check(lease->bytes()[0] == std::byte{});
                lease->bytes()[0] = std::byte{77};
            }
            check(pool.release_batch(leases).has_value());
        }
    });
    for (auto& worker : workers) worker.join();
    check(!pool.stats().cached_blocks && !pool.stats().in_use_blocks);
}
} // namespace

int main() {
    reservations();
    simultaneous();
    accounting();
    batches(false);
    batches(true);
    interleaved_returns();
    caches();
}
