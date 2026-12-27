// Allocation interception belongs to this test executable only. Inject a
// failure after metadata allocation, then check retry and steady-state reuse.
#include <axon/axon.hpp>
#include <axon/task/graph.hpp>
#ifndef AXON_NO_BULK
#include "../src/net/request_pool.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <complex>
#include <cstdlib>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
std::atomic<std::size_t> allocations{0};
thread_local std::size_t fail_bytes = 0;
thread_local bool fail_aligned = true;
thread_local void* tracked_slab = nullptr;
thread_local std::size_t track_bytes = 0;
[[gnu::noinline]] void release(void* ptr) noexcept {
    if (ptr == tracked_slab) tracked_slab = nullptr;
    std::free(ptr);
}
}  // namespace

void* operator new(std::size_t n) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    if (!fail_aligned && fail_bytes && n == fail_bytes) {
        fail_bytes = 0;
        throw std::bad_alloc{};
    }
    if (auto* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc{};
}
void* operator new(std::size_t n, std::align_val_t alignment) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    if (fail_aligned && fail_bytes && n == fail_bytes && alignment == std::align_val_t{64}) {
        fail_bytes = 0;
        throw std::bad_alloc{};
    }
    void* p = nullptr;
    const auto a = std::max(sizeof(void*), static_cast<std::size_t>(alignment));
    if (posix_memalign(&p, a, n ? n : 1) != 0) throw std::bad_alloc{};
    if (track_bytes && n == track_bytes && alignment == std::align_val_t{64}) {
        tracked_slab = p;
        track_bytes = 0;
    }
    return p;
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p) noexcept { release(p); }
void operator delete[](void* p) noexcept { release(p); }
void operator delete(void* p, std::size_t) noexcept { release(p); }
void operator delete[](void* p, std::size_t) noexcept { release(p); }
void operator delete(void* p, std::align_val_t) noexcept { release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release(p); }

namespace {
using namespace axon;

void check(bool ok) {
    if (!ok) throw std::runtime_error("required allocation check failed");
}

template<math::Real T>
void numeric() {
    std::array<T, 32 * 32> matrix{}, product{};
    std::array<std::complex<T>, 256> data{};
    std::array<std::complex<T>, 129> bins{};
    std::array<T, 256> signal{};
    signal[0] = 1;
    std::array<T, 256> table{};
    matrix.fill(T(1));
    data[0] = {T(1), T(0)};
    const auto before = allocations.load();
    const auto plan = math::FftPlan<T>::prepare(table);
    check(plan.has_value());
    for (int i = 0; i < 32; ++i) {
        check(math::matmul<T>({matrix, 32, 32}, {matrix, 32, 32}, product) == AXON_OK);
        check(plan->fft(data) == AXON_OK && plan->ifft(data) == AXON_OK);
        check(plan->rfft(signal, bins) == AXON_OK && plan->irfft(bins, signal) == AXON_OK);
    }
    check(allocations.load() == before && data[0].real() == 1 && product.back() == 32 && signal[0] == 1);
}

void fail_reservation(auto&& operation, std::size_t bytes, std::string_view item, bool aligned = true) {
    const auto expected = std::to_string(bytes) + " payload bytes";
    fail_aligned = aligned;
    fail_bytes = bytes;
    try {
        operation();
    } catch (const std::bad_alloc& e) {
        const std::string_view message = e.what();
        check(!fail_bytes && message.contains(item) && message.contains(expected));
        return;
    }
    throw std::runtime_error("required pool silently bypassed reservation failure");
}

void planned_numeric() {
    Runtime r({.memory_budget=1024, .pool_policy=PoolPolicy::required, .calibration_budget_bytes=0,
               .managed_budget=std::make_shared<memory::MemoryBudget>(1 << 20)});
    r.initialize();
    auto o = numeric_options(AXON_NUMERIC_MATMUL,32,16);
    o.m = o.k = 16;
    auto mm = r.prepare_numeric(o);
    std::array<float,256> a{}, b{}, c{}, roots{};
    a.fill(1);
    b.fill(1);
    math::MatrixView<float> lhs{a,16,16}, rhs{b,16,16};
    auto typed = r.prepare_matmul(lhs, rhs, c);
    using V = task::GraphValue;
    task::GraphPlan graph({{typed, V::input(0), V::input(1)},
                           {mm, V::node(0), V::input(1)}}, 2, r.managed_budget());
    check(graph.workspace_bytes_per_slot() == sizeof(c));
    const std::array<std::span<const float>,2> inputs{a,b};
    const auto ctx = context::for_timeout(std::chrono::seconds(10));
    o = numeric_options(AXON_NUMERIC_RFFT,32,128);
    o.twiddles = roots.data();
    o.twiddle_count = 128;
    auto fft = r.prepare_numeric(o);
    std::array<float,130> bins{};
    const auto reserved = r.budget_stats()->reserved_bytes;
    const auto before = allocations.load();
    for (unsigned i = 0; i < 64; ++i) {
        check(!mm.execute(a.data(),256,b.data(),256,c.data(),256));
        check(!typed.execute(lhs,rhs,c) && c[0] == 16);
        check(graph.execute<float>(ctx, inputs, c).has_value() && c.back() == 256);
        check(!fft.execute(c.data(),128,nullptr,0,bins.data(),130));
    }
    check(allocations.load() == before && r.budget_stats()->reserved_bytes == reserved);
}

void batch_workspace() {
    constexpr std::size_t n = 4097;
    RuntimeOptions options{.optimization=Optimization::manual, .memory_budget=1024,
        .pool_policy=PoolPolicy::required, .calibration_budget_bytes=0,
        .managed_budget=std::make_shared<memory::MemoryBudget>(1 << 20), .numeric_only=true};
    Runtime r(options);
    r.initialize();
    auto o = numeric_options(AXON_NUMERIC_MATMUL, 32, 1);
    o.m = o.k = 1;
    o.axon_only = 1;
    const auto op = r.prepare_numeric(o);
    const auto batch = r.prepare_numeric_batch(op, n);
    options.batch_capacity = n;
    Runtime fixed(options);
    fixed.initialize();
    const auto fixed_op = fixed.prepare_numeric(o);
    std::vector<float> out(n*2, -1.f);
    std::vector<std::int64_t> ints(n*2, -1);
    std::vector<NumericJob> dense(n), gapped(n);
    std::vector<MathJob> math(n);
    const float a = 3, b = 2;
    const std::int64_t input = 13;
    const axon_i64_view view{sizeof(view), 1, &input, sizeof(input), 1, 1, 8, 8};
    for (std::size_t i = 0; i < n; ++i) {
        dense[n-i-1] = {&a,1,&b,1,out.data()+i,1};
        gapped[n-i-1] = {&a,1,&b,1,out.data()+2*i,1};
        math[n-i-1] = {view,nullptr,0,ints.data()+2*i,1};
    }
    const auto reserved = r.budget_stats()->reserved_bytes;
    const auto before = allocations.load();
    check(r.run_numeric_batch(op, gapped).status == AXON_POOL_EXHAUSTED);
    check(r.run_batch(math).status == AXON_POOL_EXHAUSTED);
    check(out[0] == -1 && ints[0] == -1);
    for (int repeat = 0; repeat < 3; ++repeat) {
        check(!r.run_numeric_batch(batch, dense).status && out[n-1] == 6);
        check(!r.run_numeric_batch(batch, gapped).status && out[2*n-2] == 6);
        check(!fixed.run_numeric_batch(fixed_op, gapped).status);
        check(!fixed.run_batch(math).status && ints[2*n-2] == 13);
    }
    check(allocations.load() == before && r.budget_stats()->reserved_bytes == reserved);
}

void frames() {
    Runtime r({.optimization = Optimization::manual, .memory_budget = 256,
               .frame_bytes = 65, .simultaneous = 2, .pool_policy = PoolPolicy::required});
    const bulk::Producer fill = [](auto bytes) { bytes[0] = std::byte{42}; };
    fail_reservation([&] { r.initialize(); }, 256, "frame pool");
    check(!r.pool_stats() && !r.try_frame(1, fill));
    check(r.initialize().reserved_payload_bytes == 256);
    const auto before = allocations.load();
    for (int i = 0; i < 64; ++i) {
        auto frame = r.try_frame(65, fill).value();
        auto second = r.try_frame(1, fill).value();
        const auto rejected = r.try_frame(1, fill);
        check(!rejected && rejected.error() == status::busy);
        check(frame.bytes()[0] == std::byte{42} && second.bytes().size() == 1);
    }
    check(!r.pool_stats()->in_use_blocks && !r.pool_stats()->growths);
    check(allocations.load() == before);
}

#ifdef AXON_HAS_LOCAL
void local_pipeline() {
    auto op = numeric_options(AXON_NUMERIC_MATMUL, 32, 16);
    op.m = op.k = 16;
    auto r = device::recommend({op, Profile::embedded, Workload::thread, PoolPolicy::required, 1});
    auto budget = std::make_shared<memory::MemoryBudget>(1024 * 1024);
    r.options.managed_budget = budget;
    {
        Runtime runtime(r.options);
        auto plan = runtime.initialize().numeric.front();
        task::NumericPipeline pipeline(plan, r.max_in_flight, budget);
        bulk::LocalPeer peer(runtime.thread_config("local"), [](context, bulk::Bytes bytes) {
            return bytes.size();
        });
        std::array<float,256> a{}, b{};
        auto run = [&] {
            auto submitted = pipeline.submit<float>(peer, context::for_timeout(std::chrono::seconds(5)), a, b);
            check(submitted && submitted->get().value().reply == sizeof(a));
        };
        run();
        const auto before = allocations.load();
        for (int i = 0; i < 128; ++i) run();
        check(allocations.load() == before);
        const auto frames = peer.frame_pool_stats().value();
        const auto requests = peer.request_pool_stats().value();
        check(frames.reserved_bytes == sizeof(a) && frames.hits == 129 && !frames.growths && !frames.misses);
        check(requests.hits == 129 && !requests.growths && !requests.misses);
    }
    check(budget->stats().reserved_bytes == 0);
}
#endif

#ifndef AXON_NO_BULK
void peer() {
    Runtime r({.optimization = Optimization::manual, .memory_budget = 2048,
               .simultaneous = 2, .workload = Workload::thread,
               .pool_policy = PoolPolicy::required});
    r.initialize();
    bulk::Config c{.target = "bounded", .max_bytes = 1024};
    r.apply(c);
    const bulk::Handler handler = [](context, bulk::Bytes bytes) { return bytes.size(); };
    fail_reservation([&] { bulk::Peer peer(c, handler); }, bulk::detail::queue_storage_bytes(2),
                     "queue", false);
    fail_reservation([&] { bulk::Peer peer(c, handler); }, 2048, "frame pool");
    track_bytes = 2048;
    fail_reservation([&] { bulk::Peer peer(c, handler); }, 768, "request pool");
    check(!track_bytes && !tracked_slab);  // Already reserved frame storage was released.
    bulk::Peer peer(c, handler);
    const bulk::Producer fill = [](auto bytes) { bytes[0] = std::byte{42}; };
    const auto request = [&] {
        auto frame = peer.prepare(1024, fill);
        auto call = peer.ask({axon::clock::now() + std::chrono::seconds(5)}, std::move(frame)).value();
        auto result = call.get();
        check(result && result->reply == 1024);
    };
    request();
    const auto before = allocations.load();
    for (int i = 0; i < 64; ++i) request();
    check(allocations.load() == before);
}
#endif
}  // namespace

int main() {
    planned_numeric();
    batch_workspace();
#ifdef AXON_HAS_LOCAL
    local_pipeline();
#endif
    numeric<float>();
    numeric<double>();
    frames();
#ifndef AXON_NO_BULK
    peer();
#endif
    std::cout << "PASS required pool reservation failure, retry and no extra new calls\n";
}
