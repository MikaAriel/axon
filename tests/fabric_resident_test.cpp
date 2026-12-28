#include <axon/fabric_resident.hpp>
#include "../src/cuda_engine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <iostream>
#include <latch>
#include <source_location>
#include <stdexcept>
#include <thread>
#include <utility>

namespace {
using namespace axon::fabric;
using namespace axon::detail;
using std::size_t;
using Values = std::array<float, 4>;
constexpr Values source{1, 2, 3, 4};
constexpr size_t n = sizeof(Values), width = sizeof(float);
auto bytes(const auto& a) { return std::as_bytes(std::span(a)); }
ObjectSpec spec(std::uint64_t id, bool immutable = true, bool gpu = false) {
    return {id, 7, 2, 2, 32, immutable, gpu, payload_checksum(bytes(source))};
}
void check(bool ok, std::source_location line = std::source_location::current()) {
    if (!ok) throw std::runtime_error("fabric resident check at line " + std::to_string(line.line()));
}
template<class Error = std::logic_error>
void rejects(auto fn, std::source_location line = std::source_location::current()) {
    try { fn(); } catch (const Error&) { return; }
    check(false, line);
}

// Delayed transfers pin both endpoints until the designated lane is fenced.
// The test can pause a single fence while the caller stages another upload.
struct Delayed final : CudaEngine {
    struct Block { std::weak_ptr<void> base; size_t bytes; bool pinned; };
    struct TransferOp { void* dst; const void* src; size_t bytes; };
    std::vector<Block> blocks;
    std::vector<TransferOp> pending[2];
    std::latch started{1}, resume{1};
    bool pause{}, fail{};
    std::shared_ptr<void> allocate(size_t bytes, bool pinned) override {
        auto p = std::make_shared<std::byte[]>(bytes);
        blocks.push_back({p, bytes, pinned});
        return p;
    }
    bool contains(const void* p, size_t bytes, bool pinned) const {
        for (auto& b : blocks) if (auto base = b.base.lock(); base && b.pinned == pinned) {
            auto offset = reinterpret_cast<std::uintptr_t>(p) - reinterpret_cast<std::uintptr_t>(base.get());
            if (offset < b.bytes && bytes <= b.bytes - offset) return true;
        }
        return false;
    }
    bool owns(const void* p, size_t bytes) const override { return contains(p, bytes, false); }
    void copy(void* dst, const void* src, size_t bytes, Transfer kind, bool bulk) override {
        check(contains(dst, bytes, kind == Transfer::d2h) && contains(src, bytes, kind == Transfer::h2d));
        pending[bulk].push_back({dst, src, bytes});
    }
    void synchronize(bool bulk) override {
        if (std::exchange(pause, false)) {
            started.count_down();
            resume.wait();
        }
        if (std::exchange(fail, false)) throw std::runtime_error("injected failed fence");
        for (auto& op : pending[bulk]) std::memcpy(op.dst, op.src, op.bytes);
        pending[bulk].clear();
    }
    std::unique_ptr<CudaKernel> prepare(const axon::NumericOptions&, bool, unsigned) override { return {}; }
    std::uintptr_t stream(bool bulk) const override { return 1 + bulk; }
    std::string diagnostics() const override { return {}; }
    const std::string& uuid_bytes() const noexcept override { static const std::string id; return id; }
    bool mapped_io() const noexcept override { return false; }
    std::unique_ptr<CudaReplay> capture(bool, void (*)(void*), void*) override { return {}; }
};

void identity() {
    ResidentStore store({{3*n, 0, 0, 3*n}, n, 2});
    auto data = source;
    auto bad = spec(1);
    ++bad.checksum;
    rejects([&] { (void)store.put(bad, bytes(source)); });
    rejects([&] { (void)store.put(spec(0), bytes(source)); });
    rejects([&] { (void)store.put(spec(1, false, true), bytes(source)); });
    bad.rows = SIZE_MAX;
    rejects([&] { (void)store.put(bad, bytes(source)); });
    auto immutable = store.put(spec(1), bytes(data));
    data.fill(0);
    auto patch = bytes(data).first(width);
    auto hash = payload_checksum(patch);
    rejects([&] { (void)store.put(spec(1), bytes(source)); });
    rejects([&] { (void)store.update(immutable, 0, patch, hash); });
    auto other = store.submit(spec(2, false), bytes(source)).wait();
    check(store.stats().objects == 2 && store.stats().cpu.reserved_bytes == 2*n);
    rejects([&] { (void)store.put(spec(3), bytes(source)); });
    auto stale = other;
    ++stale.checksum;
    rejects([&] { (void)store.read(stale); });
    auto a = store.read(immutable), b = store.read(other);
    check(!std::memcmp(a.host(), source.data(), n));
    rejects([&] { store.release(immutable); });
    rejects([&] { (void)store.update(other, 0, patch, hash); });
    a.finish();
    b.finish();
    rejects([&] { (void)store.update(other, width, patch, hash + 1); });
    rejects([&] { (void)store.update(other, 1, patch, hash); });
    check(store.info(other).key == other);
    auto next = store.update(other, width, patch, hash);
    auto expected = source;
    expected[1] = 0;
    check(next.version == 8 && next.checksum == payload_checksum(bytes(expected)));
    rejects([&] { (void)store.read(other); });
    rejects([&] { store.release(other); });
    store.release(next);
    auto fresh = store.put(spec(2, false), bytes(source));
    check(fresh.generation != other.generation);
    rejects([&] { (void)store.read(other); });
    store.release(fresh);
    store.release(immutable);
    check(!store.stats().physical.reserved_bytes && !store.stats().registration.reserved_bytes);

    ResidentStore tiny({{n,0,0,n}, n-1, 2});
    rejects<std::bad_alloc>([&] { (void)tiny.submit(spec(1), bytes(source)); });
    auto one = tiny.put(spec(1), bytes(source));
    rejects<std::bad_alloc>([&] { (void)tiny.put(spec(2), bytes(source)); });
    tiny.release(one);
    check(!tiny.stats().objects && !tiny.stats().physical.reserved_bytes);
    ResidentStore fp64;
    std::array<double, 2> doubles{3.5, 1.0};
    auto key = fp64.put({5,1,1,2,64,true,false,payload_checksum(bytes(doubles))}, bytes(doubles));
    check(fp64.info(key).spec.precision == 64);
}

void device() {
    auto gpu = std::make_shared<Delayed>();
    auto store = std::make_unique<ResidentStore>(StoreLimits{{n,n,n,2*n},n,2},gpu);
    auto key = store->put(spec(1,false,true),bytes(source));
    check(store->stats().pinned.reserved_bytes == n && store->stats().device.reserved_bytes == n);
    auto patch = bytes(source).last(width);
    auto current = store->update(key, width, patch, payload_checksum(patch));
    check(store->info(current).resident.dirty_bytes == width);
    auto expected = source;
    expected[1] = 4;
    {
        auto view = store->read(current);
        check(!std::memcmp(view.device(), expected.data(), n));
        rejects([&] { (void)store->write_device(current,0,width); });
        view.finish();
    }
    check(store->info(current).traffic.h2d_bytes == n + width);
    auto stage = gpu->allocate(n, true);
    auto writer = store->write_device(current, 2*width, width, true);
    rejects([&] { (void)store->read(current); });
    rejects([&] { store->release(current); });
    std::memcpy(stage.get(),source.data(),width);
    gpu->copy(writer.data(),stage.get(),width,Transfer::h2d,true);
    expected[2] = 1;
    current = writer.commit();
    check(current.version == 9 && current.checksum == payload_checksum(bytes(expected)));
    check(store->info(current).traffic.d2h_bytes == width);
    rejects([&] { (void)writer.commit(); });
    auto read = store->read(current);
    gpu->copy(stage.get(),read.device(true),n,Transfer::d2h,true);
    store.reset();
    check(!gpu->blocks[1].base.expired());
    std::thread finish([lease = std::move(read)]() mutable { lease.finish(); });
    finish.join();
    check(!std::memcmp(stage.get(),expected.data(),n) && gpu->blocks[1].base.expired());

    auto held = [&] {
        ResidentStore tmp({},gpu);
        auto handle = tmp.put(spec(1,false,true),bytes(source));
        return tmp.write_device(handle,0,n);
    }();
    gpu->copy(held.data(),stage.get(),n,Transfer::h2d,false);
    check(held.commit().checksum == payload_checksum(bytes(expected)));
}

void pipeline() {
    auto gpu = std::make_shared<Delayed>();
    gpu->pause = true;
    ResidentStore store({{3*n,n,n,4*n}, 2*n, 3},gpu);
    auto a = store.submit(spec(1,true,true),bytes(source));
    gpu->started.wait();
    auto data = source;
    auto b = store.submit(spec(2),bytes(data));
    data.fill(0);
    check(!a.done() && !b.done() && store.stats().uploads == 2);
    check(store.stats().registration.reserved_bytes == 2*n);
    rejects<std::length_error>([&] { (void)store.submit(spec(3),bytes(source)); });
    check(a.cancel() && !a.cancel());
    check(!gpu->blocks.front().base.expired());
    gpu->resume.count_down();
    rejects<std::runtime_error>([&] { (void)a.wait(); });
    auto second = b.wait();
    check(!b.cancel() && b.done() && b.wait() == second);
    auto view = store.read(second);
    check(!std::memcmp(view.host(),source.data(),n));
    view.finish();
    store.release(second);
    check(gpu->blocks.front().base.expired() && !store.stats().objects);
    check(store.stats().physical.peak_bytes == 4*n && !store.stats().registration.reserved_bytes);

    auto bad = spec(3);
    ++bad.checksum;
    auto corrupt = store.submit(bad,bytes(source));
    rejects([&] { (void)corrupt.wait(); });
    gpu->fail = true;
    auto failed = store.submit(spec(3,true,true),bytes(source));
    rejects<std::runtime_error>([&] { (void)failed.wait(); });
    check(gpu->pending[0].empty() && !store.stats().physical.reserved_bytes);
    auto retry = store.submit(spec(3,true,true),bytes(source));
    store.release(retry.wait());

    auto delayed = std::make_shared<Delayed>();
    delayed->pause = true;
    auto pending = std::make_unique<ResidentStore>(StoreLimits{},delayed);
    auto running = pending->submit(spec(1,false,true),bytes(source));
    delayed->started.wait();
    auto queued = pending->submit(spec(2),bytes(source));
    check(queued.cancel() && running.cancel());
    std::thread destroy([&] { pending.reset(); });
    delayed->resume.count_down();
    destroy.join();
    check(running.done() && queued.done() && delayed->blocks.front().base.expired());
    rejects<std::runtime_error>([&] { (void)running.wait(); });
    rejects<std::runtime_error>([&] { (void)queued.wait(); });
}

void journal() {
    using S = RequestState;
    RequestJournal log(2,n);
    constexpr RequestId a{1,7}, b{2,7}, c{3,7};
    check(log.lookup(a).state == S::missing);
    std::latch start(2);
    std::atomic<int> accepted{}, submitted{};
    auto begin = [&] {
        start.arrive_and_wait();
        auto entry = log.begin(a,123);
        accepted += entry.state == S::accepted;
        submitted += entry.state == S::submitted;
    };
    std::thread race(begin);
    begin();
    race.join();
    check(accepted == 1 && submitted == 1 && log.lookup(a).state == S::submitted);
    rejects([&] { (void)log.begin(a,124); });
    rejects([&] { (void)log.begin({1,8},123); });
    rejects([&] { (void)log.lookup({0,7}); });
    rejects([&] { log.retire(7); });
    rejects([&] { log.ack(a); });
    check(log.begin(b,124).state == S::accepted);
    rejects<std::length_error>([&] { (void)log.begin(c,125); });
    auto data = source;
    log.complete(a,bytes(data));
    data.fill(0);
    auto saved = log.begin(a,123);
    check(saved.state == S::completed && std::ranges::equal(*saved.result,bytes(source)));
    check(log.complete(a,bytes(source)).result == saved.result);
    rejects([&] { log.complete(a,bytes(data)); });
    rejects([&] { log.fail(a); });
    check(log.ack(a).state == S::acknowledged && log.ack(a).state == S::acknowledged);
    check(!log.lookup(a).result && log.begin(a,123).state == S::acknowledged);
    rejects<std::bad_alloc>([&] { log.complete(b,bytes(source)); });
    check(log.lookup(b).state == S::submitted && log.result_budget().reserved_bytes == n);
    saved.result.reset();
    check(!log.result_budget().reserved_bytes);
    log.complete(b,bytes(source));
    check(log.begin(c,125).state == S::accepted);
    check(log.lookup(a).state == S::retired);
    rejects([&] { (void)log.begin(a,123); });
    check(log.fail(c).state == S::failed && log.begin(c,125).state == S::failed);
    log.ack(c);
    log.retire(7);
    check(!log.result_budget().reserved_bytes && log.lookup(b).state == S::retired);
    rejects([&] { (void)log.begin(b,124); });
    check(log.begin({1,8},123).state == S::accepted);
    rejects([&] { log.complete(a,bytes(source)); });
}
} // namespace

int main() try {
    identity();
    device();
    pipeline();
    journal();
    std::cout << "Fabric residency and journal checks passed\n";
    return 0;
} catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
