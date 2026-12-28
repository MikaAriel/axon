#include <axon/residency.hpp>
#include "../src/cuda_engine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <iostream>
#include <latch>
#include <source_location>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace axon::hetero;
using namespace axon::detail;
using std::size_t;
using Values = std::array<double, 8>;
constexpr Values original{1, 2, 3, 4, 5, 6, 7, 8};
constexpr size_t n = sizeof(Values), width = sizeof(double);
auto bytes(const auto& a) { return std::as_bytes(std::span(a)); }
auto output(auto& a) { return std::as_writable_bytes(std::span(a)); }
void check(bool ok, std::source_location line = std::source_location::current()) {
    if (!ok) throw std::runtime_error("residency test failed at line " + std::to_string(line.line()));
}
template<class E = std::logic_error>
void rejects(auto fn, std::source_location line = std::source_location::current()) {
    try { fn(); } catch (const E&) { return; }
    check(false, line);
}

// Emulate asynchronous DMA. Only engine-owned endpoints of the right kind
// and extent are valid, and a copy does not take effect until a lane fence.
struct Mock final : CudaEngine {
    struct Block { std::weak_ptr<void> ptr; size_t n; bool pinned; };
    struct Copy { void* dst; const void* src; size_t n; Transfer kind; };
    std::vector<Block> blocks;
    std::vector<Copy> pending[2];
    unsigned fail_fences{}, fail_allocate{};
    bool fail_copy{}, invalid_owner{};
    std::latch *entered{}, *resume{};
    size_t h2d{}, d2h{}, syncs[2]{};
    std::shared_ptr<void> allocate(size_t count, bool pinned) override {
        if (fail_allocate && --fail_allocate == 0) throw std::bad_alloc{};
        auto ptr = std::make_shared<std::byte[]>(count);
        blocks.push_back({ptr, count, pinned});
        return ptr;
    }
    bool contains(const void* p, size_t count, bool pinned) const {
        for (auto& b : blocks) if (auto base = b.ptr.lock(); base && b.pinned == pinned) {
            const auto offset = reinterpret_cast<std::uintptr_t>(p)
                              - reinterpret_cast<std::uintptr_t>(base.get());
            if (offset < b.n && count <= b.n - offset) return true;
        }
        return false;
    }
    bool owns(const void* p, size_t count) const override {
        return !invalid_owner && contains(p, count, false);
    }
    void copy(void* dst, const void* src, size_t count, Transfer kind, bool bulk) override {
        check(count && contains(dst, count, kind == Transfer::d2h));
        check(contains(src, count, kind == Transfer::h2d));
        pending[bulk].push_back({dst, src, count, kind});
        if (fail_copy) throw std::runtime_error("copy failed after submission");
    }
    void synchronize(bool bulk) override {
        ++syncs[bulk];
        if (entered) {
            entered->count_down();
            resume->wait();
        }
        if (fail_fences) {
            --fail_fences;
            throw std::runtime_error("fence failed");
        }
        for (auto c : pending[bulk]) {
            std::memcpy(c.dst, c.src, c.n);
            (c.kind == Transfer::h2d ? h2d : d2h) += c.n;
        }
        pending[bulk].clear();
    }
    std::unique_ptr<CudaKernel> prepare(const axon::NumericOptions&, bool, unsigned) override { return {}; }
    std::uintptr_t stream(bool bulk) const override { return 1 + bulk; }
    std::string diagnostics() const override { return {}; }
    const std::string& uuid_bytes() const noexcept override { static const std::string id; return id; }
    bool mapped_io() const noexcept override { return false; }
    std::unique_ptr<CudaReplay> capture(bool, void (*)(void*), void*) override { return {}; }
};

void cpu() {
    rejects([&] { Resident r(0, 8, 64, bytes(original)); });
    rejects([&] { Resident r(2, 4, 16, bytes(original)); });
    rejects([&] { Resident r(2, 4, 32, bytes(original)); });
    rejects<std::overflow_error>([&] { Resident r(SIZE_MAX, 2, 64, bytes(original)); });
    rejects<std::bad_alloc>([&] { Resident r(2, 4, 64, bytes(original), {}, {.cpu_bytes=n-1}); });
    auto source = original;
    Resident r(2, 4, 64, bytes(source), {}, {n, 0, 0, n});
    source.fill(0);
    const auto key = r.key();
    const auto info = r.info();
    check(key.id && key.version && key.generation && info.key == key);
    check(info.rows == 2 && info.cols == 4 && info.precision == 64 && info.bytes == n);
    check(info.location == Location::cpu && !info.failed && !info.writing);
    Resident other(2, 4, 64, bytes(original));
    check(other.key().id != key.id);
    rejects([&] { (void)other.read(key); });
    const auto patch = bytes(source).first(width);
    auto first = r.read(key);
    check(first.key() == key && !std::memcmp(first.host(), original.data(), n));
    rejects([&] { (void)first.device(); });
    std::thread reader([&] {
        auto second = r.read();
        check(first.host() == second.host() && r.info().readers == 2);
        rejects([&] { (void)r.update(key, 0, patch); });
        rejects([&] { r.release(key); });
    });
    reader.join();
    check(r.info().readers == 1);
    auto moved = std::move(first);
    rejects([&] { (void)first.host(); });
    moved.finish();
    rejects([&] { (void)moved.key(); });
    rejects([&] { (void)r.write_device(key, 0, width); });
    rejects([&] { (void)r.update(key, 1, patch); });
    rejects([&] { (void)r.update(key, 0, patch.first(1)); });
    rejects([&] { (void)r.update(key, 0, {}); });
    rejects([&] { (void)r.update(key, SIZE_MAX - width + 1, patch); });
    rejects([&] { (void)r.update(key, n, patch); });
    auto wrong = key;
    ++wrong.generation;
    rejects([&] { r.release(wrong); });
    std::atomic<unsigned> successes{};
    std::latch start(2);
    auto update = [&] {
        start.arrive_and_wait();
        try { (void)r.update(key, n - width, patch); ++successes; }
        catch (const std::logic_error&) {}
    };
    std::thread t(update);
    update();
    t.join();
    auto fresh = r.key();
    check(successes == 1 && fresh.version == key.version + 1 && fresh.id == key.id);
    rejects([&] { (void)r.read(key); });
    rejects([&] { r.release(key); });
    rejects([&] { r.readback(key, output(source)); });
    r.readback(fresh, output(source));
    check(source.front() == 1 && source.back() == 0 && !r.info().dirty_bytes);
    auto stats = r.stats();
    check(stats.allocations == 1 && stats.cpu_bytes == n && stats.physical_bytes == n);
    check(!stats.h2d_bytes && !stats.d2h_bytes && !stats.synchronizations);
    check(stats.local_bytes == 2*n + width);
    r.release(fresh);
    check(r.info().location == Location::released && r.key().generation != fresh.generation);
    check(r.stats().cpu_bytes == 0);
    rejects([&] { (void)r.read(); });
    rejects([&] { r.release(fresh); });
}

void limits() {
    auto engine = std::make_shared<Mock>();
    for (auto limits : {MemoryLimits{n-1}, MemoryLimits{n,n-1}, MemoryLimits{n,n,n-1},
                        MemoryLimits{n,n,n,2*n-1}})
        rejects<std::bad_alloc>([&] { Resident r(2,4,64,bytes(original),engine,limits); });
    check(engine->blocks.empty());
    auto pool = std::make_shared<ResidencyBudget>(MemoryLimits{2*n,2*n,2*n,2*n});
    auto lease = [&] {
        Resident r(2,4,64,bytes(original),engine,{n,n,n,2*n},pool);
        auto s = r.stats();
        check(s.pinned_bytes == n && s.device_bytes == n && s.cpu_bytes == n);
        check(s.physical_bytes == 2*n && pool->physical.stats().reserved_bytes == 2*n);
        return r.read();
    }();
    rejects<std::bad_alloc>([&] { Resident r(2,4,64,bytes(original),{}, {},pool); });
    check(pool->cpu.stats().reserved_bytes == n && pool->pinned.stats().reserved_bytes == n);
    check(!std::memcmp(lease.host(), original.data(), n));
    (void)lease.device();
    lease.finish();
    check(!pool->physical.stats().reserved_bytes && engine->blocks.front().ptr.expired());
    engine->fail_allocate = 2;
    rejects<std::bad_alloc>([&] { Resident r(2,4,64,bytes(original),engine,{},pool); });
    check(!pool->cpu.stats().reserved_bytes && !pool->physical.stats().reserved_bytes);
    check(engine->blocks.back().ptr.expired());
    engine->invalid_owner = true;
    rejects<std::runtime_error>([&] { Resident r(2,4,64,bytes(original),engine,{},pool); });
    check(!pool->pinned.stats().reserved_bytes && !pool->device.stats().reserved_bytes);
}

// The same endpoint, coherence and writer tests run on the mock and real engine.
void mirrored(const std::shared_ptr<CudaEngine>& engine) {
    auto expected = original;
    Resident r(2,4,64,bytes(original),engine);
    auto key = r.key();
    auto stats = r.stats();
    check(stats.h2d_bytes == n && stats.d2h_bytes == 0 && stats.synchronizations == 1);
    check(stats.allocations == 2 && r.info().location == Location::mirrored);
    auto patch = [&](size_t i, size_t count, double value) {
        std::fill_n(expected.begin() + i, count, value);
        key = r.update(key, width*i, bytes(expected).subspan(width*i, width*count));
    };
    patch(5,2,10);
    patch(1,2,20);
    patch(2,2,30);
    patch(7,1,40);
    check(r.info().dirty_bytes == 6*width && r.stats().h2d_bytes == n);
    auto read = r.read(key);
    check(!std::memcmp(read.host(), expected.data(), n));
    auto ptr = read.device(true);
    check(engine->owns(ptr, n) && !engine->owns(read.host(), n));
    check(read.device() == ptr && read.device(true) == ptr);
    check(!r.info().dirty_bytes && r.stats().h2d_bytes == n + 6*width);
    rejects([&] { (void)r.write_device(key, width, width); });
    Values out{};
    rejects([&] { r.readback(key, output(out)); });
    read.finish();
    check(r.stats().synchronizations == 4);
    if (auto mock = std::dynamic_pointer_cast<Mock>(engine)) {
        check(mock->h2d == n + 6*width && !mock->d2h);
        check(mock->syncs[0] == 2 && mock->syncs[1] == 2);
    }
    rejects([&] { r.readback(key, output(out).first(width)); });
    r.readback(key, output(out));
    check(out == expected && r.stats().d2h_bytes == n);

    auto staging = engine->allocate(width, true);
    auto write = [&](size_t i, double value, bool bulk) {
        auto writer = r.write_device(key, i*width, width, bulk);
        check(r.info().writing && r.key() == key);
        rejects([&] { (void)r.read(); });
        rejects([&] { (void)r.update(key, width, bytes(original).first(width)); });
        rejects([&] { (void)r.write_device(key, 0, width); });
        rejects([&] { r.release(key); });
        std::memcpy(staging.get(), &value, width);
        engine->copy(writer.data(), staging.get(), width, Transfer::h2d, bulk);
        auto next = writer.commit();
        check(next.version == key.version + 1 && r.info().owner == Owner::device);
        rejects([&] { (void)writer.commit(); });
        rejects([&] { (void)writer.data(); });
        rejects([&] { (void)r.read(key); });
        key = next;
        expected[i] = value;
    };
    rejects([&] { (void)r.write_device(key, n-width, 2*width); });
    write(0,50,true);
    write(6,60,false);
    check(r.info().dirty_bytes == 2*width);
    {
        auto cpu = r.read();
        check(!std::memcmp(cpu.host(), expected.data(), n));
        check(r.stats().d2h_bytes == n + 2*width && !r.info().dirty_bytes);
    }
    write(5,70,true);
    patch(4,1,80);
    check(r.stats().d2h_bytes == n + 3*width);
    write(3,90,false);
    check(r.stats().h2d_bytes == n + 7*width);
    r.readback(key, output(out));
    check(out == expected && r.stats().d2h_bytes == 2*n + 3*width);
    check(r.stats().local_bytes == 3*n + 8*width);
    check(r.stats().allocations == 2);
    r.release(key);
    check(!r.stats().device_bytes && !r.stats().pinned_bytes && !r.stats().physical_bytes);
    // Cover FP32 input and destructor fencing as well.
    const std::array<float, 4> floats{2,3,4,5};
    Resident fp32(2,2,32,bytes(floats),engine);
    { auto lease = fp32.read(); (void)lease.device(true); }
    check(fp32.stats().synchronizations == 2 && !fp32.info().readers);
}

void inflight() {
    auto mock = std::make_shared<Mock>();
    Resident r(2,4,64,bytes(original),mock);
    auto key = r.key();
    auto lease = r.read(key);
    auto destination = mock->allocate(n, true);
    mock->copy(destination.get(), lease.device(true), n, Transfer::d2h, true);
    std::latch entered(1), resume(1);
    mock->entered = &entered;
    mock->resume = &resume;
    std::thread fence([&] { lease.finish(); });
    entered.wait();
    rejects([&] { r.release(key); });
    rejects([&] { (void)r.update(key, 0, bytes(original)); });
    rejects([&] { (void)r.write_device(key, 0, width); });
    check(!mock->blocks[1].ptr.expired());
    resume.count_down();
    fence.join();
    check(!std::memcmp(destination.get(), original.data(), n));
    r.release(key);
    check(mock->blocks[1].ptr.expired());
}

void failures() {
    auto mock = std::make_shared<Mock>();
    mock->fail_copy = true;
    rejects<std::runtime_error>([&] { Resident r(2,4,64,bytes(original),mock); });
    check(mock->pending[0].empty() && mock->blocks.front().ptr.expired());
    mock->fail_copy = false;
    {
        Resident r(2,4,64,bytes(original),mock);
        Values output_buffer{};
        mock->fail_fences = 1;
        rejects<std::runtime_error>([&] { r.readback(r.key(),output(output_buffer)); });
        check(output_buffer == Values{} && r.info().failed && !r.stats().d2h_bytes);
        check(mock->pending[0].empty() && r.stats().synchronizations == 3);
        rejects<std::runtime_error>([&] { (void)r.read(); });
        r.release(r.key());
    }
    {
        Resident r(2,4,64,bytes(original),mock);
        auto key = r.key();
        auto writer = r.write_device(key, width, width);
        mock->fail_fences = 1;
        rejects<std::runtime_error>([&] { (void)writer.commit(); });
        check(r.info().failed && !r.info().writing && r.key() == key);
        rejects<std::runtime_error>([&] { (void)r.update(key, 0, bytes(original)); });
    }
    {
        Resident r(2,4,64,bytes(original),mock);
        auto key = r.key();
        { auto abandoned = r.write_device(key, width, width); }
        check(r.info().failed && r.key() == key && !r.info().writing);
        rejects<std::runtime_error>([&] { (void)r.read(key); });
    }
    {
        Resident r(2,4,64,bytes(original),mock);
        auto lease = r.read();
        (void)lease.device();
        (void)lease.device(true);
        auto before = mock->syncs[1];
        mock->fail_fences = 1;
        rejects<std::runtime_error>([&] { lease.finish(); });
        check(mock->syncs[1] == before + 1 && !r.info().readers && r.info().failed);
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--gpu") {
#ifdef AXON_HAS_CUDA
        std::shared_ptr<CudaEngine> engine;
        try { engine = make_cuda_engine({}); }
        catch (const std::runtime_error& e) {
            if (std::string_view(e.what()).contains("CUDA_ERROR_NO_DEVICE")) return 77;
            throw;
        }
        mirrored(engine);
        std::cout << "CUDA residency checks passed\n";
        return 0;
#else
        return 77;
#endif
    }
    if (argc != 1) throw std::invalid_argument("usage: axon_residency_test [--gpu]");
    cpu();
    limits();
    mirrored(std::make_shared<Mock>());
    inflight();
    failures();
    std::cout << "CPU and mock DMA residency checks passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
