// Standalone experiment. No runtime policy changes. Select one GPU via CUDA_VISIBLE_DEVICES.
// One engine owns both lanes. A slot may be reused only after its download and host consumer.
#include "../src/cuda_engine.hpp"
#include <cuda.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace axon::detail;
using Clock = std::chrono::steady_clock;
using Ns = std::int64_t;
using Buffer = std::shared_ptr<void>;

Ns elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

void check(CUresult rc, const char* what) {
    if (rc == CUDA_SUCCESS) return;
    const char* error = nullptr;
    cuGetErrorName(rc, &error);
    throw std::runtime_error(std::string(what) + ": " + (error ? error : std::to_string(rc)));
}

constexpr auto usage = "cuda_pipeline_bench [--side 32|256] [--seed N] [--blocks 1..64] "
                       "[--calls 1|10|100|1000] [--mode pageable|pinned|double|mapped]";
struct Options {
    unsigned side = 256, seed = 1729, blocks = 6, calls = 0;
    std::string_view mode;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc) throw std::invalid_argument(usage);
        std::string_view key = argv[i], value = argv[i + 1];
        if (key == "--mode") {
            if (value != "pageable" && value != "pinned" && value != "double" && value != "mapped")
                throw std::invalid_argument(usage);
            o.mode = value;
            continue;
        }
        unsigned v{};
        const auto end = value.data() + value.size();
        auto [p, ec] = std::from_chars(value.data(), end, v);
        if (ec != std::errc{} || p != end) throw std::invalid_argument(usage);
        if (key == "--side" && (v == 32 || v == 256)) o.side = v;
        else if (key == "--seed") o.seed = v;
        else if (key == "--blocks" && v && v <= 64) o.blocks = v;
        else if (key == "--calls" && (v == 1 || v == 10 || v == 100 || v == 1000)) o.calls = v;
        else throw std::invalid_argument(usage);
    }
    return o;
}

// The engine also retains this primary context. Restore the caller's current context.
// No default stream, device-wide fence or change to the primary context's flags.
struct Current {
    CUdevice device{};
    Current() {
        check(cuDeviceGet(&device, 0), "device");
        CUcontext ctx{};
        check(cuDevicePrimaryCtxRetain(&ctx, device), "retain");
        const auto rc = cuCtxPushCurrent(ctx);
        if (rc != CUDA_SUCCESS) cuDevicePrimaryCtxRelease(device);
        check(rc, "push");
    }
    ~Current() {
        CUcontext old{};
        cuCtxPopCurrent(&old);
        cuDevicePrimaryCtxRelease(device);
    }
    Current(const Current&) = delete;
};

struct Event {
    CUevent event{};
    void create() {
        check(cuEventCreate(&event, CU_EVENT_DISABLE_TIMING | CU_EVENT_BLOCKING_SYNC), "create event");
    }
    ~Event() { if (event) cuEventDestroy(event); }
    Event() = default;
    Event(const Event&) = delete;
};

// Three dense inputs cycle independently of the two slots. A[0] uniquely tags
// each call, including calls that would otherwise repeat a previous input.
// Small integers allow exact FP32 verification, including the rank-one update.
struct Data {
    unsigned n, elements, bytes;
    std::vector<float> a, b, expected, results;
    Data(unsigned side, unsigned seed, unsigned max_calls)
        : n(side), elements(n * n), bytes(elements * sizeof(float)), a(3 * elements),
          b(elements), expected(a.size()), results(max_calls * elements) {
        std::mt19937 rng(seed);
        for (auto& v : a) v = int(rng() % 15) - 7;
        for (auto& v : b) v = int(rng() % 15) - 7;
        b[0] = 1;
        for (unsigned s = 0; s < 3; ++s) {
            a[s * elements] = 0;
            for (unsigned i = 0; i < n; ++i) {
                const auto row = s * elements + i * n;
                for (unsigned k = 0; k < n; ++k)
                    for (unsigned j = 0; j < n; ++j)
                        expected[row + j] += a[row + k] * b[k * n + j];
            }
        }
    }
    void write(void* dst, unsigned i) const {
        std::memcpy(dst, a.data() + (i % 3) * elements, bytes);
        *static_cast<float*>(dst) = float(i + 1);
    }
    void verify(unsigned calls) const {
        for (unsigned i = 0; i < calls; ++i) {
            const auto* ref = expected.data() + (i % 3) * elements;
            const auto* out = results.data() + i * elements;
            for (unsigned j = 0; j < elements; ++j) {
                float value = ref[j];
                if (j < n) value += (i + 1) * b[j];
                if (out[j] != value)
                    throw std::runtime_error("wrong result at call " + std::to_string(i)
                                             + ", element " + std::to_string(j));
            }
        }
    }
};

struct Slot {
    Buffer ha, hc, da, dc;
    std::vector<float> input, output;
    Event ready, done;
    Clock::time_point start;
};

struct Measurement {
    unsigned block, order, calls, seed;
    std::string_view mode;
    Ns setup{}, run{}, release{}, total{};
    size_t pinned{}, device{};
    std::vector<Ns> latency;

    void print(unsigned side, Ns init, Ns shutdown, bool isolated) const {
        auto times = latency;
        std::sort(times.begin(), times.end());
        const auto misses = std::count_if(times.begin(), times.end(), [](Ns t) { return t > 1000000; });
        const auto bytes = size_t(side) * side * sizeof(float);
        const auto transferred = mode == "mapped" ? 0 : bytes * calls;
        std::cout << block << ',' << order << ',' << side << ',' << calls << ',' << mode << ','
                  << seed << ',' << init << ',' << setup << ',' << run << ',' << release << ','
                  << total << ',' << times[(calls * 50 - 1) / 100] << ',' << times[(calls * 99 - 1) / 100]
                  << ',' << misses << ',' << pinned << ',' << device << ',' << bytes + transferred
                  << ',' << transferred << ',' << shutdown << ',';
        if (isolated) std::cout << init + total + shutdown;
        std::cout << ',' << times.size() << ',';
        for (unsigned i = 0; i < calls; ++i)
            std::cout << (i ? "|" : "") << latency[i];
        std::cout << '\n';
    }
};

// On an exception keep every allocation and event alive until both streams have
// drained. If completion cannot be established, terminate this isolated benchmark
// without returning potentially active buffers to an allocator.
struct Drain {
    CUstream compute, upload;
    bool pending = false;
    ~Drain() {
        if (!pending) return;
        const auto a = cuStreamSynchronize(upload);
        const auto b = cuStreamSynchronize(compute);
        if (a != CUDA_SUCCESS || b != CUDA_SUCCESS) {
            std::cerr << "CUDA pipeline drain failed\n";
            std::_Exit(2);
        }
    }
};

void measure(CudaEngine& gpu, Data& data, Measurement& result) {
    const auto calls = result.calls;
    const auto bytes = data.bytes;
    const bool pageable = result.mode == "pageable";
    const bool overlap = result.mode == "double";
    const bool mapped = result.mode == "mapped";
    const unsigned depth = overlap ? 2 : 1;
    const auto compute = reinterpret_cast<CUstream>(gpu.stream(false));
    const auto upload = reinterpret_cast<CUstream>(gpu.stream(true));
    result.latency.resize(calls);
    // A missing host write must not pass because of the previous mode.
    std::fill_n(data.results.data(), calls * data.elements, 1.e30f);
    const auto start = Clock::now();
    Clock::time_point finish;
    {
        auto options = axon::numeric_options(AXON_NUMERIC_MATMUL, 32, data.n);
        options.m = options.k = options.lda = options.ldb = data.n;
        auto plan = gpu.prepare(options, false);
        auto allocate = [&](size_t size, bool host) {
            (host ? result.pinned : result.device) += size;
            return gpu.allocate(size, host);
        };
        // Workspace and B are shared only on the single compute stream.
        auto scratch = allocate(plan->workspace_bytes(), false);
        auto b = allocate(bytes, false);
        auto hb = allocate(bytes, true);
        std::array<Slot, 2> slots;
        for (unsigned i = 0; i < depth; ++i) {
            auto& s = slots[i];
            s.ha = allocate(bytes, true);
            s.hc = allocate(bytes, true);
            if (!mapped) {
                s.da = allocate(bytes, false);
                s.dc = allocate(bytes, false);
            }
            if (pageable) {
                s.input.resize(data.elements);
                s.output.resize(data.elements);
            }
            if (overlap) s.ready.create();
            s.done.create();
        }
        Drain guard{compute, upload};
        guard.pending = true;
        std::memcpy(hb.get(), data.b.data(), bytes);
        gpu.copy(b.get(), hb.get(), bytes, Transfer::h2d, false);
        gpu.synchronize(false);

        // The caller writes one input and archives one host output in every mode.
        // Pageable endpoints require AXON-style pinned staging in both directions.
        auto submit = [&](unsigned i) {
            auto& s = slots[i % depth];
            s.start = Clock::now();
            if (pageable) {
                data.write(s.input.data(), i);
                std::memcpy(s.ha.get(), s.input.data(), bytes);
            } else data.write(s.ha.get(), i);
            if (!mapped) gpu.copy(s.da.get(), s.ha.get(), bytes, Transfer::h2d, overlap);
            if (overlap) {
                check(cuEventRecord(s.ready.event, upload), "input ready");
                check(cuStreamWaitEvent(compute, s.ready.event, 0), "wait for input");
            }
            plan->execute(mapped ? s.ha.get() : s.da.get(), b.get(),
                          mapped ? s.hc.get() : s.dc.get(), scratch.get(), mapped ? 5u : 0u);
            if (!mapped) gpu.copy(s.hc.get(), s.dc.get(), bytes, Transfer::d2h, false);
            check(cuEventRecord(s.done.event, compute), "output ready");
        };
        auto consume = [&](unsigned i) {
            auto& s = slots[i % depth];
            check(cuEventSynchronize(s.done.event), "wait for output");
            if (pageable) std::memcpy(s.output.data(), s.hc.get(), bytes);
            std::memcpy(data.results.data() + i * data.elements,
                        pageable ? s.output.data() : s.hc.get(), bytes);
            result.latency[i] = elapsed(s.start);
        };
        const auto ready = Clock::now();
        for (unsigned i = 0; i < calls; ++i) {
            if (i >= depth) consume(i - depth);
            submit(i);
        }
        for (unsigned i = calls - std::min(calls, depth); i < calls; ++i) consume(i);
        finish = Clock::now();
        guard.pending = false;
        result.setup = std::chrono::duration_cast<std::chrono::nanoseconds>(ready - start).count();
        result.run = std::chrono::duration_cast<std::chrono::nanoseconds>(finish - ready).count();
    }
    result.release = elapsed(finish);
    result.total = result.setup + result.run + result.release;
    data.verify(calls);
}
} // namespace

int main(int argc, char** argv) try {
    const auto options = parse(argc, argv);
    std::vector<Measurement> rows;
    CudaConfig config;
    config.mapped_io = true;
    const auto begin = Clock::now();
    auto gpu = make_cuda_engine(config);
    Ns init{}, shutdown{};
    Clock::time_point end;
    {
        Current current;
        init = elapsed(begin);
        std::vector<std::string_view> modes{"pageable", "pinned", "double"};
        if (gpu->mapped_io()) modes.push_back("mapped");
        if (!options.mode.empty()) {
            if (options.mode == "mapped" && !gpu->mapped_io())
                throw std::runtime_error("mapped AXON I/O unsupported on this device");
            modes = {options.mode};
        }
        for (unsigned block = 0; block < options.blocks; ++block) {
            const auto seed = options.seed + block;
            Data data(options.side, seed, options.calls ? options.calls : 1000);
            auto order = modes;
            std::rotate(order.begin(), order.begin() + (block / 2) % order.size(), order.end());
            if (block % 2) std::reverse(order.begin(), order.end());
            for (unsigned calls : {1u, 10u, 100u, 1000u}) {
                if (options.calls && calls != options.calls) continue;
                for (unsigned i = 0; i < order.size(); ++i) {
                    Measurement row{block, i, calls, seed, order[i], 0, 0, 0, 0, 0, 0, {}};
                    measure(*gpu, data, row);
                    rows.push_back(std::move(row));
                }
            }
        }
        end = Clock::now();
    }
    gpu.reset();
    shutdown = elapsed(end);
    std::cout << "block,order,side,calls,mode,seed,init_ns,setup_ns,run_ns,release_ns,total_ns,"
                 "p50_ns,p99_ns,misses,pinned_bytes,device_bytes,h2d_bytes,d2h_bytes,shutdown_ns,"
                 "isolated_total_ns,verified_calls,samples_ns\n";
    for (const auto& row : rows) row.print(options.side, init, shutdown, rows.size() == 1);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
