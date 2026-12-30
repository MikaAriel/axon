#include "../src/cuda_engine.hpp"
#include <axon/array.hpp>

#include <cuda.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <iostream>
#include <future>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

namespace {
using namespace axon;
using namespace axon::detail;
void expect(bool ok, std::source_location loc = std::source_location::current()) {
    if (!ok) throw std::runtime_error("CUDA test failed at line " + std::to_string(loc.line()));
}
template<class F> void invalid(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("CUDA accepted an invalid argument");
}
void context(CUcontext expected = nullptr) {
    CUcontext current{};
    expect(cuCtxGetCurrent(&current) == CUDA_SUCCESS && current == expected);
}

struct Memory {
    CudaEngine& engine;
    size_t bytes;
    std::shared_ptr<void> pinned, gpu;
    Memory(CudaEngine& e, size_t n) : engine(e), bytes(n),
        pinned(e.allocate(n, true)), gpu(e.allocate(n, false)) {}
    void* device() const { return gpu.get(); }
    template<class T> T* host() const { return static_cast<T*>(pinned.get()); }
    void upload(bool bulk) { engine.copy(device(), pinned.get(), bytes, Transfer::h2d, bulk); }
    void download(bool bulk) {
        engine.copy(pinned.get(), device(), bytes, Transfer::d2h, bulk);
        engine.synchronize(bulk);
    }
};

size_t field(const std::string& json, const std::string& name) {
    const auto key = "\"" + name + "\":";
    const auto start = json.find(key);
    expect(start != std::string::npos);
    return std::stoull(json.substr(start + key.size()));
}

void transfer(CudaEngine& e, bool green, unsigned group = 1) {
    Memory a(e, 37), b(e, 37);
    expect(std::all_of(a.host<char>(), a.host<char>() + a.bytes, [](auto v) { return !v; }));
    std::memset(a.host<char>(), 17, a.bytes);
    a.download(false);
    expect(std::all_of(a.host<char>(), a.host<char>() + a.bytes, [](auto v) { return !v; }));
    std::memset(a.host<char>(), 13, a.bytes);
    a.upload(true);
    e.copy(b.device(), a.device(), b.bytes, Transfer::d2d, true);
    b.download(true);
    expect(std::all_of(b.host<char>(), b.host<char>() + b.bytes, [](auto v) { return v == 13; }));
    expect(e.diagnostics().find("\"bulk_chunks\":9,") != std::string::npos);
    auto ptr = static_cast<char*>(a.device());
    expect(e.owns(ptr + 3, a.bytes - 3) && !e.owns(ptr + 3, a.bytes));
    expect(!e.owns(ptr + a.bytes, 1) && !e.owns(a.host<char>(), 1) && !e.owns(nullptr, 1));
    invalid([&] { e.allocate(0, true); });
    invalid([&] { e.copy(ptr, ptr + 1, 4, Transfer::d2d, false); });
    invalid([&] { e.copy(ptr, b.host<char>(), 38, Transfer::h2d, false); });
    invalid([&] { e.copy(ptr, a.host<char>(), 1, Transfer::d2h, false); });
    invalid([&] { e.copy(ptr, nullptr, 1, Transfer::d2d, false); });
    invalid([&] { e.copy(ptr, &b, 1, Transfer::h2d, false); });
    context();

    CUdevice device{};
    CUcontext primary{}, popped{};
    CUdeviceptr external{};
    expect(cuDeviceGet(&device, 0) == CUDA_SUCCESS);
    expect(cuDevicePrimaryCtxRetain(&primary, device) == CUDA_SUCCESS);
    expect(cuCtxPushCurrent(primary) == CUDA_SUCCESS);
    std::array<CUgreenCtx, 2> attached{};
    for (bool bulk : {false, true}) {
        auto stream = reinterpret_cast<CUstream>(e.stream(bulk));
        expect(cuStreamGetGreenCtx(stream, &attached[bulk]) == CUDA_SUCCESS);
        expect(bool(attached[bulk]) == green);
    }
    if (green) expect(attached[0] != attached[1]);
    // Pending work must finish even when the query budget runs out.
    static std::array<std::atomic<bool>, 2> finished{};
    for (bool bulk : {false, true}) {
        finished[bulk] = false;
        auto stream = reinterpret_cast<CUstream>(e.stream(bulk));
        expect(cuLaunchHostFunc(stream, [](void* arg) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            static_cast<std::atomic<bool>*>(arg)->store(true);
        }, &finished[bulk]) == CUDA_SUCCESS);
        e.synchronize(bulk);
        expect(finished[bulk].load());
        context(primary);
    }
    // Each 37-byte copy has three chunks. H2D, D2D and D2H must each
    // finish their own partial group, then download and the callback fence.
    const auto stats = e.diagnostics();
    expect(field(stats, "chunks_per_wait") == group);
    expect(field(stats, "bulk_query_hits") + field(stats, "bulk_blocking_waits")
           == 3 * ((3 + group - 1) / group) + 2);
    expect(field(stats, "latency_query_hits") + field(stats, "latency_blocking_waits") == 2);
    if (!field(stats, "bulk_polls")) expect(!field(stats, "bulk_query_hits"));
    if (!field(stats, "latency_polls")) expect(!field(stats, "latency_query_hits"));
    expect(cuMemAlloc(&external, 256) == CUDA_SUCCESS);
    expect(e.owns(reinterpret_cast<void*>(external + 64), 192));
    expect(!e.owns(reinterpret_cast<void*>(external + 64), 193));
    expect(!e.owns(reinterpret_cast<void*>(external + 64), SIZE_MAX));
    context(primary);
    expect(cuMemFree(external) == CUDA_SUCCESS);
    expect(cuCtxPopCurrent(&popped) == CUDA_SUCCESS && primary == popped);
    expect(cuDevicePrimaryCtxRelease(device) == CUDA_SUCCESS);
    context();
}

template<class T> void product(CudaEngine& e, bool bulk, bool vector) {
    NumericOptions op = numeric_options(AXON_NUMERIC_MATMUL, 8 * sizeof(T), vector ? 1 : 2);
    op.m = 2;
    op.k = 3;
    op.lda = 4;
    op.ldb = 3;
    auto plan = e.prepare(op, bulk);
    Memory a(e, 7 * sizeof(T)), b(e, 8 * sizeof(T)), y(e, 2 * op.n * sizeof(T));
    const std::array<T, 7> matrix{1,2,3,99,4,5,6};
    const std::array<T, 8> right{2,1,99,4,2,99,6,3};
    std::memcpy(a.host<T>(), matrix.data(), sizeof(matrix));
    std::memcpy(b.host<T>(), right.data(), sizeof(right));
    auto workspace = e.allocate(plan->workspace_bytes(), false);
    invalid([&] { plan->execute(a.device(), b.device(), y.device(), nullptr); });
    invalid([&] { plan->execute(a.device(), b.device(), b.device(), workspace.get()); });
    invalid([&] { plan->execute(y.device(), b.device(), a.device(), workspace.get()); });
    invalid([&] { plan->execute(a.device(), b.device(), y.device(), y.device()); });
    a.upload(bulk);
    b.upload(bulk);
    plan->execute(a.device(), b.device(), y.device(), workspace.get());
    y.download(bulk);
    expect(y.host<T>()[0] == 28 && y.host<T>()[op.n] == 64);
    if (!vector) expect(y.host<T>()[1] == 14 && y.host<T>()[3] == 32);
    context();
}

template<class T> void transform(CudaEngine& e, bool real, bool inplace) {
    constexpr size_t n = 16;
    auto f = numeric_options(real ? AXON_NUMERIC_RFFT : AXON_NUMERIC_FFT, sizeof(T)*8, n);
    auto r = numeric_options(real ? AXON_NUMERIC_IRFFT : AXON_NUMERIC_IFFT, sizeof(T)*8, n);
    f.inplace = r.inplace = inplace;
    auto forward = e.prepare(f, false), reverse = e.prepare(r, false);
    Memory signal(e, (real ? n : n*2) * sizeof(T)), spec(e, (real ? n+2 : n*2) * sizeof(T));
    auto work = e.allocate(std::max(forward->workspace_bytes(), reverse->workspace_bytes()), false);
    std::array<T, n*2> original{}, spectrum{};
    original[0] = T{2};
    if (!real) original[1] = T{-1};
    std::memcpy(signal.host<T>(), original.data(), signal.bytes);
    signal.upload(false);
    Memory& frequency = inplace ? signal : spec;
    forward->execute(signal.device(), nullptr, frequency.device(), work.get());
    frequency.download(false);
    std::memcpy(spectrum.data(), frequency.host<T>(), frequency.bytes);
    for (size_t i = 0; i < frequency.bytes / sizeof(T); i += 2) {
        expect(spectrum[i] == T{2} && spectrum[i+1] == (real ? T{0} : T{-1}));
    }
    reverse->execute(frequency.device(), nullptr, signal.device(), work.get());
    signal.download(false);
    for (size_t i = 0; i < signal.bytes / sizeof(T); ++i)
        expect(std::abs(signal.host<T>()[i] - original[i]) < T(1e-5));
    if (!inplace) {
        frequency.download(false);
        expect(!std::memcmp(spectrum.data(), frequency.host<T>(), frequency.bytes));
    }
    context();
}

// Explicit opt-in only. The signal alone takes 8 GiB, before cuFFT scratch.
void large_ifft() {
    constexpr size_t n = size_t{1} << 30;
    constexpr size_t block = size_t{1} << 20;
    auto e = make_cuda_engine({0});
    auto op = numeric_options(AXON_NUMERIC_IFFT, 32, n);
    op.inplace = 1;
    auto plan = e->prepare(op, false);
    std::cout << "IFFT n=" << n << " workspace_bytes=" << plan->workspace_bytes() << std::endl;
    auto work = e->allocate(plan->workspace_bytes(), false);
    auto signal = e->allocate(2 * n * sizeof(float), false);
    auto host = e->allocate(2 * block * sizeof(float), true);
    auto* values = static_cast<float*>(host.get());
    // A single nonzero DC bin gives exactly (1,-1) after normalization.
    values[0] = static_cast<float>(n);
    values[1] = -values[0];
    e->copy(signal.get(), values, 2 * sizeof(float), Transfer::h2d, false);
    plan->execute(signal.get(), nullptr, signal.get(), work.get());
    for (size_t i = 0; i < n; i += block) {
        e->copy(values, static_cast<float*>(signal.get()) + 2 * i,
                2 * block * sizeof(float), Transfer::d2h, false);
        e->synchronize(false);
        for (size_t j = 0; j < 2 * block; j += 2)
            expect(values[j] == 1.f && values[j+1] == -1.f);
    }
    std::cout << "verified_complex_values=" << n << std::endl;
}

void device_selection() {
    RuntimeOptions options;
    options.numeric_only=true;
    options.expected_calls=100;
    Runtime rt(options);
    rt.initialize();
    auto ctx=rt.arrays();
    std::array<float,8> weights{1,0,0,1,2,0,0,2};
    std::array<float,2> x{1,3},y{-1,-1};
    auto matrix=ctx.borrow({weights.data(),sizeof(weights),4,2,2,32,0,-1,0});
    auto frozen=ctx.constant(matrix);
    auto first=frozen.rows(0,2), second=frozen.rows(2,2);
    auto input=ctx.borrow({x.data(),sizeof(x),2,1,1,32,0,-1,0});
    auto output=ctx.borrow({y.data(),sizeof(y),2,1,1,32,0,-1,1});
    auto o=numeric_options(AXON_NUMERIC_MATMUL,32,1);
    o.m=o.k=2;
    std::array<std::future<ArrayPlan>,4> pending;
    for (auto& plan : pending)
        plan=std::async(std::launch::async,[&] {
            return ctx.prepare_tuned(o,first,input,output,false,0,3);
        });
    unsigned calibrated=0;
    for (auto& plan : pending) {
        auto bound=plan.get();
        calibrated+=!bound.calibration_reused();
        const auto info=bound.diagnostics();
        expect(info.contains("\"calibration_revision\":1"));
        expect(info.contains("\"validation_rounds\":3"));
        expect(info.contains("\"calibration_consumer\":\"synthetic_host_fp64_sum\""));
        expect(info.contains(bound.calibration_reused() ? "cached_comparison" : "measured_comparison"));
        if (bound.device()>=0) expect(info.contains("\"validation_agrees\":true"));
    }
    expect(calibrated==1);
    // An unprofitable search must not discard an existing validated choice.
    const TuningCosts expensive{100,90,2000,0};
    auto reused=ctx.prepare_tuned(o,first,input,output,expensive,false,0,3);
    expect(reused.calibration_reused());
    expect(reused.diagnostics().find("\"calibration_revision\":1")!=std::string::npos);
    // Different sampling conditions cannot borrow this comparison.
    auto skipped=ctx.prepare_tuned(o,first,input,output,expensive,false,0,5);
    expect(!skipped.calibration_reused() && skipped.device()==-1);
    expect(skipped.diagnostics().find("cost_unprofitable")!=std::string::npos);
    auto measured=ctx.prepare_gemv(first,input,output);
    expect(measured.diagnostics().find("\"calibration_revision\":1")!=std::string::npos);
    expect(output.generation()==0 && y[0]==-1 && y[1]==-1);
    ctx.tune(o,first,input,output,false,0,3);
    auto updated=ctx.prepare_gemv(first,input,output);
    expect(updated.diagnostics().find("\"calibration_revision\":2")!=std::string::npos);
    expect(measured.diagnostics().find("\"calibration_revision\":1")!=std::string::npos);
    measured.execute(first,input,output);
    expect(x==y);
    expect(ctx.prepare_gemv(matrix.rows(0,2),input,output).device()==-1);

    // One resident operand fixes placement. Verify actual upload totals,
    // including a new slice and a mutable replacement between two snapshots.
    auto resident=ctx.empty({nullptr,0,2,1,1,32,0,0,1});
    ctx.copy(input,resident);
    auto gpu=ctx.prepare_gemv(first,resident,output);
    expect(gpu.device()==0 && gpu.diagnostics().find("\"selection\":\"resident\"")!=std::string::npos);
    gpu.execute(first,resident,output);
    gpu.execute(first,resident,output);
    expect(x==y);
    gpu.execute(second,resident,output);
    expect(y[0]==2 && y[1]==6);
    gpu.execute(matrix.rows(0,2),resident,output);
    expect(x==y);
    gpu.execute(second,resident,output);
    expect(y[0]==2 && y[1]==6);
    auto stats=gpu.diagnostics();
    expect(stats.find("\"h2d_bytes\":64,")!=std::string::npos);
    expect(stats.find("\"reused_h2d_bytes\":16")!=std::string::npos);
}

int run(bool green) {
    const auto init = cuInit(0);
    if (init == CUDA_ERROR_NO_DEVICE) return 77;
    expect(init == CUDA_SUCCESS);
    int count{};
    expect(cuDeviceGetCount(&count) == CUDA_SUCCESS);
    if (!count) return 77;
    context();
    invalid([] { make_cuda_engine({-1}); });
    invalid([] { make_cuda_engine({0, UINT_MAX}); });
    for (const int polls : {-2, 257}) {
        invalid([&] { make_cuda_engine({.latency_polls = polls}); });
        invalid([&] { make_cuda_engine({.bulk_polls = polls}); });
    }
    invalid([] { make_cuda_engine({.chunk_bytes = 16, .chunks_per_wait = 0}); });
    invalid([] { make_cuda_engine({.chunk_bytes = 16, .chunks_per_wait = 65}); });
    invalid([] { make_cuda_engine({.chunks_per_wait = 2}); });
    auto e = make_cuda_engine({0, green ? 2u : 0u, 16});
    const auto defaults = e->diagnostics();
    expect(field(defaults, "latency_polls") == field(defaults, "event_polls"));
    expect(field(defaults, "bulk_polls") == field(defaults, "event_polls"));
    expect(e->stream(false) && e->stream(true) && e->stream(true) != e->stream(false));
    expect(e->diagnostics().find(green ? "\"green\":true" : "\"green\":false") != std::string::npos);
    std::cout << e->diagnostics() << std::endl;
    context();
    transfer(*e, green);
    invalid([&] { e->prepare(numeric_options(AXON_NUMERIC_RFFT, 32, 7), false); });
    invalid([&] { e->prepare(numeric_options(AXON_NUMERIC_MATMUL, 32, 2), true); });
    invalid([&] { e->prepare(numeric_options(AXON_NUMERIC_IFFT, 16, 2), false); });
    invalid([&] {
        auto o = numeric_options(AXON_NUMERIC_RFFT, 32, 8);
        o.inplace = 1;
        e->prepare(o, false);
    });
    invalid([&] {
        auto o = numeric_options(AXON_NUMERIC_MATMUL, 64, UINT64_MAX);
        o.m = o.k = 1;
        e->prepare(o, false);
    });
    product<float>(*e, false, true);
    product<double>(*e, true, false);
    transform<float>(*e, true, false);
    transform<double>(*e, false, false);
    if (!green) {
        product<double>(*e, false, true);
        product<float>(*e, true, false);
        transform<float>(*e, false, true);
        transform<double>(*e, true, false);
    }
    auto keep = e->allocate(128, true);
    std::weak_ptr<CudaEngine> engine = e;
    e.reset();
    expect(!engine.expired());
    std::thread worker([&] {
        keep.reset();
        context();
    });
    worker.join();
    expect(engine.expired());
    {
        auto grouped = make_cuda_engine({0, green ? 2u : 0u, 16, 256, 0, 2});
        const auto settings = grouped->diagnostics();
        expect(field(settings, "latency_polls") == 256 && field(settings, "bulk_polls") == 0);
        transfer(*grouped, green, 2);
    }
    if (!green) device_selection();
    context();
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1) return run(false);
        if (argc == 2 && std::string_view(argv[1]) == "--green") return run(true);
        if (argc == 2 && std::string_view(argv[1]) == "--large-ifft") {
            large_ifft();
            return 0;
        }
        throw std::invalid_argument("usage: axon_cuda_engine_test [--green|--large-ifft]");
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
