#include "../src/cuda_engine.hpp"
#include "../src/cuda_l2.hpp"

#include <algorithm>
#include <atomic>
#include <iostream>
#include <source_location>
#include <stdexcept>

namespace {
using namespace axon;
using namespace axon::detail;

void expect(bool ok, std::source_location loc = std::source_location::current()) {
    if (!ok) throw std::runtime_error("CUDA L2 test failed at line " + std::to_string(loc.line()));
}

CUstreamAttrValue window(CUstream stream) {
    CUstreamAttrValue value{};
    expect(cuStreamGetAttribute(stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &value) == CUDA_SUCCESS);
    return value;
}

void check_saved(CUstream stream, const CUstreamAttrValue& saved) {
    const auto current = window(stream).accessPolicyWindow;
    const auto& prior = saved.accessPolicyWindow;
    expect(current.num_bytes == prior.num_bytes && current.base_ptr == prior.base_ptr &&
           current.hitRatio == prior.hitRatio && current.hitProp == prior.hitProp &&
           current.missProp == prior.missProp);
}

int run() {
    const auto init = cuInit(0);
    if (init == CUDA_ERROR_NO_DEVICE) return 77;
    expect(init == CUDA_SUCCESS);
    int count{};
    expect(cuDeviceGetCount(&count) == CUDA_SUCCESS);
    if (!count) return 77;

    auto engine = make_cuda_engine({.optimization_flags = 8u});
    const auto stream = reinterpret_cast<CUstream>(engine->stream(false));
    const auto other = reinterpret_cast<CUstream>(engine->stream(true));
    CUcontext ctx{};
    expect(cuStreamGetCtx(stream, &ctx) == CUDA_SUCCESS);
    expect(cuCtxPushCurrent(ctx) == CUDA_SUCCESS);
    CUdevice device{};
    expect(cuCtxGetDevice(&device) == CUDA_SUCCESS);
    const auto supported = engine->diagnostics().contains("\"l2_supported\":true");
    std::size_t initial{};
    CUstreamAttrValue saved{}, installed{}, secondary{};
    constexpr std::size_t side = 256, bytes = side * side * sizeof(float);
    auto a = engine->allocate(bytes, false), b = engine->allocate(bytes, false);
    auto y = engine->allocate(bytes, false), host = engine->allocate(bytes, true);
    auto* data = static_cast<float*>(host.get());
    std::fill_n(data, side * side, 2.0f);
    engine->copy(a.get(), host.get(), bytes, Transfer::h2d, false);
    engine->copy(b.get(), host.get(), bytes, Transfer::h2d, false);
    engine->synchronize(false);

    if (supported) {
        expect(cuCtxGetLimit(&initial, CU_LIMIT_PERSISTING_L2_CACHE_SIZE) == CUDA_SUCCESS);
        saved = window(stream);
        secondary = window(other);
        CUstreamAttrValue value{};
        auto& w = value.accessPolicyWindow;
        w.base_ptr = y.get();
        w.num_bytes = bytes;
        w.hitRatio = 0.5f;
        w.hitProp = CU_ACCESS_PROPERTY_PERSISTING;
        w.missProp = CU_ACCESS_PROPERTY_NORMAL;
        expect(cuStreamSetAttribute(stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &value) == CUDA_SUCCESS);
        installed = window(stream);
        expect(installed.accessPolicyWindow.num_bytes == bytes);
    }

    CudaL2 policy;
    policy.init(device, false);
    std::atomic<bool> poisoned{};
    unsigned calls = 0;
    for (bool gemv : {false, true}) {
        // A failed enqueue must not leak a changed policy or affect another stream.
        struct SimulatedError {};
        try {
            policy.submit(stream, false, 0, gemv, a.get(), bytes, b.get(), bytes, poisoned, [&] {
                ++calls;
                if (supported) {
                    const auto active = window(stream).accessPolicyWindow;
                    expect(active.base_ptr == (gemv ? a.get() : b.get()));
                    expect(active.num_bytes == bytes && active.hitRatio > 0 && active.hitRatio <= 1);
                    expect(active.hitProp == CU_ACCESS_PROPERTY_PERSISTING);
                    check_saved(other, secondary);
                }
                throw SimulatedError{};
            });
            expect(false);
        } catch (SimulatedError) {}
        expect(!poisoned.load());
        if (supported) check_saved(stream, installed);
        auto op = numeric_options(AXON_NUMERIC_MATMUL, 32, gemv ? 1 : side);
        op.m = op.k = side;
        auto kernel = engine->prepare(op, false);
        auto scratch = engine->allocate(kernel->workspace_bytes(), false);
        kernel->execute(a.get(), b.get(), y.get(), scratch.get());
        if (supported) check_saved(stream, installed);
        const auto n = side * op.n;
        engine->copy(data, y.get(), n * sizeof(float), Transfer::d2h, false);
        engine->synchronize(false);
        expect(std::all_of(data, data + n, [](float x) { return x == side * 4; }));
    }
    // Never change attributes while recording a graph or using mapped input.
    auto skipped = [&] {
        ++calls;
        if (supported) check_saved(stream, installed);
    };
    policy.submit(stream, true, 0, true, a.get(), bytes, b.get(), bytes, poisoned, skipped);
    policy.submit(stream, false, 1, true, a.get(), bytes, b.get(), bytes, poisoned, skipped);
    policy.submit(stream, false, 2, false, a.get(), bytes, b.get(), bytes, poisoned, skipped);
    policy.submit(stream, false, 0, false, a.get(), bytes, b.get(), 4, poisoned, skipped);
    policy.submit(stream, false, 0, true, a.get(), SIZE_MAX, b.get(), bytes, poisoned, skipped);
    expect(calls == 7);
    const auto info = engine->diagnostics();
    expect(info.contains(supported ? "\"l2_windows\":2" : "\"l2_skipped\":2"));
    std::cout << info << '\n';
    if (supported) {
        std::size_t final{};
        expect(cuCtxGetLimit(&final, CU_LIMIT_PERSISTING_L2_CACHE_SIZE) == CUDA_SUCCESS && final == initial);
        check_saved(stream, installed);
        check_saved(other, secondary);
        expect(cuStreamSetAttribute(stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &saved) == CUDA_SUCCESS);
    }
    expect(cuCtxPopCurrent(&ctx) == CUDA_SUCCESS);
    return 0;
}
}  // namespace

int main() try { return run(); }
catch (const std::exception& ex) { std::cerr << ex.what() << '\n'; return 1; }
