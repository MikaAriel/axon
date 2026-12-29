// Compile the pipeline against test-only synchronous host stubs. Covers
// reservation and lifetime errors, not CUDA ordering or device performance.
#include <axon/cuda_pipeline.hpp>
#include <axon/memory/budget.hpp>
#include "cuda_engine.hpp"
#include <cuda.h>
#include <algorithm>
#include <cstring>
#include <iostream>
#include <source_location>
#include <stdexcept>
#include <vector>

extern "C" {
CUresult cuCtxPopCurrent(CUcontext*) { return CUDA_SUCCESS; }
CUresult cuCtxPushCurrent(CUcontext) { return CUDA_SUCCESS; }
CUresult cuDeviceGet(CUdevice* d, int) { *d = 1; return CUDA_SUCCESS; }
CUresult cuDevicePrimaryCtxRelease(CUdevice) { return CUDA_SUCCESS; }
CUresult cuDevicePrimaryCtxRetain(CUcontext* c, CUdevice) {
    *c = reinterpret_cast<CUcontext>(1);
    return CUDA_SUCCESS;
}
CUresult cuEventCreate(CUevent* e, unsigned) {
    *e = reinterpret_cast<CUevent>(1);
    return CUDA_SUCCESS;
}
CUresult cuEventDestroy(CUevent) { return CUDA_SUCCESS; }
CUresult cuEventRecord(CUevent, CUstream) { return CUDA_SUCCESS; }
CUresult cuEventSynchronize(CUevent) { return CUDA_SUCCESS; }
CUresult cuGetErrorName(CUresult, const char**) { return CUDA_SUCCESS; }
CUresult cuMemcpyDtoHAsync(void* dst, CUdeviceptr src, size_t n, CUstream) {
    std::memcpy(dst, reinterpret_cast<void*>(src), n);
    return CUDA_SUCCESS;
}
CUresult cuStreamCreate(CUstream* s, unsigned) {
    *s = reinterpret_cast<CUstream>(3);
    return CUDA_SUCCESS;
}
CUresult cuStreamDestroy(CUstream) { return CUDA_SUCCESS; }
CUresult cuStreamSynchronize(CUstream) { return CUDA_SUCCESS; }
CUresult cuStreamWaitEvent(CUstream, CUevent, unsigned) { return CUDA_SUCCESS; }
}

namespace {
void check(bool ok, std::source_location where = std::source_location::current()) {
    if (!ok) throw std::runtime_error("mock pipeline check failed at " + std::to_string(where.line()));
}

template<class E, class F>
void rejected(F f) {
    try { f(); }
    catch (const E&) { return; }
    throw std::runtime_error("missing pipeline error");
}

unsigned fail_sync{};
size_t uploaded{};
}

namespace axon::detail {
namespace {
// One row of three inputs by a 3x5 resident weight matrix.
struct Product final : CudaKernel {
    size_t workspace_bytes() const override { return operator_workspace_bytes; }
    void execute(const void* a, const void* b, void* c, void*, unsigned) override {
        for (int i = 0; i < 5; ++i) {
            auto& v = static_cast<float*>(c)[i];
            v = 0;
            for (int j = 0; j < 3; ++j)
                v += static_cast<const float*>(a)[j] * static_cast<const float*>(b)[j*5 + i];
        }
    }
};
struct HostEngine final : CudaEngine {
    std::shared_ptr<void> allocate(size_t bytes, bool) override {
        return std::shared_ptr<unsigned char[]>(new unsigned char[bytes]());
    }
    std::unique_ptr<CudaKernel> prepare(const NumericOptions& op, bool, unsigned) override {
        check(op.m == 1 && op.k == 3 && op.n == 5);
        return std::make_unique<Product>();
    }
    void copy(void* d, const void* s, size_t n, Transfer kind, bool) override {
        if (kind == Transfer::h2d) uploaded += n;
        std::memcpy(d, s, n);
    }
    void synchronize(bool) override {
        if (fail_sync && !--fail_sync) throw std::runtime_error("injected sync failure");
    }
    std::uintptr_t stream(bool bulk) const override { return bulk ? 1 : 2; }
    std::string diagnostics() const override { return "{}"; }
    const std::string& uuid_bytes() const noexcept override { static std::string s; return s; }
    bool owns(const void*, size_t) const override { return true; }
    bool mapped_io() const noexcept override { return false; }
    std::unique_ptr<CudaReplay> capture(bool, void (*)(void*), void*) override { return {}; }
};
}
std::shared_ptr<CudaEngine> make_cuda_engine(const CudaConfig&) { return std::make_shared<HostEngine>(); }
} // namespace axon::detail

int main() try {
    using Pipeline = axon::experimental::CudaGemmPipeline;
    using Mode = Pipeline::TransferMode;
    for (auto mode : {Mode::staged, Mode::pinned, Mode::events, Mode::duplex}) {
        auto host = std::make_shared<axon::memory::MemoryBudget>(1 << 20);
        std::vector<float> b(15, 1), a(9, 2), c(15, -1), patch(12, 3);
        uploaded = 0;
        Pipeline p(0, 1, 3, 5, b, mode == Mode::duplex ? 2 : 1, 1 << 24, 10000, host);
        rejected<std::logic_error>([&] { (void)p.transfer_mode(); });
        if (mode == Mode::duplex) {
            p.reserve_async(3, 124, mode); // enough for startup, too small for the pinned batch
            check(p.transfer_mode() == Mode::staged);
        }
        p.reserve_async(3, 10000, mode);
        check(p.transfer_mode() == mode);
        auto used = host->stats().reserved_bytes;
        auto t = p.submit(a);
        rejected<std::logic_error>([&] { (void)p.update_weights(1, 0, b); });
        for (auto v : p.wait(t)) check(v == 6);
        p.release(t);
        rejected<std::invalid_argument>([&] { (void)p.update_weights(1, SIZE_MAX, b); });
        rejected<std::invalid_argument>([&] { (void)p.update_weights(1, 0, {}); });
        rejected<std::invalid_argument>([&] { (void)p.update_weights(1, 1, b); });
        check(p.update_weights(1, 2, patch) == 2);
        check(host->stats().reserved_bytes == used);
        rejected<std::invalid_argument>([&] { (void)p.update_weights(1, 2, patch); });
        p.run(a, c);
        for (int i = 0; i < 15; ++i) check(c[i] == ((i%5 == 2 || i%5 == 3) ? 18 : 14));
        auto ticket = p.submit(a);
        auto actual = p.wait(ticket);
        check(std::equal(actual.begin(), actual.end(), c.begin(), c.end()));
        p.release(ticket);
        check(uploaded == sizeof(float) * (b.size() + patch.size() + 3*a.size()));
        check(p.diagnostics().find(R"("weight_h2d_bytes":108)") != std::string::npos);
        fail_sync = 2; // after one confirmed chunk and a second partial upload
        rejected<std::runtime_error>([&] { (void)p.update_weights(2, 0, b); });
        rejected<std::runtime_error>([&] { (void)p.submit(a); });
        rejected<std::runtime_error>([&] { (void)p.update_weights(2, 0, b); });
    }
    std::cout << "host mock pipeline tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
