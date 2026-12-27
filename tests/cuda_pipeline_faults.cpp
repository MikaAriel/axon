// Test-only linker wrappers. No production fault switch or CUDA driver change.
#include <axon/cuda_pipeline.hpp>
#include <axon/memory/budget.hpp>
#include <cuda.h>
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using Plan = axon::experimental::CudaGemmPipeline;
std::atomic<CUresult> fail_host{CUDA_SUCCESS};
std::atomic<bool> uncertain{};
std::atomic<unsigned> frees{}, fail_record{}, drained{};
std::atomic<CUstream> recorded[3]{};

void check(bool ok) {
    if (!ok) throw std::runtime_error("incorrect CUDA failure handling");
}

template<class F>
void rejected(F f) {
    try { f(); }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("CUDA error was silently ignored");
}
}

extern "C" {
CUresult __real_cuMemHostAlloc(void**, size_t, unsigned);
CUresult __real_cuMemFreeHost(void*);
CUresult __real_cuEventRecord(CUevent, CUstream);
CUresult __real_cuStreamSynchronize(CUstream);

CUresult __wrap_cuMemHostAlloc(void** p, size_t size, unsigned flags) {
    const auto code = fail_host.exchange(CUDA_SUCCESS);
    return code == CUDA_SUCCESS ? __real_cuMemHostAlloc(p, size, flags) : code;
}
CUresult __wrap_cuMemFreeHost(void* p) {
    ++frees;
    return __real_cuMemFreeHost(p);
}
CUresult __wrap_cuEventRecord(CUevent e, CUstream s) {
    if (const auto remaining = fail_record.load()) {
        recorded[remaining - 1] = s;
        if (--fail_record == 0) return CUDA_ERROR_INVALID_HANDLE;
    }
    return __real_cuEventRecord(e, s);
}
CUresult __wrap_cuStreamSynchronize(CUstream s) {
    const auto rc = __real_cuStreamSynchronize(s);
    for (unsigned i=0; i<3; ++i)
        if (recorded[i] == s) drained |= 1u<<i;
    // Fail only the stream where the last record operation failed.
    return uncertain && s == recorded[0] ? CUDA_ERROR_UNKNOWN : rc;
}
}

int main() try {
    using namespace std::literals;
    const char* enabled = std::getenv("AXON_TEST_CUDA");
    if (!enabled || enabled != "1"sv || cuInit(0) == CUDA_ERROR_NO_DEVICE) return 77;
    const std::vector<float> b(16, 1), batch(80, 2);
    {
        Plan plan(0, 4, 4, 4, b, 2, SIZE_MAX);
        fail_host = CUDA_ERROR_OUT_OF_MEMORY;
        plan.reserve_async(5);
        check(plan.diagnostics().find(R"("fallback":"pinned_oom")") != std::string::npos);
        const auto t = plan.submit(batch);
        check(plan.wait(t).back() == 8);
        plan.release(t);
        fail_host = CUDA_ERROR_INVALID_VALUE;
        rejected([&] { plan.reserve_async(5); });
        plan.reserve_async(5);
        plan.release(plan.submit(batch));
    }
    for (bool duplex : {false, true}) for (bool quarantine : {false, true}) {
        unsigned before{};
        auto host = std::make_shared<axon::memory::MemoryBudget>(SIZE_MAX);
        std::size_t held{};
        {
            Plan plan(0, 4, 4, 4, b, 2, SIZE_MAX, SIZE_MAX, host);
            plan.reserve_async(5, SIZE_MAX, duplex ? Plan::TransferMode::duplex : Plan::TransferMode::events);
            held = host->stats().reserved_bytes;
            check(held > 0);
            before = frees;
            uncertain = quarantine;
            drained = 0;
            // The third record comes immediately after queuing D2H.
            fail_record = duplex ? 3 : 1;
            const auto ticket = plan.submit(batch);
            rejected([&] { (void)plan.wait(ticket); });
            if (duplex) {
                check(recorded[0] != recorded[1] && recorded[0] != recorded[2] && recorded[1] != recorded[2]);
                check(drained == 7);
            }
            plan.release(ticket);
            rejected([&] { plan.reserve_async(1); });
            rejected([&] { (void)plan.submit(batch); });
        }
        uncertain = false;
        // Four private slot leases and the pinned batch live or die together.
        check(frees == before + (quarantine ? 0u : 5u));
        check(host->stats().reserved_bytes == (quarantine ? held : 0));
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
