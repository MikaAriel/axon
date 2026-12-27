// Optional native benchmark adapter. Keep both clocks inside the same C ABI
// boundary to avoid charging direct cuBLAS for multiple Python FFI transitions.
#include <axon/array.h>
#include <cuda.h>
#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <vector>

namespace {
struct Reference {
    CUstream stream{};
    CUevent done{}, start{}, stop{};
    cublasHandle_t handle{};
    CUdeviceptr staging[3]{}, scratch{};
    bool active{};

    ~Reference() {
        if (!active) return;
        cuStreamSynchronize(stream);
        if (handle) cublasDestroy(handle);
        for (auto p : staging) if (p) cuMemFree(p);
        if (scratch) cuMemFree(scratch);
        if (done) cuEventDestroy(done);
        if (start) cuEventDestroy(start);
        if (stop) cuEventDestroy(stop);
        CUcontext saved{};
        cuCtxPopCurrent(&saved);
    }
};
} // namespace

// The caller owns the AXON context, arrays and plan. No concurrent users.
// Return the failed native check's source line instead of partial measurements.
#define CHECK(condition) do { if (!(condition)) return __LINE__; } while (false)
extern "C" int measure_reference(axon_arrays* ctx, axon_array_plan* plan, axon_array* a,
        axon_array* b, axon_array* c, const float* expected, bool pinned, size_t workspace,
        unsigned polls, size_t calls, const unsigned char* schedule, uint64_t* times,
        int* version, unsigned* query_hits) noexcept try {
    using Clock = std::chrono::steady_clock;
    Reference ref;
    ref.stream = reinterpret_cast<CUstream>(axon_array_stream(ctx, 0, 0));
    CUcontext primary{};
    CHECK(ref.stream && !cuStreamGetCtx(ref.stream, &primary) && !cuCtxPushCurrent(primary));
    ref.active = true;
    CHECK(!cuEventCreate(&ref.done, CU_EVENT_DISABLE_TIMING | CU_EVENT_BLOCKING_SYNC));
    CHECK(!cuEventCreate(&ref.start, CU_EVENT_DEFAULT));
    CHECK(!cuEventCreate(&ref.stop, CU_EVENT_DEFAULT));
    CHECK(!cublasCreate(&ref.handle) && !cublasGetVersion(ref.handle, version));
    CHECK(!cublasSetStream(ref.handle, ref.stream));
    CHECK(!cublasSetMathMode(ref.handle, CUBLAS_PEDANTIC_MATH));
    CHECK(!cuMemAlloc(&ref.scratch, workspace));
    axon_array* arrays[]{a, b, c};
    axon_array_desc d[3]{};
    CUdeviceptr dev[3]{};
    for (int i = 0; i < 3; ++i) {
        CHECK(!axon_array_describe(arrays[i], &d[i]));
        CHECK(d[i].device == (pinned ? -1 : 0) && d[i].precision == 32 && d[i].data &&
              d[i].columns == d[i].stride && d[i].bytes == 4 * d[i].rows * d[i].columns);
        if (pinned) CHECK(!cuMemAlloc(&ref.staging[i], d[i].bytes));
        dev[i] = pinned ? ref.staging[i] : reinterpret_cast<CUdeviceptr>(d[i].data);
    }
    const int m = d[0].rows, k = d[0].columns, n = d[1].columns;
    CHECK(n > 1 && d[1].rows == unsigned(k) && d[2].rows == unsigned(m) && d[2].columns == unsigned(n));
    const float one = 1, zero = 0;
    std::vector<float> result(d[2].bytes / 4);
    for (size_t i = 0; i < calls; ++i) {
        // Poison and readback are outside both measured windows.
        if (pinned) std::memset(d[2].data, 0xff, d[2].bytes);
        else CHECK(!cuMemsetD8Async(dev[2], 0xff, d[2].bytes, ref.stream) &&
                   !cuStreamSynchronize(ref.stream));
        const auto mode = schedule[i];
        const auto begin = Clock::now();
        if (!mode) {
            CHECK(!axon_array_execute(plan, a, b, c));
        } else {
            if (mode == 2) CHECK(!cuEventRecord(ref.start, ref.stream));
            if (pinned) {
                CHECK(!cuMemcpyHtoDAsync(dev[0], d[0].data, d[0].bytes, ref.stream));
                CHECK(!cuMemcpyHtoDAsync(dev[1], d[1].data, d[1].bytes, ref.stream));
            }
            CHECK(!cublasSetWorkspace(ref.handle, reinterpret_cast<void*>(ref.scratch), workspace));
            CHECK(!cublasSgemm(ref.handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &one,
                reinterpret_cast<const float*>(dev[1]), n, reinterpret_cast<const float*>(dev[0]), k,
                &zero, reinterpret_cast<float*>(dev[2]), n));
            if (pinned) CHECK(!cuMemcpyDtoHAsync(d[2].data, dev[2], d[2].bytes, ref.stream));
            if (mode == 2) CHECK(!cuEventRecord(ref.stop, ref.stream));
            CHECK(!cuEventRecord(ref.done, ref.stream));
            auto status = CUDA_ERROR_NOT_READY;
            for (unsigned poll = 0; poll < polls && status == CUDA_ERROR_NOT_READY; ++poll)
                status = cuEventQuery(ref.done);
            if (mode == 1 && status == CUDA_SUCCESS) ++*query_hits;
            if (status == CUDA_ERROR_NOT_READY) status = cuEventSynchronize(ref.done);
            CHECK(status == CUDA_SUCCESS);
        }
        const auto elapsed = Clock::now() - begin;
        if (mode == 2) {
            float milliseconds{};
            CHECK(!cuEventElapsedTime(&milliseconds, ref.start, ref.stop));
            times[i] = static_cast<uint64_t>(milliseconds * 1e6 + 0.5);
        } else {
            times[i] = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
        }
        if (pinned) std::memcpy(result.data(), d[2].data, d[2].bytes);
        else CHECK(!cuMemcpyDtoH(result.data(), dev[2], d[2].bytes));
        CHECK(std::equal(result.begin(), result.end(), expected));
    }
    return 0;
} catch (...) { return -1; }
