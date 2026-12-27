// Test-only 2 x 2 experiment. Only this executable owns the private context
// whose L2 set-aside is changed. Never reuse an application's primary context.
#include "../src/cuda_l2.hpp"
#include <cublas_v2.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using axon::detail::CudaL2;

void check(CUresult rc, const char* action) {
    if (rc == CUDA_SUCCESS) return;
    const char* text{};
    cuGetErrorName(rc, &text);
    throw std::runtime_error(std::string(action) + ": " + (text ? text : std::to_string(rc)));
}
void check(cublasStatus_t rc, const char* action) {
    if (rc != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(action) + ": " + cublasGetStatusString(rc));
}
#define GPU(call) check((call), #call)
void require(bool ok, const char* reason) { if (!ok) throw std::runtime_error(reason); }
long long elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

struct Context {
    CUcontext own{};
    explicit Context(CUdevice device) {
        CUcontext prior{};
        GPU(cuCtxGetCurrent(&prior));
        require(!prior, "run the benchmark in a fresh process");
#if CUDA_VERSION >= 13000
        CUctxCreateParams params{};
        GPU(cuCtxCreate(&own, &params, CU_CTX_SCHED_AUTO, device));
#else
        GPU(cuCtxCreate(&own, CU_CTX_SCHED_AUTO, device));
#endif
    }
    Context(const Context&) = delete;
    ~Context() { cuCtxDestroy(own); }

    void confirm_owner() const {
        CUcontext current{};
        GPU(cuCtxGetCurrent(&current));
        require(current && current == own, "refusing to change an unrelated context");
    }
    std::size_t limit() const {
        confirm_owner();
        std::size_t bytes{};
        GPU(cuCtxGetLimit(&bytes, CU_LIMIT_PERSISTING_L2_CACHE_SIZE));
        return bytes;
    }
    void clear_and_set(std::size_t bytes) const {
        confirm_owner();
        GPU(cuCtxSynchronize());
        GPU(cuCtxResetPersistingL2Cache());
        if (limit() != bytes) GPU(cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, bytes));
    }
};

struct Buffer {
    CUdeviceptr address{};
    explicit Buffer(std::size_t bytes) { GPU(cuMemAlloc(&address, bytes)); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cuMemFree(address); }
    float* data() const { return reinterpret_cast<float*>(address); }
};

struct Gemv {
    int n;
    std::size_t bytes;
    Buffer matrix, vector, output;
    std::vector<float> expected;
    CUstream stream{};
    CUevent start{}, stop{};
    cublasHandle_t handle{};

    explicit Gemv(int side)
        : n(side), bytes(std::size_t(n) * n * sizeof(float)), matrix(bytes),
          vector(n * sizeof(float)), output(n * sizeof(float)), expected(n) {
        std::vector<float> a(std::size_t(n) * n), x(n);
        for (int k = 0; k < n; ++k) x[k] = float(k % 7 - 3);
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < n; ++k) {
                const auto j = std::size_t(i) * n + k;
                a[j] = float(int((i * 5 + k * 3) % 13) - 6);
                expected[i] += a[j] * x[k];
            }
        GPU(cuMemcpyHtoD(matrix.address, a.data(), bytes));
        GPU(cuMemcpyHtoD(vector.address, x.data(), n * sizeof(float)));
        GPU(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
        GPU(cuEventCreate(&start, CU_EVENT_DEFAULT));
        GPU(cuEventCreate(&stop, CU_EVENT_DEFAULT));
        GPU(cublasCreate(&handle));
        GPU(cublasSetStream(handle, stream));
        GPU(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
    }
    Gemv(const Gemv&) = delete;
    ~Gemv() {
        cuStreamSynchronize(stream);
        cublasDestroy(handle);
        cuEventDestroy(stop);
        cuEventDestroy(start);
        cuStreamDestroy(stream);
    }
    void issue() {
        const float one = 1, zero = 0;
        GPU(cuEventRecord(start, stream));
        GPU(cublasSgemv(handle, CUBLAS_OP_T, n, n, &one, matrix.data(), n, vector.data(), 1,
                        &zero, output.data(), 1));
        GPU(cuEventRecord(stop, stream));
    }
    void wait() { GPU(cuEventSynchronize(stop)); }
    long long time_ns() const {
        float ms{};
        GPU(cuEventElapsedTime(&ms, start, stop));
        return static_cast<long long>(ms * 1e6f + 0.5f);
    }
    void check_output() const {
        std::vector<float> actual(n);
        GPU(cuMemcpyDtoH(actual.data(), output.address, n * sizeof(float)));
        require(actual == expected, "GEMV output mismatch");
    }
    void check_window() const {
        CUstreamAttrValue value{};
        GPU(cuStreamGetAttribute(stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &value));
        require(!value.accessPolicyWindow.num_bytes, "stream policy was not restored");
    }
};

struct Timing { long long wall, target, background; };

void sample(const Context& ctx, CUdevice device, Gemv& op, Gemv* other, int block,
            int count, unsigned mode, std::size_t capacity) {
    const auto initial = ctx.limit();
    const bool hint = mode & 2;
    const auto request = (mode & 1) ? std::min(capacity, op.bytes) : 0;
    std::vector<Timing> timings(count);
    // Keep policy setup and the end-of-run verification separate from
    // synchronous call time, which includes stream access and restoration.
    const auto start = Clock::now();
    ctx.clear_and_set(request);
    const auto granted = ctx.limit();
    CudaL2 policy;
    policy.init(device, false);
    const auto setup_ns = elapsed(start);
    std::atomic<bool> poisoned{};
    auto enqueue = [&] { op.issue(); };
    auto run = [&] {
        if (other) other->issue();
        if (hint)
            policy.submit(op.stream, false, 0, true, op.matrix.data(), op.bytes, op.vector.data(),
                          op.n * sizeof(float), poisoned, enqueue);
        else enqueue();
        op.wait();
        if (other) other->wait();
    };
    for (int i = 0; i < 16; ++i) run();
    for (auto& row : timings) {
        const auto begin = Clock::now();
        run();
        row = {elapsed(begin), op.time_ns(), other ? other->time_ns() : 0};
    }
    require(!poisoned.load(), "policy restore failed");
    if (hint) require(!policy.diagnostics().contains("\"l2_windows\":0,"), "window unavailable");
    op.check_output();
    op.check_window();
    if (other) { other->check_output(); other->check_window(); }
    ctx.clear_and_set(initial);
    require(ctx.limit() == initial, "private context limit was not restored");
    for (int i = 0; i < count; ++i) {
        const auto& row = timings[i];
        std::cout << block << ',' << i << ',' << op.n << ',' << (other ? other->n : 0) << ','
                  << mode << ',' << initial << ',' << request << ',' << granted << ',' << hint << ','
                  << setup_ns << ',' << row.wall << ',' << row.target << ',' << row.background << '\n';
    }
}

int parse(std::string_view arg, int min, int max) {
    int result{};
    auto end = arg.data() + arg.size();
    auto [ptr, error] = std::from_chars(arg.data(), end, result);
    require(error == std::errc{} && ptr == end && result >= min && result <= max, "invalid argument");
    return result;
}

int run(int argc, char** argv) {
    require(argc >= 2 && argc <= 5 && std::string_view(argv[1]) == "--isolated",
            "usage: axon_cuda_l2_bench --isolated [calls=200] [blocks=4] [side=1024]");
    const int count = argc > 2 ? parse(argv[2], 1, 100000) : 200;
    const int blocks = argc > 3 ? parse(argv[3], 1, 100) : 4;
    const int side = argc > 4 ? parse(argv[4], 128, 4096) : 1024;
    GPU(cuInit(0));
    int devices{};
    GPU(cuDeviceGetCount(&devices));
    require(devices == 1, "expose a single GPU to the isolated benchmark");
    CUdevice device{};
    GPU(cuDeviceGet(&device, 0));
    int major{}, capacity{}, maximum{};
    GPU(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
    GPU(cuDeviceGetAttribute(&capacity, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, device));
    GPU(cuDeviceGetAttribute(&maximum, CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE, device));
    if (major < 8 || capacity <= 0 || maximum < 4 * side * side) {
        std::cerr << "L2 persistence unavailable for this device or shape\n";
        return 77;
    }

    Context ctx(device);
    Gemv op(side), pressure(4096);
    std::cout << "block,iteration,side,background_side,mode,initial_bytes,request_bytes,granted_bytes,"
                 "window,setup_ns,wall_ns,target_event_ns,background_event_ns\n";
    for (int block = 0; block < blocks; ++block) {
        for (int mixed = 0; mixed < 2; ++mixed) {
            for (unsigned step = 0; step < 4; ++step) {
                const auto mode = (step + unsigned(block)) % 4;
                sample(ctx, device, op, (mixed ^ (block & 1)) ? &pressure : nullptr,
                       block, count, mode, capacity);
            }
        }
    }
    return 0;
}
} // namespace

int main(int argc, char** argv) try { return run(argc, argv); }
catch (const std::exception& ex) { std::cerr << ex.what() << '\n'; return 1; }
