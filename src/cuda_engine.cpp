#include "cuda_engine.hpp"
#include "numeric_validation.hpp"

#include <cuda.h>
#include <cublas_v2.h>
#include <cufft.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

#if CUDA_VERSION < 12050
#error "AXON requires CUDA 12.5 or later for cuGreenCtxStreamCreate"
#endif

namespace axon::detail {
namespace {
using std::size_t;
using std::uintptr_t;

void check(CUresult code, const char* action) {
    if (code == CUDA_SUCCESS) return;
    const char* error{};
    cuGetErrorName(code, &error);
    throw std::runtime_error(std::string(action) + ": " + (error ? error : std::to_string(code)));
}
void check(cublasStatus_t code, const char* action) {
    if (code != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(action) + ": " + cublasGetStatusString(code));
}
void check(cufftResult code, const char* action) {
    if (code != CUFFT_SUCCESS)
        throw std::runtime_error(std::string(action) + ": cuFFT status " + std::to_string(code));
}
void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(what);
}

uintptr_t address(const void* ptr) { return reinterpret_cast<uintptr_t>(ptr); }
bool range(const void* p, size_t n) {
    return p && n && n <= PTRDIFF_MAX && address(p) <= UINTPTR_MAX - n;
}
bool overlap(const void* a, size_t na, const void* b, size_t nb) {
    return na && nb && address(a) < address(b) + nb && address(b) < address(a) + na;
}

// Use explicit streams on the primary context. Never install a green context
// as thread-current, reset the device, or change the application's flags.
class Current {
    bool pushed_;
public:
    explicit Current(CUcontext ctx, bool throwing = true) {
        const auto result = cuCtxPushCurrent(ctx);
        pushed_ = result == CUDA_SUCCESS;
        if (throwing) check(result, "cuCtxPushCurrent");
    }
    Current(const Current&) = delete;
    ~Current() {
        CUcontext previous{};
        if (pushed_) cuCtxPopCurrent(&previous);
    }
    explicit operator bool() const { return pushed_; }
};

struct Lane {
    CUgreenCtx green{};
    CUstream stream{};
    CUevent completed{};
    unsigned sms{};
    int priority{};
    std::atomic<size_t> chunks{};

    void create(CUdevice device, CUdevResource* resource) {
        if (resource) {
            CUdevResourceDesc desc{};
            check(cuDevResourceGenerateDesc(&desc, resource, 1), "cuDevResourceGenerateDesc");
            check(cuGreenCtxCreate(&green, desc, device, CU_GREEN_CTX_DEFAULT_STREAM), "cuGreenCtxCreate");
            CUdevResource actual{};
            check(cuGreenCtxGetDevResource(green, &actual, CU_DEV_RESOURCE_TYPE_SM),
                  "cuGreenCtxGetDevResource");
            sms = actual.sm.smCount;
            require(sms == resource->sm.smCount, "CUDA changed requested SM partition");
            check(cuGreenCtxStreamCreate(&stream, green, CU_STREAM_NON_BLOCKING, priority),
                  "cuGreenCtxStreamCreate");
        } else {
            check(cuStreamCreateWithPriority(&stream, CU_STREAM_NON_BLOCKING, priority),
                  "cuStreamCreateWithPriority");
        }
        check(cuEventCreate(&completed, CU_EVENT_DISABLE_TIMING | CU_EVENT_BLOCKING_SYNC),
              "cuEventCreate");
    }

    // Only this lane is fenced. The scheduler owns the lane until completion.
    void wait() {
        check(cuEventRecord(completed, stream), "cuEventRecord");
        check(cuEventSynchronize(completed), "cuEventSynchronize");
    }
    void destroy() noexcept {
        if (stream) cuStreamSynchronize(stream);
        if (completed) cuEventDestroy(completed);
        if (stream) cuStreamDestroy(stream);
        if (green) cuGreenCtxDestroy(green);
    }
};

struct Engine final : CudaEngine, std::enable_shared_from_this<Engine> {
    struct Allocation { size_t bytes; bool pinned; };
    CudaConfig config;
    CUdevice device{};
    CUcontext primary{};
    Lane lanes[2];
    CUstream setup{};
    std::mutex initialization;
    // Optional software admission control. CUDA stream priority does not
    // prioritize DMA. Never hold this mutex while waiting for the device.
    std::mutex dma;
    std::atomic<bool> latency_waiting{};
    CUevent latency_transfer{};
    std::atomic<size_t> deferred{};
    std::string info;
    std::atomic<bool> poisoned{};
    mutable std::mutex mutex;
    std::map<uintptr_t, Allocation> allocations;

    void init(CudaConfig c) {
        require(c.device >= 0 && c.chunk_bytes <= PTRDIFF_MAX, "invalid CUDA configuration");
        config = c;
        check(cuInit(0), "cuInit");
        check(cuDeviceGet(&device, config.device), "cuDeviceGet");
        auto attribute = [&](CUdevice_attribute attr) {
            int value{};
            check(cuDeviceGetAttribute(&value, attr, device), "cuDeviceGetAttribute");
            return value;
        };
        const int major = attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
        const int minor = attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
        const auto sms = unsigned(attribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT));
        require(c.latency_sms < sms, "CUDA split must leave SMs for bulk");
#if CUDA_VERSION >= 13000
        require(major > 7 || (major == 7 && minor >= 5), "pre-Turing device requires CUDA 12.x");
#endif
        int version{};
        char name[256]{};
        check(cuDriverGetVersion(&version), "cuDriverGetVersion");
        check(cuDeviceGetName(name, sizeof(name), device), "cuDeviceGetName");
        for (auto& ch : name)
            if (ch && (ch < ' ' || ch == '"' || ch == '\\')) ch = '_';
        check(cuDevicePrimaryCtxRetain(&primary, device), "cuDevicePrimaryCtxRetain");
        Current current(primary);
        check(cuStreamCreate(&setup, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
        if (c.chunk_bytes)
            check(cuEventCreate(&latency_transfer, CU_EVENT_DISABLE_TIMING), "cuEventCreate");
        check(cuCtxGetStreamPriorityRange(&lanes[1].priority, &lanes[0].priority),
              "cuCtxGetStreamPriorityRange");
        if (c.latency_sms) {
            CUdevResource full{}, first{}, rest{};
            check(cuDeviceGetDevResource(device, &full, CU_DEV_RESOURCE_TYPE_SM),
                  "cuDeviceGetDevResource");
            unsigned groups = 1;
            check(cuDevSmResourceSplitByCount(&first, &groups, &full, &rest, 0, c.latency_sms),
                  "cuDevSmResourceSplitByCount");
            require(groups == 1 && first.sm.smCount >= c.latency_sms && rest.sm.smCount &&
                    first.sm.smCount + rest.sm.smCount == full.sm.smCount,
                    "CUDA cannot split SMs into two non-empty groups");
            lanes[0].create(device, &first);
            lanes[1].create(device, &rest);
        } else {
            for (auto& lane : lanes) {
                lane.sms = sms;
                lane.create(device, nullptr);
            }
        }
        info = "{\"device\":" + std::to_string(c.device) + ",\"name\":\"" + name + "\"" +
            ",\"driver_api\":" + std::to_string(version) + ",\"build_api\":" + std::to_string(CUDA_VERSION) +
            ",\"major\":" + std::to_string(major) + ",\"minor\":" + std::to_string(minor) +
            ",\"total_sms\":" + std::to_string(sms) +
            ",\"async_engines\":" + std::to_string(attribute(CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT)) +
            ",\"integrated\":" + std::to_string(attribute(CU_DEVICE_ATTRIBUTE_INTEGRATED)) +
            ",\"can_map_host\":" + std::to_string(attribute(CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY)) +
            ",\"pageable_access\":" + std::to_string(attribute(CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS)) +
            ",\"green\":" + (c.latency_sms ? "true" : "false") +
            ",\"requested_latency_sms\":" + std::to_string(c.latency_sms) +
            ",\"latency_sms\":" + std::to_string(lanes[0].sms) +
            ",\"bulk_sms\":" + std::to_string(lanes[1].sms) +
            ",\"latency_priority\":" + std::to_string(lanes[0].priority) +
            ",\"bulk_priority\":" + std::to_string(lanes[1].priority) +
            ",\"chunk_bytes\":" + std::to_string(c.chunk_bytes) +
            ",\"work_queue_partition\":false,\"deadline_guarantee\":false";
    }
    ~Engine() override {
        if (!primary) return;
        {
            Current current(primary, false);
            if (current) {
                for (auto& lane : lanes) lane.destroy();
                if (latency_transfer) cuEventDestroy(latency_transfer);
                if (setup) cuStreamDestroy(setup);
            }
        }
        cuDevicePrimaryCtxRelease(device);
    }
    std::string diagnostics() const override {
        return info + ",\"latency_chunks\":" + std::to_string(lanes[0].chunks.load()) +
            ",\"bulk_chunks\":" + std::to_string(lanes[1].chunks.load()) +
            ",\"bulk_deferrals\":" + std::to_string(deferred.load()) +
            ",\"poisoned\":" + (poisoned.load() ? "true}" : "false}");
    }
    uintptr_t stream(bool bulk) const override { return address(lanes[bulk].stream); }

    // Any failure after a successful enqueue must drain prior work before
    // ownership is returned to the caller, including partially copied batches.
    template<class F>
    void submit(bool bulk, F operation) {
        Current current(primary);
        if (poisoned.load()) throw std::runtime_error("CUDA engine failed to drain a stream");
        auto& lane = lanes[bulk];
        try {
            operation(lane);
        } catch (...) {
            if (cuStreamSynchronize(lane.stream) != CUDA_SUCCESS) poisoned = true;
            throw;
        }
    }
    void synchronize(bool bulk) override { submit(bulk, [](Lane& lane) { lane.wait(); }); }

    void release(void* ptr, bool pinned) noexcept {
        {
            std::lock_guard guard(mutex);
            allocations.erase(address(ptr));
        }
        Current current(primary, false);
        if (!current || poisoned.load()) return; // Quarantine instead of reusing uncertain storage.
        if (pinned) cuMemFreeHost(ptr);
        else cuMemFree(address(ptr));
    }

    std::shared_ptr<void> allocate(size_t bytes, bool pinned) override {
        require(bytes && bytes <= PTRDIFF_MAX, "invalid CUDA allocation size");
        Current current(primary);
        if (poisoned.load()) throw std::runtime_error("CUDA engine unavailable");
        void* p{};
        if (pinned) {
            check(cuMemHostAlloc(&p, bytes, 0), "cuMemHostAlloc");
        } else {
            CUdeviceptr ptr{};
            check(cuMemAlloc(&ptr, bytes), "cuMemAlloc");
            p = reinterpret_cast<void*>(ptr);
        }
        std::shared_ptr<void> owned(p, [engine = shared_from_this(), pinned](void* ptr) {
            engine->release(ptr, pinned);
        });
        if (pinned) {
            std::memset(p, 0, bytes);
        } else {
            std::lock_guard init_guard(initialization);
            check(cuMemsetD8Async(address(p), 0, bytes, setup), "cuMemsetD8Async");
            const auto rc = cuStreamSynchronize(setup);
            if (rc != CUDA_SUCCESS) poisoned = true;
            check(rc, "CUDA allocation initialization");
        }
        std::lock_guard guard(mutex);
        allocations.emplace(address(p), Allocation{bytes, pinned});
        return owned;
    }

    // AXON allocations have exact byte limits. For external device storage,
    // check the driver allocation, not just a pointer's device ordinal.
    bool contains(const void* ptr, size_t n, bool pinned = false) const {
        if (!range(ptr, n)) return false;
        {
            std::lock_guard guard(mutex);
            auto it = allocations.upper_bound(address(ptr));
            if (it != allocations.begin()) {
                const auto& [base, block] = *--it;
                const auto offset = address(ptr) - base;
                if (offset < block.bytes)
                    return block.pinned == pinned && n <= block.bytes - offset;
            }
        }
        if (pinned) return false;
        CUcontext owner{};
        CUmemorytype type{};
        unsigned managed{};
        int ordinal{};
        CUdeviceptr base{};
        size_t bytes{};
        CUpointer_attribute attrs[]{CU_POINTER_ATTRIBUTE_CONTEXT, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
            CU_POINTER_ATTRIBUTE_IS_MANAGED, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
            CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, CU_POINTER_ATTRIBUTE_RANGE_SIZE};
        void* data[]{&owner, &type, &managed, &ordinal, &base, &bytes};
        const auto rc = cuPointerGetAttributes(std::size(attrs), attrs, data, address(ptr));
        if (rc == CUDA_SUCCESS && base) {
            std::lock_guard guard(mutex);
            if (allocations.contains(base)) return false;
        }
        return rc == CUDA_SUCCESS && owner == primary && type == CU_MEMORYTYPE_DEVICE &&
               !managed && ordinal == config.device && address(ptr) >= base &&
               address(ptr) - base < bytes && n <= bytes - (address(ptr) - base);
    }
    bool owns(const void* p, size_t n) const override {
        Current current(primary);
        return contains(p, n);
    }

    void copy(void* dst, const void* src, size_t n, Transfer kind, bool bulk) override {
        submit(bulk, [&](Lane& lane) {
            require(kind == Transfer::h2d || kind == Transfer::d2h || kind == Transfer::d2d,
                    "invalid CUDA copy direction");
            require(contains(dst, n, kind == Transfer::d2h) && contains(src, n, kind == Transfer::h2d) &&
                    !overlap(dst, n, src, n), "invalid CUDA transfer range, kind or overlap");
            const auto chunk = bulk && config.chunk_bytes ? config.chunk_bytes : n;
            for (size_t offset = 0; offset < n;) {
                const auto bytes = std::min(chunk, n - offset);
                std::unique_lock guard(dma, std::defer_lock);
                if (latency_transfer) {
                    if (bulk) {
                        while (latency_waiting.load()) latency_waiting.wait(true);
                        guard.lock();
                        // The event is complete before its first recording.
                        // Wait only for transfers that have already arrived.
                        const auto state = cuEventQuery(latency_transfer);
                        if (state == CUDA_ERROR_NOT_READY) {
                            ++deferred;
                            check(cuStreamWaitEvent(lane.stream, latency_transfer, 0),
                                  "cuStreamWaitEvent");
                        } else check(state, "cuEventQuery");
                    } else {
                        latency_waiting = true;
                        guard.lock();
                        latency_waiting = false;
                        latency_waiting.notify_all();
                    }
                }
                if (kind == Transfer::h2d)
                    check(cuMemcpyHtoDAsync(address(dst) + offset, static_cast<const char*>(src) + offset,
                                            bytes, lane.stream), "cuMemcpyHtoDAsync");
                else if (kind == Transfer::d2h)
                    check(cuMemcpyDtoHAsync(static_cast<char*>(dst) + offset, address(src) + offset,
                                            bytes, lane.stream), "cuMemcpyDtoHAsync");
                else
                    check(cuMemcpyDtoDAsync(address(dst) + offset, address(src) + offset,
                                            bytes, lane.stream), "cuMemcpyDtoDAsync");
                lane.chunks.fetch_add(1, std::memory_order_relaxed);
                offset += bytes;
                if (latency_transfer && !bulk)
                    check(cuEventRecord(latency_transfer, lane.stream), "cuEventRecord");
                if (guard.owns_lock()) guard.unlock();
                // Do not put the entire bulk transfer on the DMA queue ahead
                // of a short latency-sensitive transfer.
                if (latency_transfer && bulk) lane.wait();
            }
        });
    }
    std::unique_ptr<CudaKernel> prepare(const NumericOptions&, bool bulk) override;
};

struct Kernel final : CudaKernel {
    static constexpr size_t blas_bytes = 4 * 1024 * 1024;
    std::shared_ptr<Engine> engine;
    NumericOptions op;
    bool bulk;
    cublasHandle_t blas{};
    cufftHandle fft{};
    size_t a_bytes{}, b_bytes{}, out_bytes{}, scratch{}, preserve{};
    unsigned a_alignment{}, out_alignment{};

    Kernel(std::shared_ptr<Engine> e, NumericOptions o, bool lane)
        : engine(std::move(e)), op(o), bulk(lane) {}
    ~Kernel() override {
        Current current(engine->primary, false);
        if (!current) return;
        if (fft) cufftDestroy(fft);
        if (blas) cublasDestroy(blas);
    }

    template<class T> void init() {
        require(op.struct_size == sizeof(op) && op.abi_version == 1 && op.provider == AXON_NUMERIC_AUTO &&
                !op.kernel && !op.axon_only && op.slots <= 64 && op.vendor_threads == 1 &&
                op.inplace <= 1 && !op.twiddles && !op.twiddle_count, "unsupported CUDA plan options");
        auto& lane = engine->lanes[bulk];
        a_alignment = out_alignment = sizeof(T);
        if (op.op == AXON_NUMERIC_MATMUL) {
            if (!op.lda) op.lda = op.k;
            if (!op.ldb) op.ldb = op.n;
            require(!op.inplace && std::max({op.m, op.n, op.k, op.lda, op.ldb}) <= INT_MAX &&
                    validation::product_shape<T>(op.m, op.n, op.k, op.lda, op.ldb) == AXON_OK,
                    "invalid CUDA product layout");
            a_bytes = validation::matrix_span(op.m, op.k, op.lda) * sizeof(T);
            b_bytes = validation::matrix_span(op.k, op.n, op.ldb) * sizeof(T);
            out_bytes = op.m * op.n * sizeof(T);
        } else {
            const bool forward_real = op.op == AXON_NUMERIC_RFFT;
            const bool inverse_real = op.op == AXON_NUMERIC_IRFFT;
            require((forward_real || inverse_real || op.op == AXON_NUMERIC_FFT ||
                     op.op == AXON_NUMERIC_IFFT) && !op.m && !op.k && !op.lda && !op.ldb &&
                    !(op.inplace && (forward_real || inverse_real)) && op.n <= INT_MAX &&
                    validation::length_status<T>(op.n) == AXON_OK, "invalid CUDA FFT layout");
            if (!forward_real) a_alignment *= 2;
            if (!inverse_real) out_alignment *= 2;
            const size_t spec = 2 * (op.n / 2 + 1);
            a_bytes = (forward_real ? op.n : inverse_real ? spec : 2 * op.n) * sizeof(T);
            out_bytes = (inverse_real ? op.n : forward_real ? spec : 2 * op.n) * sizeof(T);
            if (inverse_real) preserve = (a_bytes + 255) & ~size_t{255};
            const auto kind = forward_real ? (sizeof(T) == 4 ? CUFFT_R2C : CUFFT_D2Z) :
                              inverse_real ? (sizeof(T) == 4 ? CUFFT_C2R : CUFFT_Z2D) :
                                             (sizeof(T) == 4 ? CUFFT_C2C : CUFFT_Z2Z);
            check(cufftCreate(&fft), "cufftCreate");
            check(cufftSetAutoAllocation(fft, 0), "cufftSetAutoAllocation");
            check(cufftMakePlan1d(fft, int(op.n), kind, 1, &scratch), "cufftMakePlan1d");
            check(cufftSetStream(fft, lane.stream), "cufftSetStream");
            size_t required{};
            check(cufftGetSize(fft, &required), "cufftGetSize");
            scratch = std::max(scratch, required);
        }
        if (!fft || op.op == AXON_NUMERIC_IRFFT || op.op == AXON_NUMERIC_IFFT) {
            check(cublasCreate(&blas), "cublasCreate");
            check(cublasSetStream(blas, lane.stream), "cublasSetStream");
            check(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH), "cublasSetMathMode");
            scratch = std::max(scratch, blas_bytes);
        }
        require(scratch <= PTRDIFF_MAX - preserve, "CUDA workspace overflow");
    }
    size_t workspace_bytes() const override { return scratch + preserve; }

    template<class T> void product(const T* a, const T* b, T* out) {
        const T one{1}, zero{};
        // Row-major C = A B is column-major C.T = B.T A.T. A single
        // column of B can be strided, including a padded vector view.
        const int m = int(op.m), n = int(op.n), k = int(op.k), lda = int(op.lda), ldb = int(op.ldb);
        if (n == 1) {
            constexpr auto gemv = [] {
                if constexpr (sizeof(T) == 4) return &cublasSgemv;
                else return &cublasDgemv;
            }();
            check(gemv(blas, CUBLAS_OP_T, k, m, &one, a, lda, b, ldb, &zero, out, 1), "cublasGemv");
        } else {
            constexpr auto gemm = [] {
                if constexpr (sizeof(T) == 4) return &cublasSgemm;
                else return &cublasDgemm;
            }();
            check(gemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &one, b, ldb,
                       a, lda, &zero, out, n), "cublasGemm");
        }
    }

    template<class T> void transform(const void* a, T* out, void* workspace, CUstream stream) {
        using C = std::conditional_t<sizeof(T) == 4, cufftComplex, cufftDoubleComplex>;
        auto* real = static_cast<T*>(const_cast<void*>(a));
        auto* complex = static_cast<C*>(const_cast<void*>(a));
        auto* dest = reinterpret_cast<C*>(out);
        if (op.op == AXON_NUMERIC_RFFT) {
            if constexpr (sizeof(T) == 4) check(cufftExecR2C(fft, real, dest), "cufftExecR2C");
            else check(cufftExecD2Z(fft, real, dest), "cufftExecD2Z");
        } else if (op.op == AXON_NUMERIC_IRFFT) {
            // cuFFT can destroy the input even for an out-of-place inverse
            // real transform. The caller may still hold an immutable lease.
            check(cuMemcpyDtoDAsync(address(workspace), address(a), a_bytes, stream), "cuFFT preserve input");
            complex = static_cast<C*>(workspace);
            if constexpr (sizeof(T) == 4) check(cufftExecC2R(fft, complex, out), "cufftExecC2R");
            else check(cufftExecZ2D(fft, complex, out), "cufftExecZ2D");
        } else {
            const auto sign = op.op == AXON_NUMERIC_IFFT ? CUFFT_INVERSE : CUFFT_FORWARD;
            if constexpr (sizeof(T) == 4) check(cufftExecC2C(fft, complex, dest, sign), "cufftExecC2C");
            else check(cufftExecZ2Z(fft, complex, dest, sign), "cufftExecZ2Z");
        }
        if (blas) { // AXON's inverse is normalized. cuFFT performs an unscaled inverse.
            const T scale = T{1} / static_cast<T>(op.n);
            const int count = int(out_bytes / sizeof(T));
            if constexpr (sizeof(T) == 4) check(cublasSscal(blas, count, &scale, out, 1), "cublasSscal");
            else check(cublasDscal(blas, count, &scale, out, 1), "cublasDscal");
        }
    }

    void execute(const void* a, const void* b, void* out, void* workspace) override {
        engine->submit(bulk, [&](Lane& lane) {
            const auto bytes = workspace_bytes();
            require(engine->contains(a, a_bytes) && engine->contains(out, out_bytes) &&
                    !(address(a) % a_alignment) && !(address(out) % out_alignment) &&
                    (b_bytes ? engine->contains(b, b_bytes) && !(address(b) % a_alignment) : !b) &&
                    (!bytes || (engine->contains(workspace, bytes) && !(address(workspace) % 256))),
                    "invalid CUDA argument, range, alignment or workspace");
            require((op.inplace ? a == out : !overlap(a, a_bytes, out, out_bytes)) &&
                    !overlap(b, b_bytes, out, out_bytes) && !overlap(a, a_bytes, workspace, bytes) &&
                    !overlap(b, b_bytes, workspace, bytes) && !overlap(out, out_bytes, workspace, bytes),
                    "invalid CUDA argument overlap");
            // Reuse scratch between operations ordered by the same stream.
            auto* work = reinterpret_cast<void*>(address(workspace) + preserve);
            if (blas) check(cublasSetWorkspace(blas, work, scratch), "cublasSetWorkspace");
            if (fft && scratch) check(cufftSetWorkArea(fft, work), "cufftSetWorkArea");
            if (op.precision == 32) {
                if (fft) transform<float>(a, static_cast<float*>(out), workspace, lane.stream);
                else product(static_cast<const float*>(a), static_cast<const float*>(b), static_cast<float*>(out));
            } else {
                if (fft) transform<double>(a, static_cast<double*>(out), workspace, lane.stream);
                else product(static_cast<const double*>(a), static_cast<const double*>(b), static_cast<double*>(out));
            }
        });
    }
};

std::unique_ptr<CudaKernel> Engine::prepare(const NumericOptions& op, bool bulk) {
    require(op.precision == 32 || op.precision == 64, "invalid CUDA precision");
    Current current(primary);
    auto kernel = std::make_unique<Kernel>(shared_from_this(), op, bulk);
    if (op.precision == 32) kernel->init<float>();
    else kernel->init<double>();
    return kernel;
}
} // namespace

std::shared_ptr<CudaEngine> make_cuda_engine(const CudaConfig& config) {
    auto engine = std::make_shared<Engine>();
    engine->init(config);
    return engine;
}
} // namespace axon::detail
