#include "cuda_engine.hpp"
#include "packed_shape.hpp"
#include <axon/abi/operators.h>
#include "numeric_validation.hpp"

#include <cuda.h>
#include <cublas_v2.h>
#include <cufft.h>
#include "cuda_lt.hpp"
#include "cuda_l2.hpp"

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
constexpr unsigned event_polls = AXON_CUDA_EVENT_POLLS;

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

struct alignas(64) Lane {
    CUgreenCtx green{};
    CUstream stream{};
    CUevent completed{};
    unsigned sms{};
    int priority{};
    unsigned polls{};
    bool recording{}; // protected by the owning array context's lane lock
    size_t recorded_chunks{};
    std::atomic<size_t> chunks{}, query_hits{}, blocking_waits{};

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
            CUgreenCtx attached{};
            check(cuStreamGetGreenCtx(stream, &attached), "cuStreamGetGreenCtx");
            require(attached == green, "CUDA stream is not attached to the requested green context");
            int actual_priority{};
            check(cuStreamGetPriority(stream, &actual_priority), "cuStreamGetPriority");
            require(actual_priority == priority, "CUDA changed requested stream priority");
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
        // Avoid a sleep/wakeup for short work. Never spin until completion.
        for (unsigned i = 0; i != polls; ++i) {
            const auto status = cuEventQuery(completed);
            if (status == CUDA_SUCCESS) {
                query_hits.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            if (status != CUDA_ERROR_NOT_READY) check(status, "cuEventQuery");
        }
        // Count transitions to the blocking API, not inferred host sleeps.
        blocking_waits.fetch_add(1, std::memory_order_relaxed);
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
    CudaL2 l2;
    bool mapped{};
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
    std::string uuid;
    std::atomic<bool> poisoned{};
    mutable std::mutex mutex;
    std::map<uintptr_t, Allocation> allocations;

    void init(CudaConfig c) {
        require(c.device >= 0 && c.chunk_bytes <= PTRDIFF_MAX, "invalid CUDA configuration");
        auto budget = [](int polls) {
            require(polls >= -1 && polls <= 256, "CUDA event polls must be -1 or 0..256");
            return polls < 0 ? event_polls : static_cast<unsigned>(polls);
        };
        lanes[0].polls = budget(c.latency_polls);
        lanes[1].polls = budget(c.bulk_polls);
        require(c.chunks_per_wait >= 1 && c.chunks_per_wait <= 64 &&
                (c.chunk_bytes || c.chunks_per_wait == 1),
                "CUDA chunks per wait must be 1..64 and 1 without chunking");
        config = c;
        check(cuInit(0), "cuInit");
        check(cuDeviceGet(&device, config.device), "cuDeviceGet");
        CUuuid identity{};
        check(cuDeviceGetUuid_v2(&identity, device), "cuDeviceGetUuid_v2");
        uuid.assign(identity.bytes, sizeof identity.bytes);
        auto attribute = [&](CUdevice_attribute attr) {
            int value{};
            check(cuDeviceGetAttribute(&value, attr, device), "cuDeviceGetAttribute");
            return value;
        };
        const int major = attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
        const int minor = attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
        mapped = c.mapped_io && attribute(CU_DEVICE_ATTRIBUTE_INTEGRATED) &&
                 attribute(CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY) &&
                 attribute(CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING);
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
        l2.init(device, c.latency_sms != 0);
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
            require(groups == 1 && full.sm.smCount == sms && first.sm.smCount >= c.latency_sms && rest.sm.smCount &&
                    first.sm.smCount + rest.sm.smCount == full.sm.smCount,
                    "CUDA cannot split SMs into two non-empty groups");
            lanes[0].create(device, &first);
            lanes[1].create(device, &rest);
            require(lanes[0].green && lanes[1].green && lanes[0].green != lanes[1].green,
                    "CUDA returned non-distinct green contexts");
        } else {
            for (auto& lane : lanes) {
                lane.sms = sms;
                lane.create(device, nullptr);
            }
        }
        // Keep raw hardware identifiers out of published diagnostics.
        std::uint64_t tag = 14695981039346656037ULL;
        for (unsigned char v : uuid) tag = (tag ^ v) * 1099511628211ULL;
        info = "{\"device_key\":\"" + std::to_string(tag) + "\",\"device\":" + std::to_string(c.device) + ",\"name\":\"" + name + "\"" +
            ",\"driver_api\":" + std::to_string(version) + ",\"build_api\":" + std::to_string(CUDA_VERSION) +
            ",\"major\":" + std::to_string(major) + ",\"minor\":" + std::to_string(minor) +
            ",\"total_sms\":" + std::to_string(sms) +
            ",\"async_engines\":" + std::to_string(attribute(CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT)) +
            ",\"integrated\":" + std::to_string(attribute(CU_DEVICE_ATTRIBUTE_INTEGRATED)) +
            ",\"can_map_host\":" + std::to_string(attribute(CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY)) +
            ",\"mapped_io_requested\":" + (c.mapped_io ? "true" : "false") +
            ",\"mapped_io\":" + (mapped ? "true" : "false") +
            ",\"pageable_access\":" + std::to_string(attribute(CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS)) +
            ",\"green\":" + (c.latency_sms ? "true" : "false") +
            ",\"requested_latency_sms\":" + std::to_string(c.latency_sms) +
            ",\"latency_sms\":" + std::to_string(lanes[0].sms) +
            ",\"bulk_sms\":" + std::to_string(lanes[1].sms) +
            ",\"latency_priority\":" + std::to_string(lanes[0].priority) +
            ",\"bulk_priority\":" + std::to_string(lanes[1].priority) +
            ",\"event_polls\":" + std::to_string(event_polls) +
            ",\"latency_polls\":" + std::to_string(lanes[0].polls) +
            ",\"bulk_polls\":" + std::to_string(lanes[1].polls) +
            ",\"chunk_bytes\":" + std::to_string(c.chunk_bytes) +
            ",\"chunks_per_wait\":" + std::to_string(c.chunks_per_wait) +
            ",\"work_queue_partition\":false,\"deadline_guarantee\":false";
    }
#ifdef AXON_HAS_CUDA_OPS
    CUmodule ops_module{};
    CUfunction row_functions[2]{};
    cublasHandle_t batch_handle{};
#include "cuda_ops.inc"
#endif
    ~Engine() override {
        if (!primary) return;
        {
            Current current(primary, false);
            if (current) {
#ifdef AXON_HAS_CUDA_OPS
                if (batch_handle) cublasDestroy(batch_handle);
                if (ops_module) cuModuleUnload(ops_module);
#endif
                for (auto& lane : lanes) lane.destroy();
                if (latency_transfer) cuEventDestroy(latency_transfer);
                if (setup) cuStreamDestroy(setup);
            }
        }
        cuDevicePrimaryCtxRelease(device);
    }
    const std::string& uuid_bytes() const noexcept override { return uuid; }
    std::string diagnostics() const override {
        return info + l2.diagnostics() + ",\"latency_chunks\":" + std::to_string(lanes[0].chunks.load()) +
            ",\"bulk_chunks\":" + std::to_string(lanes[1].chunks.load()) +
            ",\"latency_query_hits\":" + std::to_string(lanes[0].query_hits.load()) +
            ",\"bulk_query_hits\":" + std::to_string(lanes[1].query_hits.load()) +
            ",\"latency_blocking_waits\":" + std::to_string(lanes[0].blocking_waits.load()) +
            ",\"bulk_blocking_waits\":" + std::to_string(lanes[1].blocking_waits.load()) +
            ",\"bulk_deferrals\":" + std::to_string(deferred.load()) +
            ",\"poisoned\":" + (poisoned.load() ? "true}" : "false}");
    }
    uintptr_t stream(bool bulk) const override { return address(lanes[bulk].stream); }

    // Any failure after a successful enqueue must drain prior work before
    // ownership is returned to the caller, including partially copied batches.
    template<class F>
    void submit(bool bulk, F operation, bool fence=false) {
        Current current(primary);
        auto& lane = lanes[bulk];
        if (poisoned.load()) {
            // The other lane may have failed after we submitted work. Refuse
            // new work but still drain this lane before releasing its leases.
            if (fence) check(cuStreamSynchronize(lane.stream), "cuStreamSynchronize after error");
            throw std::runtime_error("CUDA engine failed to drain a stream");
        }
        try {
            operation(lane);
        } catch (...) {
            // During capture no commands are running. End the capture before
            // attempting to synchronize or query the stream.
            if (!lane.recording && cuStreamSynchronize(lane.stream) != CUDA_SUCCESS) poisoned = true;
            throw;
        }
    }
    void synchronize(bool bulk) override { submit(bulk, [](Lane& lane) { lane.wait(); }, true); }
    void quarantine() noexcept override { poisoned=true; }
    std::unique_ptr<TransferEvent> transfer_event() override;
    void finish_exchange(bool bulk) override {
        // A blocking event forces a sleep and wakeup even for a short round
        // trip. Leave explicit polling and partitioned streams unchanged.
        if (bulk || config.latency_sms || lanes[0].polls) return synchronize(bulk);
        submit(false, [](Lane& lane) {
            check(cuStreamSynchronize(lane.stream), "wait for CUDA host exchange");
        }, true);
    }
    bool mapped_io() const noexcept override { return mapped; }
    std::unique_ptr<CudaReplay> capture(bool bulk, void (*enqueue)(void*), void* arg) override;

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
            check(cuMemHostAlloc(&p, bytes, mapped ? CU_MEMHOSTALLOC_DEVICEMAP : 0), "cuMemHostAlloc");
        } else {
            CUdeviceptr ptr{};
            check(cuMemAlloc(&ptr, bytes), "cuMemAlloc");
            p = reinterpret_cast<void*>(ptr);
        }
        std::shared_ptr<void> owned(p, [engine = shared_from_this(), pinned](void* ptr) {
            engine->release(ptr, pinned);
        });
        if (pinned) {
            if (mapped) {
                CUdeviceptr alias{};
                check(cuMemHostGetDevicePointer(&alias, p, 0), "cuMemHostGetDevicePointer");
                require(alias == address(p), "mapped host allocation requires unified addressing");
            }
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
            unsigned pending = 0;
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
                if (lane.recording) ++lane.recorded_chunks;
                else lane.chunks.fetch_add(1, std::memory_order_relaxed);
                offset += bytes;
                if (latency_transfer && !bulk)
                    check(cuEventRecord(latency_transfer, lane.stream), "cuEventRecord");
                if (guard.owns_lock()) guard.unlock();
                // Recheck latency admission for every chunk. Bound outstanding
                // work within each copy and always drain the final partial group.
                if (latency_transfer && bulk && (++pending == config.chunks_per_wait || offset == n)) {
                    lane.wait();
                    pending = 0;
                }
            }
        });
    }
    std::unique_ptr<CudaKernel> prepare(const NumericOptions&, bool bulk, unsigned flags) override;
    std::unique_ptr<CudaKernel> prepare_linear(const NumericOptions&, const void*, bool) override;
};

struct DmaEvent final : TransferEvent {
    std::shared_ptr<Engine> engine;
    CUevent ready{};

    explicit DmaEvent(std::shared_ptr<Engine> owner) : engine(std::move(owner)) {
        Current current(engine->primary);
        check(cuEventCreate(&ready, CU_EVENT_DISABLE_TIMING), "create transfer event");
    }
    ~DmaEvent() override {
        Current current(engine->primary, false);
        if (current) cuEventDestroy(ready);
    }
    void record(bool bulk) override {
        engine->submit(bulk, [&](Lane& lane) {
            check(cuEventRecord(ready, lane.stream), "record transfer event");
        });
    }
    void wait(bool bulk) override {
        engine->submit(bulk, [&](Lane&) {
            check(cuEventSynchronize(ready), "wait for transfer buffer");
        }, true);
    }
};

std::unique_ptr<TransferEvent> Engine::transfer_event() {
    return std::make_unique<DmaEvent>(shared_from_this());
}

struct Replay final : CudaReplay {
    std::shared_ptr<Engine> engine;
    bool bulk;
    CUgraphExec executable{};
    size_t chunks{};

    Replay(std::shared_ptr<Engine> owner, bool background)
        : engine(std::move(owner)), bulk(background) {}
    ~Replay() override {
        Current current(engine->primary, false);
        if (current && executable) cuGraphExecDestroy(executable);
    }
    void launch() override {
        engine->submit(bulk, [&](Lane& lane) {
            check(cuGraphLaunch(executable, lane.stream), "cuGraphLaunch");
            lane.chunks.fetch_add(chunks, std::memory_order_relaxed);
        });
    }
};

std::unique_ptr<CudaReplay> Engine::capture(bool bulk, void (*enqueue)(void*), void* arg) {
    if (config.chunk_bytes || config.latency_sms) return {};
    Current current(primary);
    if (poisoned.load()) throw std::runtime_error("CUDA engine unavailable");
    auto& lane=lanes[bulk];
    auto replay=std::make_unique<Replay>(shared_from_this(),bulk);
    struct Graph {
        CUgraph handle{};
        ~Graph() { if (handle) cuGraphDestroy(handle); }
    } graph;
    auto rc=cuStreamBeginCapture(lane.stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
    if (rc==CUDA_ERROR_NOT_SUPPORTED || rc==CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED) return {};
    check(rc,"cuStreamBeginCapture");
    lane.recorded_chunks=0;
    lane.recording=true;
    try {
        enqueue(arg);
    } catch (...) {
        lane.recording=false;
        rc=cuStreamEndCapture(lane.stream,&graph.handle);
        if (rc==CUDA_ERROR_STREAM_CAPTURE_INVALIDATED) return {};
        check(rc,"cuStreamEndCapture");
        throw;
    }
    lane.recording=false;
    rc=cuStreamEndCapture(lane.stream,&graph.handle);
    if (rc==CUDA_ERROR_STREAM_CAPTURE_INVALIDATED) return {};
    check(rc,"cuStreamEndCapture");
    rc=cuGraphInstantiate(&replay->executable,graph.handle,0);
    if (rc==CUDA_ERROR_NOT_SUPPORTED || rc==CUDA_ERROR_OUT_OF_MEMORY) return {};
    check(rc,"cuGraphInstantiate");
    replay->chunks=lane.recorded_chunks;
    return replay;
}

struct Kernel final : CudaKernel {
    static constexpr size_t blas_bytes = 4 * 1024 * 1024;
    std::shared_ptr<Engine> engine;
    NumericOptions op;
    bool bulk;
    cublasHandle_t blas{};
    LtGemm lt;
    unsigned flags{};
    cufftHandle fft{};
    size_t a_bytes{}, b_bytes{}, out_bytes{}, scratch{}, preserve{};
    unsigned a_alignment{}, out_alignment{};

    Kernel(std::shared_ptr<Engine> e, NumericOptions o, bool lane)
        : engine(std::move(e)), op(o), bulk(lane) {}
    ~Kernel() override {
        Current current(engine->primary, false);
        if (!current) return;
        lt.destroy();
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
            // cuFFT requires complex alignment on both sides of a real FFT.
            a_alignment *= 2;
            out_alignment *= 2;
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
            scratch = std::max(scratch, blas_bytes);
            if (!fft && op.n > 1 && (flags & 4u)) {
                constexpr size_t mib[] = {4, 0, 1, 4, 16, 32};
                const unsigned slot = (flags >> 8) & 255u, budget = (flags >> 16) & 15u;
                const unsigned shift = flags >> 20;
                require(slot <= 8 && budget < std::size(mib) && shift <= 8, "invalid cuBLASLt candidate");
                const unsigned alignment = shift ? 1u << shift : sizeof(T);
                require(alignment >= sizeof(T) && op.lda * sizeof(T) % alignment == 0 &&
                        op.ldb * sizeof(T) % alignment == 0 && op.n * sizeof(T) % alignment == 0,
                        "invalid cuBLASLt row alignment");
                lt.prepare(op, mib[budget] * 1024 * 1024, alignment, slot);
                // Keep the legacy allocation for the default path. Indexed
                // plans reserve only what the validated candidate needs.
                if (lt.ready() && (slot || budget)) scratch = lt.workspace();
            }
            if (!lt.ready()) {
                check(cublasCreate(&blas), "cublasCreate");
                check(cublasSetStream(blas, lane.stream), "cublasSetStream");
                check(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH), "cublasSetMathMode");
            }
        }
        require(scratch <= PTRDIFF_MAX - preserve, "CUDA workspace overflow");
    }
    size_t workspace_bytes() const override { return scratch + preserve; }
    bool uses_blas_lt() const noexcept override { return lt.ready(); }
    std::string optimization() const override {
        return !fft && op.n > 1 ? lt.diagnostics() : "{}";
    }

    template<class T> void product(const T* a, const T* b, T* out, void* workspace) {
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
        } else if (lt.ready()) {
            check(lt.multiply(a, b, out, workspace, engine->lanes[bulk].stream), "cublasLtMatmul");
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
            // A valid 2^30-point complex IFFT has 2^31 real components.
            const auto count = static_cast<std::int64_t>(out_bytes / sizeof(T));
            if constexpr (sizeof(T) == 4)
                check(cublasSscal_64(blas, count, &scale, out, 1), "cublasSscal_64");
            else check(cublasDscal_64(blas, count, &scale, out, 1), "cublasDscal_64");
        }
    }

    void execute(const void* a, const void* b, void* out, void* workspace,
                 unsigned mapped_mask) override {
        if (lt.ready()) {
            // Rebinding a row view may invalidate the measured alignment.
            // Reject it before entering the stream and before any write.
            require(!((address(a) | address(b) | address(out)) % lt.alignment()),
                    "cuBLASLt binding alignment changed");
        }
        engine->submit(bulk, [&](Lane& lane) {
            const auto bytes = workspace_bytes();
            require(!mapped_mask || (engine->mapped && mapped_mask<8 &&
                    !(mapped_mask & 1 && op.op==AXON_NUMERIC_IRFFT) &&
                    (!(mapped_mask & 2) || b_bytes)), "invalid mapped CUDA operands");
            require(engine->contains(a, a_bytes, mapped_mask & 1) &&
                    engine->contains(out, out_bytes, mapped_mask & 4) &&
                    !(address(a) % a_alignment) && !(address(out) % out_alignment) &&
                    (b_bytes ? engine->contains(b, b_bytes, mapped_mask & 2) && !(address(b) % a_alignment) : !b) &&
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
            auto launch = [&] {
                if (op.precision == 32) {
                    if (fft) transform<float>(a, static_cast<float*>(out), workspace, lane.stream);
                    else product(static_cast<const float*>(a), static_cast<const float*>(b), static_cast<float*>(out), work);
                } else {
                    if (fft) transform<double>(a, static_cast<double*>(out), workspace, lane.stream);
                    else product(static_cast<const double*>(a), static_cast<const double*>(b), static_cast<double*>(out), work);
                }
            };
            if (!fft && (flags & 8u))
                engine->l2.submit(lane.stream, lane.recording, mapped_mask, op.n == 1, a, a_bytes,
                                  b, b_bytes, engine->poisoned, launch);
            else launch();
        });
    }
};

std::unique_ptr<CudaKernel> Engine::prepare_linear(const NumericOptions& op, const void* bias, bool relu) {
    require(op.op==AXON_NUMERIC_MATMUL && (op.precision==32 || op.precision==64) &&
            op.m && op.k && op.n && op.lda==op.k && op.ldb==op.k &&
            std::max({op.m,op.k,op.n})<=INT_MAX, "invalid linear layout");
    const unsigned unit=op.precision/8;
    if (op.n==1 || address(bias)%16 || !contains(bias,op.n*unit)) return {};
    Current current(primary);
    auto kernel=std::make_unique<Kernel>(shared_from_this(),op,false);
    // The chain validated the extents of all three packed arrays in
    // operator_shape. Require only scalar alignment for non-square rows.
    kernel->a_bytes=op.m*op.k*unit;
    kernel->b_bytes=op.n*op.k*unit;
    kernel->out_bytes=op.m*op.n*unit;
    kernel->a_alignment=kernel->out_alignment=unit;
    kernel->lt.prepare(op,operator_workspace_bytes,unit,0,bias,relu);
    if (!kernel->lt.ready()) return {};
    kernel->scratch=kernel->lt.workspace();
    return kernel;
}

std::unique_ptr<CudaKernel> Engine::prepare(const NumericOptions& op, bool bulk, unsigned flags) {
    require(op.precision == 32 || op.precision == 64, "invalid CUDA precision");
    Current current(primary);
    auto kernel = std::make_unique<Kernel>(shared_from_this(), op, bulk);
    kernel->flags = flags == ~0u ? config.optimization_flags : flags;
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
