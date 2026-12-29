#include <axon/cuda_pipeline.hpp>
#include <axon/memory/budget.hpp>
#include "cuda_engine.hpp"

#include <cuda.h>
#include <algorithm>
#include <array>
#include <climits>
#include <chrono>
#include <cstdlib>
#include <dlfcn.h>
#include <sstream>
#include <string_view>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>

namespace axon::experimental {
namespace {
using namespace detail;
using std::size_t;
using Clock = std::chrono::steady_clock;
std::uint64_t elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}

// Enable only when the caller has already loaded the optional tracing bridge.
struct Trace {
    void* library{};
    int (*push)(const char*){};
    int (*pop)(){};
    Trace() {
        const char* name = std::getenv("AXON_TRACE_NVTX_LIBRARY");
        if (!name || !*name) return;
        library = dlopen(name, RTLD_NOW | RTLD_NOLOAD);
        if (!library) return;
        pop = reinterpret_cast<decltype(pop)>(dlsym(library, "axonTracePop"));
        if (pop) push = reinterpret_cast<decltype(push)>(dlsym(library, "axonTracePush"));
    }
    ~Trace() { if (library) dlclose(library); }
};
struct Range {
    const Trace& trace;
    Range(const Trace& t, const char* name) : trace(t) { if (t.push) t.push(name); }
    ~Range() { if (trace.push) trace.pop(); }
};

void check(CUresult rc, const char* action) {
    if (rc == CUDA_SUCCESS) return;
    const char* name{};
    cuGetErrorName(rc, &name);
    throw std::runtime_error(std::string(action) + ": " + (name ? name : std::to_string(rc)));
}

// The engine holds the primary context reference for the lifetime of the streams.
struct Current {
    explicit Current(CUcontext ctx) { check(cuCtxPushCurrent(ctx), "push pipeline context"); }
    ~Current() {
        CUcontext previous{};
        cuCtxPopCurrent(&previous);
    }
    Current(const Current&) = delete;
};

CUcontext primary(int ordinal) {
    CUdevice device{};
    CUcontext ctx{};
    check(cuDeviceGet(&device, ordinal), "find pipeline device");
    check(cuDevicePrimaryCtxRetain(&ctx, device), "retain pipeline context");
    check(cuDevicePrimaryCtxRelease(device), "release temporary pipeline context reference");
    return ctx;
}

size_t pinned_charge(size_t bytes) {
    // All payloads are bounded by PTRDIFF_MAX via required_bytes or grow.
    static const auto page = size_t(std::max<long>(4096, sysconf(_SC_PAGESIZE)));
    return ((bytes + page - 1) / page) * page;
}

void host_range(const float* data, size_t count) {
    const auto address = reinterpret_cast<std::uintptr_t>(data);
    if (!data || address % alignof(float) || !count || count > PTRDIFF_MAX / sizeof(float) ||
        address > UINTPTR_MAX - count * sizeof(float))
        throw std::invalid_argument("invalid pipeline host range");
}
} // namespace

struct CudaGemmPipeline::State {
    struct Slot {
        std::shared_ptr<void> host_a, host_c, a, c;
        CUevent ready{}, computed{}, done{};
    };
    std::shared_ptr<detail::CudaEngine> gpu;
    std::unique_ptr<detail::CudaKernel> kernel;
    CUcontext ctx{};
    CUstream compute{}, upload{}, download{};
    // Every DMA endpoint, including an asynchronous snapshot, shares this
    // lifetime. Failure to drain quarantines the entire state.
    std::shared_ptr<memory::MemoryBudget> host;
    memory::Reservation slot_charge, staging_charge, batch_charge;
    std::shared_ptr<void> b, workspace, staging, pinned_batch;
    Trace trace;
    std::array<Slot, 2> buffers;
    size_t depth{}, a_count{}, b_count{}, c_count{}, pinned_elements{};
    std::uint64_t weight_version{1}, weight_h2d_bytes{};

    // Only reserve_async(duplex) prepares these objects. The ordinary engine
    // keeps ownership of the two original streams and all data allocations.
    void prepare_duplex() {
        if (download) return;
        Current current(ctx);
        for (auto& slot : buffers)
            if (!slot.computed)
                check(cuEventCreate(&slot.computed, CU_EVENT_DISABLE_TIMING), "create compute event");
        CUstream stream{};
        check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "create download stream");
        download = stream;
    }

    ~State() {
        if (!ctx || cuCtxPushCurrent(ctx) != CUDA_SUCCESS) return;
        for (auto& slot : buffers) {
            if (slot.ready) cuEventDestroy(slot.ready);
            if (slot.computed) cuEventDestroy(slot.computed);
            if (slot.done) cuEventDestroy(slot.done);
        }
        if (download) cuStreamDestroy(download);
        CUcontext previous{};
        cuCtxPopCurrent(&previous);
    }
};

struct CudaGemmPipeline::Execution {
    TransferMode mode{};
    std::uint64_t enqueue_ns{}, wait_ns{}, host_waits{}, stream_waits{};
};

// The worker never accesses user memory or interpreter objects. owner_ guards
// submission and consumption. The worker only needs this separate mutex so a
// caller can wait with owner_ held. Stop and join before releasing CUDA state.
struct CudaGemmPipeline::Queue {
    CudaGemmPipeline& pipeline;
    memory::Reservation pageable_charge;
    std::unique_ptr<float[]> pageable;
    float* scratch{};
    TransferMode mode{};
    const char* fallback = "none";
    std::uint64_t allocations{}, prepare_ns{}, allocation_ns{}, first_touch_ns{}, snapshot_ns{};
    std::uint64_t worker_ns{}, queue_ns{}, publish_ns{}, gil_ns{}, worker_start_ns{};
    bool published{};
    Clock::time_point submitted;
    Execution last;
    std::size_t capacity{}, inputs{}, outputs{};
    std::uint64_t ticket{};
    bool pending{}, running{}, stop{}, started{};
    std::exception_ptr failure;
    std::mutex mutex;
    std::condition_variable changed;
    std::thread worker;

    explicit Queue(CudaGemmPipeline& owner) : pipeline(owner), worker([this] {
        std::unique_lock lock(mutex);
        started = true;
        changed.notify_one();
        for (;;) {
            changed.wait(lock, [&] { return running || stop; });
            if (stop && !running) break;
            const auto delay = elapsed(submitted);
            const auto begin = Clock::now();
            Execution current{mode};
            lock.unlock();
            try {
                pipeline.run_owned({scratch, inputs}, {scratch + inputs, outputs}, &current);
            } catch (...) {
                failure = std::current_exception();
            }
            lock.lock();
            worker_ns = elapsed(begin);
            queue_ns = delay;
            last = current;
            running = false;
            changed.notify_all();
        }
    }) {
        std::unique_lock lock(mutex);
        changed.wait(lock, [&] { return started; });
    }

    void finish() {
        std::unique_lock lock(mutex);
        changed.wait(lock, [&] { return !running; });
    }

    ~Queue() {
        {
            std::lock_guard lock(mutex);
            stop = true;
        }
        changed.notify_all();
        worker.join();
    }
};

std::size_t CudaGemmPipeline::required_bytes(size_t m, size_t k, size_t n, unsigned slots) {
    if (!m || !k || !n || std::max({m, k, n}) > INT_MAX || (slots != 1 && slots != 2))
        throw std::invalid_argument("invalid pipeline dimensions or slot count");
    // CUDA builds use 64-bit size_t. Products of two positive int dimensions fit.
    size_t total = detail::operator_workspace_bytes;
    auto add = [&](size_t elements, unsigned copies) {
        const auto bytes = copies * sizeof(float);
        if (elements > (PTRDIFF_MAX - total) / bytes)
            throw std::length_error("pipeline size overflow");
        total += elements * bytes;
    };
    add(k * n, 2); // B device allocation and upload staging
    add(m * k, 2 * slots);
    add(m * n, 2 * slots);
    return total;
}

CudaGemmPipeline::CudaGemmPipeline(int device, size_t m, size_t k, size_t n,
                                 std::span<const float> fixed_b, unsigned slots, size_t budget_bytes,
                                 size_t pinned_budget_bytes)
    : CudaGemmPipeline(device, m, k, n, fixed_b, slots, budget_bytes, pinned_budget_bytes, {}) {}

CudaGemmPipeline::CudaGemmPipeline(int device, size_t m, size_t k, size_t n,
                                 std::span<const float> fixed_b, unsigned slots, size_t budget_bytes,
                                 size_t pinned_budget_bytes, std::shared_ptr<memory::MemoryBudget> host) {
    const auto peak = required_bytes(m, k, n, slots);
    if (device < 0 || fixed_b.size() != k * n)
        throw std::invalid_argument("invalid pipeline device or B size");
    host_range(fixed_b.data(), fixed_b.size());
    if (peak > budget_bytes) throw std::length_error("pipeline memory budget exceeded");
    slots_ = slots;
    peak_ = peak;
    budget_remaining_ = budget_bytes - peak;
    pinned_slots_ = slots * m * (k + n) * sizeof(float);
    pinned_peak_ = pinned_slots_ + k * n * sizeof(float);
    pin_limit_ = pinned_budget_bytes;
    if (pinned_peak_ > pin_limit_) throw std::length_error("pinned budget below initial staging peak");
    state_ = std::make_unique<State>();
    auto& s = *state_;
    s.depth = slots;
    s.a_count = m * k;
    s.b_count = fixed_b.size();
    s.weight_h2d_bytes = fixed_b.size_bytes();
    s.c_count = m * n;
    s.host = std::move(host);
    if (s.host) {
        const auto slot = pinned_charge(s.a_count * sizeof(float)) + pinned_charge(s.c_count * sizeof(float));
        s.slot_charge = s.host->reserve(slots * slot);
        s.staging_charge = s.host->reserve(pinned_charge(fixed_b.size_bytes()));
    }
    detail::CudaConfig config;
    config.device = device;
    s.gpu = detail::make_cuda_engine(config);
    s.ctx = primary(device);
    Current current(s.ctx);
    s.compute = reinterpret_cast<CUstream>(s.gpu->stream(false));
    s.upload = reinterpret_cast<CUstream>(s.gpu->stream(true));
    auto options = numeric_options(AXON_NUMERIC_MATMUL, 32, n);
    options.m = m;
    options.lda = options.k = k;
    options.ldb = n;
    s.kernel = s.gpu->prepare(options, false);
    if (s.kernel->workspace_bytes() != detail::operator_workspace_bytes)
        throw std::runtime_error("pipeline workspace estimate changed");
    s.workspace = s.gpu->allocate(s.kernel->workspace_bytes(), false);
    s.b = s.gpu->allocate(fixed_b.size_bytes(), false);
    for (size_t i = 0; i < s.depth; ++i) {
        auto& slot = s.buffers[i];
        slot.host_a = s.gpu->allocate(s.a_count * sizeof(float), true);
        slot.host_c = s.gpu->allocate(s.c_count * sizeof(float), true);
        slot.a = s.gpu->allocate(s.a_count * sizeof(float), false);
        slot.c = s.gpu->allocate(s.c_count * sizeof(float), false);
        if (slots == 2)
            check(cuEventCreate(&slot.ready, CU_EVENT_DISABLE_TIMING), "create upload event");
        check(cuEventCreate(&slot.done, CU_EVENT_DISABLE_TIMING | CU_EVENT_BLOCKING_SYNC),
              "create download event");
    }
    s.staging = s.gpu->allocate(fixed_b.size_bytes(), true);
    std::memcpy(s.staging.get(), fixed_b.data(), fixed_b.size_bytes());
    try {
        s.gpu->copy(s.b.get(), s.staging.get(), fixed_b.size_bytes(), detail::Transfer::h2d, false);
        s.gpu->synchronize(false);
    } catch (...) {
        drain_after_failure();
        throw;
    }
    s.staging.reset();
    s.staging_charge.reset();
}

CudaGemmPipeline::~CudaGemmPipeline() { queue_.reset(); }

void CudaGemmPipeline::drain_after_failure() noexcept {
    const auto a = cuStreamSynchronize(state_->upload);
    const auto b = cuStreamSynchronize(state_->compute);
    const auto c = state_->download ? cuStreamSynchronize(state_->download) : CUDA_SUCCESS;
    // No caller pointer is a DMA endpoint. If the driver cannot establish
    // completion, quarantine internal leases and reject any further use.
    if (a != CUDA_SUCCESS || b != CUDA_SUCCESS || c != CUDA_SUCCESS) (void)state_.release();
}

void CudaGemmPipeline::run(std::span<const float> input, std::span<float> output) {
    std::unique_lock lock(owner_, std::try_to_lock);
    if (!lock || (queue_ && queue_->pending)) throw std::logic_error("pipeline busy");
    run_owned(input, output, nullptr);
}

std::uint64_t CudaGemmPipeline::update_weights(std::uint64_t version, size_t offset,
                                               std::span<const float> values) {
    std::unique_lock lock(owner_, std::try_to_lock);
    if (!lock || (queue_ && queue_->pending)) throw std::logic_error("pipeline busy");
    if (!state_) throw std::runtime_error("pipeline unavailable after CUDA failure");
    auto& s = *state_;
    host_range(values.data(), values.size());
    if (version != s.weight_version) throw std::invalid_argument("stale weight version");
    if (offset > s.b_count || values.size() > s.b_count - offset)
        throw std::invalid_argument("invalid weight range");
    if (version == UINT64_MAX || values.size_bytes() > UINT64_MAX - s.weight_h2d_bytes)
        throw std::overflow_error("pipeline weight counter exhausted");

    // The last ticket has drained. Reuse an idle pinned slot instead of
    // reserving a second weight matrix or registering the caller's storage.
    auto& slot = s.buffers[0];
    void* staging = s.a_count >= s.c_count ? slot.host_a.get() : slot.host_c.get();
    const auto capacity = std::max(s.a_count, s.c_count);
    const auto base = reinterpret_cast<std::uintptr_t>(s.b.get());
    Current current(s.ctx);
    try {
        for (size_t i = 0; i < values.size();) {
            const auto chunk = values.subspan(i, std::min(capacity, values.size() - i));
            std::memcpy(staging, chunk.data(), chunk.size_bytes());
            auto dst = reinterpret_cast<void*>(base + (offset + i) * sizeof(float));
            s.gpu->copy(dst, staging, chunk.size_bytes(), detail::Transfer::h2d, false);
            s.gpu->synchronize(false);
            i += chunk.size();
        }
    } catch (...) {
        drain_after_failure();
        state_.reset();
        throw;
    }
    s.weight_h2d_bytes += values.size_bytes();
    return ++s.weight_version;
}

void CudaGemmPipeline::run_owned(std::span<const float> input, std::span<float> output, Execution* async) {
    if (!state_) throw std::runtime_error("pipeline unavailable after CUDA failure");
    auto& s = *state_;
    host_range(input.data(), input.size());
    host_range(output.data(), output.size());
    const auto a = reinterpret_cast<std::uintptr_t>(input.data());
    const auto c = reinterpret_cast<std::uintptr_t>(output.data());
    const size_t count = input.size() / s.a_count;
    if (input.size() % s.a_count || output.size() % s.c_count || output.size() / s.c_count != count ||
        (a < c + output.size_bytes() && c < a + input.size_bytes()))
        throw std::invalid_argument("invalid pipeline batch or overlapping arrays");

    Current current(s.ctx);
    const auto in_bytes = s.a_count * sizeof(float), out_bytes = s.c_count * sizeof(float);
    const bool direct = async && async->mode != TransferMode::staged;
    const bool duplex = async && async->mode == TransferMode::duplex;
    const bool events = duplex || (async && async->mode == TransferMode::events);
    // The third stream only touches our private, capacity-checked storage.
    if (duplex && (s.depth != 2 || !s.download || input.data() != s.pinned_batch.get() ||
                   output.data() != input.data() + input.size() ||
                   input.size() + output.size() > s.pinned_elements))
        throw std::logic_error("invalid duplex pipeline reservation");
    const auto begin = async ? Clock::now() : Clock::time_point{};
    auto finish = [&](size_t i) {
        auto& slot = s.buffers[i % s.depth];
        const auto start = async ? Clock::now() : Clock::time_point{};
        check(cuEventSynchronize(slot.done), "pipeline result");
        if (async) {
            async->wait_ns += elapsed(start);
            ++async->host_waits;
        }
        if (!direct) std::memcpy(output.data() + i * s.c_count, slot.host_c.get(), out_bytes);
    };
    try {
        {
            Range scope(s.trace, "axon_pipeline_enqueue");
            for (size_t i = 0; i < count; ++i) {
                auto& slot = s.buffers[i % s.depth];
                if (i >= s.depth) {
                    if (!events) finish(i - s.depth);
                    else if (s.depth == 2) {
                        // A can be overwritten once GEMM has consumed it. In
                        // duplex mode the previous C can still be in flight.
                        check(cuStreamWaitEvent(s.upload, duplex ? slot.computed : slot.done, 0),
                              "wait for input slot reuse");
                        ++async->stream_waits;
                    }
                }
                const auto* src = input.data() + i * s.a_count;
                if (!direct) std::memcpy(slot.host_a.get(), src, in_bytes);
                s.gpu->copy(slot.a.get(), direct ? src : slot.host_a.get(), in_bytes,
                            detail::Transfer::h2d, s.depth == 2);
                if (s.depth == 2) {
                    check(cuEventRecord(slot.ready, s.upload), "record upload");
                    check(cuStreamWaitEvent(s.compute, slot.ready, 0), "wait for upload");
                    if (duplex && i >= s.depth) {
                        // Capture the old C generation before recording the
                        // next download. Reusing A and C has separate fences.
                        check(cuStreamWaitEvent(s.compute, slot.done, 0), "wait for output slot reuse");
                        ++async->stream_waits;
                    }
                }
                s.kernel->execute(slot.a.get(), s.b.get(), slot.c.get(), s.workspace.get());
                auto* dst = direct ? output.data() + i * s.c_count : slot.host_c.get();
                if (duplex) {
                    check(cuEventRecord(slot.computed, s.compute), "record GEMM completion");
                    check(cuStreamWaitEvent(s.download, slot.computed, 0), "wait for GEMM");
                    check(cuMemcpyDtoHAsync(dst, reinterpret_cast<CUdeviceptr>(slot.c.get()),
                                            out_bytes, s.download), "pipeline download");
                } else {
                    s.gpu->copy(dst, slot.c.get(), out_bytes, detail::Transfer::d2h, false);
                }
                check(cuEventRecord(slot.done, duplex ? s.download : s.compute), "record download");
            }
        }
        if (async) async->enqueue_ns = elapsed(begin);
        Range scope(s.trace, "axon_pipeline_drain");
        // The last completion on the ordered download stream also covers
        // every upstream compute and upload event for this private batch.
        if (duplex) finish(count - 1);
        else for (size_t i = count - std::min(count, s.depth); i < count; ++i) finish(i);
    } catch (...) {
        drain_after_failure();
        state_.reset();
        throw;
    }
}

void CudaGemmPipeline::grow(size_t count, TransferMode target, size_t pin_budget, bool prepare) {
    pin_budget = std::min(pin_budget, pin_limit_);
    auto& s = *state_;
    const auto stride = s.a_count + s.c_count;
    if (!count || count > (PTRDIFF_MAX / sizeof(float)) / stride)
        throw std::invalid_argument("invalid async batch size");
    const auto elements = count * stride;
    if (elements > budget_remaining_ / sizeof(float) || pin_budget < pinned_peak_)
        throw std::length_error("pipeline async memory budget exceeded");
    const auto bytes = elements * sizeof(float);
    const char* fallback = "none";
    if (target != TransferMode::staged && bytes > pin_budget - pinned_slots_) {
        target = TransferMode::staged;
        fallback = "pinned_budget";
    }
    if (target == TransferMode::duplex) s.prepare_duplex();
    if (!queue_) {
        const auto start = Clock::now();
        queue_ = std::make_unique<Queue>(*this);
        queue_->worker_start_ns = elapsed(start);
    }
    auto& q = *queue_;
    const bool pin = target != TransferMode::staged;
    if (q.capacity >= elements && (!prepare || (pin == bool(s.pinned_batch) &&
            (!pin || q.capacity * sizeof(float) <= pin_budget - pinned_slots_)))) {
        if (prepare) {
            if (q.pageable && !q.first_touch_ns) {
                const auto touch = Clock::now();
                std::memset(q.pageable.get(), 0, q.capacity*sizeof(float));
                q.first_touch_ns = elapsed(touch);
            }
            q.mode = target;
            q.fallback = fallback;
        }
        return;
    }
    // Never transiently charge both leases. This is called only when idle.
    q.capacity = 0;
    q.scratch = nullptr;
    q.pageable.reset();
    q.pageable_charge.reset();
    s.pinned_batch.reset();
    s.batch_charge.reset();
    s.pinned_elements = 0;
    const auto alloc_begin = Clock::now();
    if (pin) {
        try {
            memory::Reservation charge;
            if (s.host) charge = s.host->reserve(pinned_charge(bytes));
            s.pinned_batch = s.gpu->allocate(bytes, true);
            s.batch_charge = std::move(charge);
        } catch (const std::bad_alloc&) {
            fallback = "pinned_oom";
        } catch (const std::runtime_error& error) {
            if (std::string_view(error.what()) != "cuMemHostAlloc: CUDA_ERROR_OUT_OF_MEMORY") throw;
            fallback = "pinned_oom";
        }
    }
    if (!s.pinned_batch) {
        target = TransferMode::staged;
        memory::Reservation charge;
        if (s.host) charge = s.host->reserve(bytes);
        q.pageable = std::make_unique_for_overwrite<float[]>(elements);
        q.pageable_charge = std::move(charge);
    }
    q.allocation_ns = elapsed(alloc_begin);
    q.first_touch_ns = 0;
    // The CUDA engine already zeroes pinned memory on allocation.
    if (prepare && q.pageable) {
        const auto touch = Clock::now();
        std::memset(q.pageable.get(), 0, bytes);
        q.first_touch_ns = elapsed(touch);
    }
    q.mode = target;
    q.fallback = fallback;
    q.scratch = s.pinned_batch ? static_cast<float*>(s.pinned_batch.get()) : q.pageable.get();
    if (s.pinned_batch) s.pinned_elements = elements;
    q.capacity = elements;
    ++q.allocations;
}

void CudaGemmPipeline::reserve_async(size_t count, size_t pinned_budget, TransferMode mode) {
    std::unique_lock lock(owner_, std::try_to_lock);
    if (!lock || (queue_ && queue_->pending)) throw std::logic_error("pipeline busy");
    if (!state_) throw std::runtime_error("pipeline unavailable after CUDA failure");
    if (mode != TransferMode::staged && mode != TransferMode::pinned &&
        mode != TransferMode::events && mode != TransferMode::duplex)
        throw std::invalid_argument("invalid pipeline transfer mode");
    if (mode == TransferMode::duplex && slots_ != 2)
        throw std::invalid_argument("duplex transfers require two slots");
    const auto start = Clock::now();
    grow(count, mode, pinned_budget, true);
    queue_->prepare_ns = elapsed(start);
}

CudaGemmPipeline::TransferMode CudaGemmPipeline::transfer_mode() {
    std::lock_guard lock(owner_);
    if (!queue_ || !queue_->capacity) throw std::logic_error("pipeline not reserved");
    return queue_->mode;
}

std::uint64_t CudaGemmPipeline::submit(std::span<const float> input) {
    std::unique_lock lock(owner_, std::try_to_lock);
    if (!lock || (queue_ && queue_->pending)) throw std::logic_error("pipeline busy");
    if (!state_) throw std::runtime_error("pipeline unavailable after CUDA failure");
    host_range(input.data(), input.size());
    if (input.size() % state_->a_count) throw std::invalid_argument("invalid pipeline batch");
    const auto count = input.size() / state_->a_count;
    grow(count, TransferMode::staged, SIZE_MAX, false);
    auto& q = *queue_;
    if (q.ticket == UINT64_MAX) throw std::overflow_error("pipeline ticket exhausted");
    {
        Range scope(state_->trace, "axon_pipeline_snapshot");
        const auto start = Clock::now();
        std::memcpy(q.scratch, input.data(), input.size_bytes());
        q.snapshot_ns = elapsed(start);
    }
    q.inputs = input.size();
    q.outputs = count * state_->c_count;
    q.published = false;
    q.publish_ns = q.gil_ns = 0;
    q.pending = true;
    ++q.ticket;
    {
        std::lock_guard guard(q.mutex);
        q.failure = {};
        q.submitted = Clock::now();
        q.running = true;
    }
    q.changed.notify_one();
    return q.ticket;
}

CudaGemmPipeline::Queue& CudaGemmPipeline::pending(std::uint64_t ticket) {
    if (!queue_ || !queue_->pending || queue_->ticket != ticket)
        throw std::invalid_argument("invalid or expired pipeline ticket");
    return *queue_;
}

bool CudaGemmPipeline::done(std::uint64_t ticket) {
    std::lock_guard lock(owner_);
    auto& q = pending(ticket);
    std::lock_guard guard(q.mutex);
    return !q.running;
}

std::span<const float> CudaGemmPipeline::wait(std::uint64_t ticket) {
    std::lock_guard lock(owner_);
    auto& q = pending(ticket);
    q.finish();
    if (q.failure) std::rethrow_exception(q.failure);
    return {q.scratch + q.inputs, q.outputs};
}

void CudaGemmPipeline::release(std::uint64_t ticket) {
    std::lock_guard lock(owner_);
    auto& q = pending(ticket);
    q.finish();
    q.pending = false;
}

std::size_t CudaGemmPipeline::async_bytes() {
    std::lock_guard lock(owner_);
    return queue_ ? queue_->capacity * sizeof(float) : 0;
}

void CudaGemmPipeline::publish(std::uint64_t ticket, std::uint64_t copy_ns, std::uint64_t gil_ns) {
    std::lock_guard lock(owner_);
    auto& q = pending(ticket);
    std::lock_guard guard(q.mutex);
    if (q.running || q.failure) throw std::logic_error("pipeline result is not available");
    q.publish_ns = copy_ns;
    q.gil_ns = gil_ns;
    q.published = true;
    q.pending = false;
}

std::string CudaGemmPipeline::diagnostics() {
    std::lock_guard lock(owner_);
    std::ostringstream stream;
    stream.imbue(std::locale::classic());
    const auto extra = queue_ ? queue_->capacity * sizeof(float) : 0;
    stream << R"({"slots":)" << slots_ << R"(,"peak_bytes":)" << peak_
           << R"(,"reserved_budget_bytes":)" << peak_ + extra
           << R"(,"pinned_startup_bytes":)" << pinned_peak_
           << R"(,"pinned_slot_bytes":)" << pinned_slots_;
    // A running worker may quarantine state_ on failure. Read it only while
    // idle and under owner_ (and the queue mutex for an asynchronous batch).
    const auto weights = [&] {
        if (state_) stream << R"(,"weight_version":)" << state_->weight_version
                           << R"(,"weight_h2d_bytes":)" << state_->weight_h2d_bytes;
    };
    if (!queue_) {
        weights();
        return stream.str() + R"(,"async_bytes":0,"transfer":"unreserved","allocations":0,"async_pinned_bytes":0})";
    }
    auto& q = *queue_;
    std::lock_guard guard(q.mutex);
    if (!q.running) weights();
    const auto bytes = q.capacity * sizeof(float);
    const auto pinned = q.mode != TransferMode::staged;
    const auto& last = q.last;
    const auto input = q.inputs*sizeof(float), output = q.outputs*sizeof(float);
    stream << R"(,"async_bytes":)" << bytes
           << R"(,"async_pinned_bytes":)" << (pinned ? bytes : 0)
           << R"(,"allocations":)" << q.allocations
           << R"(,"transfer":")" << (q.mode == TransferMode::duplex ? "duplex" :
                                    q.mode == TransferMode::events ? "events" : pinned ? "pinned" : "staged")
           << R"(","fallback":")" << q.fallback << R"(","pending":)" << (q.pending ? "true" : "false")
           << R"(,"reserve_ns":)" << q.prepare_ns
           << R"(,"worker_start_ns":)" << q.worker_start_ns
           << R"(,"allocation_ns":)" << q.allocation_ns
           << R"(,"first_touch_ns":)" << q.first_touch_ns;
    if (!q.running && !q.failure && q.ticket) {
        stream << R"(,"snapshot_ns":)" << q.snapshot_ns
               << R"(,"queue_ns":)" << q.queue_ns
               << R"(,"worker_ns":)" << q.worker_ns
               << R"(,"enqueue_ns":)" << last.enqueue_ns
               << R"(,"slot_wait_ns":)" << last.wait_ns
               << R"(,"host_waits":)" << last.host_waits
               << R"(,"reuse_stream_waits":)" << last.stream_waits
               << R"(,"gil_reacquire_ns":)" << q.gil_ns
               << R"(,"publish_ns":)" << q.publish_ns
               << R"(,"h2d_bytes":)" << input << R"(,"d2h_bytes":)" << output
               << R"(,"host_copy_bytes":)" << (input + (q.published ? output : 0) +
                    (last.mode == TransferMode::staged ? input+output : 0));
    }
    stream << '}';
    return stream.str();
}
} // namespace axon::experimental
