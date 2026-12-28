#include <axon/pcie.hpp>
#include "pcie_gdr.hpp"
#include "pcie_vec.hpp"
#include <cuda.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(AXON_WITH_CUDA_BATCH_COPY) && CUDA_VERSION >= 12080
#define AXON_PCIE_BATCH 1
#endif

namespace axon::pcie {
namespace {
using detail::pcie::Store;
using Clock = std::chrono::steady_clock;
constexpr std::size_t page = 65536;
constexpr std::size_t competing = 256 << 10;
std::uint64_t elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}
void check(CUresult r, const char* step) {
    if (r == CUDA_SUCCESS) return;
    const char* name{};
    cuGetErrorName(r, &name);
    throw std::runtime_error(std::string(step) + " " + (name ? name : "CUDA error"));
}
struct Current {
    explicit Current(CUcontext c) { check(cuCtxPushCurrent(c), "push"); }
    bool active{true};
    void restore() {
        CUcontext old{};
        active = false;
        check(cuCtxPopCurrent(&old), "pop");
    }
    ~Current() {
        CUcontext old{};
        if (active) cuCtxPopCurrent(&old);
    }
    Current(const Current&) = delete;
};
Store store_for(Path path) {
    switch (path) {
        case Path::avx2: return Store::avx2;
        case Path::avx512: return Store::avx512;
        case Path::movdir64b: return Store::movdir64b;
        default: return Store::library;
    }
}
} // namespace

struct Slot::State {
    CUcontext context{};
    CUdevice device{};
    CUstream stream{}, other{};
    CUevent done{};
    CUmodule module{};
    CUfunction consumer{};
    CUdeviceptr allocation{}, source{}, sink{}, scratch{}, mapped_in{}, mapped_out{};
    void* in{};
    void* out{};
    void* background{};
    std::unique_ptr<std::byte[]> staging;
    std::size_t capacity{}, valid{};
    bool poisoned{}, closed{}, cleanup_ok{true};
    Info meta;
    Traffic counts;
    detail::pcie::Gdr mapping;
#ifdef AXON_PCIE_BATCH
    decltype(&cuMemcpyBatchAsync) batch{};
#endif

    void init(Options o) {
        if (!o.capacity || o.capacity > (1u << 30))
            throw std::invalid_argument("invalid PCIe capacity");
        capacity = o.capacity;
        const auto padded = std::max(capacity, page) + page - 1;
        if (o.pinned_limit < 2 * capacity + (o.competing_copy ? competing : 0) ||
            o.device_limit < padded + capacity + (o.competing_copy ? competing : 0))
            throw std::length_error("PCIe slot budget");
        staging.reset(new std::byte[2 * capacity]{});
        check(cuInit(0), "init");
        check(cuDeviceGet(&device, o.device), "device");
        check(cuDevicePrimaryCtxRetain(&context, device), "retain");
        Current bind(context);
        check(cuDriverGetVersion(&meta.driver), "driver");
        meta.headers = CUDA_VERSION;
        check(cuDeviceGetName(meta.name, sizeof meta.name, device), "name");
        auto attr = [this](CUdevice_attribute key) {
            int value{};
            check(cuDeviceGetAttribute(&value, key, device), "attribute");
            return value;
        };
        meta.cc = 10 * attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR) +
                  attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
        if (meta.cc < 70) throw std::runtime_error("consumer requires SM70+");
        check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "stream");
        check(cuEventCreate(&done, CU_EVENT_DISABLE_TIMING), "event");
        check(cuModuleLoadData(&module, detail::pcie::vector_ptx), "consumer PTX");
        check(cuModuleGetFunction(&consumer, module, "consume"), "consumer");
        check(cuMemAlloc(&allocation, padded), "input");
        source = (allocation + page - 1) & ~(page - 1);
        check(cuMemAlloc(&sink, capacity), "result");
        if (o.competing_copy) {
            check(cuStreamCreate(&other, CU_STREAM_NON_BLOCKING), "other stream");
            check(cuMemAlloc(&scratch, competing), "other buffer");
            check(cuMemHostAlloc(&background, competing, 0), "other host");
            std::memset(background, 42, competing);
        }
        const bool can_map = attr(CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY);
        const unsigned flags = can_map ? CU_MEMHOSTALLOC_DEVICEMAP : 0;
        check(cuMemHostAlloc(&in, capacity, flags), "pin input");
        check(cuMemHostAlloc(&out, capacity, flags), "pin output");
        std::memset(in, 0, capacity);
        std::memset(out, 0, capacity);
        meta.mapped = can_map &&
            cuMemHostGetDevicePointer(&mapped_in, in, 0) == CUDA_SUCCESS &&
            cuMemHostGetDevicePointer(&mapped_out, out, 0) == CUDA_SUCCESS &&
            mapped_in && mapped_out && ((mapped_in | mapped_out | source | sink) & 15) == 0;
#ifdef AXON_PCIE_BATCH
        if (o.batch && meta.mapped && attr(CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING)) {
            void* entry{};
            constexpr int abi = CUDA_VERSION >= 13000 ? 13000 : 12080;
            if (meta.driver >= abi &&
                cuGetProcAddress("cuMemcpyBatchAsync", &entry, abi, 0, nullptr) == CUDA_SUCCESS && entry)
                batch = reinterpret_cast<decltype(batch)>(entry);
            meta.batch = batch != nullptr;
        }
#endif
        meta.avx2 = detail::pcie::supported(Store::avx2);
        meta.avx512 = detail::pcie::supported(Store::avx512);
        meta.movdir64b = detail::pcie::supported(Store::movdir64b);
        meta.gdr = "bar_budget_disabled";
        if (o.bar_limit >= page) {
            auto start = Clock::now();
#ifdef AXON_WITH_GDRCOPY
            unsigned sync = 1;
            if (attr(CU_DEVICE_ATTRIBUTE_INTEGRATED)) meta.gdr = "integrated";
            else if (cuPointerSetAttribute(&sync, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, allocation) != CUDA_SUCCESS)
                meta.gdr = "sync_memops_unavailable";
            else
#endif
            {
                // Only the first page is mapped. The rest always uses DMA.
                meta.gdr_ready = mapping.prepare(source, page, o.bar_limit);
                meta.gdr = mapping.reason();
                if (!meta.gdr_ready && !mapping.close())
                    throw std::runtime_error("GDR preparation cleanup failed");
            }
            meta.gdr_setup_ns = elapsed(start);
        }
        bind.restore();
    }

    void require(std::size_t n) const {
        if (poisoned || closed) throw std::logic_error("inactive PCIe slot");
        if (!n || n > capacity) throw std::length_error("PCIe message size");
    }

    void copy(bool upload, bool use_batch, std::size_t n) {
#ifdef AXON_PCIE_BATCH
        if (use_batch) {
            // Four independent, disjoint contiguous spans in one stream.
            CUdeviceptr dst[4], src[4];
            std::size_t sizes[4], idx = 0, parts = std::min<std::size_t>(n, 4);
            CUmemcpyAttributes attrs{};
            attrs.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
            for (std::size_t i = 0; i < parts; ++i) {
                auto offset = n * i / parts;
                src[i] = (upload ? mapped_in : sink) + offset;
                dst[i] = (upload ? source : mapped_out) + offset;
                sizes[i] = n * (i+1) / parts - offset;
            }
#if CUDA_VERSION >= 13000
            check(batch(dst, src, sizes, parts, &attrs, &idx, 1, stream), "batch");
#else
            std::size_t failed{};
            check(batch(dst, src, sizes, parts, &attrs, &idx, 1, &failed, stream), "batch");
#endif
            return;
        }
#else
        (void)use_batch;
#endif
        if (upload) check(cuMemcpyHtoDAsync(source, in, n, stream), "H2D");
        else check(cuMemcpyDtoHAsync(out, sink, n, stream), "D2H");
    }

    void consume(CUdeviceptr dst, CUdeviceptr src, unsigned n) {
        void* args[]{&dst, &src, &n};
        check(cuLaunchKernel(consumer, (n+2047)/2048, 1, 1, 128, 1, 1, 0, stream, args, nullptr),
              "consume");
    }

    template<bool custom = false>
    Sample run(Direction dir, Path path, std::size_t n, DeviceStep step = {}) {
        require(n);
        if (dir < Direction::h2d || dir > Direction::ping || path < Path::staged || path > Path::movdir64b)
            throw std::invalid_argument("PCIe request");
        if (dir == Direction::d2h && n > valid)
            throw std::length_error("device result not initialized");
        Current bind(context);
        poisoned = true;
        if (other) check(cuMemcpyHtoDAsync(scratch, background, competing, other), "other copy");
        auto start = Clock::now();
        auto actual = path;
        const bool upload = dir != Direction::d2h, download = dir != Direction::h2d;
        if ((path == Path::mapped && !meta.mapped) || (path == Path::batch && !meta.batch))
            actual = Path::pinned;
        if (path >= Path::gdr) {
            const int result = upload ? mapping.write(store_for(path), in, n) : 0;
            if (result < 0) throw std::runtime_error("GDR write failed");
            if (result == 0) actual = Path::pinned;
        }
        auto launch = [&](CUdeviceptr dst, CUdeviceptr src) {
            if constexpr (custom) step.enqueue(step.user, stream, dst, src, n);
            else consume(dst, src, n);
        };
        if (actual == Path::mapped) {
            launch(download ? mapped_out : sink, upload ? mapped_in : sink);
        } else {
            if (upload) {
                if (actual == Path::staged) std::memcpy(in, staging.get(), n);
                if (actual < Path::gdr) copy(true, actual == Path::batch, n);
                launch(sink, source);
            }
            if (download) copy(false, actual == Path::batch, n);
        }
        check(cuEventRecord(done, stream), "record");
        const auto submitted = elapsed(start);
        check(cuEventSynchronize(done), "completion");
        if (download && actual == Path::staged) std::memcpy(staging.get() + capacity, out, n);
        const auto completed = elapsed(start);
        if (other) check(cuStreamSynchronize(other), "other completion");
        bind.restore();
        if (upload) valid = dir == Direction::ping && actual == Path::mapped ? 0 : n;
        const auto bytes = (unsigned(upload) + unsigned(download)) * n;
        counts.h2d_bytes += upload ? n : 0;
        counts.d2h_bytes += download ? n : 0;
        counts.host_bytes += actual == Path::staged ? bytes : 0;
        counts.mapped_bytes += actual == Path::mapped ? bytes : 0;
        counts.gdr_bytes += actual >= Path::gdr ? n : 0;
        counts.fallbacks += actual != path;
        poisoned = false;
        return {actual, submitted, completed};
    }

    void auxiliary(bool seed, std::size_t n) {
        require(n);
        if (!seed && n > valid) throw std::length_error("device result not initialized");
        Current bind(context);
        poisoned = true;
        if (seed) check(cuMemcpyHtoDAsync(sink, in, n, stream), "seed");
        else check(cuMemcpyDtoHAsync(out, sink, n, stream), "inspect");
        check(cuStreamSynchronize(stream), "auxiliary completion");
        bind.restore();
        if (seed) valid = n;
        poisoned = false;
    }

    bool release() noexcept {
        if (closed) return cleanup_ok;
        poisoned = true;
        if (!context) return true;
        if (cuCtxPushCurrent(context) != CUDA_SUCCESS) return false;
        closed = true;
        auto release_one = [this](CUresult result) {
            if (result != CUDA_SUCCESS) cleanup_ok = false;
        };
        if (stream) release_one(cuStreamSynchronize(stream));
        if (other) release_one(cuStreamSynchronize(other));
        if (!mapping.close()) cleanup_ok = false;
        if (in) release_one(cuMemFreeHost(in));
        if (out) release_one(cuMemFreeHost(out));
        if (background) release_one(cuMemFreeHost(background));
        if (scratch) release_one(cuMemFree(scratch));
        if (sink) release_one(cuMemFree(sink));
        if (allocation) release_one(cuMemFree(allocation));
        if (done) release_one(cuEventDestroy(done));
        if (other) release_one(cuStreamDestroy(other));
        if (stream) release_one(cuStreamDestroy(stream));
        if (module) release_one(cuModuleUnload(module));
        CUcontext popped{};
        release_one(cuCtxPopCurrent(&popped));
        release_one(cuDevicePrimaryCtxRelease(device));
        return cleanup_ok;
    }
    ~State() { release(); }
};

Slot::Slot(Options o) : s_(std::make_unique<State>()) { s_->init(o); }
Slot::~Slot() = default;
const Info& Slot::info() const noexcept { return s_->meta; }
const Traffic& Slot::traffic() const noexcept { return s_->counts; }
std::span<std::byte> Slot::input(Path path) {
    s_->require(1);
    return {path == Path::staged ? s_->staging.get() : static_cast<std::byte*>(s_->in), s_->capacity};
}
std::span<const std::byte> Slot::output(Path path) const {
    s_->require(1);
    return {path == Path::staged ? s_->staging.get()+s_->capacity :
                                   static_cast<const std::byte*>(s_->out), s_->capacity};
}
void Slot::seed_device(std::size_t n) { s_->auxiliary(true, n); }
void Slot::inspect_result(std::size_t n) { s_->auxiliary(false, n); }
Sample Slot::execute(Direction dir, Path route, std::size_t n) { return s_->run(dir, route, n); }
Sample Slot::apply(Direction dir, Path path, std::size_t n, DeviceStep step) {
    if (!step.enqueue || dir == Direction::d2h) throw std::invalid_argument("PCIe consumer");
    return s_->run<true>(dir, path, n, step);
}
void Slot::close() {
    if (!s_->release()) throw std::runtime_error("PCIe cleanup failed");
}
} // namespace axon::pcie
