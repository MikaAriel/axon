#include <axon/array.hpp>
#include "array_batch.hpp"
#include "array_exchange.hpp"
#include "array_region.hpp"
#include "packed_shape.hpp"
#include <axon/abi/operators.h>
#include "array_selection.hpp"
#include "numeric_reuse.hpp"
#include "numeric_calibration.hpp"
#include <cfenv>
#include "cuda_engine.hpp"
#include "numeric_validation.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <climits>
#include <chrono>
#include <cmath>
#include <map>
#include <cstring>
#include <mutex>
#include <sched.h>
#include <sstream>
#include <unistd.h>

namespace axon {
namespace {
using Desc = ArrayDescriptor;
using Budget = std::shared_ptr<memory::MemoryBudget>;
using detail::Transfer;
void require(bool condition, const char* message, int status = AXON_BAD_LAYOUT) {
    if (!condition) throw NumericError(status, message);
}
std::size_t element(const Desc& d) {
    return (d.precision / 8) * (1 + d.complex_data);
}
std::size_t extent(const Desc& d) {
    require((d.precision == 32 || d.precision == 64) && d.complex_data <= 1 &&
            d.device >= -1 && d.writable <= 1 && d.rows && d.columns && d.stride >= d.columns,
            "invalid array descriptor");
    auto limit = PTRDIFF_MAX / element(d);
    require(d.columns <= limit && d.rows - 1 <= (limit - d.columns) / d.stride &&
            d.stride <= limit, "array size overflow", AXON_OVERFLOW);
    return ((d.rows - 1) * d.stride + d.columns) * element(d);
}
std::size_t rounded(std::size_t bytes, std::size_t alignment) {
    require(bytes && bytes <= PTRDIFF_MAX - alignment, "allocation overflow", AXON_OVERFLOW);
    return (bytes + alignment - 1) / alignment * alignment;
}
bool same_shape(const Desc& a, const Desc& b) {
    return a.rows == b.rows && a.columns == b.columns &&
           a.precision == b.precision && a.complex_data == b.complex_data;
}
bool overlap(const Desc& a, const Desc& b) {
    if (!a.data || !b.data || a.device != b.device) return false;
    auto x = reinterpret_cast<std::uintptr_t>(a.data), y = reinterpret_cast<std::uintptr_t>(b.data);
    return x < y + b.bytes && y < x + a.bytes;
}
struct Traffic {
    std::atomic<std::uint64_t> h2d{}, d2h{}, d2d{}, host{}, mapped{}, calls{};
    void report(std::ostream& s) const {
        s << "\"h2d_bytes\":" << h2d << ",\"d2h_bytes\":" << d2h << ",\"d2d_bytes\":" << d2d
          << ",\"host_copy_bytes\":" << host << ",\"mapped_bytes\":" << mapped << ",\"calls\":" << calls;
    }
};
struct Allocation {
    Budget region;
    memory::Reservation physical, quota;
    std::shared_ptr<detail::CudaEngine> engine;
    std::shared_ptr<void> data;
};
} // namespace

namespace detail {
struct Comparison {
    int device = -1, ordinal = -1;
    unsigned rounds{};
    std::uint64_t revision{}, calls{};
    std::uint64_t calibration_ns{};
    const char* action = "none";
    std::optional<TuningDecision> cost;
    // A scratch-free GEMM plan only holds the immutable kernel selection.
    // Never share FFT descriptors or mutable packing buffers across bindings.
    std::optional<NumericPlan> product;
    std::shared_ptr<const std::vector<NumericFileStamp>> dependencies;
    bool current() const {
        return !dependencies || std::ranges::all_of(*dependencies, &NumericFileStamp::current);
    }
    Comparison reused() const {
        auto copy = *this;
        copy.calibration_ns = 0;
        copy.validation_ns = 0;
        copy.action = "reused";
        return copy;
    }
    DeviceTiming cpu, gpu, validation_cpu, validation_gpu;
    int previous=-2, proposed=-2, validation_device=-2;
    std::uint64_t validation_ns{};
    std::shared_ptr<DeviceFeedback> feedback;
    DeviceFeedback::Clock::time_point last_attempt{};
    bool due() const noexcept {
        if (!feedback) return false;
        const auto now = DeviceFeedback::Clock::now();
        return now - last_attempt >= std::chrono::seconds(1) && feedback->due(now);
    }
};
struct ArrayState {
    Runtime runtime;
    ArrayOptions config;
    Budget host, pinned, device;
    bool strict;
    bool realtime{};
    std::shared_ptr<RuntimeResources> resources;
    std::mutex tuning, comparing;
#ifdef AXON_HAS_CUDA_OPS
    Allocation blas_workspace;
#endif
    std::map<std::string, Comparison> choices;
    std::shared_ptr<CudaEngine> engine;
    int ordinal = -1;
    mutable std::mutex init, lane[2];
    Traffic traffic;
    ArrayState(const Runtime& r, ArrayOptions c, bool required)
        : runtime(r), config(c), host(r.managed_budget()), strict(required) {}
    CudaEngine& cuda(int id, bool pin = false) {
        require(!strict, "required pool excludes CUDA providers", AXON_NUMERIC_UNAVAILABLE);
        std::lock_guard lock(init);
        if (pin && config.device == -2) id = engine ? ordinal : 0;
        require(id >= 0 && (config.device == -2 || config.device == id), "CUDA device mismatch");
        if (!engine) {
#ifdef AXON_HAS_CUDA
            if (resources) device=resources->region(id,config.device_bytes);
            engine = make_cuda_engine({id, config.latency_sms, config.chunk_bytes,
                                       config.latency_polls, config.bulk_polls,
                                       config.chunks_per_wait, config.mapped_io, config.optimization_flags & 12u});
            ordinal = id;
#else
            throw NumericError(AXON_NUMERIC_UNAVAILABLE, "CUDA backend not built");
#endif
        }
        require(id == ordinal, "mixed CUDA devices require separate contexts");
        return *engine;
    }

    Allocation allocate(std::size_t bytes, bool pin) {
        Allocation a;
        if (!bytes) return a;
        a.engine = engine;
        a.region = pin ? pinned : device;
        const auto charge = pin ? rounded(bytes, std::max<long>(4096, sysconf(_SC_PAGESIZE))) : bytes;
        if (pin && host) a.physical = host->reserve(charge);
        a.quota = a.region->reserve(charge);
        a.data = engine->allocate(charge, pin);
        return a;
    }
};
struct ArrayStorage {
    std::shared_ptr<ArrayState> state;
    std::optional<memory::Buffer> buffer;
    Allocation gpu;
    std::shared_ptr<void> owner;
    std::size_t full_bytes{};
    bool pinned = false, immutable = false;
    std::atomic<int> access{};
    std::atomic<std::uint64_t> generation{};
    // Protected by the existing storage lease. A row write advances the
    // shared generation but does not publish a complete model input.
    bool full_generation{};
    std::atomic<bool> valid{true};
    // An in-flight DMA that could not be drained forbids even a whole
    // allocation overwrite. This state is permanent for the allocation.
    std::atomic<bool> quarantined{};
    explicit ArrayStorage(std::shared_ptr<ArrayState> s) : state(std::move(s)) {}
    void publish(bool whole=true) noexcept {
        full_generation=whole;
        generation.fetch_add(1);
        valid=true;
    }
};
} // namespace detail

namespace {
// The same storage can be read repeatedly. A writer owns it exclusively even
// across slices. Independently borrowed foreign aliases remain caller-owned.
struct Access {
    detail::ArrayStorage* p;
    bool writer, whole;
    Access(detail::ArrayStorage* block, bool write, std::size_t bytes=0)
        : p(block), writer(write), whole(block && write && bytes==block->full_bytes) {
        if (!p) return;
        int n = p->access.load(std::memory_order_relaxed);
        do {
            require(n >= 0 && n < INT_MAX && (!write || n == 0), "array in use", AXON_NUMERIC_BUSY);
        } while (!p->access.compare_exchange_weak(n, write ? -1 : n + 1, std::memory_order_acquire));
        if (p->quarantined || (!p->valid && (!write || bytes != p->full_bytes))) {
            p->access.fetch_add(writer ? 1 : -1, std::memory_order_release);
            throw NumericError(AXON_BAD_LAYOUT, "discard invalid output");
        }
    }
    ~Access() {
        if (p) p->access.fetch_add(writer ? 1 : -1, std::memory_order_release);
    }
    void publish() { p->publish(whole); }
};
int device_for(const detail::ArrayState& s, const Desc& a, const Desc& b = {}, const Desc& y = {}) {
    int id = s.config.device;
    for (const auto& v : {a,b,y}) if (v.data && v.device >= 0) {
        if (id == -2) id = v.device;
        require(id == v.device, "device mismatch");
    }
    return id == -2 ? -1 : id;
}
void move_rows(void* dst, std::size_t dst_stride, const void* src, std::size_t src_stride,
               const Desc& d, detail::CudaEngine* engine, Transfer kind, bool bulk,
               Traffic& total, Traffic* plan = nullptr) {
    auto width = element(d) * d.columns;
    auto count = d.rows;
    if (dst_stride == d.columns && src_stride == d.columns) {
        width *= count;
        count = 1;
    }
    for (std::size_t row = 0; row < count; ++row) {
        auto* to = static_cast<std::byte*>(dst) + row * dst_stride * element(d);
        auto* from = static_cast<const std::byte*>(src) + row * src_stride * element(d);
        if (engine) engine->copy(to, from, width, kind, bulk);
        else std::memcpy(to, from, width);
    }
    auto record = [&](Traffic& t) {
        auto& field = !engine ? t.host : kind == Transfer::h2d ? t.h2d :
                      kind == Transfer::d2h ? t.d2h : t.d2d;
        field.fetch_add(width * count, std::memory_order_relaxed);
    };
    record(total);
    if (plan) record(*plan);
}
} // namespace

ArrayContext Runtime::arrays(const ArrayOptions& config) const { return ArrayContext(*this, config); }
ArrayContext Runtime::arrays() const { return arrays({}); }
int ArrayContext::preferred_device() const noexcept { return state_->config.device; }
ArrayGraphMode ArrayContext::graph_mode() const noexcept { return state_->config.graph_mode; }
Budget ArrayContext::managed_budget() const { return state_->host; }
ArrayContext::ArrayContext(const Runtime& rt, ArrayOptions config) {
    (void)rt.plan();
    require(config.device >= -2 && (!config.latency_sms || config.device >= 0),
            "green contexts require a specific CUDA device");
    require(!(config.optimization_flags & ~(detail::row_mask | 12u)) &&
            std::popcount(config.optimization_flags & detail::pool_mask) <= 1 &&
            config.latency_polls >= -1 && config.latency_polls <= 256 &&
            config.bulk_polls >= -1 && config.bulk_polls <= 256 &&
            config.chunks_per_wait && config.chunks_per_wait <= 64 &&
            (config.chunk_bytes || config.chunks_per_wait == 1) &&
            (config.graph_mode == ArrayGraphMode::staged || config.graph_mode == ArrayGraphMode::chained ||
             config.graph_mode == ArrayGraphMode::replay), "invalid array CUDA execution options");
    state_ = std::allocate_shared<detail::ArrayState>(memory::BudgetAllocator<detail::ArrayState>{rt.managed_budget()},
        rt, config, rt.options_.pool_policy == PoolPolicy::required);
    auto region = [&](int device, std::size_t limit) {
        if (rt.options_.resources) return rt.options_.resources->region(device, limit);
        return std::make_shared<memory::MemoryBudget>(limit);
    };
    state_->resources = rt.options_.resources;
    state_->realtime = rt.options_.realtime.has_value();
    state_->pinned = config.device == -1 ? std::make_shared<memory::MemoryBudget>(0) :
                     region(-1, config.pinned_bytes);
    state_->device = std::make_shared<memory::MemoryBudget>(config.device_bytes);
    if (config.device >= 0) state_->cuda(config.device);
}

Array::Array(std::shared_ptr<detail::ArrayStorage> storage, Desc d) : storage_(std::move(storage)), desc_(d) {}
bool ArrayContext::owns(const Array& a) const noexcept {
    return a.storage_ && a.storage_->state==state_;
}
ArrayRead::ArrayRead(const std::shared_ptr<detail::ArrayStorage>& p,const ArrayDescriptor& d,int& status) {
    status=AXON_BAD_LAYOUT;
    if (!p) return;
    int n=p->access.load(std::memory_order_relaxed);
    do {
        if (n<0 || n==INT_MAX) {
            status=AXON_NUMERIC_BUSY;
            return;
        }
    } while (!p->access.compare_exchange_weak(n,n+1,std::memory_order_acquire));
    if (!p->valid || p->quarantined) {
        p->access.fetch_sub(1,std::memory_order_release);
        return;
    }
    storage_=p;
    status=AXON_OK;
    if (d.device<0) bytes_={static_cast<const std::byte*>(d.data),std::size_t(d.bytes)};
}
ArrayRead::~ArrayRead() {
    if (storage_) storage_->access.fetch_sub(1,std::memory_order_release);
}
ArrayRead& ArrayRead::operator=(ArrayRead&& other) noexcept {
    storage_.swap(other.storage_);
    std::swap(bytes_,other.bytes_);
    return *this;
}
ArrayRead Array::try_read(int& status) const { return ArrayRead(storage_,desc_,status); }
ArrayRead Array::try_read() const {
    int status;
    return try_read(status);
}
ArrayWrite::ArrayWrite(const std::shared_ptr<detail::ArrayStorage>& p,const Desc& d,int& status) noexcept {
    status=AXON_BAD_LAYOUT;
    if (!p || !d.writable || p->immutable || d.bytes!=p->full_bytes) return;
    int idle=0;
    if (!p->access.compare_exchange_strong(idle,-1,std::memory_order_acquire)) {
        status=AXON_NUMERIC_BUSY;
        return;
    }
    if (p->quarantined) {
        p->access.store(0,std::memory_order_release);
        return;
    }
    storage_=p;
    data_=d.data;
    status=AXON_OK;
}
void ArrayWrite::finish(bool success) noexcept {
    if (!storage_) return;
    if (success) storage_->publish();
    else storage_->valid=false;
    storage_->access.store(0,std::memory_order_release);
    storage_.reset();
}
void ArrayWrite::cancel_unwritten() noexcept {
    if (storage_) storage_->access.store(0,std::memory_order_release);
    storage_.reset();
}
ArrayWrite::~ArrayWrite() { finish(false); }
ArrayWrite& ArrayWrite::operator=(ArrayWrite&& other) noexcept {
    if (this!=&other) {
        finish(false);
        storage_=std::move(other.storage_);
        data_=other.data_;
    }
    return *this;
}
ArrayWrite Array::try_write(int& status) noexcept { return ArrayWrite(storage_,desc_,status); }
bool Array::pinned() const noexcept { return storage_ && storage_->pinned; }
bool Array::immutable() const noexcept { return storage_ && storage_->immutable; }
std::uint64_t Array::generation() const noexcept { return storage_ ? storage_->generation.load() : 0; }
std::span<const std::byte> Array::try_host_view() const & noexcept {
    if (!storage_ || desc_.device >= 0 || storage_->access < 0 || !storage_->valid ||
        storage_->quarantined) return {};
    return {static_cast<const std::byte*>(desc_.data), static_cast<std::size_t>(desc_.bytes)};
}
Array Array::rows(std::size_t first, std::size_t count) const {
    auto d = desc_;
    require(count && first < d.rows && count <= d.rows - first, "row slice out of range");
    d.data = static_cast<std::byte*>(d.data) + first * d.stride * element(d);
    d.rows = count;
    d.bytes = extent(d);
    return Array(storage_, d);
}

Array ArrayContext::borrow(Desc d, std::shared_ptr<void> owner) const {
    const auto n = extent(d);
    const auto address = reinterpret_cast<std::uintptr_t>(d.data);
    require(d.data && d.bytes >= n && address <= UINTPTR_MAX - n &&
            address % (d.device >= 0 ? element(d) : d.precision / 8) == 0,
            "invalid array extent or alignment");
    if (d.device >= 0)
        require(state_->cuda(d.device).owns(d.data, n), "foreign CUDA memory or invalid range");
    d.bytes = n;
    auto p = std::allocate_shared<detail::ArrayStorage>(memory::BudgetAllocator<detail::ArrayStorage>{state_->host},state_);
    p->full_bytes = d.bytes;
    p->owner = std::move(owner);
    return Array(std::move(p), d);
}

Array ArrayContext::empty(Desc d, bool pin) const {
    d.writable = 1;
    require(d.columns == d.stride && (!pin || d.device == -1), "expected packed output");
    d.bytes = extent(d);
    auto p = std::allocate_shared<detail::ArrayStorage>(memory::BudgetAllocator<detail::ArrayStorage>{state_->host},state_);
    p->full_bytes = d.bytes;
    if (d.device >= 0 || pin) {
        state_->cuda(pin ? state_->config.device : d.device, pin);
        p->gpu = state_->allocate(d.bytes, pin);
        d.data = p->gpu.data.get();
        p->pinned = pin;
    } else {
        memory::Pool pool({{rounded(d.bytes, memory::block_alignment), 1, 1}}, state_->host);
        p->buffer = std::move(pool.try_acquire(d.bytes)).value();
        d.data = p->buffer->bytes().data();
    }
    return Array(std::move(p), d);
}

Array ArrayContext::device_zeros(Desc d) const {
    require(d.device >= 0, "device allocation required");
    auto result = empty(d);
    // CudaEngine::allocate synchronizes the zero-fill before returning.
    // Publish only this fresh allocation. empty() keeps its unwritten state.
    result.storage_->publish();
    return result;
}

void ArrayContext::copy(const Array& src, Array& dst) const {
    const auto& a = src.desc_;
    const auto& y = dst.desc_;
    require(src && dst && src.storage_->state == state_ && dst.storage_->state == state_ &&
            same_shape(a,y) && y.writable && !dst.immutable(), "incompatible array copy");
    require(!state_->config.copy_never, "copy policy forbids materialization");
    require(!overlap(a,y), "copy overlaps output", AXON_ALIAS);
    Access read(src.storage_.get(),false), write(dst.storage_.get(),true,y.bytes);
    auto& t = state_->traffic;
    if (a.device < 0 && y.device < 0) {
        move_rows(y.data,y.stride,a.data,a.stride,a,nullptr,Transfer::h2d,false,t);
    } else {
        auto& gpu = state_->cuda(std::max(a.device, y.device));
        const bool pack = a.device < 0 && !src.pinned();
        const bool unpack = y.device < 0 && !dst.pinned();
        auto scratch = state_->allocate((pack || unpack) ? a.rows*a.columns*element(a) : 0, true);
        auto* tmp = scratch.data.get();
        std::lock_guard guard(state_->lane[0]);
        if (pack) move_rows(tmp,a.columns,a.data,a.stride,a,nullptr,Transfer::h2d,false,t);
        auto kind = a.device < 0 ? Transfer::h2d : y.device < 0 ? Transfer::d2h : Transfer::d2d;
        try {
            move_rows(unpack ? tmp : y.data, unpack ? y.columns : y.stride,
                      pack ? tmp : a.data, pack ? a.columns : a.stride, a,&gpu,kind,false,t);
            gpu.synchronize(false);
        } catch (...) {
            dst.storage_->valid = false;
            gpu.synchronize(false);
            throw;
        }
        if (unpack) move_rows(y.data,y.stride,tmp,a.columns,a,nullptr,Transfer::d2h,false,t);
    }
    write.publish();
}
#include "array_operators.inc"
void ArrayContext::to_host(const Array& src, Array& out) const {
    require(out.desc_.device < 0, "host result required");
    copy(src, out);
}
Array ArrayContext::constant(const Array& a) const {
    require(a && a.storage_->state == state_, "foreign array");
    if (a.immutable()) return a;
    require(!state_->config.copy_never, "snapshot requires a copy");
    auto d = a.desc_;
    d.device = device_for(*state_, d);
    d.stride = d.columns;
    auto result = empty(d);
    copy(a,result);
    result.desc_.writable = 0;
    result.storage_->immutable = true;
    return result;
}
std::shared_ptr<detail::CudaEngine> detail::ArrayBatch::isolated_engine(
        const Runtime& runtime, int device, bool mapped) {
    if (device < 0) throw std::invalid_argument("explicit CUDA ordinal required");
    auto context = runtime.arrays({.device=device, .mapped_io=mapped});
    return context.state_->engine;
}

std::uintptr_t ArrayContext::stream(int device, bool bulk) const {
    return state_->cuda(device).stream(bulk);
}
std::string ArrayContext::diagnostics() const {
    std::lock_guard guard(state_->init);
    auto pin = state_->pinned->stats(), dev = state_->device->stats();
    std::ostringstream s;
    s << "{";
    state_->traffic.report(s);
    s << ",\"pinned_reserved_bytes\":" << pin.reserved_bytes << ",\"device_reserved_bytes\":" << dev.reserved_bytes
      << ",\"pinned_peak_bytes\":" << pin.peak_bytes << ",\"device_peak_bytes\":" << dev.peak_bytes
      << ",\"cuda\":" << (state_->engine ? state_->engine->diagnostics() : "null") << "}";
    return s.str();
}

namespace detail {
struct ArrayOperation {
    Comparison choice;
    struct Slot {
        Allocation dev[3], stage[3], workspace;
        // Aliasing weak pointers identify an AXON constant and its row slice.
        // Mutable or foreign arrays must be uploaded on every invocation.
        std::weak_ptr<void> uploaded[2];
        std::unique_ptr<CudaKernel> kernel;
        unsigned mapped{}; // effective mask for this binding, also used on replay
    };
    std::shared_ptr<ArrayState> state;
    NumericOptions spec;
    int device;
    bool bulk;
    Desc layout[3];
    bool pinned[3];
    unsigned mapped_mask{};
    std::optional<NumericPlan> cpu;
    std::vector<Slot,memory::BudgetAllocator<Slot>> slots;
    std::atomic<std::uint64_t> free{};
    std::size_t workspace{};
    Traffic traffic;
    std::atomic<std::uint64_t> reused_h2d{};

    void check(const Array& a, const Array& b, const Array& out) const {
        const Array* all[]{&a,&b,&out};
        for (unsigned i=0;i<3;++i) {
            const auto& v = *all[i];
            if (!v && !layout[i].rows) continue;
            require(v && v.storage_->state == state && same_shape(v.desc_,layout[i]) &&
                v.desc_.device == layout[i].device && v.desc_.stride == layout[i].stride &&
                (device < 0 || v.pinned() == pinned[i]), "array plan layout or context mismatch");
            if (v.desc_.device >= 0 && spec.op != AXON_NUMERIC_MATMUL)
                require(reinterpret_cast<uintptr_t>(v.desc_.data) % (spec.precision/4) == 0,
                        "cuFFT requires complex-aligned device arrays");
        }
        require(out && out.desc_.writable && !out.immutable(), "read-only output");
        require(!overlap(a.desc_,out.desc_) && !overlap(b.desc_,out.desc_), "output overlaps input", AXON_ALIAS);
    }

    ArrayOperation(std::shared_ptr<ArrayState> s, NumericOptions options, const Array& a,
                   const Array& b, const Array& out, bool background, Comparison selected = {},
                   const Runtime* calibration_runtime = nullptr,
                   NumericSelection* selection = nullptr, std::uint64_t expected = 0,
                   unsigned flags = ~0u, bool defer_workspace = false)
        : choice(selected), state(std::move(s)), spec(options),
          device(choice.device >= 0 ? choice.device : device_for(*state,a.desc_,b.desc_,out.desc_)),
          bulk(background), layout{a.desc_,b.desc_,out.desc_}, pinned{a.pinned(),b.pinned(),out.pinned()},
          slots(memory::BudgetAllocator<Slot>{state->host}) {
        auto& o = spec;
        require(o.struct_size == sizeof(o) && o.abi_version == 1, "bad array plan ABI", AXON_BAD_ABI);
        require(a && out && !o.inplace && !o.twiddles && !o.twiddle_count &&
                o.op >= AXON_NUMERIC_MATMUL && o.op <= AXON_NUMERIC_IRFFT &&
                o.slots <= 64 && o.vendor_threads && (o.precision == 32 || o.precision == 64),
                "invalid array options");
        check(a,b,out);
        const auto& x = layout[0];
        const auto& y = layout[1];
        const auto& z = layout[2];
        auto shape = [&](const Desc& d, std::uint64_t rows, std::uint64_t cols, bool complex) {
            require(d.rows == rows && d.columns == cols && d.precision == o.precision &&
                    d.complex_data == complex, "array shape or precision mismatch");
        };
        require(z.columns == z.stride, "packed output required");
        if (o.op == AXON_NUMERIC_MATMUL) {
            require(bool(b), "missing matrix operand");
            shape(x,o.m,o.k,false); shape(y,o.k,o.n,false); shape(z,o.m,o.n,false);
            require((!o.lda || o.lda == x.stride) && (!o.ldb || o.ldb == y.stride), "stride mismatch");
            o.lda=x.stride; o.ldb=y.stride;
        } else {
            require(!b && !o.m && !o.k && !o.lda && !o.ldb && x.stride == 1 &&
                    std::has_single_bit(o.n), "invalid FFT layout");
            shape(x, o.op == AXON_NUMERIC_IRFFT ? o.n/2+1 : o.n, 1, o.op != AXON_NUMERIC_RFFT);
            shape(z, o.op == AXON_NUMERIC_RFFT ? o.n/2+1 : o.n, 1, o.op != AXON_NUMERIC_IRFFT);
        }
        if (!o.slots) o.slots=1;
        if (device < 0) {
            auto mod=[](const Desc& d) { return d.data ? unsigned(reinterpret_cast<uintptr_t>(d.data)%64) : 64U; };
            const auto& rt=calibration_runtime ? *calibration_runtime : state->runtime;
            NumericAlignment offsets{mod(x),mod(y),mod(z)};
            if (choice.product) cpu = choice.product;
            else if (selection) cpu.emplace(rt.prepare_numeric(o, offsets, expected, selection));
            else cpu.emplace(rt.prepare_numeric(o, offsets));
            workspace = cpu->requirements().execution_scratch_bytes;
        } else {
            require(!o.provider && !o.kernel && !o.axon_only && o.vendor_threads == 1,
                    "CPU provider or kernel conflicts with CUDA", AXON_NUMERIC_UNAVAILABLE);
            require(std::max({o.m,o.k,o.n,o.lda,o.ldb}) <= INT_MAX, "CUDA dimension overflow", AXON_OVERFLOW);
            require(!state->config.copy_never || o.op != AXON_NUMERIC_IRFFT,
                    "CUDA IRFFT requires a copy to preserve its input");
            for (const auto& d : layout) if (d.data && d.device < 0)
                require(!state->config.copy_never, "copy policy forbids host transfer");
            if (o.op == AXON_NUMERIC_MATMUL) {
                if (x.device < 0) o.lda = o.k;
                if (y.device < 0) o.ldb = o.n;
            }
            auto& gpu=state->cuda(device);
            std::lock_guard guard(state->lane[bulk]);
            slots.resize(o.slots);
            for (auto& slot : slots) {
                for (unsigned i=0;i<3;++i) {
                    const auto& d=layout[i];
                    if (!d.data || d.device>=0) continue;
                    // Mapped addresses are only granted to packed AXON-owned,
                    // pinned operands. IRFFT preserves its input via D2D.
                    if (gpu.mapped_io() && pinned[i] && d.stride==d.columns &&
                        !(i==0 && o.op==AXON_NUMERIC_IRFFT)) {
                        mapped_mask |= 1u << i;
                        // A real row view can become misaligned on rebind.
                        // Keep a preallocated staging buffer for that case.
                        if (o.op==AXON_NUMERIC_MATMUL || d.complex_data) continue;
                    }
                    const auto n=d.rows*d.columns*element(d);
                    slot.dev[i]=state->allocate(n,false);
                    if (!pinned[i]) slot.stage[i]=state->allocate(n,true);
                }
                slot.kernel=gpu.prepare(o,bulk,flags);
                workspace=slot.kernel->workspace_bytes();
                if (!defer_workspace) slot.workspace=state->allocate(workspace,false);
            }
        }
        // The examples are used for layout only. Never retain user pointers.
        for (auto& d : layout) d.data = nullptr;
        free.store(~std::uint64_t{} >> (64-o.slots));
    }

    // Caller owns the lane and this slot until complete_gpu. During capture
    // only packed, AXON-owned pinned endpoints and device buffers are used.
    void enqueue_gpu(Slot& slot, const Array& a, const Array& b, Array& out, bool recording=false) {
        const Desc args[]{a.desc_,b.desc_,out.desc_};
        const Array* inputs[]{&a,&b};
        void* data[3]{};
        auto& gpu = *state->engine;
        auto& t = state->traffic;
        slot.mapped=mapped_mask;
        for (unsigned i=0;i<3;++i) {
            const auto& d=args[i];
            data[i]=d.data;
            if (!d.data || d.device >= 0) continue;
            if (slot.mapped & (1u<<i)) {
                if (spec.op==AXON_NUMERIC_MATMUL ||
                    reinterpret_cast<uintptr_t>(d.data) % (spec.precision/4) == 0) continue;
                slot.mapped &= ~(1u<<i);
            }
            data[i]=slot.dev[i].data.get();
            if (i == 2) continue;
            if (recording) {
                gpu.copy(data[i],d.data,d.bytes,Transfer::h2d,bulk);
                continue;
            }
            if (inputs[i]->immutable() && slot.uploaded[i].lock().get() == d.data) {
                reused_h2d += d.rows*d.columns*element(d);
                continue;
            }
            // Invalidate before the first write, including failed transfers.
            slot.uploaded[i].reset();
            auto* p = slot.stage[i].data.get();
            if (p) move_rows(p,d.columns,d.data,d.stride,d,nullptr,Transfer::h2d,false,t,&traffic);
            move_rows(data[i],d.columns,p ? p : d.data,p ? d.columns : d.stride,d,&gpu,
                      Transfer::h2d,bulk,t,&traffic);
        }
        slot.kernel->execute(data[0],data[1],data[2],slot.workspace.data.get(),slot.mapped);
        const auto& z=args[2];
        if (z.device < 0 && !(slot.mapped & 4)) {
            auto* p=slot.stage[2].data.get();
            if (recording) gpu.copy(z.data,data[2],z.bytes,Transfer::d2h,bulk);
            else move_rows(p ? p : z.data,z.columns,data[2],z.columns,z,&gpu,Transfer::d2h,bulk,t,&traffic);
        }
    }

    void complete_gpu(Slot& slot, const Array& a, const Array& b, Array& out, bool replayed=false) {
        const Array* args[]{&a,&b,&out};
        auto& t=state->traffic;
        const auto& z=out.desc_;
        if (auto* p=slot.stage[2].data.get())
            move_rows(z.data,z.columns,p,z.columns,z,nullptr,Transfer::d2h,bulk,t,&traffic);
        if (spec.op==AXON_NUMERIC_IRFFT) {
            traffic.d2d += a.desc_.bytes;
            t.d2d += a.desc_.bytes;
        }
        for (unsigned i=0;i<3;++i) {
            const auto& v=*args[i];
            const auto& d=v.desc_;
            if (!d.data || d.device>=0) continue;
            if (slot.mapped & (1u<<i)) {
                traffic.mapped += d.bytes;
                t.mapped += d.bytes;
            } else if (replayed) {
                // Graph launches bypass move_rows. Count transfers on each
                // completed launch, never when merely recording a graph.
                (i==2 ? traffic.d2h : traffic.h2d) += d.bytes;
                (i==2 ? t.d2h : t.h2d) += d.bytes;
            } else if (i<2 && v.immutable()) {
                slot.uploaded[i] = std::shared_ptr<void>(v.storage_,d.data);
            }
        }
    }

    void run_gpu(Slot& slot, const Array& a, const Array& b, Array& out) {
        std::lock_guard guard(state->lane[bulk]);
        try {
            enqueue_gpu(slot,a,b,out);
            state->engine->synchronize(bulk);
            complete_gpu(slot,a,b,out);
        } catch (...) {
            out.storage_->valid=false;
            state->engine->synchronize(bulk);
            throw;
        }
    }

    int run(const Array& a, const Array& b, Array& out) {
        check(a,b,out);
        auto mask=free.load(std::memory_order_relaxed);
        do {
            if (!mask) return AXON_NUMERIC_BUSY;
        } while (!free.compare_exchange_weak(mask,mask&(mask-1),std::memory_order_acquire));
        struct Release {
            std::atomic<std::uint64_t>& free;
            std::uint64_t bit;
            ~Release() { free.fetch_or(bit,std::memory_order_release); }
        } release{free, mask & (~mask+1)};
        Access first(a.storage_.get(),false), second(b.storage_.get(),false),
               write(out.storage_.get(),true,out.desc_.bytes);
        if (cpu) {
            const auto r=cpu->requirements();
            auto rc=cpu->try_execute(a.desc_.data,r.a_count,b.desc_.data,r.b_count,
                                     out.desc_.data,r.output_count);
            if (!rc) return AXON_NUMERIC_BUSY;
            if (*rc) {
                out.storage_->valid=false;
                return *rc;
            }
        } else run_gpu(slots[std::countr_zero(mask)],a,b,out);
        write.publish();
        ++traffic.calls;
        ++state->traffic.calls;
        return AXON_OK;
    }
};

ArrayPlan ArrayBatch::prepare(const ArrayContext& ctx, NumericOptions o, const Array& a,
                              const Array& b, const Array& out, bool bulk) {
    require(ctx.preferred_device() >= 0, "graph workspace requires explicit CUDA");
    return ArrayPlan(std::allocate_shared<ArrayOperation>(memory::BudgetAllocator<ArrayOperation>{ctx.state_->host},
        ctx.state_,o,a,b,out,bulk,Comparison{},nullptr,nullptr,0,~0u,true));
}

std::size_t ArrayBatch::share_workspace(std::span<const ArrayPlan* const> plans) {
    require(!plans.empty(), "empty CUDA graph");
    auto& first = *plans.front()->op_;
    std::size_t peak = 0;
    for (auto* plan : plans) {
        auto& op = *plan->op_;
        require(op.state==first.state && op.bulk==first.bulk && op.device==first.device &&
                op.slots.size()==first.slots.size(), "mixed graph workspace owners");
        peak = std::max(peak, op.workspace);
    }
    if (!peak) return 0;
    // A frame exclusively owns one scratch allocation. Its kernels are
    // ordered on one stream and cannot overlap, including during replay.
    for (std::size_t i=0;i<first.slots.size();++i) {
        auto owner=std::allocate_shared<Allocation>(memory::BudgetAllocator<Allocation>{first.state->host},
                                                   first.state->allocate(peak,false));
        for (auto* plan : plans) {
            auto& op=*plan->op_;
            if (op.workspace)
                op.slots[i].workspace.data=std::shared_ptr<void>(owner,owner->data.get());
        }
    }
    return peak;
}

#include "array_transfer.inc"

int ArrayBatch::run(std::size_t frame, std::span<const Array> inputs, Array& output,
                    GraphCounts& counts, std::size_t index, const Array* source, Array* destination,
                    TiledExchange* tiled) try {
    auto& first=*calls.front().plan->op_;
    auto& state=*first.state;
    auto& gpu=*state.engine;
    const bool bulk=first.bulk;
    const auto* dynamic=(source || tiled) ? &inputs[index] : nullptr;
    if (dynamic) {
        auto owned=[&](const Array& v) {
            return v.storage_->state.get()==&state && v.desc_.stride==v.desc_.columns &&
                   bool(v.storage_->gpu.data);
        };
        require(!state.config.copy_never && !state.realtime && owned(*dynamic) && owned(output) &&
                dynamic->desc_.device==first.device && output.desc_.device==first.device &&
                dynamic->desc_.writable && !dynamic->immutable(), "invalid CUDA graph operands");
        if (source)
            require(destination && source->pinned() && owned(*source) &&
                    same_shape(source->desc_,dynamic->desc_), "invalid CUDA graph input");
        if (destination)
            require(destination->pinned() && owned(*destination) && destination->desc_.writable &&
                    !destination->immutable() && same_shape(destination->desc_,output.desc_),
                    "invalid CUDA graph output");
        if (source && destination)
            require(!overlap(source->desc_,destination->desc_), "overlapping staging arrays", AXON_ALIAS);
        if (tiled) {
            for (auto& tile : tiled->buffers.tiles)
                require(owned(tile) && tile.pinned(), "foreign CUDA transfer buffers");
        }
        for (std::size_t i=0; i<inputs.size(); ++i) {
            require(inputs[i].desc_.device==first.device, "all graph operands must be resident");
            if (i!=index) require(!overlap(dynamic->desc_,inputs[i].desc_), "changing input aliased", AXON_ALIAS);
        }
    }
    Access upload(dynamic ? dynamic->storage_.get() : nullptr,true,dynamic ? dynamic->desc_.bytes : 0);
    Access read(source ? source->storage_.get() : nullptr,false);
    Access download(destination ? destination->storage_.get() : nullptr,true,
                    destination ? destination->desc_.bytes : 0);
    Access write(output.storage_.get(),true,output.desc_.bytes);
    std::lock_guard guard(state.lane[bulk]);

    // An aliased weak reference checks both the lifetime of the allocation
    // and the offset of a row view. Never retain the user's example arrays.
    bool eligible=!bindings.empty() && !disabled && !state.realtime &&
                  !state.config.chunk_bytes && !state.config.latency_sms;
    bool stable=eligible;
    if (eligible) {
        for (std::size_t i=0;i<bindings.size();++i) {
            const auto& v=i==inputs.size() ? output : inputs[i];
            if (!v.storage_->gpu.data || (v.desc_.device<0 &&
                (!v.pinned() || v.immutable() || v.desc_.stride!=v.desc_.columns))) {
                eligible=false;
                break;
            }
            if (bindings[i].lock().get()!=v.desc_.data) stable=false;
        }
        if (!eligible || !stable) replay.reset();
    }
    auto enqueue=[&](bool recording) {
        for (const auto& call : calls) {
            auto& op=*call.plan->op_;
            op.enqueue_gpu(op.slots[frame],*call.a,*call.b,*call.out,recording);
        }
    };
    try {
        // Warm the exact operands once before attempting capture. Capture
        // failure may fall back only before any graph has been launched.
        if (eligible && stable && !replay) {
            replay=gpu.capture(bulk,[](void* arg) {
                (*static_cast<decltype(enqueue)*>(arg))(true);
            },&enqueue);
            if (replay) ++counts.captures;
            else {
                disabled=true;
                ++counts.failures;
            }
        }
        // Endpoints stay outside the captured kernel sequence. A later
        // device-only execution must never replay an old user's transfer.
        if (tiled) tiled->upload(gpu,bulk,dynamic->desc_.data);
        else if (source)
            gpu.copy(dynamic->desc_.data,source->desc_.data,source->desc_.bytes,Transfer::h2d,bulk);
        if (eligible && replay) replay->launch();
        else enqueue(false);
        if (destination) {
            gpu.copy(destination->desc_.data,output.desc_.data,output.desc_.bytes,Transfer::d2h,bulk);
            gpu.finish_exchange(bulk);
        } else if (tiled && !tiled->resident) {
            tiled->download(gpu,bulk,output.desc_.data);
        } else gpu.synchronize(bulk);
        for (const auto& call : calls) {
            auto& op=*call.plan->op_;
            op.complete_gpu(op.slots[frame],*call.a,*call.b,*call.out,bool(replay));
            ++op.traffic.calls;
            ++state.traffic.calls;
        }
        if (eligible && !stable) {
            for (std::size_t i=0;i<bindings.size();++i) {
                const auto& v=i==inputs.size() ? output : inputs[i];
                bindings[i]=std::shared_ptr<void>(v.storage_,v.desc_.data);
            }
        }
    } catch (...) {
        // No retry here: a failed submission may have already written data.
        output.storage_->valid=false;
        if (dynamic) dynamic->storage_->valid=false;
        if (destination) destination->storage_->valid=false;
        if (tiled) tiled->buffers.failed=true;
        disabled=true;
        auto failed=std::move(replay);
        gpu.synchronize(bulk);
        throw;
    }
    write.publish();
    if (dynamic) {
        upload.publish();
        if (destination) download.publish();
        const auto up=dynamic->desc_.bytes;
        const auto down=tiled && tiled->resident ? 0 : output.desc_.bytes;
        counts.upload_bytes+=up;
        counts.download_bytes+=down;
        state.traffic.h2d+=up;
        state.traffic.d2h+=down;
        if (tiled) {
            ++counts.tiled;
            counts.tile_waits+=tiled->waits;
            counts.transfer_host_copy+=up+down;
        }
        if (down) ++counts.exchanges;
        else ++counts.resident_uploads;
    }
    if (replay) ++counts.replay;
    else ++counts.chained;
    return AXON_OK;
} catch (const NumericError& e) {
    if (e.status==AXON_NUMERIC_BUSY) return e.status;
    throw;
}
} // namespace detail

#include "array_calibration.inc"
ArrayPlan ArrayContext::prepare_matmul(const Array& a, const Array& b, const Array& out) const {
    auto o=numeric_options(AXON_NUMERIC_MATMUL,a.desc_.precision,b.desc_.columns);
    o.m=a.desc_.rows;
    o.k=a.desc_.columns;
    return prepare(o,a,b,out);
}
ArrayPlan ArrayContext::prepare_matmul(const Array& a, const Array& b, const Array& out,
                                       unsigned flags) const {
    require(!(flags & ~0x17ff0cu) && state_->config.device >= 0 && a.desc_.device >= 0 &&
            b.desc_.device >= 0 && out.desc_.device >= 0, "expected resident CUDA product");
    // Bits 8..15 select a cuBLASLt heuristic, bits 16..18 its workspace
    // limit. Bit 20 requests the alignment of this binding. Never accept
    // a user-supplied alignment value in place of inspecting the arrays.
    require(!(flags >> 8) || ((flags & 4u) && b.desc_.columns > 1 &&
            ((flags >> 8) & 255u) <= 8 && ((flags >> 16) & 7u) <= 5), "invalid cuBLASLt selection");
    if (flags & (1u << 20)) {
        std::uintptr_t bits = 256;
        for (const auto* d : {&a.desc_, &b.desc_, &out.desc_}) {
            bits |= reinterpret_cast<std::uintptr_t>(d->data);
            bits |= d->stride * element(*d);
        }
        flags = (flags & ~(1u << 20)) | (unsigned(std::countr_zero(bits)) << 20);
    }
    auto o = numeric_options(AXON_NUMERIC_MATMUL, a.desc_.precision, b.desc_.columns);
    o.m = a.desc_.rows;
    o.k = a.desc_.columns;
    return ArrayPlan(std::allocate_shared<detail::ArrayOperation>(
        memory::BudgetAllocator<detail::ArrayOperation>{state_->host}, state_, o, a, b, out, false,
        detail::Comparison{}, nullptr, nullptr, 0, flags));
}
ArrayPlan ArrayContext::prepare_gemv(const Array& a, const Array& b, const Array& out) const {
    require(b.desc_.columns == 1, "GEMV expects a vector");
    return prepare_matmul(a,b,out);
}
Array ArrayContext::matmul(const Array& a,const Array& b) const {
    auto d=a.desc_;
    d.device=device_for(*state_,d,b.desc_);
    d.columns=d.stride=b.desc_.columns;
    auto result=empty(d);
    prepare_matmul(a,b,result).execute(a,b,result);
    return result;
}
Array ArrayContext::gemv(const Array& a,const Array& b) const {
    require(b.desc_.columns == 1, "GEMV expects a vector");
    return matmul(a,b);
}
Array ArrayContext::transform(std::uint32_t op,const Array& in,std::size_t n) const {
    auto d=in.desc_;
    d.device=device_for(*state_,d);
    d.rows=op == AXON_NUMERIC_RFFT ? n/2+1 : n;
    d.complex_data=op != AXON_NUMERIC_IRFFT;
    auto result=empty(d);
    prepare(numeric_options(op,d.precision,n),in,{},result).execute(in,{},result);
    return result;
}
ArrayPlan::ArrayPlan(std::shared_ptr<detail::ArrayOperation> p) : op_(std::move(p)) {}
int ArrayPlan::device() const { return op_->device; }
bool ArrayPlan::uses_blas_lt() const noexcept {
    return op_ && !op_->slots.empty() && std::ranges::all_of(op_->slots, [](const auto& slot) {
        return slot.kernel && slot.kernel->uses_blas_lt();
    });
}
const char* ArrayPlan::provider_name() const noexcept {
    static constexpr const char* names[]{"auto","axon","openblas","onemkl"};
    if (op_->cpu) return names[op_->cpu->provider()];
    return op_->spec.op == AXON_NUMERIC_MATMUL ? "cublas" : "cufft";
}
const char* ArrayPlan::kernel_name() const noexcept {
    return op_->cpu ? op_->cpu->kernel_name() : provider_name();
}
void ArrayPlan::validate(const Array& a,const Array& b,const Array& out) const {
    op_->check(a,b,out);
}
int ArrayPlan::try_execute(const Array& a,const Array& b,Array& out) const try {
    auto* feedback = op_->choice.feedback.get();
    if (!feedback) return op_->run(a,b,out);
    using namespace std::chrono;
    const auto start=steady_clock::now();
    const auto rc=op_->run(a,b,out);
    if (!rc) feedback->observe(duration_cast<nanoseconds>(steady_clock::now()-start).count());
    return rc;
} catch (const NumericError& e) {
    if (e.status == AXON_NUMERIC_BUSY) return e.status;
    throw;
}
void ArrayPlan::execute(const Array& a,const Array& b,Array& out) const {
    auto code=try_execute(a,b,out);
    if (code) throw NumericError(code,code == AXON_NUMERIC_BUSY ? "array plan busy" : "array execution failed");
}
bool ArrayPlan::calibration_reused() const noexcept {
    return op_->choice.rounds && op_->choice.calibration_ns==0;
}
std::string ArrayPlan::diagnostics() const {
    auto& p=*op_;
    std::ostringstream s;
    s << "{\"device\":" << p.device << ",\"provider\":\"" <<
        provider_name()
      << "\",\"workspace_bytes\":" << p.workspace << ",\"slots\":" << p.spec.slots
      << ",\"bulk\":" << (p.bulk ? "true" : "false") << ",";
    p.traffic.report(s);
    s << ",\"selection\":\"" << (p.choice.rounds ? "calibrated" :
        p.state->config.device != -2 ? "explicit" : p.device < 0 ? "host" : "resident")
      << "\",\"calibration_rounds\":" << p.choice.rounds
      << ",\"calibration_revision\":" << p.choice.revision
      << ",\"calibration_action\":\"" << p.choice.action << "\""
      << ",\"placement_evidence\":\"" << (p.choice.rounds ?
          (calibration_reused() ? "cached_comparison" : "measured_comparison") :
          p.choice.cost ? "cost_estimate" : p.state->config.device != -2 || p.device >= 0 ?
          "fixed" : "host_default") << "\""
      << ",\"numeric_plan_reused\":" << (p.choice.product ? "true" : "false")
      << ",\"calibration_ns\":" << p.choice.calibration_ns
      << ",\"calibration_ordinal\":" << p.choice.ordinal
      << ",\"calibration_due\":" << (p.choice.due() ? "true" : "false")
      << ",\"expected_calls\":" << p.choice.calls
      << ",\"cpu_ns\":" << p.choice.cpu.steady_ns << ",\"gpu_ns\":" << p.choice.gpu.steady_ns
      << ",\"cpu_first_ns\":" << p.choice.cpu.first_ns << ",\"gpu_first_ns\":" << p.choice.gpu.first_ns
      << ",\"cpu_setup_ns\":" << p.choice.cpu.setup_ns << ",\"gpu_setup_ns\":" << p.choice.gpu.setup_ns
      << ",\"reused_h2d_bytes\":" << p.reused_h2d;
    if (p.choice.rounds) {
        const auto& c=p.choice;
        s << ",\"calibration_consumer\":\"synthetic_host_fp64_sum\""
          << ",\"calibration_statistic\":\"" << (p.state->runtime.plan().profile==Profile::latency ?
                  "maximum" : "upper_median") << "\""
          << ",\"calibration_previous_device\":" << c.previous
          << ",\"calibration_proposed_device\":" << c.proposed
          << ",\"validation_device\":" << c.validation_device
          << ",\"validation_agrees\":" << (c.validation_device==c.proposed ? "true" : "false")
          << ",\"validation_rounds\":" << c.rounds << ",\"validation_ns\":" << c.validation_ns
          << ",\"cpu_validation_first_ns\":" << c.validation_cpu.first_ns
          << ",\"gpu_validation_first_ns\":" << c.validation_gpu.first_ns
          << ",\"cpu_validation_ns\":" << c.validation_cpu.steady_ns
          << ",\"gpu_validation_ns\":" << c.validation_gpu.steady_ns;
    }
    if (!p.slots.empty() && p.slots.front().kernel)
        s << ",\"gemm\":" << p.slots.front().kernel->optimization();
    if (p.choice.cost) p.choice.cost->report(s);
    if (p.cpu) s << ",\"numeric\":" << p.cpu->diagnostics();
    s << "}";
    return s.str();
}
} // namespace axon
