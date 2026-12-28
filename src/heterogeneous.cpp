#include <axon/heterogeneous.hpp>
#ifdef AXON_WORKLOAD_TRACE
#include <axon/workload_trace.hpp>
#endif
#include "array_batch.hpp"
#include "pcie_gdr.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstring>
#include <mutex>
#include <thread>
#ifdef AXON_HAS_CUDA
#include <cuda.h>
#endif

namespace axon::hetero {
namespace {
using Clock = std::chrono::steady_clock;
using detail::Transfer;
using std::size_t;
using std::uint64_t;
using std::uintptr_t;
uint64_t elapsed(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
}
size_t product(size_t a, size_t b) {
    if (b && a > PTRDIFF_MAX/b) throw std::overflow_error("product size");
    return a*b;
}
size_t sum(size_t a, size_t b) {
    if (a > PTRDIFF_MAX-b) throw std::overflow_error("slot size");
    return a+b;
}
bool overlaps(const void* p,size_t a,const void* q,size_t b) {
    const auto l=reinterpret_cast<uintptr_t>(p), r=reinterpret_cast<uintptr_t>(q);
    if (!l || !r || l>UINTPTR_MAX-a || r>UINTPTR_MAX-b) throw std::invalid_argument("address");
    return l < r+b && r < l+a;
}

// A single persistent CPU lane. Publish only stack data that stays live
// through wait(), including when the GPU submitter throws.
class Worker {
    std::atomic<unsigned> state{};
    void (*function)(void*) noexcept{};
    void* argument{};
    std::thread thread{[this] {
        for (;;) {
            state.wait(0, std::memory_order_acquire);
            if (state.load()==2) return;
            function(argument);
            state.store(0, std::memory_order_release);
            state.notify_one();
        }
    }};
public:
    template<class F> void start(F& f) noexcept {
        argument=&f;
        function=[](void* p) noexcept { (*static_cast<F*>(p))(); };
        state.store(1, std::memory_order_release);
        state.notify_one();
    }
    void wait() noexcept { state.wait(1, std::memory_order_acquire); }
    ~Worker() {
        wait();
        state.store(2);
        state.notify_one();
        thread.join();
    }
};

#ifdef AXON_HAS_CUDA
void check(CUresult rc) {
    if (rc!=CUDA_SUCCESS) throw std::runtime_error("CUDA row event failure");
}
struct Current {
    CUcontext previous{};
    explicit Current(CUcontext c) { check(cuCtxPushCurrent(c)); }
    ~Current() { cuCtxPopCurrent(&previous); }
};
struct Markers {
    CUdevice device{};
    CUcontext ctx{};
    CUevent first{},last{};
    CUstream stream{};
    void init(int ordinal, uintptr_t lane) {
        check(cuDeviceGet(&device,ordinal));
        check(cuDevicePrimaryCtxRetain(&ctx,device));
        Current bind(ctx);
        stream=reinterpret_cast<CUstream>(lane);
        check(cuEventCreate(&first,0));
        check(cuEventCreate(&last,0));
    }
    void record(bool start) {
        Current bind(ctx);
        check(cuEventRecord(start ? first:last,stream));
    }
    uint64_t duration() {
        Current bind(ctx);
        float ms{};
        check(cuEventElapsedTime(&ms,first,last));
        return static_cast<uint64_t>(ms*1000000.);
    }
    ~Markers() {
        if (!ctx) return;
        if (cuCtxPushCurrent(ctx)==CUDA_SUCCESS) {
            if (first) cuEventDestroy(first);
            if (last) cuEventDestroy(last);
            CUcontext ignored{};
            cuCtxPopCurrent(&ignored);
        }
        cuDevicePrimaryCtxRelease(device);
    }
};
#endif
} // namespace

size_t select(std::span<const Observation> samples, MemoryLimits cap, uint64_t calls) {
    if (!calls) throw std::invalid_argument("expected calls");
    auto valid=[&](const Observation& x) {
        const auto& m=x.memory;
        return x.p50_ns && x.p99_ns>=x.p50_ns && m.pinned<=m.host &&
            m.host<=SIZE_MAX-m.device && m.physical==m.host+m.device && m.host<=cap.cpu_bytes &&
            m.pinned<=cap.pinned_bytes && m.device<=cap.device_bytes && m.physical<=cap.physical_bytes;
    };
    auto cost=[&](const Observation& x) {
        return 0.8L*x.p50_ns+0.2L*x.p99_ns+static_cast<long double>(x.setup_ns)/calls;
    };
    const auto none=samples.size();
    auto split=[](const Observation& x) { return x.placement.cpu_rows && x.memory.device; };
    size_t single=none, hybrid=none;
    for (size_t i=0;i<none;++i) {
        const auto& x=samples[i];
        if (valid(x) && !split(x) && (single==none || cost(x)<cost(samples[single]))) single=i;
    }
    // Check every split against the same baseline. The cheapest one can
    // have a worse tail than a slightly more expensive eligible split.
    for (size_t i=0;i<none;++i) {
        const auto& x=samples[i];
        if (!valid(x) || !split(x)) continue;
        if (single!=none && (x.p99_ns>samples[single].p99_ns ||
            x.p50_ns>=samples[single].p50_ns || cost(x)>=0.95L*cost(samples[single]))) continue;
        if (hybrid==none || cost(x)<cost(samples[hybrid])) hybrid=i;
    }
    if (hybrid!=none) return hybrid;
    if (single==none) throw std::length_error("no measured plan within budget");
    return single;
}

struct RowEngine::State {
    Resources options;
    Runtime runtime;
    std::shared_ptr<ResidencyBudget> budget;
    std::shared_ptr<detail::CudaEngine> gpu;
    memory::MemoryBudget bar{options.bar_bytes};
    std::mutex lock;
    std::unique_ptr<Worker> worker;
    bool poisoned{};
#ifdef AXON_HAS_CUDA
    Markers events;
#endif
    explicit State(Resources r) : options(r),
        runtime([] {
            RuntimeOptions o;
            o.max_threads=1;
            o.numeric_only=true;
            o.calibration_budget_bytes=0;
            return o;
        }()),
        budget(std::make_shared<ResidencyBudget>(r.limits)) {
        if (r.device< -1) throw std::invalid_argument("CUDA ordinal");
        runtime.initialize();
        if (r.device>=0) {
            gpu=detail::ArrayBatch::isolated_engine(runtime,r.device,r.allow_mapped);
#ifdef AXON_HAS_CUDA
            events.init(r.device,gpu->stream(false));
#endif
        }
    }
    auto enter() {
        std::unique_lock guard(lock,std::try_to_lock);
        if (!guard) throw NumericError(AXON_NUMERIC_BUSY,"row engine busy");
        if (poisoned) throw std::logic_error("row engine failed");
        return guard;
    }
};

RowEngine::RowEngine(Resources o) : state_(std::make_shared<State>(o)) {}
bool RowEngine::mapped() const noexcept { return state_->gpu && state_->gpu->mapped_io(); }
size_t RowEngine::peak_bytes() const { return state_->budget->physical.stats().peak_bytes; }

struct RowPlan::State {
    std::shared_ptr<RowEngine::State> engine;
    Product shape;
    Placement split;
    Storage mem;
    size_t unit{},gr{},x_bytes{},y_bytes{},result_bytes{};
    memory::Reservation host_charge, device_charge, pinned_charge, physical_charge, bar_charge;
    std::optional<Resident> host_w, device_w;
    std::optional<NumericPlan> cpu;
    std::unique_ptr<detail::CudaKernel> kernel;
    std::shared_ptr<void> x,y,dx,dy,scratch;
    void* input_device{};
    detail::pcie::Gdr gdr;
#ifdef AXON_WORKLOAD_TRACE
    // Cache only logical shard identities, under the existing engine guard.
    // Reading the Resident metadata on every observation would reacquire its mutex.
    workload::Buffer host_key{}, device_key{};
    static workload::Buffer buffer_key(ResidentKey k) noexcept {
        return {k.id,k.version,k.generation};
    }
    void describe(workload::Event& e) const noexcept {
        e.rows=shape.rows; e.inner=shape.inner; e.columns=shape.columns; e.bits=shape.bits;
        e.cpu_rows=split.cpu_rows; e.gpu_rows=gr;
        e.device=gr ? engine->options.device : -1;
    }
#endif
    bool quarantined{};
    // Called with the engine lock held and the CPU command joined.
    void quarantine() noexcept {
        engine->poisoned=true;
        engine->worker.reset();
        quarantined=true;
    }
    State(const RowEngine& r,Product s,Placement p,std::span<const std::byte> weights)
        :engine(r.state_), shape(s), split(p) {
        auto guard=engine->enter();
        if (!s.rows || !s.inner || !s.columns || std::max({s.rows,s.inner,s.columns})>INT_MAX ||
            (s.bits!=32 && s.bits!=64) || p.cpu_rows>s.rows ||
            p.exchange<Exchange::dma || p.exchange>Exchange::gdr ||
            p.schedule<Schedule::overlap || p.schedule>Schedule::worker)
            throw std::invalid_argument("invalid row plan");
        unit=s.bits/8;
        gr=s.rows-p.cpu_rows;
        const auto wbytes=product(product(s.rows,s.inner),unit);
        if (!weights.data() || weights.size()!=wbytes) throw std::invalid_argument("weight extent");
        x_bytes=product(product(s.inner,s.columns),unit);
        y_bytes=product(product(s.rows,s.columns),unit);
        result_bytes=gr*s.columns*unit;
        auto& gpu=engine->gpu;
        if (gr && !gpu) throw NumericError(AXON_NUMERIC_UNAVAILABLE,"explicit GPU required");
        if (!gr || (p.exchange==Exchange::mapped && !r.mapped()) ||
            (p.exchange==Exchange::gdr && (x_bytes>65536 || engine->options.bar_bytes<65536)))
            split.exchange=Exchange::dma;
#ifndef AXON_WITH_GDRCOPY
        if (split.exchange==Exchange::gdr) split.exchange=Exchange::dma;
#endif
        if (split.exchange==Exchange::gdr) {
            const auto cap=engine->bar.stats();
            if (cap.limit_bytes-cap.reserved_bytes<65536) split.exchange=Exchange::dma;
            else bar_charge=engine->bar.reserve(65536);
        }
        const bool mapped=split.exchange==Exchange::mapped;
        size_t ws=0;
        auto op=numeric_options(AXON_NUMERIC_MATMUL,s.bits,s.columns);
        op.k=op.lda=s.inner;
        op.ldb=s.columns;
        if (gr) {
            op.m=gr;
            kernel=gpu->prepare(op,false,p.lt ? cuda_options::blas_lt : 0);
            ws=kernel->workspace_bytes();
        }
        const size_t gpu_input=split.exchange==Exchange::gdr ? 131071 : x_bytes;
        const size_t buffers=sum(x_bytes,y_bytes);
        const size_t dev=gr ? sum(ws,mapped ? 0:sum(gpu_input,result_bytes)) : 0;
        auto& b=engine->budget;
        const size_t gw=gr*s.inner*unit;
        mem.host=sum(buffers,wbytes);
        mem.pinned=gr ? sum(buffers,gw):0;
        mem.device=sum(dev,gw);
        mem.physical=sum(mem.host,mem.device);
        host_charge=b->cpu.reserve(buffers);
        device_charge=b->device.reserve(dev);
        pinned_charge=b->pinned.reserve(gr ? buffers : 0);
        physical_charge=b->physical.reserve(sum(buffers,dev));
        const auto limits=engine->options.limits;
        auto allocate=[&](size_t n,bool pin) {
            ++mem.allocations;
            if (gr) return gpu->allocate(n,pin);
            return std::shared_ptr<void>(::operator new(n),[](void* p){::operator delete(p);});
        };
        x=allocate(x_bytes,true);
        y=allocate(y_bytes,true);
        if (!gr) {
            std::memset(x.get(),0,x_bytes);
            std::memset(y.get(),0,y_bytes);
        }
        if (p.cpu_rows) {
            host_w.emplace(p.cpu_rows,s.inner,s.bits,weights.subspan(gw),nullptr,limits,b);
            op.m=p.cpu_rows;
            op.provider=p.cpu_provider;
            cpu.emplace(engine->runtime.prepare_numeric(op));
            mem.allocations+=host_w->stats().allocations;
#ifdef AXON_WORKLOAD_TRACE
            host_key=buffer_key(host_w->key());
#endif
        }
        if (gr) {
            device_w.emplace(gr,s.inner,s.bits,weights.first(gw),gpu,limits,b);
            mem.allocations+=device_w->stats().allocations;
#ifdef AXON_WORKLOAD_TRACE
            device_key=buffer_key(device_w->key());
#endif
            mem.weight_upload=device_w->stats().h2d_bytes;
            if (ws) scratch=allocate(ws,false);
            if (!mapped) {
                dx=allocate(gpu_input,false);
                dy=allocate(result_bytes,false);
                input_device=dx.get();
            }
            if (cpu && p.schedule==Schedule::worker && !engine->worker)
                engine->worker=std::make_unique<Worker>();
#ifdef AXON_WITH_GDRCOPY
            if (split.exchange==Exchange::gdr) {
                Current bind(engine->events.ctx);
                const auto addr=reinterpret_cast<uintptr_t>(dx.get());
                const auto aligned=(addr+65535u)&~uintptr_t(65535u);
                unsigned sync=1;
                if (cuPointerSetAttribute(&sync,CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,addr)==CUDA_SUCCESS &&
                    gdr.prepare(aligned,65536,engine->options.bar_bytes))
                    input_device=reinterpret_cast<void*>(aligned);
                else {
                    if (!gdr.close()) { quarantine(); return; }
                    bar_charge.reset();
                    split.exchange=Exchange::dma;
                }
            }
#endif
        }
    }
    Resident& shard(Shard which) {
        if (which==Shard::gpu && device_w) return *device_w;
        if (which==Shard::cpu && host_w) return *host_w;
        throw std::invalid_argument("missing weight shard");
    }
    Run execute(const void* input,size_t count,void* out,size_t length,unsigned bits,size_t ld,bool trace) {
#ifdef AXON_WORKLOAD_TRACE
        workload::detail::Ticket observation(workload::Kind::Product);
#endif
        auto guard=engine->enter();
        if (!ld) ld=shape.columns;
#ifdef AXON_WORKLOAD_TRACE
        if (auto* e=observation.event) {
            describe(*e);
            e->stride=ld;
            e->cpu_weights=host_key; e->gpu_weights=device_key;
        }
#endif
        if (bits!=shape.bits || ld<shape.columns || length!=y_bytes/unit ||
            count!=sum(product(shape.inner-1,ld),shape.columns) ||
            reinterpret_cast<uintptr_t>(input)%unit || reinterpret_cast<uintptr_t>(out)%unit ||
            overlaps(input,product(count,unit),out,y_bytes))
            throw std::invalid_argument("row I/O layout");
        const bool bound=input==x.get() && out==y.get() && ld==shape.columns;
        if (!bound && (overlaps(input,count*unit,x.get(),x_bytes) || overlaps(input,count*unit,y.get(),y_bytes) ||
                       overlaps(out,y_bytes,x.get(),x_bytes) || overlaps(out,y_bytes,y.get(),y_bytes)))
            throw std::invalid_argument("partial slot binding");
        Run r;
        auto start=Clock::now();
        if (!bound && (gr || ld!=shape.columns)) {
            if (ld==shape.columns) std::memcpy(x.get(),input,x_bytes);
            else for (size_t i=0;i<shape.inner;++i)
                std::memcpy(static_cast<std::byte*>(x.get())+i*shape.columns*unit,
                            static_cast<const std::byte*>(input)+i*ld*unit,shape.columns*unit);
            r.local+=x_bytes;
            input=x.get();
        }
        std::optional<Resident::Read> hw, gw;
        const void* a{};
        if (cpu) { hw.emplace(host_w->read()); a=hw->host(); }
        int status=0;
        auto run_cpu=[&]() noexcept {
            r.cpu_begin=elapsed(start);
            status=cpu->execute(a,split.cpu_rows*shape.inner,input,x_bytes/unit,
                                static_cast<std::byte*>(out)+result_bytes,split.cpu_rows*shape.columns);
            r.cpu_end=elapsed(start);
        };
        const bool worker=gr && cpu && split.schedule==Schedule::worker;
        if (worker) engine->worker->start(run_cpu);
        try {
            if (gr) {
                gw.emplace(device_w->read());
                const auto* w=gw->device();
                auto& gpu=*engine->gpu;
                const bool mapped=split.exchange==Exchange::mapped;
                r.submit_begin=elapsed(start);
#ifdef AXON_HAS_CUDA
                if (trace) engine->events.record(true);
#endif
                if (!mapped) {
                    const int write=split.exchange==Exchange::gdr ?
                        gdr.write(detail::pcie::Store::library,x.get(),x_bytes):0;
                    if (write<0) throw std::runtime_error("GDR write failed");
                    if (write) r.gdr=x_bytes;
                    else gpu.copy(input_device,x.get(),x_bytes,Transfer::h2d,false);
                    r.h2d=x_bytes;
                } else r.mapped=x_bytes+result_bytes;
                kernel->execute(w,mapped ? x.get():input_device,mapped ? y.get():dy.get(),scratch.get(),mapped ? 6:0);
                if (!mapped) {
                    gpu.copy(y.get(),dy.get(),result_bytes,Transfer::d2h,false);
                    r.d2h=result_bytes;
                }
#ifdef AXON_HAS_CUDA
                if (trace) engine->events.record(false);
#endif
                r.submit_end=elapsed(start);
                if (cpu && split.schedule==Schedule::overlap) run_cpu();
#ifdef AXON_WORKLOAD_TRACE
                const auto sync_start=observation.event ? Clock::now() : Clock::time_point{};
#endif
                gw->finish(!engine->options.blocking_event);
#ifdef AXON_WORKLOAD_TRACE
                if (auto* e=observation.event) e->sync_ns=elapsed(sync_start);
#endif
                ++r.fences;
                r.gpu_done=elapsed(start);
                if (!bound) {
                    std::memcpy(out,y.get(),result_bytes);
                    r.local+=result_bytes;
                }
                if (cpu && split.schedule==Schedule::serial) run_cpu();
            } else run_cpu();
            if (worker) engine->worker->wait();
            r.join=elapsed(start);
            if (hw) hw->finish();
            if (status) throw NumericError(status,"CPU row product failed");
#ifdef AXON_HAS_CUDA
            if (gr && trace) {
                r.gpu_interval=engine->events.duration();
                // The event span lies within [submit_begin,gpu_done]. Subtract
                // all possible time outside the CPU window, conservatively.
                if (cpu) {
                    const auto before=r.cpu_begin>r.submit_begin ? r.cpu_begin-r.submit_begin:0;
                    const auto after=r.gpu_done>r.cpu_end ? r.gpu_done-r.cpu_end:0;
                    if (r.gpu_interval>before+after)
                        r.overlap_lower=std::min(r.cpu_end-r.cpu_begin,r.gpu_interval-before-after);
                }
            }
#else
            (void)trace;
#endif
#ifdef AXON_WORKLOAD_TRACE
            if (auto* e=observation.event) {
                e->bound=bound; e->cpu_ns=r.cpu_end-r.cpu_begin;
                e->gpu_interval_ns=r.gpu_interval;
                e->h2d=r.h2d; e->d2h=r.d2h; e->local=r.local;
                e->mapped=r.mapped; e->gdr=r.gdr; e->fences=r.fences;
                observation.success();
            }
#endif
            return r;
        } catch (...) {
            engine->poisoned=true;
            if (worker) engine->worker->wait();
            if (gw) {
                // Finish any prefix submitted before an exception. The read
                // lease drains on a failed fence and records an uncertain lane.
                try { gw->finish(); } catch (...) {}
                if (device_w->info().location==Location::quarantined) quarantine();
            }
            throw;
        }
    }
};

RowPlan::RowPlan(const RowEngine& e,Product p,Placement o,std::span<const std::byte> w)
    :state_(std::make_unique<State>(e,p,o,w)) {
    if (state_->quarantined) {
        (void)state_.release();
        throw std::runtime_error("GDR cleanup failed");
    }
}
RowPlan::~RowPlan() {
#ifdef AXON_WITH_GDRCOPY
    if (!state_->quarantined && state_->split.exchange==Exchange::gdr) {
        std::lock_guard guard(state_->engine->lock);
        try {
            Current bind(state_->engine->events.ctx);
            if (!state_->gdr.close()) state_->quarantine();
        } catch (...) { state_->quarantine(); }
    }
#endif
    // Retain all possible DMA endpoints, workspace, kernel, GDR mapping and
    // budget charges together if we could not confirm completion or teardown.
    if (state_->quarantined) (void)state_.release();
}
Storage RowPlan::storage() const { return state_->mem; }
Placement RowPlan::actual() const { return state_->split; }
const char* RowPlan::cpu_kernel() const { return state_->cpu ? state_->cpu->kernel_name():"none"; }
ResidentInfo RowPlan::weights(Shard which) const {
    auto guard=state_->engine->enter();
    return state_->shard(which).info();
}
ResidencyStats RowPlan::weight_stats(Shard which) const {
    auto guard=state_->engine->enter();
    return state_->shard(which).stats();
}
ResidentKey RowPlan::update_weights(Shard which, ResidentKey key, size_t offset,
                                   std::span<const std::byte> patch) {
#ifdef AXON_WORKLOAD_TRACE
    workload::detail::Ticket observation(workload::Kind::Patch);
#endif
    auto guard=state_->engine->enter();
    const auto result=state_->shard(which).update(key,offset,patch);
#ifdef AXON_WORKLOAD_TRACE
    auto& buffer=which==Shard::cpu ? state_->host_key : state_->device_key;
    buffer=State::buffer_key(result);
    if (auto* e=observation.event) {
        state_->describe(*e);
        e->input={}; e->output={};
        e->offset=offset; e->bytes=patch.size();
        (which==Shard::cpu ? e->cpu_weights : e->gpu_weights)=buffer;
        observation.success();
    }
#endif
    return result;
}
void* RowPlan::binding(bool output,unsigned bits,size_t& count) {
    auto guard=state_->engine->enter();
    if (bits!=state_->shape.bits) throw std::invalid_argument("binding precision");
    count=(output ? state_->y_bytes:state_->x_bytes)/state_->unit;
    return output ? state_->y.get():state_->x.get();
}
Run RowPlan::execute_bound(bool trace) {
    auto& s=*state_;
    return s.execute(s.x.get(),s.x_bytes/s.unit,s.y.get(),s.y_bytes/s.unit,s.shape.bits,s.shape.columns,trace);
}
Run RowPlan::call(const void* x,size_t count,void* y,size_t n,unsigned bits,size_t stride,bool trace) {
    return state_->execute(x,count,y,n,bits,stride,trace);
}
} // namespace axon::hetero
