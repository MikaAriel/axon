#include <axon/workload_trace.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <limits>
#include <locale>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <type_traits>

namespace axon::workload {
namespace {
using namespace std::chrono;
using Counter = std::atomic<std::uint32_t>;
static_assert(Counter::is_always_lock_free);
static_assert(std::is_trivially_copyable_v<Event>);

std::uint64_t now_ns() noexcept {
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}
std::uint64_t add(std::uint64_t x, std::uint64_t y) noexcept {
    return x+std::min(y,std::numeric_limits<std::uint64_t>::max()-x);
}

void aggregate(Summary& s, const Event& e) noexcept {
    ++s.recorded;
    const auto elapsed=add(e.end_ns-e.begin_ns,e.queue_ns);
    const bool miss=e.deadline_ns && elapsed>e.deadline_ns;
    s.misses+=miss;
    s.failed+=e.failed;
    if (e.op && (e.kind==Kind::Product || e.kind==Kind::Patch || e.kind==Kind::Inference)) {
        auto it=std::find_if(s.operations.begin(),s.operations.end(),
                              [&](const OpStats& v){return !v.op || v.op==e.op;});
        if (it==s.operations.end()) ++s.op_overflow;
        else {
            it->op=e.op;
            ++it->calls;
            it->failed+=e.failed;
            it->misses+=miss;
            it->total_ns=add(it->total_ns,elapsed);
            it->max_ns=std::max(it->max_ns,elapsed);
        }
    }
    if (e.failed) return;
    auto access=[&](Buffer key,bool weight,bool write) {
        if (!key.id) return;
        for (auto& b:s.buffers) {
            if (b.last.id && (b.last.id!=key.id || b.last.generation!=key.generation ||
                              weight!=b.weight)) continue;
            if (!b.last.id) b.first_ns=e.begin_ns;
            b.last_ns=e.end_ns;
            if (e.kind==Kind::Release) ++b.releases;
            else if (e.kind!=Kind::Acquire) {
                if (write) ++b.writes;
                else {
                    if (b.last_was_read && key.version && b.last.version==key.version)
                        ++b.reused_reads;
                    ++b.reads;
                }
            }
            b.last_was_read=!write;
            b.weight=weight;
            b.last=key;
            return;
        }
        ++s.buffer_overflow;
    };
    if (e.kind==Kind::Product || e.kind==Kind::Inference) access(e.input,false,false);
    if (e.kind!=Kind::Patch) access(e.output,false,true);
    if (e.kind==Kind::Product || e.kind==Kind::Patch) {
        access(e.cpu_weights,true,e.kind==Kind::Patch);
        access(e.gpu_weights,true,e.kind==Kind::Patch);
    }
}
} // namespace

struct Recorder::State {
    Options options;
    Sink sink;
    void* user;
    std::unique_ptr<Event[]> ring;
    // The producer never signals a waiter, even when dropping a record.
    alignas(64) Counter head{};
    std::uint32_t remaining{};
    std::uint64_t seen{}, sampled{}, dropped{};
    bool writing{};
    Event pending{};
    alignas(64) Counter tail{};
    Summary summary{};
    enum Lifecycle : std::uint32_t { Idle, Active, Closing, Closed };
    alignas(64) Counter lifecycle{Idle};
    std::atomic<bool> stop{};
    std::thread thread;

    State(Options opt,Sink writer,void* arg)
        : options(opt),sink(writer),user(arg),remaining(opt.phase) {
        if (opt.capacity<2 || opt.capacity>65536 || (opt.capacity&(opt.capacity-1)) ||
            !opt.sample_every || opt.phase>=opt.sample_every)
            throw std::invalid_argument("invalid workload trace limits");
        ring=std::make_unique<Event[]>(opt.capacity);
        if (opt.async) thread=std::thread([this] {
            while (!stop.load(std::memory_order_acquire)) {
                if (!drain()) std::this_thread::sleep_for(microseconds(250));
            }
            drain();
        });
    }
    bool drain() noexcept {
        auto first=tail.load(std::memory_order_relaxed);
        const auto last=head.load(std::memory_order_acquire);
        if (first==last) return false;
        while (first!=last) {
            const auto& e=ring[first&(options.capacity-1)];
            aggregate(summary,e);
            if (sink) sink(e,user);
            tail.store(++first,std::memory_order_release);
        }
        return true;
    }
    void close() noexcept {
        if (thread.joinable()) {
            stop.store(true,std::memory_order_release);
            thread.join();
        } else drain();
        summary.seen=seen;
        summary.sampled=sampled;
        summary.dropped=dropped;
        lifecycle.store(Closed,std::memory_order_release);
    }
    ~State() { if (lifecycle.load()!=Closed) close(); }
};

Recorder::Recorder(Options opts,Sink sink,void* arg)
    : state_(std::make_shared<State>(opts,sink,arg)) {}
Recorder::~Recorder()=default;
const Summary& Recorder::finish() {
    std::uint32_t expected=State::Idle;
    if (state_->lifecycle.compare_exchange_strong(expected,State::Closing,std::memory_order_acq_rel))
        state_->close();
    else if (expected!=State::Closed) throw std::logic_error("trace scope or close active");
    return state_->summary;
}

Scope::Scope(Recorder& recorder):state_(recorder.state_) {
    std::uint32_t expected=Recorder::State::Idle;
    if (current_ || !state_->lifecycle.compare_exchange_strong(
            expected,Recorder::State::Active,std::memory_order_acquire))
        throw std::logic_error("trace already active or closed");
    current_=this;
}
Scope::~Scope() {
    if (current_!=this) std::terminate(); // thread-affine scope
    current_=nullptr;
    state_->lifecycle.store(Recorder::State::Idle,std::memory_order_release);
}
Event* Scope::begin(Kind kind) noexcept {
    auto& s=*state_;
    ++s.seen;
    if (kind==Kind::Product) {
        if (s.remaining) { --s.remaining; return nullptr; }
        s.remaining=s.options.sample_every-1;
    }
    ++s.sampled;
    if (s.writing || s.head.load(std::memory_order_relaxed)-s.tail.load(std::memory_order_acquire)>=s.options.capacity) {
        ++s.dropped;
        return nullptr;
    }
    s.writing=true;
    auto& e=s.pending;
    e={};
    static_cast<Context&>(e)=context_;
    e.kind=kind;
    e.sequence=s.seen;
    e.begin_ns=now_ns();
    return &e;
}
void Scope::end(bool failed) noexcept {
    auto& s=*state_;
    s.pending.end_ns=now_ns();
    s.pending.failed=failed;
    auto pos=s.head.load(std::memory_order_relaxed);
    s.ring[pos&(s.options.capacity-1)]=s.pending;
    s.head.store(pos+1,std::memory_order_release);
    s.writing=false;
}
void Scope::acquire(Buffer key,std::uint64_t bytes) noexcept {
    if (auto* e=begin(Kind::Acquire)) {
        e->input={}; e->output=key; e->bytes=bytes;
        e->deadline_ns=e->queue_ns=0;
        end(false);
    }
}
void Scope::release(Buffer key) noexcept {
    if (auto* e=begin(Kind::Release)) {
        e->input={}; e->output=key;
        e->deadline_ns=e->queue_ns=0;
        end(false);
    }
}

void write_json(std::ostream& out,const Event& e) {
    std::ostringstream line;
    line.imbue(std::locale::classic());
    line << "{\"kind\":" << unsigned(e.kind);
#define AXON_TRACE_FIELD(name) line << ",\"" #name "\":" << e.name
    AXON_TRACE_FIELD(op); AXON_TRACE_FIELD(sequence); AXON_TRACE_FIELD(begin_ns);
    AXON_TRACE_FIELD(end_ns); AXON_TRACE_FIELD(queue_ns); AXON_TRACE_FIELD(deadline_ns);
    AXON_TRACE_FIELD(sync_ns); AXON_TRACE_FIELD(cpu_ns); AXON_TRACE_FIELD(gpu_interval_ns);
    AXON_TRACE_FIELD(h2d); AXON_TRACE_FIELD(d2h); AXON_TRACE_FIELD(local);
    AXON_TRACE_FIELD(mapped); AXON_TRACE_FIELD(gdr); AXON_TRACE_FIELD(fences);
    AXON_TRACE_FIELD(rows); AXON_TRACE_FIELD(inner); AXON_TRACE_FIELD(columns);
    AXON_TRACE_FIELD(cpu_rows); AXON_TRACE_FIELD(gpu_rows); AXON_TRACE_FIELD(stride);
    AXON_TRACE_FIELD(bits); AXON_TRACE_FIELD(device); AXON_TRACE_FIELD(offset);
    AXON_TRACE_FIELD(bytes); AXON_TRACE_FIELD(correlation);
    line << std::boolalpha;
    AXON_TRACE_FIELD(failed); AXON_TRACE_FIELD(bound);
#undef AXON_TRACE_FIELD
    auto buffer=[&](const char* name,Buffer b) {
        line << ",\"" << name << "\":{\"id\":" << b.id << ",\"version\":" << b.version
             << ",\"generation\":" << b.generation << '}';
    };
    buffer("input",e.input); buffer("output",e.output);
    buffer("cpu_weights",e.cpu_weights); buffer("gpu_weights",e.gpu_weights);
    line << "}\n";
    out << line.view();
}
} // namespace axon::workload
