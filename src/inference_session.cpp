#include "inference_session_detail.hpp"
#include <axon/workload_trace.hpp>
#include <algorithm>
#include <sstream>
#include <thread>

namespace axon::inference {
namespace {
using Input=std::span<const float>;
using Output=std::span<float>;
using Ns=std::chrono::nanoseconds;
using Time=clock::time_point;
std::uint64_t ns(clock::duration d) noexcept {
    return std::chrono::duration_cast<Ns>(d).count();
}
auto reject(status code) { return std::unexpected(failure{code,delivery::not_sent}); }
bool valid(Input x,std::size_t size) noexcept {
    auto a=reinterpret_cast<std::uintptr_t>(x.data());
    return x.size()==size && a && !(a%alignof(float)) && a<=UINTPTR_MAX-x.size_bytes();
}
} // namespace

struct Session::State {
    struct Stamp { Time start,deadline; };
    detail::Decision d;
    PerformanceGuard guard;
    std::thread::id owner=std::this_thread::get_id();
    std::uint64_t deadline,period;
    detail::ReleaseGate gate{};
    unsigned burst;
    unsigned pending{};
    bool consuming{};
    std::vector<Stamp> submitted;
    // No resizing or I/O on the producer. Report overflow, never overwrite.
    std::vector<workload::Event> events;
    std::uint64_t seen{},refused{},misses{},uncertain{};
    std::uint64_t consumed{},invalid{},max_consume_ns{};
    State(detail::Decision decision,const Goal& g)
        : d(std::move(decision)), guard([&] {
              auto o=g.guard;
              if (!o.target_ns) o.target_ns=g.latency_ns ? g.latency_ns : g.deadline_ns;
              return o;
          }()), deadline(g.deadline_ns),
          period(g.mode==Mode::strict ? g.period_ns : 0), burst(g.burst), submitted(d.slots), events(4096) {}
    bool producer() const noexcept { return owner==std::this_thread::get_id() && !consuming; }
    Time due(Time start) const noexcept { return deadline ? start+Ns(deadline) : Time::max(); }
    bool record(Stamp stamp,bool failed,bool unknown=false,std::uint64_t queue=0,
                Time end=clock::now(),std::uint64_t service=0,bool worker_late=false) noexcept {
        uncertain+=unknown;
        const bool late=worker_late || end>=stamp.deadline;
        const auto duration=ns(end-stamp.start);
        // GPU service can include staging and DMA. Do not attribute that entire interval to a kernel.
        auto work=d.slots ? service : duration;
        guard.observe({.elapsed_ns=duration,.queue_ns=queue,
                       .compute_ns=d.device<0 ? work : 0,.inference_ns=d.device>=0 ? work : 0,
                       .missed=late,.failed=failed || unknown});
        misses+=failed || unknown || late;
        if (++seen>events.size()) return late;
        auto& e=events[seen-1];
        e.kind=workload::Kind::Inference;
        e.sequence=e.correlation=seen;
        e.op=1;
        e.device=d.device;
        e.bits=32;
        e.rows=d.output.rows;
        e.columns=d.output.cols;
        e.bytes=d.output.size()*sizeof(float);
        e.failed=failed || unknown;
        e.begin_ns=ns(stamp.start.time_since_epoch());
        e.end_ns=ns(end.time_since_epoch());
        e.queue_ns=std::min(queue,e.end_ns-e.begin_ns);
        e.begin_ns+=e.queue_ns;
        if (stamp.deadline!=Time::max() && stamp.deadline>stamp.start)
            e.deadline_ns=ns(stamp.deadline-stamp.start);
        return late;
    }
};

Session::Session(std::unique_ptr<State> s):state_(std::move(s)) {
    auto& d=state_->d;
    if (d.admission) d.prepared->worker->tighten_admission(d.admission);
}
Session::~Session()=default;
Session::Session(Session&&) noexcept=default;
Session& Session::operator=(Session&&) noexcept=default;
Session Session::prepare(const std::filesystem::path& path,Input example,Goal goal) {
    return Session(std::make_unique<State>(detail::plan(path,example,goal),goal));
}
Session Session::prepare(const std::filesystem::path& path,Goal goal) {
    return Session(std::make_unique<State>(detail::plan(path,std::nullopt,goal),goal));
}
Session Session::prepare_family(const std::filesystem::path& path,Input canaries,Goal goal) {
    return Session(std::make_unique<State>(detail::plan(path,std::nullopt,goal,std::nullopt,canaries),goal));
}
Session Session::prepare_cuda_checked(const std::filesystem::path& path,Goal goal,
                                      std::string expected_payload_sha256,Input references) {
    const detail::CudaReferences external{expected_payload_sha256,references};
    return Session(std::make_unique<State>(detail::plan(path,std::nullopt,goal,external),goal));
}
Shape Session::input() const noexcept { return state_->d.input; }
Shape Session::output() const noexcept { return state_->d.output; }
std::string_view Session::profile_key() const noexcept { return state_->d.key; }
std::string_view Session::selected_route() const noexcept { return state_->d.selected; }
bool Session::queued() const noexcept { return state_->d.slots!=0; }

result<task::SlotTicket> Session::try_submit(Input x) noexcept {
    return try_submit(context{Time::max()},x);
}
result<task::SlotTicket> Session::try_submit(const context& ctx,Input x) noexcept {
    return submit(clock::now(),ctx,x);
}
result<task::SlotTicket> Session::try_submit_at(Time arrival,Input x) noexcept {
    if (arrival<Time{} || arrival>clock::now() || !state_->deadline) return reject(status::invalid);
    return submit(arrival,context{Time::max()},x);
}
result<task::SlotTicket> Session::submit(Time start,const context& ctx,Input x) noexcept {
    auto& s=*state_;
    if (!s.producer() || !valid(x,input().size())) return reject(status::invalid);
    if (!queued()) return reject(status::unavailable);
    if (s.d.expires && (clock::now()>=s.d.valid_until ||
        std::chrono::system_clock::now().time_since_epoch()>=std::chrono::seconds(s.d.expires))) {
        ++s.refused;
        s.guard.observe({.rejected=true});
        return reject(status::denied);
    }
    const auto deadline=std::min(ctx.deadline,s.due(start));
    auto ticket=s.gate.submit(*s.d.prepared->worker,{deadline,ctx.stop},x,start,s.period,s.burst);
    if (ticket) {
        s.submitted[ticket->index]={start,deadline};
        ++s.pending;
    } else {
        ++s.refused;
        s.guard.observe({.missed=ticket.error().reason==status::expired,.rejected=true});
    }
    return ticket;
}
std::expected<DeadlineCompletion,status> Session::try_take() noexcept {
    return collect(nullptr,nullptr);
}
std::expected<DeadlineCompletion,status> Session::collect(void* user,Consume consume) noexcept {
    auto& s=*state_;
    if (!s.producer()) return std::unexpected(status::invalid);
    if (!queued()) return std::unexpected(status::unavailable);
    auto completion=s.d.prepared->worker->try_take();
    if (completion) {
        --s.pending;
        const auto stamp=s.submitted[completion->ticket.index];
        auto end=clock::now();
        if (consume && completion->outcome && !completion->uncertain) {
            const auto begin=end;
            s.consuming=true;
            const bool ok=consume(user,completion->outcome->values());
            end=clock::now();
            s.consuming=false;
            s.max_consume_ns=std::max(s.max_consume_ns,ns(end-begin));
            if (ok) ++s.consumed;
            else {
                ++s.invalid;
                completion->outcome=std::unexpected(failure{status::invalid,delivery::replied});
            }
        }
        completion->elapsed_ns=ns(end-stamp.start);
        completion->delivery_late=s.record(stamp,!completion->outcome,completion->uncertain,
                                           completion->queue_ns,end,completion->service_ns,completion->late);
    }
    return completion;
}
result<void> Session::cancel(task::SlotTicket ticket) noexcept {
    if (!state_->producer()) return reject(status::invalid);
    if (!queued()) return reject(status::unavailable);
    return state_->d.prepared->worker->cancel(ticket);
}
void Session::run(Input x,Output y) {
    auto& s=*state_;
    if (!s.producer() || s.pending) throw std::logic_error("wrong producer or pending session tickets");
    const auto a=reinterpret_cast<std::uintptr_t>(x.data()),b=reinterpret_cast<std::uintptr_t>(y.data());
    if (!valid(x,input().size()) || !valid(y,output().size()) || (a<b+y.size_bytes() && b<a+x.size_bytes()))
        throw std::invalid_argument("invalid or overlapping session buffers");
    if (!queued()) {
        const auto start=clock::now();
        const State::Stamp stamp{start,s.due(start)};
        try { s.d.prepared->direct->run(x,y); }
        catch (...) { s.record(stamp,true,true); throw; }
        s.record(stamp,false);
        return;
    }
    auto ticket=try_submit(x);
    if (!ticket) throw std::runtime_error("session admission refused");
    for (;;) {
        auto done=s.d.prepared->worker->try_take();
        if (done) {
            --s.pending;
            const bool failed=done->ticket!=*ticket || !done->outcome;
            if (!failed && !done->uncertain) std::ranges::copy(done->outcome->values(),y.begin());
            const bool late=s.record(s.submitted[ticket->index],failed,done->uncertain,done->queue_ns,
                                     clock::now(),done->service_ns,done->late);
            if (failed || done->uncertain)
                throw std::runtime_error("session delivery failed, expired or uncertain");
            if (s.d.admission && (late || done->late))
                throw std::runtime_error("strict delivery late, discard output");
            return;
        }
        if (done.error()!=status::busy) throw std::runtime_error("session worker unavailable");
        std::this_thread::yield();
    }
}
void Session::background(Input x,Output y) { state_->d.prepared->background(x,y); }
GuardSnapshot Session::performance() const {
    if (!state_->producer()) throw std::logic_error("performance requires session producer");
    return state_->guard.snapshot();
}
bool Session::try_background_credit() noexcept {
    return state_->producer() && state_->guard.try_background();
}
bool Session::refresh_if_needed(const std::filesystem::path& path,Goal g,Input example) {
    auto& s=*state_;
    if (!s.producer() || s.pending) throw std::logic_error("drain all work before refresh");
    if (!s.guard.snapshot().retune_requested) return false;
    if (g.profiling!=Profiling::automatic || g.fixed_arrivals() || g.mode==Mode::strict ||
        s.d.device>=0 || g.cuda_idle || !g.require_key.empty())
        throw std::logic_error("requalify this session offline before replacing it");
    // The model remains owned by the caller. Do not retain a copy of its
    // inputs or start a tuning thread in a live service.
    auto input=example.empty() ? std::optional<Input>{} : std::optional<Input>{example};
    auto updated=detail::plan(path,input,g,std::nullopt,std::nullopt,s.d.key);
    Session replacement(std::make_unique<State>(std::move(updated),g));
    *this=std::move(replacement);
    return true;
}
std::string Session::explain() const {
    const auto& s=*state_;
    if (!s.producer() || s.pending) throw std::logic_error("collect all session requests first");
    const auto recorded=std::min<std::size_t>(s.seen,s.events.size());
    std::ostringstream out;
    const auto guard=performance();
    out << s.d.json << std::boolalpha << R"(,"performance":{"observed":)" << guard.observed
        << R"(,"windows":)" << guard.windows << R"(,"p99_ns":)" << guard.p99_ns
        << R"(,"bottleneck":")" << bottleneck_name(guard.bottleneck)
        << R"(","background_credits":)" << guard.background_credits
        << R"(,"remaining_credits":)" << guard.remaining_credits
        << R"(,"retune_requested":)" << guard.retune_requested
        << R"(},"trace":{"seen":)" << s.seen << R"(,"recorded":)" << recorded
        << R"(,"dropped":)" << s.seen-recorded << R"(,"refused":)" << s.refused
        << R"(,"uncertain":)" << s.uncertain << R"(,"delivery_misses":)" << s.misses
        << R"(,"offered":)" << s.seen+s.refused << R"(,"offer_misses":)" << s.misses+s.refused
        << R"(,"app_consumed":)" << s.consumed << R"(,"app_invalid":)" << s.invalid
        << R"(,"max_consume_ns":)" << s.max_consume_ns
        << R"(},"engine":)" << s.d.prepared->diagnostics() << '}';
    return out.str();
}
void Session::write_trace(std::ostream& out) const {
    const auto& s=*state_;
    if (!s.producer() || s.pending) throw std::logic_error("collect all session requests first");
    for (std::size_t i=0;i<std::min<std::size_t>(s.seen,s.events.size());++i)
        workload::write_json(out,s.events[i]);
}
} // namespace axon::inference

namespace axon {
inference::Goal PrepareOptions::goal() const {
    if (latency.count()<0 || deadline.count()<0 || period.count()<0 ||
        (device!=Device::auto_select && device!=Device::cpu) || (device==Device::cpu && cuda_idle))
        throw std::invalid_argument("invalid device or negative timing option");
    inference::Goal g;
    g.mode=mode;
    g.latency_ns=latency.count();
    g.deadline_ns=deadline.count();
    g.period_ns=period.count();
    g.concurrency=concurrency;
    g.burst=burst;
    g.profiling=profiling;
    g.prepare_budget=prepare_budget;
    g.auto_device=device==Device::auto_select;
    g.optimize=optimize;
    g.cpu_threads=cpu_threads;
    g.expected_calls=expected_calls;
    g.cuda_idle=cuda_idle;
    g.profiles=profiles;
    g.contention=contention;
    return g;
}
inference::Session prepare(const std::filesystem::path& path, PrepareOptions options) {
    return inference::Session::prepare(path,options.goal());
}
inference::Session prepare(const std::filesystem::path& path, std::span<const float> example,
                           PrepareOptions options) {
    return inference::Session::prepare(path,example,options.goal());
}
} // namespace axon
