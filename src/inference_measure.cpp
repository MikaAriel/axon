#include "inference_session_detail.hpp"
#include <axon/workload_trace.hpp>
#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <future>

namespace axon::inference::detail {
bool matches_reference(std::span<const float> output,std::span<const float> expected) noexcept {
    if (output.size()!=expected.size()) return false;
    for (std::size_t i=0;i<output.size();++i)
        if (!std::isfinite(output[i]) || !std::isfinite(expected[i]) ||
            std::abs(double(output[i])-expected[i])>1e-5+1e-4*std::abs(double(expected[i]))) return false;
    return true;
}

namespace {
using Ns=std::chrono::nanoseconds;
using Count=std::uint64_t;
Count ns(clock::duration d) { return std::chrono::duration_cast<Ns>(d).count(); }

void verify(std::span<const float> output,std::span<const float> expected) {
    if (!matches_reference(output,expected)) throw std::runtime_error("candidate differs from reference");
}

// Only the setup path starts a competing caller. It must make progress on
// the same prepared model during measurement. No thread survives selection.
struct Load {
    std::atomic<Count> done{};
    std::exception_ptr error;
    std::jthread thread;
    Load(Prepared& engine,std::span<const float> x,std::span<const float> expected,bool mixed) {
        if (!mixed) return;
        std::promise<void> ready;
        auto started=ready.get_future();
        thread=std::jthread([this,&engine,x,expected,p=std::move(ready)](std::stop_token stop) mutable {
            try {
                std::vector<float> y(expected.size());
                while (!stop.stop_requested()) {
                    engine.background(x,y);
                    verify(y,expected);
                    if (!done.fetch_add(1)) p.set_value();
                }
            } catch (...) {
                error=std::current_exception();
                if (!done.load()) p.set_exception(error);
            }
        });
        started.get();
    }
    void finish() {
        if (thread.joinable()) { thread.request_stop(); thread.join(); }
        if (error) std::rethrow_exception(error);
    }
};
} // namespace

Prepared::Prepared(std::span<const std::byte> data,const Candidate& candidate,const Goal& g,Count admission,
                   std::optional<std::span<const float>> references) {
    const auto begin=clock::now();
    auto engine=references ? Engine::from_bytes_cuda_checked(data,candidate.options,*references)
                           : Engine::from_bytes(data,candidate.options);
    arena=engine.arena_bytes();
    prepare_arena=engine.prepare_arena_bytes();
    output=engine.output();
    if (candidate.slots) {
        DeadlineOptions options;
        options.slots.slots=candidate.slots;
        options.slots.worker_cpu=candidate.worker_cpu;
        options.admission_ns=admission;
        options.slot_bytes=g.slot_bytes;
        worker=std::make_unique<DeadlineService>(std::move(engine),options);
        storage=worker->reserved_bytes();
    } else direct.emplace(std::move(engine));
    setup_ns=ns(clock::now()-begin);
}

void Prepared::background(std::span<const float> x,std::span<float> y) {
    if (direct) direct->background(x,y);
    else worker->background(x,y);
}
std::string Prepared::diagnostics() const {
    return direct ? direct->diagnostics() : worker->diagnostics();
}

Window measure(Prepared& engine,const Candidate& plan,const Goal& g,std::span<const float> x,
               std::span<const float> expected,bool enforce,clock::time_point limit) {
    check_budget(limit);
    Window w{};
    w.setup=engine.setup_ns;
    const unsigned slots=std::max(1u,plan.slots);
    std::vector<float> y(expected.size());
    std::vector<Count> latencies(g.samples);
    struct Pending { clock::time_point release; task::SlotTicket ticket; };
    std::vector<Pending> pending(slots);
    workload::Recorder recorder({.capacity=std::bit_ceil(g.samples),.async=false});
    Load load(engine,x,expected,g.background);
    const bool strict=enforce && g.mode==Mode::strict;
    auto batch=[&](unsigned count,bool timed) {
        unsigned next=0, received=0;
        const auto start=clock::now();
        const auto period=Ns(timed ? g.period_ns : 0);
        const auto before=load.done.load();
        auto consume=[&](std::span<const float> output,clock::time_point release) {
            const double sum=std::accumulate(output.begin(),output.end(),0.);
            const auto end=clock::now();
            if (!std::isfinite(sum)) throw std::runtime_error("nonfinite calibration result");
            if (timed) {
                const auto elapsed=std::max<Count>(1,ns(end-release));
                latencies[received]=elapsed;
                if (g.deadline_ns && elapsed>=g.deadline_ns) ++w.misses;
                workload::detail::Ticket record(workload::Kind::Inference);
                if (auto* e=record.event) {
                    e->op=1;
                    e->begin_ns=ns(release.time_since_epoch());
                    e->device=plan.options.device;
                    e->bits=32;
                    e->correlation=received+1;
                    e->bytes=output.size_bytes();
                    e->rows=engine.output.rows;
                    e->columns=engine.output.cols;
                    e->deadline_ns=g.deadline_ns;
                    record.success();
                }
            }
            verify(output,expected);
            ++received;
        };
        while (received<count) {
            check_budget(limit);
            auto target=start+period*next;
            if (next<count && next==received && clock::now()<target) std::this_thread::sleep_until(target);
            if (next<count && next-received<slots && clock::now()>=target) {
                const auto release=period.count() ? target : clock::now();
                if (engine.direct) {
                    ++next;
                    engine.direct->run(x,y);
                    consume(y,release);
                } else {
                    const context ctx{strict && timed ? release+Ns(g.deadline_ns) : clock::time_point::max()};
                    auto ticket=engine.worker->try_submit(ctx,x);
                    if (!ticket) throw std::runtime_error("calibration admission rejected or expired");
                    pending[next++%slots]={release,*ticket};
                }
                continue;
            }
            if (engine.direct) continue;
            auto done=engine.worker->try_take();
            if (!done) {
                if (done.error()!=status::busy) throw std::runtime_error("calibration worker unavailable");
                std::this_thread::yield();
                continue;
            }
            const auto& p=pending[received%slots];
            if (done->ticket!=p.ticket || !done->outcome || done->uncertain)
                throw std::runtime_error("calibration delivery failed, expired or uncertain");
            consume(done->outcome->values(),p.release);
        }
        if (timed) {
            w.elapsed=ns(clock::now()-start);
            w.bulk=load.done.load()-before;
        }
    };
    batch(g.warmup,false);
    {
        workload::Scope scope(recorder);
        batch(g.samples,true);
    }
    load.finish();
    check_budget(limit);
    if (g.background && !w.bulk) throw std::runtime_error("no background progress in measured window");
    const auto& summary=recorder.finish();
    w.seen=summary.recorded;
    if (summary.recorded!=g.samples || summary.dropped || summary.failed)
        throw std::runtime_error("incomplete workload trace");
    std::ranges::sort(latencies);
    auto q=[&](Count permille) { return latencies[(latencies.size()*permille-1)/1000]; };
    w.p50=q(500); w.p95=q(950); w.p99=q(990); w.p999=q(999); w.maximum=latencies.back();
    return w;
}
} // namespace axon::inference::detail
