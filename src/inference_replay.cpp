#include "inference_session_detail.hpp"
#include <axon/workload_trace.hpp>
#include <algorithm>
#include <bit>
#include <cmath>
#include <latch>
#include <numeric>
#include <thread>

namespace axon::inference::detail {
namespace {
using Time=clock::time_point;
using Ns=std::chrono::nanoseconds;
using Count=std::uint64_t;
using Input=std::span<const float>;
Count ns(clock::duration d) { return std::chrono::duration_cast<Ns>(d).count(); }
} // namespace

result<task::SlotTicket> ReleaseGate::submit(DeadlineService& worker,const context& ctx,Input x,
                                              Time arrival,Count period,unsigned burst) noexcept {
    if (!period) return worker.try_submit(ctx,x);
    if (accepted && arrival<last) return std::unexpected(failure{status::invalid,delivery::not_sent});
    // A new burst opens only after a full period from the prior burst's
    // first accepted release. A late wakeup cannot spend future credits.
    const unsigned used=accepted && ns(arrival-origin)<period ? accepted : 0;
    if (used>=burst && clock::now()<ctx.deadline && !ctx.stop.stop_requested())
        return std::unexpected(failure{status::denied,delivery::not_sent});
    auto ticket=worker.try_submit(ctx,x);
    if (ticket) {
        if (!used) origin=arrival;
        accepted=used+1;
        last=arrival;
    }
    return ticket;
}

Arrivals::Arrivals(const Goal& g) {
    if (!g.burst || g.burst>256 || g.repeats<2 || g.repeats>16)
        throw std::invalid_argument("burst must be 1..256 and repeats 2..16");
    if (!g.fixed_arrivals()) {
        if (g.burst!=1 || g.repeats!=2 || g.background_period_ns || g.min_background_per_second)
            throw std::invalid_argument("arrival settings require both deadline and period");
        return;
    }
    // plan() bounds samples and intervals before constructing the timeline.
    horizon=((g.samples-1)/g.burst+1)*g.period_ns;
    if (g.background) {
        if (!g.background_period_ns) throw std::invalid_argument("missing background interval");
        const Count background_count=1+(horizon-1)/g.background_period_ns;
        if (background_count>65536)
            throw std::invalid_argument("more than 65536 scheduled background arrivals");
        background.reserve(background_count);
        for (Count i=0;i<background_count;++i) background.push_back(i*g.background_period_ns);
    }
    foreground.reserve(g.samples);
    for (unsigned i=0;i<g.samples;++i) foreground.push_back((i/g.burst)*g.period_ns);
}

void Window::observe_delivery(Time offered,Time published,const DeadlineCompletion& done,
                              Time taken,Time consumed) {
    // Actual enqueue lies in [publish_begin, published]. Queue and service
    // are measured inside SlotWorker. Charge any unmeasured enqueue preamble
    // to collection so that the five raw intervals cover offer to consumption.
    const auto first=done.publish_begin;
    if (first<offered || published<first || taken<published || consumed<taken ||
        done.queue_ns>ns(taken-first) || done.service_ns>ns(taken-first)-done.queue_ns)
        throw std::logic_error("inconsistent arrival timing");
    const auto work=done.queue_ns+done.service_ns;
    const auto collect=ns(taken-first)-work;
    max_submit_ns=std::max(max_submit_ns,ns(first-offered));
    max_queue_ns=std::max(max_queue_ns,done.queue_ns);
    max_service_ns=std::max(max_service_ns,done.service_ns);
    max_collect_ns=std::max(max_collect_ns,collect);
    max_consume_ns=std::max(max_consume_ns,ns(consumed-taken));

    // The FIFO worker cannot start this ticket until the preceding one
    // finishes. Likewise the producer cannot take it until the previous
    // consumption finishes. Subtract only overlap guaranteed even at the
    // latest possible enqueue. Do not charge producer lag a second time,
    // since admission already checks the remaining absolute deadline.
    const auto queued=previous_finish_floor>published ? ns(previous_finish_floor-published) : 0;
    const auto held=previous_consumed>published ? ns(previous_consumed-published) : 0;
    max_dispatch_ns=std::max(max_dispatch_ns,done.queue_ns-std::min(done.queue_ns,queued));
    max_unshared_collect_ns=std::max(max_unshared_collect_ns,
                                    collect-std::min(collect,held>work ? held-work : 0));
    previous_finish_floor=first+Ns(work);
    previous_consumed=consumed;

    // Reserve the sum of stage maxima per uncollected request. Overflow
    // denies admission, and zero-duration clock ticks cannot disable it.
    reservation_ns=0;
    for (auto cost:{max_submit_ns,max_dispatch_ns,max_service_ns,max_unshared_collect_ns,max_consume_ns})
        reservation_ns+=std::min<Count>(cost,INT64_MAX-reservation_ns);
    if (!reservation_ns) reservation_ns=1;
}

namespace {
void warm(Prepared& engine,const Goal& g,Input x,Input expected) {
    for (unsigned i=0;i<g.warmup;++i) {
        auto ticket=engine.worker->try_submit({Time::max()},x);
        if (!ticket) throw std::runtime_error("arrival warmup refused");
        for (;;) {
            auto done=engine.worker->try_take();
            if (done) {
                if (done->ticket!=*ticket || !done->outcome || done->uncertain ||
                    !matches_reference(done->outcome->values(),expected))
                    throw std::runtime_error("arrival warmup failed");
                break;
            }
            if (done.error()!=status::busy) throw std::runtime_error("arrival worker unavailable");
            std::this_thread::yield();
        }
    }
}

// The bulk lane is synchronous. Never shift future arrivals to accommodate it.
// A missed service opportunity expires at the next release or the window end.
void replay_background(Prepared& engine,const Goal& g,const Arrivals& a,Time epoch,Input x,
                       Input expected,std::span<float> output,ArrivalStats& stats) {
    const auto end=epoch+Ns(a.horizon);
    for (auto offset:a.background) {
        const auto release=epoch+Ns(offset);
        const auto due=std::min(end,release+Ns(g.background_period_ns));
        std::this_thread::sleep_until(release);
        const auto start=clock::now();
        stats.observe(ns(start-release));
        if (start>=due || stats.errors || stats.uncertain) { ++stats.skipped; continue; }
        ++stats.submitted;
        try {
            engine.background(x,output);
            const double sum=std::accumulate(output.begin(),output.end(),0.);
            const auto consumed=clock::now();
            const bool ok=std::isfinite(sum) && matches_reference(output,expected);
            stats.complete(ok,status::internal,false,false,consumed>=due,consumed<end);
        } catch (...) {
            stats.complete(false,status::internal,true,false,false,false);
        }
    }
}
} // namespace

Window replay_arrivals(Prepared& engine,const Candidate& plan,const Goal& g,const Arrivals& a,
                       std::array<Input,2> inputs,std::array<Input,2> references,bool alternate,unsigned round) {
    if (!engine.worker || !a.horizon) throw std::logic_error("fixed arrivals require a queued engine");
    Window w{};
    w.setup=engine.setup_ns;
    w.horizon=a.horizon;
    if (alternate) w.canary_submitted.emplace();
    auto probe_index=[&](unsigned index) { return alternate ? (index+round)%2 : 0u; };
    const auto first=probe_index(0);
    const auto x=inputs[first], expected=references[first];
    const auto bulk_input=inputs[1-first], bulk_expected=references[1-first];
    auto& fg=w.foreground;
    auto& bg=w.background;
    struct Pending { Time release,offered,published; unsigned index; task::SlotTicket ticket; };
    std::vector<Pending> pending(plan.slots);
    std::vector<float> y(expected.size()), bulk(g.background ? bulk_expected.size() : 0);
    std::vector<Count> latencies(g.samples);
    workload::Recorder recorder({.capacity=std::bit_ceil(g.samples),.async=false});
    ReleaseGate gate{};
    warm(engine,g,x,expected);
    if (g.background) for (unsigned i=0;i<g.warmup;++i) {
        engine.background(bulk_input,bulk);
        if (!matches_reference(bulk,bulk_expected)) throw std::runtime_error("background warmup failed");
    }

    Time epoch;
    std::latch ready(g.background ? 1 : 0), launch(1);
    std::jthread caller;

    auto record=[&](unsigned index,Time release,bool delivered) {
        workload::detail::Ticket ticket(workload::Kind::Inference);
        if (auto* e=ticket.event) {
            e->op=1;
            e->correlation=index+1;
            e->begin_ns=ns(release.time_since_epoch());
            e->deadline_ns=g.deadline_ns;
            e->device=plan.options.device;
            e->bits=32;
            e->rows=engine.output.rows;
            e->columns=engine.output.cols;
            e->bytes=expected.size_bytes();
            if (delivered) ticket.success();
        }
    };
    {
        workload::Scope scope(recorder);
        if (g.background) caller=std::jthread([&] {
            ready.count_down();
            launch.wait();
            replay_background(engine,g,a,epoch,bulk_input,bulk_expected,bulk,bg);
        });
        ready.wait();
        epoch=clock::now()+std::chrono::microseconds(250);
        const Time stop=epoch+Ns(a.horizon);
        launch.count_down();
        unsigned next=0, collected=0;
        while (next<g.samples || collected<fg.submitted) {
            // Offer the entire due burst before polling. A completed but uncollected
            // ticket still occupies a slot in the actual DeadlineService.
            if (next<g.samples) {
                const auto release=epoch+Ns(a.foreground[next]);
                if (fg.submitted==collected) std::this_thread::sleep_until(release);
                const auto now=clock::now();
                if (now>=release) {
                    const auto index=next++;
                    const auto due=release+Ns(g.deadline_ns);
                    fg.observe(ns(now-release));
                    if (now>=due) {
                        ++fg.skipped;
                        record(index,release,false);
                        continue;
                    }
                    // Index by the scheduled arrival, including skipped offers.
                    // Every candidate sees the same input at a given offset.
                    const auto probe=probe_index(index);
                    auto id=gate.submit(*engine.worker,{due},inputs[probe],release,
                                        g.mode==Mode::strict ? g.period_ns : 0,g.burst);
                    if (id) {
                        if (w.canary_submitted) ++(*w.canary_submitted)[probe];
                        pending[fg.submitted%plan.slots]={release,now,clock::now(),index,*id};
                        ++fg.submitted;
                    } else {
                        fg.reject(id.error().reason);
                        record(index,release,false);
                    }
                    continue;
                }
            }
            auto done=engine.worker->try_take();
            if (!done) {
                if (done.error()!=status::busy) throw std::runtime_error("arrival worker unavailable");
                std::this_thread::yield();
                continue;
            }
            const auto& p=pending[collected++%plan.slots];
            if (p.ticket!=done->ticket) throw std::runtime_error("out-of-order arrival completion");
            bool ok=false;
            const auto taken=clock::now();
            auto consumed=taken;
            if (done->outcome && !done->uncertain) {
                auto values=done->outcome->values();
                if (values.size()==y.size()) {
                    std::ranges::copy(values,y.begin());
                    const double sum=std::accumulate(y.begin(),y.end(),0.);
                    consumed=clock::now();
                    const auto reference=references[probe_index(p.index)];
                    ok=std::isfinite(sum) && matches_reference(y,reference);
                }
            }
            if (ok) {
                w.observe_delivery(p.offered,p.published,*done,taken,consumed);
                latencies[fg.delivered]=std::max<Count>(1,ns(consumed-p.release));
            }
            const auto error=done->outcome ? status::internal : done->outcome.error().reason;
            fg.complete(ok,error,done->uncertain,done->late,consumed>=p.release+Ns(g.deadline_ns),consumed<stop);
            record(p.index,p.release,ok);
        }
    }
    if (caller.joinable()) caller.join();
    std::this_thread::sleep_until(epoch+Ns(a.horizon));
    w.elapsed=ns(clock::now()-epoch);
    const auto& summary=recorder.finish();
    if (summary.recorded!=g.samples || summary.dropped || summary.failed!=g.samples-fg.delivered)
        throw std::runtime_error("incomplete scheduled workload events");
    w.seen=fg.offered;
    w.bulk=bg.within_window;
    w.misses=w.seen-fg.on_time;
    if (!fg.balanced() || !bg.balanced() || fg.offered!=g.samples || bg.offered!=a.background.size())
        throw std::runtime_error("incomplete scheduled arrival accounting");
    if (fg.delivered) {
        latencies.resize(fg.delivered);
        std::ranges::sort(latencies);
        auto q=[&](Count p){ return latencies[(latencies.size()*p-1)/1000]; };
        w.p50=q(500); w.p95=q(950); w.p99=q(990); w.p999=q(999); w.maximum=latencies.back();
    }
    const bool progress=g.min_background_per_second ?
        bg.meets_rate(g.min_background_per_second,a.horizon) : bg.within_window==bg.offered;
    w.passed=!w.misses && (!g.latency_ns || w.p99<=g.latency_ns) && progress && !bg.errors && !bg.uncertain;
    return w;
}
} // namespace axon::inference::detail
