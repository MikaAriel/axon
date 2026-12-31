#include <axon/db/inference.hpp>
#include <algorithm>
#include <cmath>
#include <thread>

namespace axon::db {
namespace {
using Time = clock::time_point;
using State = CycleState;
struct Job {
    Time arrival{};
    Cycle cycle{};
};
using Queue = task::SlotWorker<Job, CycleResult>;
using Stage = trace::Stage;

struct Engine {
    PipelineSpec spec;
    inference::Session session;
    ReceiptStore store;
    std::vector<float> input, output;
    std::uint64_t sequence{};

    explicit Engine(PipelineSpec s)
        : spec(std::move(s)),
          session(spec.example.empty() ? inference::Session::prepare(spec.model, spec.goal)
                                       : inference::Session::prepare(spec.model, spec.example, spec.goal)),
          store(spec.sink, spec.limits), input(session.input().size()),
          output(session.queued() ? 0 : session.output().size()) {}

    std::optional<State> compute(const context& ctx, CycleResult& r,
                                 std::optional<inference::ResultLease>& lease) {
        trace::Timer timer(Stage::inference);
        if (!session.queued()) {
            r.session_sequence = ++sequence;
            session.run(input, output);
        } else {
            auto ticket = session.try_submit(ctx, input);
            if (!ticket) {
                if (ticket.error().reason == status::expired) return State::expired;
                if (ticket.error().reason == status::cancelled) return State::cancelled;
                return State::rejected;
            }
            for (;;) {
                auto done = session.try_take();
                if (!done && done.error() == status::busy) {
                    std::this_thread::yield();
                    continue;
                }
                if (!done || done->ticket != *ticket) return State::uncertain;
                r.session_sequence = ++sequence;
                if (done->uncertain) return State::uncertain;
                if (done->late || done->delivery_late) return State::expired;
                if (!done->outcome) return State::inference_error;
                lease.emplace(std::move(*done->outcome));
                break;
            }
        }
        r.output_bytes = lease ? lease->values().size_bytes() : output.size()*sizeof(float);
        return std::nullopt;
    }

    State process(const context& ctx, CycleResult& r) {
        const auto cycle = r.request;
        auto stopped = [&] { return ctx.stop.stop_requested() || clock::now() >= ctx.deadline; };
        auto stop_reason = [&] { return ctx.stop.stop_requested() ? State::cancelled : State::expired; };
        State failure = State::read_error;
        try {
            {
                trace::Timer timer(Stage::read);
                std::ranges::fill(input, std::numeric_limits<float>::quiet_NaN());
                if (!spec.load(cycle, input) || !spec.current(cycle)) return State::stale;
                if (!std::ranges::all_of(input, [](float x) { return std::isfinite(x); }))
                    return State::invalid;
                r.input_bytes = input.size()*sizeof(float);
                r.read_queries = r.sample[Stage::query].calls;
            }
            if (stopped()) return stop_reason();
            failure = State::inference_error;
            // The queued service owns the output. Encode into an owning
            // record before releasing the lease, including on exceptions.
            std::optional<inference::ResultLease> lease;
            if (const auto computed = compute(ctx, r, lease)) return *computed;
            if (stopped()) return stop_reason();
            const auto values = lease ? lease->values() : std::span<const float>(output);
            if (!std::ranges::all_of(values, [](float x) { return std::isfinite(x); }))
                return State::invalid;
            failure = State::invalid;
            ResultRecord result = spec.encode(cycle, values);
            lease.reset();
            r.payload_bytes = result.payload.size();
            if (!spec.current(cycle)) return State::stale;
            if (stopped()) return stop_reason();
            failure = State::write_error;
            {
                trace::Timer timer(Stage::record);
                const auto [written, inserted] = store.insert_once(result);
                if (written == ReceiptState::unknown) return State::uncertain;
                if (written == ReceiptState::conflict) return State::conflict;
                if (written != ReceiptState::committed && written != ReceiptState::consumed)
                    return State::write_error;
                r.committed = true;
                r.recorded = clock::now();
                if (written == ReceiptState::consumed) {
                    r.acknowledged = true;
                    return State::duplicate;
                }
                // A previous consumer may have completed an external effect
                // without recording its acknowledgement. Never redispatch it.
                if (!inserted) return State::uncertain;
            }
            failure = State::consumer_error;
            {
                trace::Timer timer(Stage::consume);
                if (stopped()) return stop_reason();
                const auto stored = store.lookup(result.request_id);
                if (!stored || *stored != result) return State::conflict;
                if (!spec.current(cycle)) return State::stale;
                if (stopped()) return stop_reason();
                failure = State::uncertain;
                if (!spec.consume(cycle, *stored)) return State::consumer_error;
            }
            // The consuming callback has already succeeded. Always try to
            // persist that fact, even if the remaining time is now negative.
            trace::Timer timer(Stage::ack);
            const auto ack = store.acknowledge(result);
            if (ack == ReceiptState::conflict) return State::conflict;
            if (ack != ReceiptState::consumed) return State::uncertain;
            r.acknowledged = true;
            return State::consumed;
        } catch (const Error& e) {
            if (failure == State::read_error && e.code == ErrorCode::timeout && stopped())
                return stop_reason();
            return failure;
        } catch (...) { return failure; }
    }
};

std::uint64_t epoch_seconds() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}
} // namespace

struct InferencePipeline::Impl {
    std::string explanation, key, route;
    std::uint64_t measured{}, ttl{}, deadline_ns{}, period_ns{};
    std::uint32_t burst{}, issued{};
    std::size_t outstanding{}; // producer only, including completed but uncollected tickets
    Time last{};
    const std::thread::id owner = std::this_thread::get_id();
    PerformanceGuard guard;
    std::exception_ptr startup_error;
    Queue worker;

    Impl(PipelineSpec spec, task::SlotOptions options)
        : guard([&] {
              auto g=spec.goal.guard;
              if (!g.target_ns) g.target_ns=spec.goal.latency_ns;
              return g;
          }()), worker(std::move(options),
                 [this, spec = std::move(spec), engine = std::unique_ptr<Engine>{}]
                 (const context& ctx, const Job& job, task::SlotTicket) mutable -> result<CycleResult> {
                     if (!engine) {
                         try {
                             engine = std::make_unique<Engine>(std::move(spec));
                             explanation = engine->session.explain();
                             key = engine->session.profile_key();
                             route = engine->session.selected_route();
                         } catch (...) { startup_error = std::current_exception(); }
                         return CycleResult{};
                     }
                     CycleResult r{.request = job.cycle, .arrival = job.arrival};
                     trace::Scope scope(r.sample, ctx.deadline);
                     r.state = engine->process(ctx, r);
                     r.finished = clock::now();
                     r.late = r.finished >= ctx.deadline;
                     return r;
                 }) {
        if (!worker.try_submit({Time::max()}, {})) throw std::runtime_error("DB worker startup rejected");
        for (;;) {
            auto done = worker.try_take();
            if (done) {
                if (startup_error) std::rethrow_exception(startup_error);
                if (!done->outcome) throw std::runtime_error("DB worker startup failed");
                break;
            }
            if (done.error() != status::busy) throw std::runtime_error("DB worker unavailable");
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
};

std::uint64_t session_binding(std::string_view key, std::string_view route) {
    if (key.size()!=64 || key.find_first_not_of("0123456789abcdef")!=std::string_view::npos ||
        route.empty() || route.size()>60)
        throw std::invalid_argument("incomplete session identity");
    std::uint64_t id=14695981039346656037ULL;
    for (auto part : {key,route})
        for (unsigned char c : part) id=(id^c)*1099511628211ULL;
    return id;
}

InferencePipeline::InferencePipeline(PipelineSpec spec, task::SlotOptions options) {
    if (!spec.load || !spec.current || !spec.encode || !spec.consume ||
        options.realtime.scheduler != task::Scheduler::normal)
        throw std::invalid_argument("incomplete DB pipeline or nonstandard scheduler");
    impl_ = std::make_unique<Impl>(std::move(spec), std::move(options));
}
InferencePipeline::~InferencePipeline() = default;
InferencePipeline::InferencePipeline(InferencePipeline&&) noexcept = default;
InferencePipeline& InferencePipeline::operator=(InferencePipeline&&) noexcept = default;
InferencePipeline InferencePipeline::prepare_fixed(PipelineSpec spec, task::SlotOptions options) {
    return InferencePipeline(std::move(spec), std::move(options));
}
InferencePipeline InferencePipeline::prepare(PipelineSpec spec, const PathPlan& plan, const PathKey& key,
                                              PathPolicy policy) {
    return prepare(std::move(spec), plan, key, policy, {.slots = key.concurrency});
}
InferencePipeline InferencePipeline::prepare(PipelineSpec spec, const PathPlan& plan, const PathKey& key,
                                              PathPolicy policy, task::SlotOptions options) {
    if (plan.require_qualified(key, epoch_seconds(), policy) != spec.candidate_id ||
        options.slots != key.concurrency || spec.sink.driver() != key.batch.driver ||
        spec.goal.expected_calls != key.expected_calls || key.deadline_ns > INT64_MAX ||
        session_binding(spec.goal.require_key, spec.goal.require_route) != key.model)
        throw std::invalid_argument("DB route or session binding mismatch");
    auto out = prepare_fixed(std::move(spec), std::move(options));
    (void)plan.require_qualified(key, epoch_seconds(), policy);
    out.impl_->measured = plan.measured_at();
    out.impl_->ttl = policy.max_age_seconds;
    out.impl_->deadline_ns = key.deadline_ns;
    out.impl_->period_ns = key.period_ns;
    out.impl_->burst = key.burst;
    out.impl_->explanation = plan.explain() + "\n" + out.impl_->explanation;
    return out;
}
result<CycleResult> InferencePipeline::run(Cycle cycle, clock::duration timeout) noexcept {
    if (timeout <= clock::duration::zero()) {
        if (std::this_thread::get_id()==impl_->owner)
            impl_->guard.observe({.missed=true,.rejected=true});
        return std::unexpected(failure{status::expired, delivery::not_sent});
    }
    const auto arrival = clock::now();
    const auto due = arrival > Time::max() - timeout ? Time::max() : arrival + timeout;
    return run_at(arrival, {due}, cycle);
}

result<CycleResult> InferencePipeline::run_at(Time arrival, const context& ctx, Cycle cycle) noexcept {
    if (std::this_thread::get_id() != impl_->owner)
        return std::unexpected(failure{status::invalid, delivery::not_sent});
    if (impl_->outstanding) {
        impl_->guard.observe({.rejected=true});
        return std::unexpected(failure{status::busy, delivery::not_sent});
    }
    const auto ticket = try_submit_at(arrival, ctx, cycle);
    if (!ticket) return std::unexpected(ticket.error());
    for (;;) {
        auto done = try_take();
        if (!done && done.error() == status::busy) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
            continue;
        }
        if (!done || done->ticket != *ticket)
            return std::unexpected(failure{status::internal, delivery::uncertain});
        if (done->outcome && done->late) done->outcome->late = true;
        return done->outcome;
    }
}

result<task::SlotTicket> InferencePipeline::try_submit_at(Time arrival, const context& ctx,
                                                         Cycle cycle) noexcept {
    if (std::this_thread::get_id()!=impl_->owner || !cycle.id || !cycle.snapshot || !cycle.state || arrival < Time{} || arrival > clock::now() ||
        ctx.deadline <= arrival)
        return std::unexpected(failure{status::invalid, delivery::not_sent});
    auto deny = [&]() -> result<task::SlotTicket> {
        impl_->guard.observe({.rejected=true});
        return std::unexpected(failure{status::denied, delivery::not_sent});
    };
    auto deadline = ctx.deadline;
    if (impl_->measured) {
        const auto now = epoch_seconds();
        if (now < impl_->measured || now - impl_->measured >= impl_->ttl)
            return deny();
        auto span = std::chrono::nanoseconds(impl_->deadline_ns);
        if (arrival <= Time::max()-span) deadline = std::min(deadline,arrival+span);
    }
    // Same timestamp for a burst. Do not reset the budget for a delayed
    // producer and do not admit out-of-order or faster-than-profile traffic.
    const bool same = arrival == impl_->last;
    if (impl_->measured && impl_->issued &&
        (same ? impl_->issued >= impl_->burst :
                arrival - impl_->last < std::chrono::nanoseconds(impl_->period_ns)))
        return deny();
    auto ticket = impl_->worker.try_submit({deadline, ctx.stop}, Job{arrival, cycle});
    if (ticket) ++impl_->outstanding;
    else impl_->guard.observe({.missed=ticket.error().reason==status::expired,.rejected=true});
    if (ticket && impl_->measured) {
        impl_->issued = same ? impl_->issued + 1 : 1;
        impl_->last = arrival;
    }
    return ticket;
}
std::expected<task::SlotCompletion<CycleResult>,status> InferencePipeline::try_take() noexcept {
    auto done = impl_->worker.try_take();
    if (done) {
        --impl_->outstanding;
        if (done->outcome) {
            const auto& r=*done->outcome;
            // Aggregate disjoint top-level stages only. Query/decode can nest.
            const auto db=r.sample[Stage::read].ns+r.sample[Stage::record].ns+r.sample[Stage::ack].ns;
            const auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(r.finished-r.arrival);
            impl_->guard.observe({.elapsed_ns=static_cast<std::uint64_t>(elapsed.count()),
                .queue_ns=done->queue_ns,.db_ns=db,.inference_ns=r.sample[Stage::inference].ns,
                .missed=r.late || done->late || r.state==State::expired,
                .failed=r.state!=State::consumed || !r.committed || !r.acknowledged});
        } else {
            impl_->guard.observe({.missed=done->late || done->outcome.error().reason==status::expired,
                                  .failed=true});
        }
    }
    return done;
}
result<void> InferencePipeline::cancel(task::SlotTicket ticket) noexcept { return impl_->worker.cancel(ticket); }
std::string_view InferencePipeline::session_key() const noexcept { return impl_->key; }
std::string_view InferencePipeline::session_route() const noexcept { return impl_->route; }
GuardSnapshot InferencePipeline::performance() const {
    if (std::this_thread::get_id()!=impl_->owner) throw std::logic_error("performance requires DB producer");
    return impl_->guard.snapshot();
}
bool InferencePipeline::try_background_credit() noexcept {
    return std::this_thread::get_id()==impl_->owner && impl_->guard.try_background();
}
const std::string& InferencePipeline::explain() const noexcept { return impl_->explanation; }
} // namespace axon::db
