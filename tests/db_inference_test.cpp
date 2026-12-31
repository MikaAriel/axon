#include <axon/db/inference.hpp>
#include <axon/db/reader.hpp>
#include "../tools/db_fixture.hpp"

#include <algorithm>
#include <array>
#include <semaphore>
#include <source_location>
#include <thread>

using namespace axon::db;
using namespace std::chrono_literals;

namespace {
using Clock = axon::clock;
using State = CycleState;
using Stage = trace::Stage;
using axon::status;

void check(bool ok, std::source_location loc = std::source_location::current()) {
    if (!ok) throw std::runtime_error("DB inference check failed at " + std::to_string(loc.line()));
}
template <class E> void fails(auto f) {
    try {
        f();
    } catch (const E&) {
        return;
    }
    throw std::runtime_error("expected DB inference rejection");
}

enum Case : std::uint64_t {
    ok = 1, missing, stale_input, stale_output, stale_record, partial, bad_key, encode_error,
    consumer_reject, consumer_throw, consumer_slow, read_slow, blocking, queued, async_ok, sync_ok
};
Cycle request(Case id) { return {id, 7, 1}; }
constexpr std::array<float, 8> answer{1, 0, 3, 0, 0, 6, 0, 8};

ResultRecord result_for(Cycle cycle, std::span<const float> values = answer) {
    auto bytes = std::as_bytes(values);
    return {std::to_string(cycle.id), std::to_string(cycle.snapshot) + "/" + std::to_string(cycle.state),
            Blob(bytes.begin(), bytes.end())};
}

void finish_late() {
    check(trace::deadline() < Clock::now() + 1s);
    std::this_thread::sleep_until(trace::deadline() + 1ms);
}

struct App {
    fixture::Directory directory;
    Pool source{PoolOptions{.driver = Driver::sqlite, .database = ":memory:"}};
    Pool sink{PoolOptions{.driver = Driver::sqlite, .database = ":memory:"}};
    std::optional<Reader> reader;
    std::binary_semaphore entered{0}, resume{0};
    unsigned seen{}, calls{};

    App() {
        source.acquire().query("CREATE TABLE src(k INTEGER,rev INTEGER,a,b,c,d)");
        source.acquire().query("INSERT INTO src VALUES (2,7,-5,6,-7,8),(1,7,1,-2,3,-4)");
        reader.emplace(source, "SELECT k,rev,a,b,c,d FROM src WHERE rev=:rev ORDER BY k");
        ReceiptStore::create_schema(sink);
    }

    PipelineSpec spec() {
        return {
            .sink = sink,
            .model = directory.model(2),
            .load = [this](Cycle cycle, std::span<float> input) {
                seen = 0;
                if (cycle.id == missing) return false;
                if (cycle.id == partial) {
                    input.front() = 1;
                    return true; // stale bytes in the remaining input must be rejected
                }
                const std::int64_t keys[]{1, 7, cycle.id == bad_key ? 1 : 2, 7};
                reader->read_into({input, 2, 4, 0, keys},
                                  {{"rev", static_cast<std::int64_t>(cycle.snapshot)}});
                if (cycle.id == read_slow) finish_late();
                if (cycle.id == blocking) {
                    entered.release();
                    if (!resume.try_acquire_for(5s)) return false;
                }
                return true;
            },
            .current = [this](Cycle cycle) {
                ++seen;
                return !((cycle.id == stale_input && seen == 1) ||
                         (cycle.id == stale_output && seen == 2) ||
                         (cycle.id == stale_record && seen == 3));
            },
            .encode = [](Cycle cycle, std::span<const float> output) {
                if (cycle.id == encode_error) throw std::invalid_argument("encoding rejected");
                check(std::ranges::equal(output, answer));
                return result_for(cycle, output);
            },
            .consume = [this](Cycle cycle, const ResultRecord& record) {
                ++calls;
                if (cycle.id == consumer_throw) throw std::runtime_error("lost consumer reply");
                if (cycle.id == consumer_slow) finish_late();
                return record == result_for(cycle) && cycle.id != consumer_reject;
            },
            .goal = {.warmup = 2, .samples = 4}
        };
    }
};

auto take(InferencePipeline& p) {
    const auto end = Clock::now() + 5s;
    for (;;) {
        auto done = p.try_take();
        if (done) return *done;
        check(done.error() == status::busy && Clock::now() < end);
        std::this_thread::sleep_for(50us);
    }
}

CycleResult run(InferencePipeline& p, Case id, State expected, std::uint64_t state = 1) {
    const auto arrival = Clock::now() - 1ms;
    const auto deadline = Clock::now() + ((id == consumer_slow || id == read_slow) ? 250ms : 5s);
    const auto ticket = p.try_submit_at(arrival, {deadline}, {id, 7, state});
    check(ticket.has_value());
    auto done = take(p);
    check(done.ticket == *ticket && done.outcome.has_value());
    auto r = *done.outcome;
    check(r.state == expected && r.request.id == id && r.arrival == arrival && r.finished >= arrival);
    check(!r.acknowledged || r.committed);
    check(r.late == (r.finished >= deadline));
    return r;
}

void setup(App& app) {
    auto spec = app.spec();
    fails<std::runtime_error>([&] { InferencePipeline::prepare(spec, {}, {}); });
    auto missing = spec;
    missing.consume = {};
    fails<std::invalid_argument>([&] { InferencePipeline::prepare_fixed(missing); });
    auto bad = spec;
    bad.goal.samples = 1;
    fails<std::invalid_argument>([&] { InferencePipeline::prepare_fixed(bad); });
    spec.sink = Pool(PoolOptions{.driver = Driver::sqlite, .database = ":memory:"});
    fails<Error>([&] { InferencePipeline::prepare_fixed(spec); }); // no implicit schema creation
    check(!app.sink.stats().checked_out && !spec.sink.stats().checked_out);
}

void queue(App& app, InferencePipeline& p) {
    const auto now = Clock::now();
    const axon::context ctx{now + 5s};
    check(p.try_submit_at(now, ctx, {}).error().reason == status::invalid);
    check(p.try_submit_at(now + 1h, ctx, request(ok)).error().reason == status::invalid);
    check(p.try_submit_at(now, {now}, request(ok)).error().reason == status::invalid);
    check(p.try_submit_at(now - 2s, {now - 1s}, request(ok)).error().reason == status::expired);

    // Hold the first job inside load, filling the second slot deterministically.
    std::stop_source stop;
    auto first = p.try_submit_at(now, {ctx.deadline, stop.get_token()}, request(blocking));
    check(first && app.entered.try_acquire_for(2s));
    auto busy = p.run(request(ok), 5s);
    check(!busy && busy.error().reason == status::busy && busy.error().sent == axon::delivery::not_sent);
    auto second = p.try_submit_at(now, ctx, request(queued));
    check(second && p.try_submit_at(now, ctx, request(ok)).error().reason == status::busy);
    check(p.cancel(*first).error().reason == status::busy);
    check(p.cancel(*second).has_value());
    stop.request_stop();
    app.resume.release();
    auto a = take(p);
    check(p.run_at(now, ctx, request(ok)).error().reason == status::busy);
    auto b = take(p);
    check(a.ticket == *first && a.outcome && a.outcome->state == State::cancelled && !a.outcome->committed);
    check(b.ticket == *second && !b.outcome && b.outcome.error().reason == status::cancelled);
    check(p.cancel(*second).error().reason == status::invalid && p.try_take().error() == status::busy);
}

void synchronous(App& app) {
    auto p = InferencePipeline::prepare_fixed(app.spec(), {.slots = 3});
    const auto now = Clock::now();
    check(p.run({}, 1s).error().reason == status::invalid);
    check(p.run(request(ok), 0ms).error().reason == status::expired);
    check(p.performance().rejections==1 && p.performance().misses==1);
    check(p.run_at(now - 2s, {now - 1s}, request(ok)).error().reason == status::expired);
    check(p.run_at(now + 1h, {now + 2h}, request(ok)).error().reason == status::invalid);
    std::stop_source stop;
    stop.request_stop();
    auto refused = p.run_at(now, {now + 5s, stop.get_token()}, request(ok));
    check(!refused && refused.error().reason == status::cancelled &&
          refused.error().sent == axon::delivery::not_sent);
    std::jthread wrong_owner([&] { check(p.run(request(ok), 1s).error().reason == status::invalid); });
    wrong_owner.join();

    auto good = p.run(request(sync_ok), Clock::duration::max());
    check(good && good->on_time() && good->request.id == sync_ok);
    auto duplicate = p.run(request(sync_ok), 5s);
    check(duplicate && !duplicate->on_time() && duplicate->state == State::duplicate);
    auto stale = p.run(request(stale_input), 5s);
    check(stale && !stale->on_time() && stale->state == State::stale);

    const auto arrival = Clock::now() - 1ms;
    const auto deadline = Clock::now() + 250ms;
    auto late = p.run_at(arrival, {deadline}, request(consumer_slow));
    check(late && late->state == State::consumed && late->arrival == arrival && late->finished >= deadline);
    check(late->late && !late->on_time() && late->acknowledged && late->sample[Stage::ack].calls == 1);
    check(p.try_take().error() == status::busy);

    // The first job has completed by the time the second starts. Neither
    // ticket may be consumed by the blocking API even with spare queue space.
    std::stop_source running;
    auto first = p.try_submit_at(now, {now + 5s}, request(ok));
    auto second = p.try_submit_at(now, {now + 5s, running.get_token()}, request(blocking));
    check(first && second && app.entered.try_acquire_for(2s));
    check(p.run(request(ok), 5s).error().reason == status::busy);
    auto completed = take(p);
    check(completed.ticket == *first && completed.outcome && completed.outcome->state == State::duplicate);
    running.request_stop();
    app.resume.release();
    check(take(p).ticket == *second);
    auto resumed = p.run(request(ok), 5s);
    check(resumed && resumed->state == State::duplicate);
}

void cycles(App& app) {
    auto p = InferencePipeline::prepare_fixed(app.spec(), {.slots = 2});
    check(!p.explain().empty());
    auto r = run(p, ok, State::consumed);
    check(!r.late && r.acknowledged && r.session_sequence && app.calls == 1);
    check(r.recorded >= r.arrival && r.finished >= r.recorded);
    check(r.input_bytes == 32 && r.output_bytes == 32 && r.payload_bytes == 32);
    for (auto stage : {Stage::read, Stage::inference, Stage::record, Stage::consume, Stage::ack})
        check(r.sample[stage].calls == 1);
    check(r.sample[Stage::query].calls == 4 && r.sample[Stage::decode].calls == 2);
    auto duplicate = run(p, ok, State::duplicate);
    check(duplicate.acknowledged && !duplicate.sample[Stage::consume].calls);
    check(!run(p, ok, State::conflict, 2).committed && app.calls == 1);
    check(!run(p, missing, State::stale).session_sequence);
    check(!run(p, stale_input, State::stale).session_sequence);
    check(!run(p, stale_output, State::stale).committed);
    check(run(p, stale_record, State::stale).committed && app.calls == 1);
    check(!run(p, partial, State::invalid).session_sequence);
    check(!run(p, bad_key, State::read_error).committed);
    check(!run(p, encode_error, State::invalid).committed);
    check(!run(p, consumer_reject, State::consumer_error).acknowledged);
    auto unknown = run(p, consumer_throw, State::uncertain);
    check(unknown.committed && !unknown.acknowledged);
    const auto attempts=app.calls;
    check(run(p, consumer_throw, State::uncertain).committed);
    check(app.calls==attempts); // ambiguous earlier delivery is never repeated
    auto expired = run(p, read_slow, State::expired);
    check(expired.late && !expired.session_sequence && !expired.committed);
    queue(app, p);
}

// Synthetic evidence exercises the admission contract only.
void binding(App& app) {
    auto spec = app.spec();
    spec.candidate_id = 7;
    {
        auto fixed = InferencePipeline::prepare_fixed(spec);
        spec.goal.require_key = fixed.session_key();
        spec.goal.require_route = fixed.session_route();
    }
    const auto model = session_binding(spec.goal.require_key, spec.goal.require_route);
    const auto now = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
    PathKey key{.batch={.driver=Driver::sqlite,.client_version=1,.server_version=1,
                       .storage=1,.durability=1,.row_bytes=32},
                .query=1,.schema=1,.security=1,.topology=1,.workload=1,.model=model,.limits=1,
                .period_ns=1'000'000'000,.deadline_ns=500'000'000,
                .expected_calls=spec.goal.expected_calls};
    PathProfile profile{path_profile_id(key),7,1,now,{}};
    for (unsigned i=0;i<6;++i) {
        PathRun a{2+i*2,1+i,10000,10000,100,200,0,0,10'000'000'000'000,true};
        auto b=a;
        ++b.run_id;
        b.p99_ns=80;
        profile.validation.push_back({a,b,i%2==0});
    }
    auto plan=recommend(key,std::span(&profile,1),now);
    check(plan.require_qualified()==7);
    auto wrong=spec;
    wrong.goal.require_route+="x";
    fails<std::invalid_argument>([&] { InferencePipeline::prepare(wrong,plan,key); });
    auto stale=key;
    stale.schema++;
    fails<std::runtime_error>([&] { InferencePipeline::prepare(spec,plan,stale); });
    fails<std::invalid_argument>([&] {
        InferencePipeline::prepare(spec, plan, key, {}, {.slots=2});
    });
    auto p=InferencePipeline::prepare(spec,plan,key);
    check(p.explain().contains("qualified path 7"));
    const auto expired=p.run_at(Clock::now()-1s, {Clock::now()+5s}, request(ok));
    check(!expired && expired.error().reason==status::expired);
    const auto duplicate=run(p,ok,State::duplicate);
    check(duplicate.acknowledged);
    const auto excess=p.try_submit_at(duplicate.arrival, {Clock::now()+5s}, request(ok));
    check(!excess && excess.error().reason==status::denied);
}

void verify(App& app) {
    auto spec = app.spec();
    spec.goal.async = true;
    {
        auto p = InferencePipeline::prepare_fixed(spec);
        // An exception in the encoder must return the queued result lease.
        // Exhaust every slot several times before a successful write.
        for (int i = 0; i < 32; ++i)
            check(!run(p, encode_error, State::invalid).committed);
        const auto first = run(p, async_ok, State::consumed);
        check(first.acknowledged && first.output_bytes == sizeof(answer));
        for (int i = 0; i < 16; ++i)
            check(run(p, async_ok, State::duplicate).acknowledged);
    }
    // Inspect the committed state from a new checkout, independent of callbacks.
    ReceiptStore receipts(app.sink);
    for (auto id : {ok, async_ok, sync_ok, consumer_slow})
        check(receipts.reconcile(result_for(request(id))) == ReceiptState::consumed);
    for (auto id : {stale_record, consumer_reject, consumer_throw})
        check(receipts.reconcile(result_for(request(id))) == ReceiptState::committed);
    for (auto id : {missing, stale_input, stale_output, partial, bad_key, encode_error, read_slow,
                    blocking, queued})
        check(receipts.reconcile(result_for(request(id))) == ReceiptState::missing);
}
} // namespace

int main() {
    App app;
    setup(app);
    cycles(app);
    synchronous(app);
    verify(app);
    binding(app);
}
