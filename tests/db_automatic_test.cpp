#include <axon/db/automatic.hpp>
#include "../tools/db_fixture.hpp"
#include <array>
#include <source_location>

namespace {
using namespace axon::db;
using namespace std::chrono_literals;
using U64 = std::uint64_t;

void check(bool valid, std::source_location line = std::source_location::current()) {
    if (!valid) throw std::runtime_error("DB automatic check at " + std::to_string(line.line()));
}

template<class E> void rejects(auto f) {
    try {
        f();
    } catch (const E&) {
        return;
    }
    throw std::runtime_error("missing DB profile rejection");
}

void batches(const AutomaticProfiles& profiles) {
    // No connection or query required, even with a PostgreSQL key.
    BatchProfileKey key{.driver = Driver::postgresql, .client_version = 1, .server_version = 2,
                        .storage = 3, .durability = 4, .row_bytes = 16,
                        .pipeline = true, .pipeline_bytes = 1024};
    PoolOptions options{.pipeline_bytes = key.pipeline_bytes};
    auto miss = profiles.configure(options, key);
    check(!miss.measured && miss.rows == 1 && !miss.pipeline && !options.pipeline_rows);
    options.pipeline_rows = 64;
    rejects<std::runtime_error>([&] {
        (void)profiles.configure(options, key, {.max_p95_ns = 2000});
    });
    check(options.pipeline_rows == 64);
    const BatchSample samples[]{{1, false, std::vector<U64>(20, 1000)},
                                {4, true, std::vector<U64>(20, 1200)}};
    check(save_batch_profile(profiles.directory(), key, samples));
    auto hit = profiles.configure(options, key, {.profile = axon::Profile::throughput});
    check(hit.measured && hit.rows == 4 && hit.pipeline && options.pipeline_rows == 4);
    check(profiles.configure(options, key, {.max_p95_ns = 1100}).rows == 1);
    check(!options.pipeline_rows);
    ++key.durability;
    check(!profiles.configure(options, key).measured);
    key.storage = 0;
    rejects<std::invalid_argument>([&] { (void)profiles.configure(options, key); });
}

// Contract fixtures only. These are not elapsed times from an actual deployment.
PathProfile evidence(const PathKey& key, U64 id, U64 age, U64 p99) {
    const U64 now = std::chrono::floor<std::chrono::seconds>(
        std::chrono::system_clock::now()).time_since_epoch().count();
    PathProfile profile{path_profile_id(key), id, 1, now - age, {}};
    for (unsigned i=0; i<6; ++i) {
        PathRun a{2+i*2, 1+i, 10'000, 10'000, 100, 200, 0, 0, 10'000*key.period_ns, true};
        auto b = a;
        ++b.run_id;
        b.p99_ns = p99;
        profile.validation.push_back({a, b, i%2 == 0});
    }
    return profile;
}

PipelineSpec spec(fixture::Directory& dir, const Pool& sink) {
    return {
        .sink = sink, .model = dir.model(1),
        .load = [](Cycle, std::span<float> x) {
            for (auto& v : x) v = -1;
            return true;
        },
        .current = [](Cycle) { return true; },
        .encode = [](Cycle c, std::span<const float> y) {
            for (auto v : y) check(v == 0);
            return ResultRecord{std::to_string(c.id), "1", {std::byte{1}}};
        },
        .consume = [](Cycle, const ResultRecord& r) { return r.payload == Blob{std::byte{1}}; },
        // Offer a single complete burst. The four-slot route must qualify,
        // even if a shared runner wakes the producer after a scheduling gap.
        // A one-slot candidate must still fail on the very same trace.
        .goal = {.mode = axon::inference::Mode::strict, .deadline_ns = 1'000'000'000,
                 .period_ns = 100'000'000, .concurrency = 4, .warmup = 1, .samples = 4, .burst = 4},
        .candidate_id = 7
    };
}

void pipeline(fixture::Directory& dir, const AutomaticProfiles& profiles) {
    auto sink = Pool::sqlite(":memory:");
    ReceiptStore::create_schema(sink);
    auto candidate = spec(dir, sink);
    candidate.goal.guard = {.window = 2, .background_credits = 2, .min_background_credits = 1};
    PathKey key{
        .batch = {.driver = Driver::sqlite, .client_version = 1, .server_version = 1,
                  .storage = 1, .durability = 1, .row_bytes = 16},
        .query = 1, .schema = 1, .security = 1, .topology = 1, .workload = 1,
        .limits = 1, .period_ns = 60'000'000'000, .deadline_ns = 2'000'000'000
    };
    const auto before = sink.stats().acquisitions;
    const auto report = profiles.qualify_session(candidate, key);
    check(report.contains("fixed_arrivals") && sink.stats().acquisitions == before);
    check(candidate.goal.require_route == "cpu-q4");
    check(key.model == session_binding(candidate.goal.require_key, candidate.goal.require_route));
    check(key.expected_calls == candidate.goal.expected_calls);
    check(candidate.goal.profiling == axon::inference::Profiling::automatic);
    candidate.goal.profiles.clear(); // automatic preparation uses the same private directory
    const U64 ids[]{7, 8};
    int calls = 0;
    auto factory = [&](U64 id) {
        ++calls;
        check(id == 7);
        return candidate;
    };
    check(profiles.recommend({}, ids).status == PathStatus::unsupported);
    check(profiles.recommend(key, ids).status == PathStatus::not_qualified);
    rejects<std::runtime_error>([&] { (void)profiles.prepare(key, ids, factory); });
    const U64 duplicates[]{7, 7};
    rejects<std::invalid_argument>([&] { (void)profiles.recommend(key, duplicates); });
    check(!calls && !sink.stats().checked_out);
    using Route = AutomaticProfiles::Route;
    auto campaign = evidence(key, 9, 0, 80);
    unsigned measured = 0;
    auto replay = [&](unsigned i, Route route) {
        check(i == measured / 2);
        check((route == Route::candidate) == (measured % 2 != i % 2));
        ++measured;
        return route == Route::baseline ? campaign.validation[i].baseline : campaign.validation[i].candidate;
    };
    rejects<std::invalid_argument>([&] { (void)profiles.qualify_path(key, 9, 1, replay, {}, 5); });
    check(!measured);
    check(profiles.qualify_path(key, 9, 1, replay).require_qualified() == 9);
    check(measured == 12);
    measured = 0;
    campaign.validation.back().candidate.trace_id++;
    check(profiles.qualify_path(key, 10, 1, replay).status == PathStatus::not_qualified);
    check(measured == 12);
    auto stale = evidence(key, 7, 100'000, 75);
    rejects<std::invalid_argument>([&] { (void)profiles.publish(key, stale); });
    check(save_path_profile(profiles.directory(), key, stale));
    check(profiles.recommend(key, ids).status == PathStatus::stale);
    rejects<std::runtime_error>([&] { (void)profiles.prepare(key, ids, factory); });
    check(!calls);
    check(profiles.publish(key, evidence(key, 8, 10, 80)).require_qualified() == 8);
    check(profiles.publish(key, evidence(key, 7, 10, 75)).require_qualified() == 7);
    rejects<std::invalid_argument>([&] { (void)profiles.publish(key, evidence(key, 7, 30, 50)); });
    auto changed = key;
    ++changed.schema;
    rejects<std::runtime_error>([&] { (void)profiles.prepare(changed, ids, factory); });
    check(!calls);
    {
        fixture::Directory empty;
        auto unqualified = candidate;
        unqualified.goal.profiles = empty.root;
        unqualified.goal.profiling = axon::inference::Profiling::qualify;
        const auto acquired = sink.stats().acquisitions;
        // A valid DB receipt neither authorizes an unverified schedule nor
        // triggers a long qualification run when the Session cache is absent.
        rejects<axon::inference::NotQualified>([&] { (void)profiles.prepare(unqualified, key); });
        check(acquired == sink.stats().acquisitions && std::filesystem::is_empty(empty.root));
    }
    {
        auto app = profiles.prepare(key, ids, factory);
        check(calls == 1 && app.explain().contains("qualified path 7"));
        check(app.explain().contains("cached_qualification"));
        check(app.try_background_credit() && app.try_background_credit() && !app.try_background_credit());
        auto result = app.run({1, 1, 1}, 2s);
        check(result && result->on_time());
        auto denied = app.run({2, 2, 1}, 2s);
        check(!denied && denied.error().reason == axon::status::denied);
        auto first = app.performance();
        check(first.observed == 2 && first.rejections == 1 && first.windows == 1);
        check(first.consumed_in_window == 1 && first.p99_ns && !first.retune_requested);
        check(!app.run({3, 3, 1}, 2s) && !app.run({4, 4, 1}, 2s));
        auto second = app.performance();
        check(second.observed == 4 && second.rejections == 3 && second.windows == 2);
        check(second.retune_requested && second.background_credits == 1);
        check(app.try_background_credit() && !app.try_background_credit());
    }
    {
        auto app = profiles.prepare(candidate, key);
        check(app.session_key() == candidate.goal.require_key);
    }
    auto mismatch = candidate;
    mismatch.goal.require_route += "x";
    rejects<std::invalid_argument>([&] { (void)profiles.prepare(mismatch, key); });
    auto failed = evidence(key, 7, 1, 75);
    failed.validation.back().candidate.consumed--;
    bool replaced = false;
    rejects<std::runtime_error>([&] {
        (void)profiles.prepare(key, ids, [&](U64 id) {
            check(id == 7);
            replaced = profiles.publish(key, failed).status == PathStatus::not_qualified;
            return candidate;
        });
    });
    check(replaced);
    check(profiles.recommend(key, ids).require_qualified() == 8);
    rejects<std::runtime_error>([&] { (void)profiles.prepare(candidate, key); });
    check(!sink.stats().checked_out);
}
} // namespace

int main() {
    fixture::Directory dir;
    check(!::setenv("XDG_CACHE_HOME", dir.root.c_str(), 1));
    const AutomaticProfiles profiles;
    check(profiles.directory() == dir.root / "axon");
    batches(profiles);
    pipeline(dir, profiles);
}
