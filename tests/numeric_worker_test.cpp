#include <axon/task/numeric_worker.hpp>
#include <axon/runtime.hpp>

#include <array>
#include <atomic>
#include <latch>
#include <source_location>
#include <thread>

namespace {
using namespace axon;
using namespace axon::bulk;
using namespace std::chrono_literals;

void check(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok) throw std::runtime_error("numeric worker test line " + std::to_string(at.line()));
}
context ctx() { return context::for_timeout(5s); }
Config config() {
    Config c;
    c.target = "numeric";
    c.max_bytes = c.inline_bytes = 64;
    c.queue_slots = 1;
    c.request_slots = 4;
    c.frame_pool = {{64, 2, 2}};
    c.managed_budget = std::make_shared<memory::MemoryBudget>(65536);
    return c;
}

void product(Runtime& runtime) {
    auto options = numeric_options(AXON_NUMERIC_MATMUL, 32, 1);
    options.m = options.k = 2;
    options.axon_only = 1;
    auto plan = runtime.prepare_numeric(options);
    const auto caller = std::this_thread::get_id();
    std::array<float,4> a{1,2,3,4};
    std::array<float,2> x{5,6};
    std::latch entered(1), release(1);
    std::atomic<unsigned> calls{};
    auto cfg = config();
    auto receive = [&](context, std::span<const float> y) {
        if (++calls == 1) {
            entered.count_down();
            release.wait();
        }
        check(std::this_thread::get_id() != caller);
        check(y.size() == 2 && y[0] == 17 && y[1] == 39);
        return UINT64_MAX;
    };
    task::PipelineCompletion retained;
    {
        task::NumericWorker<float> worker(plan, cfg, receive);
        auto reserved = cfg.managed_budget->stats().reserved_bytes;
        check(reserved > 0 && worker.input_bytes() == 24 && worker.output_bytes() == 8);
        check(worker.try_prepare(a).error() == status::invalid);
        Frame bad(std::vector<std::byte>(23));
        auto invalid = worker.submit(ctx(), std::move(bad));
        check(!invalid && invalid.error().sent == delivery::not_sent && bad.bytes().size() == 23);
        auto input = worker.try_prepare(a, x).value();
        auto expired = worker.submit({}, std::move(input));
        check(!expired && expired.error().reason == status::expired && input.bytes().size() == 24);
        auto first = worker.submit(ctx(), std::move(input)).value();
        entered.wait();
        check(input.bytes().empty() && !first.ready());
        auto early = first.wait(context::for_timeout(2ms));
        check(!early && early.error().reason == status::expired &&
              early.error().sent == delivery::uncertain && first.valid());
        std::stop_source stop;
        auto second = worker.submit({ctx().deadline, stop.get_token()}, worker.try_prepare(a, x).value()).value();
        check(worker.try_prepare(a, x).error() == status::busy);
        auto external = Frame::sealed(worker.input_bytes(), [&](auto dst) {
            std::memcpy(dst.data(), a.data(), sizeof(a));
            std::memcpy(dst.data() + sizeof(a), x.data(), sizeof(x));
        });
        auto full = worker.submit(ctx(), std::move(external));
        check(!full && full.error().reason == status::busy && full.error().sent == delivery::not_sent);
        stop.request_stop();
        release.count_down();
        auto reply = first.wait(ctx()).value();
        check(reply.reply == UINT64_MAX && reply.bytes == worker.input_bytes());
        auto cancelled = second.wait(ctx());
        check(!cancelled && cancelled.error().reason == status::cancelled &&
              cancelled.error().sent == delivery::not_sent && calls == 1);
        retained = worker.submit(ctx(), std::move(external)).value();
        check(cfg.managed_budget->stats().reserved_bytes == reserved);
        worker.close();
    }
    check(retained.get().value().reply == UINT64_MAX && calls == 2);
    check(cfg.managed_budget->stats().reserved_bytes == 0);
    auto small = config();
    small.managed_budget = std::make_shared<memory::MemoryBudget>(64);
    try { task::NumericWorker<float> bad(plan, small, receive); check(false); }
    catch (const std::bad_alloc&) {}
    check(!small.managed_budget->stats().reserved_bytes);
}

void transform(Runtime& runtime) {
    auto options = numeric_options(AXON_NUMERIC_FFT, 64, 4);
    options.provider = AXON_NUMERIC_AXON;
    auto cfg = config();
    cfg.frame_pool.clear();
    cfg.request_slots = 1;
    unsigned calls{};
    auto receive = [&](context, std::span<const double> out) {
        if (!calls++) throw std::runtime_error("consumer failure");
        for (unsigned i = 0; i < out.size(); ++i) check(out[i] == double(!(i % 2)));
        return out.size();
    };
    task::NumericWorker<double> worker(runtime.prepare_numeric(options), cfg, receive);
    const std::array<double,8> impulse{1};
    check(worker.try_prepare(impulse).error() == status::unavailable);
    auto source = std::vector<std::byte>(sizeof(impulse));
    std::memcpy(source.data(), impulse.data(), sizeof(impulse));
    Frame external(std::move(source));
    auto pending = worker.submit(ctx(), Frame(external)).value();
    const auto deadline = ctx().deadline;
    while (!pending.ready() && axon::clock::now() < deadline) std::this_thread::yield();
    check(pending.ready());
    auto exhausted = worker.submit(ctx(), std::move(external));
    check(!exhausted && exhausted.error().reason == status::busy && !external.bytes().empty());
    auto failed = pending.try_get();
    check(!failed && failed.error().reason == status::internal && failed.error().sent == delivery::uncertain);
    check(worker.submit(ctx(), std::move(external)).value().get().value().reply == impulse.size());
    options.inplace = 1;
    try { task::NumericWorker<double> bad(runtime.prepare_numeric(options), cfg, receive); check(false); }
    catch (const std::invalid_argument&) {}
}
}

int main() {
    axon::Runtime runtime({.optimization = axon::Optimization::manual,
                           .backend = axon::Parallel::serial, .numeric_only = true});
    runtime.initialize();
    product(runtime);
    transform(runtime);
}
