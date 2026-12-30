#include <axon/axon.hpp>
#include <axon/array.h>
#include <openssl/sha.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <source_location>
#include <sstream>
#include <thread>
#include <unistd.h>

#if !defined(__SANITIZE_THREAD__) && !defined(__SANITIZE_ADDRESS__)
#include "periodic_allocations.hpp"
#endif

namespace {
using namespace axon;
using namespace axon::inference;
using namespace std::chrono_literals;
using Row=std::array<float,4>;
constexpr Row input{1,-2,3,-4}, answer{1,0,3,0};

void check(bool ok,std::source_location where=std::source_location::current()) {
    if (!ok) throw std::runtime_error("session test failed at "+std::to_string(where.line()));
}
template<class E> void rejects(auto f) {
    try { f(); }
    catch (const E&) { return; }
    throw std::runtime_error("missing rejection");
}

struct Fixture {
    std::filesystem::path root,path;
    Fixture() {
        auto name=(std::filesystem::temp_directory_path()/"axon-session-XXXXXX").string();
        check(mkdtemp(name.data())!=nullptr);
        root=name;
        path=root/"relu.axir";
        std::array<unsigned char,64+24+48> data{};
        std::memcpy(data.data(),"AXONIR1",8);
        std::size_t off=8;
        auto put=[&](auto value) {
            check(off+sizeof value<=data.size());
            std::memcpy(data.data()+off,&value,sizeof value);
            off+=sizeof value;
        };
        put(1u); put(32u); put(0u); put(1u); put(std::uint64_t(0));
        off=64;
        for (int i=0;i<2;++i) { put(1u); put(4u); put(4u); }
        put(unsigned(AXON_OP_RELU)); put(1u); put(std::uint64_t(0));
        put(UINT64_MAX); put(UINT64_MAX); put(1e-5); put(1.);
        check(off==data.size() && SHA256(data.data()+64,off-64,data.data()+32));
        std::ofstream file(path,std::ios::binary);
        check(file.write(reinterpret_cast<const char*>(data.data()),off).good());
    }
    ~Fixture() { std::filesystem::remove_all(root); }
};

void no_allocations(auto f) {
#if !defined(__SANITIZE_THREAD__) && !defined(__SANITIZE_ADDRESS__)
    const auto before=cpp_allocations.load();
#endif
    f();
#if !defined(__SANITIZE_THREAD__) && !defined(__SANITIZE_ADDRESS__)
    check(before==cpp_allocations.load());
#endif
}
DeadlineCompletion take(Session& s) {
    const auto until=axon::clock::now()+5s;
    for (;;) {
        auto d=s.try_take();
        if (d) return std::move(*d);
        check(d.error()==status::busy && axon::clock::now()<until);
        std::this_thread::yield();
    }
}
DeadlineCompletion consume(Session& s,auto&& callback) {
    const auto until=axon::clock::now()+5s;
    for (;;) {
        auto d=s.try_consume(callback);
        if (d) return std::move(*d);
        check(d.error()==status::busy && axon::clock::now()<until);
        std::this_thread::yield();
    }
}
void direct(const Fixture& f) {
    auto goal=Goal::for_latency(1ms);
    check(goal.mode==Mode::latency && goal.latency_ns==1'000'000 && !goal.fixed_arrivals());
    rejects<std::invalid_argument>([]{ (void)Goal::for_latency(-1ns); });
    rejects<std::invalid_argument>([]{ (void)Goal::for_latency(0ms); });
    rejects<std::invalid_argument>([]{ (void)Goal::strict_periodic({.period=5ms}); });
    rejects<std::invalid_argument>([]{ (void)Goal::strict_periodic({.period=-1ms,.deadline=5ms}); });
    try {
        (void)Session::prepare(f.path,Goal{.samples=1});
        check(false);
    } catch (const std::invalid_argument& e) {
        check(std::string_view(e.what()).contains("samples must be 2..4096 (got 1)"));
    }
    try {
        (void)Session::prepare(f.path,Goal{.input={2,2}});
        check(false);
    } catch (const std::invalid_argument& e) {
        check(std::string_view(e.what()).contains("1x4 (4 FP32 values)"));
    }
    auto s=Session::prepare(f.path,input,{.input={1,4},.samples=4});
    check(!s.queued() && s.input()==Shape{1,4} && s.output()==s.input());
    check(s.try_submit(input).error().reason==status::unavailable);
    auto y=s.make_output();
    check(y.size()==answer.size());
    rejects<std::invalid_argument>([&] { s.run(y,y); });
    rejects<std::invalid_argument>([&] { s.run(input,std::span(y).first(3)); });
    no_allocations([&] {
        for (int i=0;i<4100;++i) {
            s.run(input,y);
            check(std::ranges::equal(y,answer));
        }
    });
    check(s.explain().contains(R"("recorded":4096,"dropped":4)"));
    std::ostringstream trace;
    s.write_trace(trace);
    check(std::ranges::count(trace.view(),'\n')==4096);
}
ResultLease queued(const Fixture& f) {
    auto s=Session::prepare(f.path,Goal{.samples=4,.async=true});
    check(s.queued() && s.try_take().error()==status::busy);
    std::thread other([&]{check(s.try_submit(input).error().reason==status::invalid);});
    other.join();
    Row y{};
    no_allocations([&] {
        for (int i=0;i<128;++i) {
            s.run(input,y);
            check(y==answer);
            const auto id=s.try_submit(input);
            auto d=take(s);
            check(d.ticket==*id && d.outcome && std::ranges::equal(d.outcome->values(),answer));
        }
    });
    check(s.try_submit(input).has_value());
    rejects<std::logic_error>([&]{ s.run(input,y); });
    rejects<std::logic_error>([&]{ (void)s.explain(); });
    auto d=take(s);
    check(s.try_submit(input).error().reason==status::busy);
    return std::move(d.outcome.value());
}
void consumption(const Fixture& f) {
    auto s=Session::prepare(f.path,Goal{.deadline_ns=2'000'000'000,.samples=4,.async=true});
    unsigned calls=0;
    auto validate=[&](std::span<const float> values) noexcept {
        ++calls;
        return std::ranges::equal(values,answer) && s.try_take().error()==status::invalid;
    };
    check(s.try_consume(validate).error()==status::busy && !calls);
    no_allocations([&] {
        const auto arrival=axon::clock::now()-100ms;
        const auto ticket=s.try_submit_at(arrival,input);
        check(ticket.has_value());
        auto d=consume(s,validate);
        check(d.ticket==*ticket && d.outcome && !d.uncertain && !d.delivery_late && calls==1);
        check(d.elapsed_ns>=100'000'000 && d.elapsed_ns>=d.queue_ns+d.service_ns);
        check(s.try_submit(input).error().reason==status::busy); // live lease
    });
    {
        check(s.try_submit(input).has_value());
        auto d=consume(s,[](auto) noexcept { return false; });
        check(!d.outcome && d.outcome.error().reason==status::invalid &&
              d.outcome.error().sent==delivery::replied && !d.uncertain);
    }
    {
        auto ticket=s.try_submit(input).value();
        auto cancel=s.cancel(ticket);
        auto d=consume(s,validate);
        check(calls==1 && d.ticket==ticket);
        if (cancel) check(!d.outcome && d.outcome.error().reason==status::cancelled);
        else check(cancel.error().sent==delivery::uncertain && d.uncertain);
    }
    {
        // The worker can finish on time but the consumer crosses the
        // caller's tighter deadline. Keep the valid output and mark it late.
        const auto ctx=context::for_timeout(200ms);
        check(s.try_submit(ctx,input).has_value());
        auto d=consume(s,[&](auto values) noexcept {
            const bool ok=validate(values);
            std::this_thread::sleep_until(ctx.deadline);
            return ok;
        });
        check(d.outcome && !d.uncertain && d.delivery_late && calls==2);
    }
    const auto report=s.explain();
    check(report.contains(R"("app_consumed":2,"app_invalid":1)"));
    check(report.contains(R"("delivery_misses":3,"offered":5,"offer_misses":4)"));
}
void family(const Fixture& f) {
    Goal g{.samples=4};
    std::array<float,8> pair{1,-2,3,-4, 0,0,0,0};
    auto s=Session::prepare_family(f.path,pair,g);
    check(s.explain().contains(R"("input_binding":"canary_pair")"));
    Row y{};
    s.run(input,y);
    check(y==answer);
    rejects<std::invalid_argument>([&]{ (void)Session::prepare_family(f.path,input,g); });
    std::ranges::copy(input,pair.begin()+4);
    rejects<std::invalid_argument>([&]{ (void)Session::prepare_family(f.path,pair,g); });
    pair.back()=std::numeric_limits<float>::infinity();
    rejects<std::invalid_argument>([&]{ (void)Session::prepare_family(f.path,pair,g); });
}
void shared_capacity(const Fixture& f) {
    auto pool=std::make_shared<ResourcePool>(-1,1,0,0);
    Goal goal{.samples=4,.cpu_pool=pool};
    {
        auto a=Session::prepare(f.path,goal);
        check(pool->usage().instance_credits==1);
        rejects<std::runtime_error>([&]{ Session::prepare(f.path,goal); });
        Row y{};
        a.run(input,y);
        check(y==answer);
    }
    check(pool->usage().instance_credits==0);
    check(!Session::prepare(f.path,goal).queued());
}
void scheduled(const Fixture& f) {
    auto g=Goal::strict_periodic({.period=40ms,.deadline=1s,.concurrency=2,.burst=2});
    check(g.fixed_arrivals() && g.mode==Mode::strict && g.deadline_ns==1'000'000'000 &&
          g.period_ns==40'000'000 && g.concurrency==2 && g.burst==2);
    g.samples=2;
    auto s=Session::prepare(f.path,g);
    check(s.explain().contains(R"("qualified":true)"));
    auto epoch=axon::clock::now();
    check(s.try_submit_at(epoch+10s,input).error().reason==status::invalid);
    check(s.try_submit_at(epoch-2s,input).error().reason==status::expired);
    no_allocations([&] {
        auto first=s.try_submit_at(epoch,input);
        auto second=s.try_submit_at(epoch,input);
        check(first && second);
        check(s.try_submit_at(epoch,input).error().reason==status::denied);
        check(take(s).ticket==*first);
        check(take(s).ticket==*second);
        check(s.try_submit_at(epoch,input).error().reason==status::denied);
    });
    std::this_thread::sleep_until(epoch+40ms);
    check(s.try_submit_at(epoch+40ms,input).has_value());
    check(take(s).outcome.has_value());

    g.burst=3;
    g.samples=3;
    try {
        (void)Session::prepare(f.path,g);
        check(false);
    } catch (const NotQualified& e) {
        check(e.explain().contains(R"("qualified":false)"));
        check(e.explain().contains(R"("selected":null)"));
        check(e.explain().contains(R"("offered":3)"));
    }
    g.slot_bytes=1;
    rejects<NotQualified>([&]{Session::prepare(f.path,g);});
    g.background_period_ns=1;
    rejects<std::invalid_argument>([&]{Session::prepare(f.path,g);});
}
void automatic(const Fixture& f) {
    auto easy=axon::prepare(f.path,input,{.device=Device::cpu,.latency=250ms,.profiles=f.root});
    auto y=easy.make_output();
    easy.run(input,y);
    check(std::ranges::equal(y,answer) && easy.performance().observed==1);
    check(easy.explain().contains(R"("profiling":"auto")"));
    auto implicit=axon::prepare(f.path,{.profiles=f.root});
    implicit.run(input,y);
    check(std::ranges::equal(y,answer));
    rejects<std::invalid_argument>([&] {
        (void)axon::prepare(f.path,{.device=Device::cpu,.cuda_idle=true,.profiles=f.root});
    });
    rejects<std::invalid_argument>([&] { (void)axon::prepare(f.path,{.period=-1ns}); });
    rejects<NotQualified>([&] {
        (void)axon::prepare(f.path,{.mode=Mode::strict,.deadline=1s,.period=60s,.profiles=f.root});
    });
    Goal g{.warmup=1,.samples=4,.profiles=f.root,.profiling=Profiling::automatic,
           .guard={.target_ns=1,.window=2,.background_credits=4,.min_background_credits=1}};
    auto session=Session::prepare(f.path,input,g);
    check(!session.refresh_if_needed(f.path,g,input));
    no_allocations([&] {
        for (int i=0;i<4;++i) session.run(input,y);
        auto p=session.performance();
        check(p.retune_requested && p.windows==2 && p.background_credits==2 &&
              p.observed==4 && p.bottleneck==Bottleneck::compute);
        check(session.try_background_credit() && session.try_background_credit() &&
              !session.try_background_credit());
    });
    auto original=std::string(session.profile_key());
    auto other=g;
    other.contention="different";
    rejects<std::invalid_argument>([&] { (void)session.refresh_if_needed(f.path,other,input); });
    check(session.profile_key()==original && session.performance().retune_requested);
    session.run(input,y); // failed refresh retains a usable session
    check(std::ranges::equal(y,answer));
    check(session.refresh_if_needed(f.path,g,input));
    check(session.profile_key()==original && !session.performance().retune_requested);
    check(session.explain().contains(R"("cache":"refresh")"));
    session.run(input,y);
    check(std::ranges::equal(y,answer));
    g.async=true;
    auto queued=Session::prepare(f.path,input,g);
    check(queued.try_submit(input).has_value());
    rejects<std::logic_error>([&]{(void)queued.refresh_if_needed(f.path,g,input);});
    check(take(queued).outcome.has_value());
    check(queued.performance().observed==1);
    std::jthread outsider([&] {
        check(!queued.try_background_credit());
        rejects<std::logic_error>([&]{(void)queued.performance();});
    });
}
void expiration(const Fixture& f) {
    auto g=Goal::strict_periodic({.period=10ms,.deadline=1s,.concurrency=2});
    g.warmup=1;
    g.samples=2;
    g.profiles=f.root;
    g.profiling=Profiling::qualify;
    (void)Session::prepare(f.path,input,g);
    g.profiling=Profiling::automatic;
    g.ttl_seconds=3;
    auto s=Session::prepare(f.path,input,g);
    check(s.try_submit(input).has_value());
    std::this_thread::sleep_for(3100ms);
    check(s.try_submit(input).error().reason==status::denied);
    auto old=take(s);
    check(old.delivery_late && old.outcome && std::ranges::equal(old.outcome->values(),answer));
    check(s.performance().rejections==1);
    rejects<NotQualified>([&]{ (void)Session::prepare(f.path,input,g); });
}

void strict(const Fixture& f) {
    Goal g{.mode=Mode::strict,.deadline_ns=1,.samples=2};
    rejects<std::runtime_error>([&] { Session::prepare(f.path,g); });
    g.deadline_ns=1'000'000'000;
    g.period_ns=100'000'000;
    auto s=Session::prepare(f.path,g);
    check(s.queued());
    check(s.try_submit(context::for_timeout(0ns),input).error().reason==status::expired);
    auto id=s.try_submit(input);
    check(id.has_value());
    check(s.try_submit(input).error().reason==status::denied);
    auto d=take(s);
    check(!d.late && !d.uncertain && d.outcome && std::ranges::equal(d.outcome->values(),answer));
    check(s.explain().contains(R"("refused":2)"));
}
} // namespace

int main() {
    Fixture f;
    direct(f);
    automatic(f);
    expiration(f);
    shared_capacity(f);
    auto lease=queued(f);
    check(std::ranges::equal(lease.values(),answer));
    consumption(f);
    family(f);
    strict(f);
    scheduled(f);
}
