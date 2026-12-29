#include <axon/inference_rt.hpp>
#include <axon/array.h>
#include <openssl/sha.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <source_location>

#if !defined(__SANITIZE_THREAD__) && !defined(__SANITIZE_ADDRESS__)
#define AXON_PERIODIC_THREAD_ALLOCATIONS
#include "periodic_allocations.hpp"
#endif

namespace {
using namespace axon;
using namespace axon::inference;
using namespace std::chrono_literals;
using Ticket=task::SlotTicket;

void check(bool ok, std::source_location where=std::source_location::current()) {
    if (!ok) throw std::runtime_error("deadline test failed on line "+std::to_string(where.line()));
}

template<class E> void rejects(auto f) {
    try { f(); }
    catch (const E&) { return; }
    throw std::runtime_error("missing expected rejection");
}

// Synthetic one-row activation chain or one scalar product/attention with
// a constant of 2. The worker must exercise a real, independently owned engine.
Engine make_engine(unsigned op=AXON_OP_RELU, unsigned width=4, unsigned layers=1) {
    constexpr auto none=UINT64_MAX;
    bool product=op==AXON_OP_BATCH_MATMUL, attention=op==19;
    const std::uint32_t weights=product || attention;
    if (weights) check(width==1 && layers==1);
    std::vector<std::byte> bytes(64+12*(1+weights+layers)+48*layers+4*weights);
    std::memcpy(bytes.data(),"AXONIR1",8);
    std::size_t off=8;
    auto put=[&](auto value) {
        check(off+sizeof value<=bytes.size());
        std::memcpy(bytes.data()+off,&value,sizeof value);
        off+=sizeof value;
    };
    put(1u); put(32u); put(weights); put(layers); put(std::uint64_t(4*weights));
    off=64;
    for (unsigned i=0; i<1+weights+layers; ++i) { put(1u); put(width); put(width); }
    for (unsigned i=0; i<layers; ++i) {
        put(op); put(1u); put(std::uint64_t(i));
        put(weights ? std::uint64_t(1) : none);
        put(attention ? std::uint64_t(1) : none);
        put(1e-5); put(1.);
    }
    if (weights) put(2.f);
    check(off==bytes.size());
    auto raw=reinterpret_cast<unsigned char*>(bytes.data());
    check(SHA256(raw+64,bytes.size()-64,raw+32));
    return Engine::from_bytes(bytes,{.background=product});
}

DeadlineCompletion take(DeadlineService& service) {
    const auto until=axon::clock::now()+10s;
    for (;;) {
        auto done=service.try_take();
        if (done) return std::move(*done);
        check(done.error()==status::busy && axon::clock::now()<until);
        std::this_thread::yield();
    }
}

void capacity() {
    auto budget=std::make_shared<memory::MemoryBudget>(1u<<20);
    DeadlineOptions cfg{.slots={.slots=2,.budget=budget}};
    std::size_t bytes;
    {
        DeadlineService service(make_engine(),cfg);
        bytes=service.reserved_bytes();
        check(bytes && budget->stats().reserved_bytes==bytes);
    }
    check(!budget->stats().reserved_bytes);
    cfg.slot_bytes=bytes-1;
    rejects<std::bad_alloc>([&]{ DeadlineService service(make_engine(),cfg); });
    check(!budget->stats().reserved_bytes);
    cfg.slot_bytes=bytes;
    {
        DeadlineService service(make_engine(),cfg);
        check(service.reserved_bytes()==bytes && budget->stats().reserved_bytes==bytes);
    }
    check(!budget->stats().reserved_bytes);
    cfg.slots.slots=0;
    rejects<std::invalid_argument>([&]{ DeadlineService service(make_engine(),cfg); });
    cfg.slots.slots=SIZE_MAX;
    rejects<std::invalid_argument>([&]{ DeadlineService service(make_engine(),cfg); });
    cfg.slots.slots=1;
    cfg.slots.realtime.scheduler=task::Scheduler::fifo;
    rejects<std::invalid_argument>([&]{ DeadlineService service(make_engine(),cfg); });
}

void admission() {
    DeadlineService service(make_engine(),{.admission_ns=2'000'000'000});
    std::array x{1.f,2.f,-3.f,4.f};
    auto submit=[&](auto d){ return service.try_submit(context::for_timeout(d),x); };
    check(service.try_take().error()==status::busy);
    check(submit(1s).error().reason==status::denied);
    check(submit(0s).error().reason==status::expired);
    std::stop_source stop;
    stop.request_stop();
    check(service.try_submit(context::for_timeout(9s,stop.get_token()),x).error().reason==status::cancelled);
    check(service.try_submit(context::for_timeout(9s),{}).error().reason==status::invalid);
    const auto first=submit(9s).value();
    check(submit(3s).error().reason==status::denied);
    const auto second=submit(9s).value();
    check(submit(9s).error().reason==status::busy);
    x.fill(0.f);
    std::jthread other([&] {
        check(submit(9s).error().reason==status::invalid);
        check(service.try_take().error()==status::invalid);
        check(service.cancel(first).error().reason==status::invalid);
        check(service.close().error()==status::invalid);
    });
    other.join();
    check(service.close().has_value() && submit(9s).error().reason==status::closed);
    for (Ticket t : {first,second}) {
        auto done=take(service);
        check(done.ticket==t && done.outcome && !done.uncertain && !done.late);
        check(!done.delivery_late && done.elapsed_ns>=done.queue_ns+done.service_ns &&
              done.publish_begin<=axon::clock::now());
        check(std::ranges::equal(done.outcome->values(),std::array{1.f,2.f,0.f,4.f}));
        check(service.cancel(t).error().reason==status::invalid);
    }
    check(service.try_take().error()==status::closed);
    DeadlineService overflow(make_engine(),{.admission_ns=UINT64_MAX});
    check(overflow.try_submit({axon::clock::time_point::max()},x).error().reason==status::denied);
}

void lifetime() {
    auto budget=std::make_shared<memory::MemoryBudget>(1u<<20);
    std::optional<ResultLease> survivor;
    {
        DeadlineService service(make_engine(),{.slots={.slots=2,.budget=budget}});
        std::array x{3.f,1.f,0.f,2.f};
        auto submit=[&] { return service.try_submit(context::for_timeout(10s),x); };
        const auto stale=submit().value();
        auto a=take(service);
        survivor.emplace(std::move(a.outcome.value()));
        check(a.outcome->values().empty());
#ifdef AXON_PERIODIC_THREAD_ALLOCATIONS
        const auto before=cpp_allocations.load();
#endif
        for (int i=0; i<32; ++i) {
            x[0]=float(5+i);
            auto t=submit().value();
            check(service.cancel(stale).error().reason==status::invalid);
            auto b=take(service);
            check(b.ticket==t && b.outcome->values()[0]==x[0]);
            check(submit().error().reason==status::busy);
            check(survivor->values()[0]==3.f);
        }
#ifdef AXON_PERIODIC_THREAD_ALLOCATIONS
        check(cpp_allocations.load()==before);
#endif
        check(submit().has_value()); // destruction drains an uncollected job
    }
    check(budget->stats().reserved_bytes && survivor->values()[0]==3.f);
    survivor.reset();
    check(!budget->stats().reserved_bytes);

    DeadlineService service(make_engine(),{.slots={.slots=1}});
    std::array x{2.f,0.f,1.f,0.f};
    check(service.try_submit(context::for_timeout(5s),x).has_value());
    auto done=take(service);
    std::jthread reader([lease=std::move(done.outcome.value())] { check(lease.values()[0]==2.f); });
    reader.join();
    check(service.try_submit(context::for_timeout(5s),x).has_value());
    check(take(service).outcome.has_value());
}

void crossing() {
    // Exercise a genuine in-flight model. Calibrate the deadline from a
    // warm request so the test never assumes a particular CPU throughput.
    std::vector<float> x(65536,1.f);
    DeadlineService service(make_engine(AXON_OP_TANH,x.size(),192),{.slots={.slots=3}});
    check(service.try_submit(context::for_timeout(10s),x).has_value());
    auto window=std::chrono::nanoseconds(take(service).service_ns/3);
    // A preempted producer may miss its own submission window. Retry only
    // when scheduling failed to place the first execution across its deadline.
    for (unsigned attempt=0; attempt<4; ++attempt) {
        const auto ctx=context::for_timeout(window);
        auto first=service.try_submit(ctx,x);
        if (!first) { check(first.error().reason==status::expired); continue; }
        auto second=service.try_submit(ctx,x);
        auto third=service.try_submit(context::for_timeout(10s),x).value();
        auto stopped=service.cancel(third);
        std::this_thread::sleep_until(ctx.deadline);
        auto race=service.cancel(*first);
        auto a=take(service);
        auto b=second ? std::optional{take(service)} : std::nullopt;
        auto c=take(service);
        if (a.outcome && !a.late) { window=std::chrono::nanoseconds(a.service_ns/3); continue; }
        if (!a.outcome || !second || !stopped) { window*=2; continue; }
        check(a.late);
        check(a.delivery_late && b->delivery_late);
        check(a.ticket==*first && a.uncertain && !race && race.error().sent==delivery::uncertain);
        check(a.outcome->values().size()==x.size() && a.outcome->values().front()>0.f);
        check(b->ticket==*second && !b->late && !b->uncertain && !b->outcome);
        check(b->outcome.error().reason==status::expired && b->outcome.error().sent==delivery::not_sent);
        check(c.ticket==third && !c.late && !c.uncertain && !c.outcome);
        check(c.outcome.error().reason==status::cancelled && c.outcome.error().sent==delivery::not_sent);
        return;
    }
    throw std::runtime_error("could not exercise an in-flight deadline");
}

void failures() {
    DeadlineService service(make_engine(19,1),{.slots={.slots=1}});
    std::array x{std::numeric_limits<float>::infinity()};
    check(service.try_submit(context::for_timeout(5s),x).has_value());
    auto failed=take(service);
    check(!failed.outcome && failed.outcome.error().reason==status::internal &&
          failed.outcome.error().sent==delivery::uncertain && failed.uncertain && !failed.late);
    x[0]=0.f;
    check(service.try_submit(context::for_timeout(5s),x).has_value());
    auto next=take(service);
    check(next.outcome && next.outcome->values()[0]==2.f && !next.uncertain);
}

void background() {
    DeadlineService service(make_engine(AXON_OP_BATCH_MATMUL,1));
    std::jthread bulk([&] {
        for (int i=0; i<128; ++i) {
            std::array x{float(i)}, y{0.f};
            service.background(x,y);
            check(y[0]==2*i);
        }
    });
    for (int i=0; i<128; ++i) {
        std::array x{-float(i)};
        check(service.try_submit(context::for_timeout(5s),x).has_value());
        auto done=take(service);
        check(done.outcome && done.outcome->values()[0]==-2*i);
    }
}
} // namespace

int main() {
    capacity();
    admission();
    lifetime();
    crossing();
    failures();
    background();
}
