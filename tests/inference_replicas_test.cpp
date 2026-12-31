#include <axon/inference_replicas.hpp>
#include <axon/array.h>
#include <openssl/sha.h>

#include <array>
#include <cstring>
#include <limits>
#include <source_location>
#include <thread>

#if !defined(__SANITIZE_THREAD__) && !defined(__SANITIZE_ADDRESS__)
#define AXON_PERIODIC_THREAD_ALLOCATIONS
#include "periodic_allocations.hpp"
#endif

namespace {
using namespace axon;
using namespace axon::inference;
using namespace std::chrono_literals;

void check(bool ok, std::source_location where=std::source_location::current()) {
    if (!ok) throw std::runtime_error("replica test failed on line "+std::to_string(where.line()));
}
template<class Error> void rejects(auto call) {
    try { call(); }
    catch (const Error&) { return; }
    throw std::runtime_error("missing replica rejection");
}

// Tiny, independently parsed AXIR models. The attention variant rejects a
// non-finite query during execution and exercises uncertain completion.
std::vector<std::byte> model(bool attention=false) {
    const unsigned weights=attention;
    std::vector<std::byte> bytes(64+12*(2+weights)+48+4*weights);
    std::memcpy(bytes.data(),"AXONIR1",8);
    std::size_t off=8;
    auto put=[&](auto value) {
        check(off+sizeof(value)<=bytes.size());
        std::memcpy(bytes.data()+off,&value,sizeof(value));
        off+=sizeof(value);
    };
    put(1u); put(32u); put(weights); put(1u); put(std::uint64_t(4*weights));
    off=64;
    for (unsigned i=0; i<2+weights; ++i) { put(1u); put(1u); put(1u); }
    put(attention ? 19u : unsigned(AXON_OP_RELU)); put(1u); put(std::uint64_t(0));
    const auto operand=attention ? std::uint64_t(1) : UINT64_MAX;
    put(operand); put(operand); put(1e-5); put(1.);
    if (attention) put(2.f);
    check(off==bytes.size());
    auto raw=reinterpret_cast<unsigned char*>(bytes.data());
    check(SHA256(raw+64,bytes.size()-64,raw+32));
    return bytes;
}

ReplicaCompletion take(ReplicaService& service) {
    auto deadline=axon::clock::now()+10s;
    for (;;) {
        auto item=service.try_take();
        if (item) return std::move(*item);
        check(item.error()==status::busy && axon::clock::now()<deadline);
        std::this_thread::yield();
    }
}

void io_and_lifetime() {
    auto pool=std::make_shared<ResourcePool>(-1,2,0,0);
    auto budget=std::make_shared<memory::MemoryBudget>(1u<<20);
    std::optional<ResultLease> survivor;
    {
        ReplicaService service(model(),2,{.pool=pool},{.slots={.slots=1,.budget=budget}});
        check(service.replicas()==2 && pool->usage().instance_credits==2);
        check(service.input()==Shape{1,1} && service.output()==Shape{1,1});
        check(budget->stats().reserved_bytes==service.reserved_bytes());
        std::array x{5.f};
        auto submit=[&] { return service.try_submit(context::for_timeout(10s),x); };
        check(service.try_submit(context::for_timeout(0ns),x).error().reason==status::expired);
        check(service.try_submit(context::for_timeout(1s),{}).error().reason==status::invalid);
        std::stop_source stop;
        stop.request_stop();
        check(service.try_submit(context::for_timeout(1s,stop.get_token()),x).error().reason==status::cancelled);
        auto a=submit().value();
        x[0]=7;
        auto b=submit().value();
        x[0]=-1;
        check(a.replica==0 && b.replica==1 && a.slot.owner!=b.slot.owner);
        check(service.cancel({1,a.slot}).error().reason==status::invalid);
        check(service.cancel({2,b.slot}).error().reason==status::invalid);
        check(submit().error().reason==status::busy);
        std::jthread wrong([&] {
            check(submit().error().reason==status::invalid);
            check(service.try_take().error()==status::invalid);
            check(service.cancel(a).error().reason==status::invalid);
            check(service.close().error()==status::invalid);
        });
        wrong.join();
        for (int i=0; i<2; ++i) {
            auto result=take(service);
            const auto& done=result.completion;
            check(done.ticket==result.ticket.slot && !done.late && !done.uncertain && !done.delivery_late);
            check(done.elapsed_ns>=done.queue_ns+done.service_ns);
            if (result.ticket==a) survivor.emplace(std::move(result.completion.outcome.value()));
            else check(result.ticket==b && done.outcome->values()[0]==7.f);
        }
        check(survivor && survivor->values()[0]==5.f);
#ifdef AXON_PERIODIC_THREAD_ALLOCATIONS
        const auto before=cpp_allocations.load();
#endif
        for (int i=0; i<32; ++i) {
            auto t=submit().value();
            check(t.replica==1 && t.slot.generation>b.slot.generation);
            check(service.cancel(b).error().reason==status::invalid);
            auto item=take(service);
            check(item.ticket==t && item.completion.outcome->values()[0]==0);
            check(submit().error().reason==status::busy);
        }
#ifdef AXON_PERIODIC_THREAD_ALLOCATIONS
        check(cpp_allocations.load()==before);
#endif
        auto t=submit().value();
        auto stopped=service.cancel(t);
        check(service.close().has_value() && submit().error().reason==status::closed);
        auto last=take(service);
        check(last.ticket==t);
        if (stopped) check(!last.completion.outcome && last.completion.outcome.error().reason==status::cancelled);
        else check(stopped.error().sent==delivery::uncertain && last.completion.uncertain);
        check(service.try_take().error()==status::closed);
    }
    check(!pool->usage().instance_credits && budget->stats().reserved_bytes && survivor->values()[0]==5.f);
    survivor.reset();
    check(!budget->stats().reserved_bytes);
}

void errors() {
    auto pool=std::make_shared<ResourcePool>(-1,2,0,0);
    const Options options{.pool=pool};
    const auto bytes=model();
    rejects<std::invalid_argument>([&]{ ReplicaService s(bytes,2,{}); });
    rejects<std::invalid_argument>([&]{ ReplicaService s(bytes,0,options); });
    rejects<std::invalid_argument>([&]{ ReplicaService s(bytes,2,{.replay=true,.pool=pool}); });
    rejects<std::invalid_argument>([&]{ ReplicaService s(bytes,2,{.pool=pool,.expected_payload_sha256=std::string(64,'0')}); });
    rejects<std::bad_alloc>([&]{ ReplicaService s(bytes,3,options); });
    check(!pool->usage().instance_credits);
    std::size_t cap;
    {
        ReplicaService service(bytes,2,options,{.admission_ns=UINT64_MAX});
        cap=service.reserved_bytes();
        std::array x{1.f};
        check(service.try_submit(context::for_timeout(1s),x).error().reason==status::denied);
    }
    auto budget=std::make_shared<memory::MemoryBudget>(cap*2);
    DeadlineOptions worker{.slots={.budget=budget},.slot_bytes=cap-1};
    rejects<std::bad_alloc>([&]{ ReplicaService s(bytes,2,options,worker); });
    check(!pool->usage().instance_credits && !budget->stats().reserved_bytes);
    worker.slot_bytes=cap;
    ReplicaService service(model(true),2,options,worker);
    check(service.reserved_bytes()==cap);
    std::array x{std::numeric_limits<float>::infinity()};
    auto ticket=service.try_submit(context::for_timeout(10s),x).value();
    auto item=take(service);
    check(item.ticket==ticket && !item.completion.outcome && item.completion.uncertain);
    check(item.completion.outcome.error().sent==delivery::uncertain);
    check(service.close().has_value() && service.try_take().error()==status::closed);
}

void consumer() {
    auto pool=std::make_shared<ResourcePool>(-1,2,0,0);
    ReplicaService service(model(),2,{.pool=pool});
    const auto now=axon::clock::now();
    const auto ctx=context::for_timeout(5s);
    const std::array x{1.f};
    check(service.try_submit_at(now+10s,ctx,x).error().reason==status::invalid);
    const auto ticket=service.try_submit_at(now-1ms,ctx,x).value();
    bool observed=false;
    for (;;) {
        auto item=service.try_consume([&](ReplicaTicket t,std::span<const float> y) noexcept {
            observed=t==ticket && y[0]==1.f && service.close().error()==status::invalid;
            return false;
        });
        if (item) {
            check(observed && item->ticket==ticket);
            const auto& done=item->completion;
            check(done.elapsed_ns>=1'000'000 && !done.outcome && !done.uncertain);
            check(done.outcome.error().reason==status::invalid && done.outcome.error().sent==delivery::replied);
            break;
        }
        check(item.error()==status::busy && axon::clock::now()<ctx.deadline);
        std::this_thread::yield();
    }
}
} // namespace

int main() {
    io_and_lifetime();
    errors();
    consumer();
}
