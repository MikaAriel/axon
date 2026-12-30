#include "inference_session_detail.hpp"
#include <source_location>
#include <stdexcept>
#include <string>

namespace {
using axon::inference::detail::ArrivalStats;
using axon::status;

void check(bool ok,std::source_location where=std::source_location::current()) {
    if (!ok) throw std::logic_error("arrival accounting failed at line "+std::to_string(where.line()));
}

void reservation() {
    using axon::inference::DeadlineCompletion;
    using axon::inference::detail::Window;
    using Time=axon::clock::time_point;
    auto at=[](std::int64_t ns) { return Time{}+std::chrono::nanoseconds(ns); };
    Window w;
    // Only the timing fields are used. The producer is 1,000 ns late and
    // offers two requests before taking either ticket.
    auto tick=[&](int offer,int first,int published,unsigned queue,unsigned service,int taken,int end) {
        DeadlineCompletion stamp{{},std::unexpected(axon::failure{status::invalid,axon::delivery::not_sent}),
                                 queue,service,false,false,at(first)};
        w.observe_delivery(at(offer),at(published),stamp,at(taken),at(end));
    };
    w.foreground.observe(1000);
    tick(1000,1010,1011,10,100,1160,1260);
    check(w.reservation_ns==260);
    tick(1012,1022,1024,110,80,1270,1310);
    check(w.max_submit_ns==10 && w.max_queue_ns==110 && w.max_service_ns==100 &&
          w.max_collect_ns==58 && w.max_consume_ns==100);
    // 96 ns of queue overlap are certain even at the latest enqueue.
    // Collection overlaps by at least 46 ns, leaving the earlier 40 ns peak.
    check(w.max_dispatch_ns==14 && w.max_unshared_collect_ns==40 && w.reservation_ns==264);
    tick(2000,2010,2012,120,80,2270,2280);
    check(w.max_dispatch_ns==120 && w.max_unshared_collect_ns==60 && w.reservation_ns==390);
    try {
        tick(3000,3010,3011,100,10,3050,3060);
        check(false);
    } catch (const std::logic_error& e) {
        check(std::string_view(e.what()).contains("inconsistent arrival timing"));
    }
    w={};
    tick(1,1,1,0,0,1,1);
    check(w.reservation_ns==1);
    w.max_service_ns=INT64_MAX;
    tick(100,101,102,10,100,250,300);
    check(w.reservation_ns==INT64_MAX);
}
} // namespace

int main() {
    reservation();
    ArrivalStats a;
    check(a.balanced() && !a.meets_rate(0,0) && !a.meets_rate(1,1));
    check(a.meets_rate(0,INT64_MAX) && !a.meets_rate(0,UINT64_MAX));
    a.observe(40);
    ++a.skipped;
    for (auto reason:{status::busy,status::denied,status::expired,status::unavailable,
                     status::cancelled,status::invalid,status::closed,status::internal}) {
        a.observe(0);
        a.reject(reason);
    }
    check(a.balanced() && a.offered==9 && !a.submitted && a.skipped==1);
    check(a.busy==1 && a.denied==1 && a.expired==1 && a.errors==5);
    auto admit=[&](std::uint64_t lag) {
        a.observe(lag);
        ++a.submitted;
        check(!a.balanced());
    };
    admit(50);
    a.complete(true,status::internal,false,false,false,true);
    admit(10);
    a.complete(true,status::internal,false,true,false,true);
    admit(0);
    a.complete(true,status::internal,false,false,true,true);
    admit(0);
    a.complete(true,status::internal,false,true,true,false);
    admit(0);
    a.complete(true,status::internal,false,false,false,false);
    check(a.balanced() && a.submitted==5 && a.delivered==5);
    check(a.on_time==2 && a.late==3 && a.within_window==3 && a.worker_late==2);
    check(a.producer_late==3 && a.max_producer_lag_ns==50);

    // Uncertain delivery takes precedence over both values and errors.
    admit(0);
    a.complete(true,status::internal,true,true,true,true);
    admit(0);
    a.complete(false,status::expired,true,false,false,true);
    admit(0);
    a.complete(false,status::expired,false,false,false,true);
    admit(0);
    a.complete(false,status::busy,false,false,false,true);
    check(a.balanced() && a.offered==18 && a.submitted==9 && a.uncertain==2);
    check(a.expired==2 && a.errors==6 && a.busy==1 && a.worker_late==3);
    check(a.delivered==5 && a.on_time==2 && a.late==3 && a.within_window==3);
    check(a.meets_rate(6,500'000'000) && !a.meets_rate(6,500'000'001));
    check(a.meets_rate(1,2'000'000'000) && !a.meets_rate(2,2'000'000'000));
    check(!a.meets_rate(UINT64_MAX,INT64_MAX));

    auto broken=a;
    --broken.submitted;
    check(!broken.balanced());
    broken=a;
    ++broken.late;
    check(!broken.balanced());
    broken=a;
    broken.within_window=broken.delivered+1;
    check(!broken.balanced());
    broken=a;
    broken.errors=UINT64_MAX;
    check(!broken.balanced());

    ArrivalStats peak;
    for (unsigned i=0;i<65536;++i) {
        peak.observe(0);
        ++peak.submitted;
        peak.complete(true,status::internal,false,false,false,true);
    }
    check(peak.balanced() && peak.meets_rate(65'536'000'000'000ULL,1));
    check(!peak.meets_rate(65'536'000'000'001ULL,1));
    check(!peak.meets_rate(1,INT64_MAX));
}
