// Exercise the submission state machine on CPU storage. No vendor driver,
// engine deserialization or physical device behavior is simulated here.
#include "inference_trt_slot.hpp"
#include <array>
#include <limits>
#include <source_location>
#include <type_traits>

namespace {
using namespace axon;
using inference::detail::TrtSubmission;
using inference::detail::TrtTensor;
using inference::detail::trt_ranges;
void check(bool ok,std::source_location loc=std::source_location::current()) {
    if (!ok) throw std::logic_error("TensorRT slot test "+std::to_string(loc.line()));
}
template<class E> void rejects(auto f) {
    try { f(); } catch (const E&) { return; }
    throw std::logic_error("missing slot error");
}
void layout() {
    TrtTensor t{2,3,8,8,1,true,true,true,false,false};
    check(t.checked()==inference::Shape{3,8});
    auto reject=[](TrtTensor bad){rejects<std::invalid_argument>([&]{(void)bad.checked();});};
    for (auto field:{&TrtTensor::device,&TrtTensor::fp32,&TrtTensor::linear,&TrtTensor::vectorized,&TrtTensor::shape_io}) {
        auto bad=t;
        bad.*field=!(bad.*field);
        reject(bad);
    }
    for (auto field:{&TrtTensor::rows,&TrtTensor::cols,&TrtTensor::stride,&TrtTensor::inner}) {
        auto bad=t;
        bad.*field=-1;
        reject(bad);
    }
    auto bad=t;
    bad.rank=3;
    reject(bad);
    bad=t;
    bad.rows=INT64_MAX;
    reject(bad);
    alignas(256) std::array<float,128> buf{};
    ArrayDescriptor a{buf.data(),256,1,64,64,32,0,0,1};
    auto b=a;
    b.data=buf.data()+64;
    trt_ranges(a,b,256);
    for (auto ptr:{buf.data(),buf.data()+1,reinterpret_cast<float*>(UINTPTR_MAX-255)}) {
        b.data=ptr;
        rejects<std::invalid_argument>([&]{trt_ranges(a,b,256);});
    }
}
} // namespace

int main() {
    static_assert(!std::is_copy_constructible_v<inference::TensorRTSlot>);
    layout();
    RuntimeOptions o;
    o.backend=Parallel::serial;
    o.optimization=Optimization::manual;
    o.numeric_only=true;
    Runtime rt(o);
    rt.initialize();
    auto ctx=rt.arrays({.device=-1});
    const ArrayDescriptor d{nullptr,0,1,4,4,32,0,-1,1};
    auto x=ctx.empty(d),y=ctx.empty(d),dx=ctx.empty(d),dy=ctx.empty(d);
    rejects<std::invalid_argument>([&]{inference::detail::trt_host(ctx,x,dx);});
    int status;
    TrtSubmission slot;
    int submissions=0, waits=0;
    auto submit=[&]() noexcept { ++submissions;return true; };
    auto sync=[&]() noexcept { ++waits;return true; };
    auto pinned=[&]{slot.execute(x,dx,dy,&y,submit,sync);};
    auto resident=[&]{slot.execute(dx,dx,dy,nullptr,submit,sync);};
    {
        auto read=dy.try_read();
        rejects<NumericError>(pinned);
        check(dx.try_read() && y.try_read() && !dx.generation() && !y.generation());
        check(!submissions && !waits && !slot.failed());
    }
    bool exclusive=false;
    slot.execute(x,dx,dy,&y,submit,[&]() noexcept {
        exclusive=!dx.try_read() && !dy.try_read() && !y.try_read() && !x.try_write(status) &&
                  !dy.generation() && !y.generation();
        return true;
    });
    check(exclusive && dy.generation()==1 && dx.generation()==1 && y.generation()==1);
    resident();
    check(dy.generation()==2 && dx.generation()==1 && y.generation()==1);
    {
        auto writer=dx.try_write(status);
        rejects<NumericError>(resident);
        writer.cancel_unwritten();
    }
    check(dx.try_read() && dx.generation()==1);
    rejects<std::runtime_error>([&]{slot.execute(x,dx,dy,&y,[]() noexcept{return false;},sync);});
    check(waits==2 && !dy.try_read() && !dx.try_read() && !y.try_read() && x.try_read());
    check(slot.failed() && !slot.uncertain() && dy.generation()==2);
    rejects<std::runtime_error>(pinned);
    TrtSubmission unknown;
    rejects<std::runtime_error>([&]{unknown.execute(x,dx,dy,&y,submit,[]() noexcept{return false;});});
    check(unknown.failed() && unknown.uncertain());
    check(!x.try_write(status) && status==AXON_NUMERIC_BUSY);
    check(!dy.try_read(status) && status==AXON_NUMERIC_BUSY);
    unknown.drained();
    check(!dy.try_read(status) && status==AXON_BAD_LAYOUT && x.try_read());
    TrtSubmission fresh;
    fresh.execute(x,dx,dy,&y,submit,sync);
    check(dy.try_read() && dy.generation()==3 && y.generation()==2);
}
