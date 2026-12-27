// Public graph API regression tests. Driver calls query capabilities and
// hold a stream briefly to exercise concurrent submissions deterministically.
#include <axon/task/graph.hpp>
#include <cuda.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <source_location>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace axon;
using Mode=ArrayGraphMode;
using V=task::GraphValue;

void check(bool ok, std::source_location loc=std::source_location::current()) {
    if (!ok) throw std::runtime_error("CUDA array graph check failed at line "+
                                      std::to_string(loc.line()));
}

std::uint64_t field(const std::string& json, const char* key) {
    const auto token=std::string("\"")+key+"\":";
    const auto pos=json.find(token);
    if (pos==std::string::npos) throw std::runtime_error("missing diagnostic "+token);
    const auto* end=json.data()+json.size();
    std::uint64_t value{};
    const auto [p,ec]=std::from_chars(json.data()+pos+token.size(),end,value);
    check(ec==std::errc{} && p!=end && (*p==',' || *p=='}'));
    return value;
}

template<class T> T* data(const Array& a) { return static_cast<T*>(a.descriptor().data); }

template<class T> void spectrum(const Runtime& rt,Mode mode,bool mapped,bool capable) {
    constexpr unsigned n=64, bits=8*sizeof(T);
    ArrayOptions o{.device=0};
    o.latency_polls=7;
    o.bulk_polls=0;
    o.mapped_io=mapped;
    o.graph_mode=mode;
    auto ctx=rt.arrays(o);
    auto matrix=[&](T scale) {
        std::vector<T> tmp(n*n);
        for (unsigned i=0;i<n;++i) tmp[i*n+i]=scale;
        return ctx.constant(ctx.borrow({tmp.data(),tmp.size()*sizeof(T),n,n,n,bits,0,-1,0}));
    };
    auto first=matrix(2), second=matrix(-3);
    check(first.immutable() && first.descriptor().device==0);
    auto x=ctx.empty({nullptr,0,2*n,1,1,bits,0,-1,1},true);
    auto y=ctx.empty({nullptr,0,n+2,1,1,bits,1,-1,1},true);
    auto x0=x.rows(0,n), x1=x.rows(n,n);
    auto y0=y.rows(0,n/2+1), y1=y.rows(n/2+1,n/2+1);
    std::array<Array,2> inputs{first,x0};
    auto gemv=numeric_options(AXON_NUMERIC_MATMUL,bits,1);
    gemv.m=gemv.k=n;
    const task::ArrayNode nodes[]{
        {gemv,V::input(0),V::input(1)},
        {numeric_options(AXON_NUMERIC_RFFT,bits,n),V::node(0),{}}};
    task::ArrayGraphPlan graph(ctx,nodes,inputs,y0);
    check(graph.intermediate_bytes_per_slot()==n*sizeof(T));
    const auto before=ctx.diagnostics();
    auto execute=[&](int value,T scale,Array& out) {
        auto* signal=data<T>(inputs[1]);
        std::fill_n(signal,n,T(0));
        signal[0]=T(value);
        signal[n/4]=T(value-3);
        const auto gen=out.generation();
        check(graph.try_execute(inputs,out)==AXON_OK);
        check(out.generation()==gen+1);
        auto read=out.try_read();
        check(read && read.bytes().size()==(n+2)*sizeof(T));
        const auto* result=data<T>(out);
        const T a=scale*signal[0], b=scale*signal[n/4];
        const T re[]{a+b,a,a-b,a}, im[]{0,-b,0,b};
        constexpr T tol=1024*std::numeric_limits<T>::epsilon();
        for (unsigned k=0;k<=n/2;++k) {
            check(std::abs(result[2*k]-re[k%4])<=tol);
            check(std::abs(result[2*k+1]-im[k%4])<=tol);
        }
        check(signal[0]==value && signal[n/4]==value-3);
    };
    for (int k=0;k<6;++k) execute(k,2,y0);
    const auto info=graph.diagnostics(), after=ctx.diagnostics();
    std::cout<<info<<'\n';
    check(field(after,"latency_polls")==7 && field(after,"bulk_polls")==0);
    const bool effective=mapped && capable;
    check(after.find(effective ? "\"mapped_io\":true" : "\"mapped_io\":false")!=std::string::npos);
    const auto moved=[&](const char* key) { return field(after,key)-field(before,key); };
    // A capture records copies without transferring anything. Each launch
    // transfers both endpoints unless they are mapped.
    check(moved("latency_chunks")== (effective ? 0 : 12));
    if (effective) {
        check(moved("mapped_bytes")==6*(2*n+2)*sizeof(T));
        check(moved("h2d_bytes")==0 && moved("d2h_bytes")==0);
    } else {
        check(moved("mapped_bytes")==0);
        check(moved("h2d_bytes")==6*n*sizeof(T) && moved("d2h_bytes")==6*(n+2)*sizeof(T));
    }
    if (mode==Mode::staged) check(field(info,"staged_calls")==6);
    if (mode==Mode::chained) check(field(info,"chained_calls")==6);
    if (mode==Mode::replay) {
        check(field(info,"captures")>0 && field(info,"capture_failures")==0);
        check(field(info,"replay_calls")>0);
    }

    // A different view of the same allocation must not replay the previous
    // addresses. Exercise independent changes of each operand and destination.
    inputs[1]=x1;
    execute(6,2,y0);
    inputs[0]=second;
    execute(7,-3,y0);
    const std::vector<T> saved(data<T>(y0),data<T>(y0)+n+2);
    execute(8,-3,y1);
    check(std::equal(saved.begin(),saved.end(),data<T>(y0)));
    if (mode==Mode::replay)
        check(field(graph.diagnostics(),"chained_calls")>field(info,"chained_calls"));
    auto rebound=ctx.empty(y0.descriptor(),true);
    inputs={first,x0};
    execute(9,2,rebound);
    execute(10,2,y0);

    // Failed validation or a busy write lease must not publish any output
    // or consume the only execution slot.
    const auto generation=y0.generation();
    const std::vector<T> prior(data<T>(y0),data<T>(y0)+n+2);
    check(graph.try_execute(inputs,x0)==AXON_ALIAS);
    auto bad=inputs;
    bad[1]=Array{};
    check(graph.try_execute(bad,y0)==AXON_BAD_LAYOUT);
    bad[1]=x0.rows(0,n/2);
    try {
        check(graph.try_execute(bad,y0)==AXON_BAD_LAYOUT);
    } catch (const NumericError& e) {
        check(e.status==AXON_BAD_LAYOUT);
    }
    {
        auto lease=y0.try_read();
        check(bool(lease));
        check(graph.try_execute(inputs,y0)==AXON_NUMERIC_BUSY);
    }
    check(y0.generation()==generation && std::equal(prior.begin(),prior.end(),data<T>(y0)));
    execute(11,2,y0);
}

// Hold the stream ahead of both jobs. The callback never calls CUDA. The
// timeout also releases the stream if a broken busy check tried to submit.
struct StreamGate {
    using Clock=std::chrono::steady_clock;
    std::atomic<bool> release{}, done{}, timed_out{};
    static void wait(void* arg) {
        auto& gate=*static_cast<StreamGate*>(arg);
        const auto deadline=Clock::now()+std::chrono::seconds(5);
        while (!gate.release.load()) {
            if (Clock::now()>=deadline) {
                gate.timed_out=true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        gate.done=true;
    }
    explicit StreamGate(CUstream stream) {
        CUcontext ctx{}, previous{};
        check(cuStreamGetCtx(stream,&ctx)==CUDA_SUCCESS);
        check(cuCtxPushCurrent(ctx)==CUDA_SUCCESS);
        const auto rc=cuLaunchHostFunc(stream,wait,this);
        const auto pop=cuCtxPopCurrent(&previous);
        check(rc==CUDA_SUCCESS);
        if (pop!=CUDA_SUCCESS || previous!=ctx) {
            open();
            throw std::runtime_error("could not restore CUDA context");
        }
    }
    void open() {
        release=true;
        while (!done.load()) std::this_thread::yield();
    }
    ~StreamGate() { open(); }
};

void concurrent_slots(const Runtime& rt) {
    constexpr unsigned n=32;
    auto ctx=rt.arrays({.device=0,.graph_mode=Mode::replay});
    auto stream=reinterpret_cast<CUstream>(ctx.stream(0,false));
    std::array<float,n*n> weights{};
    for (unsigned k=0;k<n;++k) weights[k*n+k]=1+k%3;
    auto a=ctx.constant(ctx.borrow({weights.data(),sizeof(weights),n,n,n,32,0,-1,0}));
    auto op=numeric_options(AXON_NUMERIC_MATMUL,32,1);
    op.m=op.k=n;
    const task::ArrayNode nodes[]{
        {op,V::input(0),V::input(1)}, {op,V::input(0),V::node(0)}};
    auto pinned=[&]{ return ctx.empty({nullptr,0,n,1,1,32,0,-1,1},true); };
    auto reserved=[&]{ return field(ctx.diagnostics(),"pinned_reserved_bytes"); };
    const auto baseline=reserved();
    auto graph=[&] {
        const Array examples[]{a,pinned()};
        return task::ArrayGraphPlan(ctx,nodes,examples,pinned(),2);
    }();
    check(reserved()==baseline);
    const auto initial=field(ctx.diagnostics(),"latency_chunks");
    // Release both endpoint pairs between phases while keeping the executable
    // alive. The allocator is free to reuse a previous virtual address.
    for (unsigned phase=0;phase<2;++phase) {
        check(reserved()==baseline);
        using Inputs=std::array<Array,2>;
        Inputs inputs[]{{a,pinned()},{a,pinned()},{a,pinned()}};
        Array outputs[]{pinned(),pinned(),pinned()};
        check(reserved()>baseline);
        for (unsigned rep=0;rep<4;++rep) {
            for (unsigned i=0;i<2;++i)
                for (unsigned k=0;k<n;++k)
                    data<float>(inputs[i][1])[k]=1+phase*300+rep*50+i*500+k;
            std::exception_ptr errors[2];
            std::jthread workers[2];
            // Declare the gate last so exceptions unblock both jobs before join.
            StreamGate gate(stream);
            for (unsigned order=0;order<2;++order) {
                const unsigned i=order^(rep/2); // exchange the two frame bindings
                workers[i]=std::jthread([&,i] {
                    try {
                        check(graph.try_execute(inputs[i],outputs[i])==AXON_OK);
                    } catch (...) {
                        errors[i]=std::current_exception();
                    }
                });
                const auto deadline=StreamGate::Clock::now()+std::chrono::seconds(2);
                while (!outputs[i].try_host_view().empty()) {
                    check(StreamGate::Clock::now()<deadline);
                    std::this_thread::yield();
                }
            }
            check(graph.try_execute(inputs[2],outputs[2])==AXON_NUMERIC_BUSY);
            check(outputs[2].generation()==0);
            gate.open();
            check(!gate.timed_out);
            for (unsigned i=0;i<2;++i) {
                workers[i].join();
                if (errors[i]) std::rethrow_exception(errors[i]);
                check(outputs[i].generation()==rep+1);
                for (unsigned k=0;k<n;++k) {
                    const float value=1+phase*300+rep*50+i*500+k;
                    const float scale=weights[k*n+k];
                    check(data<float>(inputs[i][1])[k]==value);
                    check(data<float>(outputs[i])[k]==value*scale*scale);
                }
            }
        }
        const auto info=graph.diagnostics();
        check(field(info,"slots")==2 && field(info,"capture_failures")==0);
        check(field(info,"captures")==4*(phase+1) && field(info,"replay_calls")==4*(phase+1));
        check(field(info,"chained_calls")==4*(phase+1));
    }
    check(reserved()==baseline);
    check(field(ctx.diagnostics(),"latency_chunks")==initial+32);
}

template<class T> void real_offset(const Runtime& rt, bool capable) {
    constexpr unsigned n=64, bits=8*sizeof(T);
    auto ctx=rt.arrays({.device=0,.mapped_io=true,.graph_mode=Mode::replay});
    ArrayDescriptor real{nullptr,0,n+1,1,1,bits,0,0,1};
    auto device=ctx.empty(real);
    auto aligned=device.rows(0,n), odd=device.rows(1,n);
    auto spectrum=ctx.empty({nullptr,0,n/2+1,1,1,bits,1,0,1});
    auto fft=numeric_options(AXON_NUMERIC_RFFT,bits,n);
    auto ifft=numeric_options(AXON_NUMERIC_IRFFT,bits,n);
    auto forward=ctx.prepare(fft,aligned,{},spectrum);
    auto inverse=ctx.prepare(ifft,spectrum,{},aligned);
    for (bool real_input : {true,false}) {
        bool rejected=false;
        try {
            if (real_input) forward.validate(odd,{},spectrum);
            else inverse.validate(spectrum,{},odd);
        } catch (const NumericError& e) { rejected=e.status==AXON_BAD_LAYOUT; }
        check(rejected);
    }
    // The real side of a cuFFT transform needs complex alignment even
    // when a row slice is substituted after a successful graph launch.
    real.device=-1;
    auto host=ctx.empty(real,true), result=ctx.empty(real,true);
    Array inputs[]{host.rows(0,n)};
    auto out=result.rows(0,n);
    const task::ArrayNode nodes[]{
        {fft,V::input(0),{}},{ifft,V::node(0),{}}};
    task::ArrayGraphPlan graph(ctx,nodes,inputs,out);
    for (unsigned offset : {0,1,0}) {
        inputs[0]=host.rows(offset,n);
        out=result.rows(offset,n);
        for (unsigned trial=0;trial<3;++trial) {
            std::fill_n(data<T>(inputs[0]),n,T(0));
            data<T>(inputs[0])[0]=T(1+trial+offset);
            check(graph.try_execute(inputs,out)==AXON_OK);
            check(std::equal(data<T>(out),data<T>(out)+n,data<T>(inputs[0])));
        }
    }
    const auto info=ctx.diagnostics();
    check(field(info,"mapped_bytes")== (capable ? 12*n*sizeof(T) : 0));
    check(field(info,"h2d_bytes")== (capable ? 3 : 9)*n*sizeof(T));
    check(field(info,"d2h_bytes")== (capable ? 3 : 9)*n*sizeof(T));
}

void inverse_real(const Runtime& rt,bool capable) {
    // cuFFT may modify its inverse-real input. Even when the destination is
    // mapped, preserve the complete original spectrum and count the D2D copy.
    constexpr unsigned n=64;
    auto ctx=rt.arrays({.device=0,.mapped_io=true});
    auto x=ctx.empty({nullptr,0,n/2+1,1,1,32,1,-1,1},true);
    auto y=ctx.empty({nullptr,0,n,1,1,32,0,-1,1},true);
    auto plan=ctx.prepare(numeric_options(AXON_NUMERIC_IRFFT,32,n),x,{},y);
    std::array<float,n+2> spectrum{};
    for (int i=1;i<=3;++i) {
        spectrum[0]=i*n;
        spectrum[n]=n/2;
        std::copy(spectrum.begin(),spectrum.end(),data<float>(x));
        plan.execute(x,{},y);
        check(std::equal(spectrum.begin(),spectrum.end(),data<float>(x)));
        for (unsigned k=0;k<n;++k)
            check(std::abs(data<float>(y)[k]-(i+(k%2 ? -0.5f : 0.5f)))<1e-5f);
    }
    const auto info=ctx.diagnostics();
    check(field(info,"h2d_bytes")==3*(n+2)*sizeof(float));
    check(field(info,"d2d_bytes")==3*(n+2)*sizeof(float));
    check(field(info,"d2h_bytes")== (capable ? 0 : 3*n*sizeof(float)));
    check(field(info,"mapped_bytes")== (capable ? 3*n*sizeof(float) : 0));
}

void pageable(const Runtime& rt) {
    // Unpinned buffers require host staging and cannot enter a replay graph.
    constexpr unsigned n=64;
    auto ctx=rt.arrays({.device=0,.mapped_io=true,.graph_mode=Mode::replay});
    std::array<double,n> src{},dst{};
    auto input=ctx.borrow({src.data(),sizeof(src),n,1,1,64,0,-1,0});
    auto output=ctx.borrow({dst.data(),sizeof(dst),n,1,1,64,0,-1,1});
    const Array inputs[]{input};
    // Deliberately reverse the topological order.
    const task::ArrayNode nodes[]{
        {numeric_options(AXON_NUMERIC_IRFFT,64,n),V::node(1),{}},
        {numeric_options(AXON_NUMERIC_RFFT,64,n),V::input(0),{}}};
    task::ArrayGraphPlan graph(ctx,nodes,inputs,output,2);
    for (unsigned i=0;i<4;++i) {
        for (unsigned k=0;k<n;++k) src[k]=int((k*7+i)%17)-8;
        const auto copy=src;
        check(graph.try_execute(inputs,output)==AXON_OK);
        check(src==copy && output.generation()==i+1);
        for (unsigned k=0;k<n;++k) check(std::abs(dst[k]-src[k])<1e-10);
    }
    const auto info=graph.diagnostics();
    check(field(info,"replay_calls")==0 && field(info,"captures")==0);
    check(field(info,"chained_calls")==4);
    check(field(ctx.diagnostics(),"mapped_bytes")==0);
}

void exchange(const Runtime& rt) {
    auto ctx=rt.arrays({.device=0,.graph_mode=Mode::replay});
    auto x=ctx.empty({nullptr,0,2,2,2,32,0,0,1});
    auto out=ctx.empty(x.descriptor());
    auto src=ctx.empty({nullptr,0,2,2,2,32,0,-1,1},true);
    auto dst=ctx.empty(src.descriptor(),true);
    std::array<float,4> weights{2,0,0,3};
    auto host=ctx.borrow({weights.data(),sizeof(weights),2,2,2,32,0,-1,0});
    auto w=ctx.constant(host);
    const Array inputs[]{x,w};
    auto op=numeric_options(AXON_NUMERIC_MATMUL,32,2);
    op.m=op.k=2;
    const task::ArrayNode nodes[]{{op,V::input(0),V::input(1)}};
    task::ArrayGraphPlan graph(ctx,nodes,inputs,out);
    auto reject=[&](const Array& input,Array& output) {
        try { (void)graph.try_exchange(inputs,out,0,input,output); }
        catch (const NumericError&) { return; }
        check(false);
    };
    reject(host,dst);
    reject(src,src);
    auto other=rt.arrays({.device=0});
    auto foreign=other.empty(src.descriptor(),true);
    reject(src,foreign);
    for (const auto& blocked : {x,out,dst}) {
        auto lease=blocked.try_read();
        check(bool(lease));
        check(graph.try_exchange(inputs,out,0,src,dst)==AXON_NUMERIC_BUSY);
    }
    check(out.generation()==0 && dst.generation()==0 && x.generation()==0);
    check(field(graph.diagnostics(),"host_exchanges")==0);
    for (unsigned rep=1;rep<=4;++rep) {
        std::fill_n(data<float>(src),4,float(rep));
        check(graph.try_exchange(inputs,out,0,src,dst)==AXON_OK);
        for (unsigned i=0;i<4;++i) check(data<float>(dst)[i]==rep*(2+i%2));
        check(dst.generation()==rep && x.generation()==rep);
    }
    // Reusing the captured graph on device must leave the host endpoints alone.
    std::fill_n(data<float>(src),4,0.f);
    std::fill_n(data<float>(dst),4,-1.f);
    check(graph.try_execute(inputs,out)==AXON_OK);
    for (unsigned i=0;i<4;++i) check(data<float>(dst)[i]==-1.f);
    ctx.copy(out,dst);
    for (unsigned i=0;i<4;++i) check(data<float>(dst)[i]==4*(2+i%2));
    const auto info=graph.diagnostics();
    check(field(info,"host_exchanges")==4 && field(info,"upload_bytes")==64 &&
          field(info,"download_bytes")==64 && field(info,"captures")==1 &&
          field(info,"replay_calls")==4);
}

void shared_gemm_workspace(const Runtime& rt, Mode mode) {
    constexpr unsigned n=32;
    constexpr std::size_t matrix=n*n*sizeof(float), workspace=4u<<20;
    // One resident weight, two endpoint staging buffers, one intermediate
    // and exactly one cuBLAS workspace. Two independent workspaces cannot fit.
    constexpr auto budget=workspace+4*matrix;
    auto ctx=rt.arrays({.device=0,.device_bytes=budget,.graph_mode=mode});
    std::array<float,n*n> diag{};
    for (unsigned i=0;i<n;++i) diag[i*n+i]=i%2 ? 2.f : -3.f;
    auto w=ctx.constant(ctx.borrow({diag.data(),matrix,n,n,n,32,0,-1,0}));
    auto x=ctx.empty({nullptr,0,n,n,n,32,0,-1,1},true);
    auto y=ctx.empty(x.descriptor(),true);
    const Array inputs[]{w,x};
    auto op=numeric_options(AXON_NUMERIC_MATMUL,32,n);
    op.m=op.k=n;
    const task::ArrayNode nodes[]{
        {op,V::input(0),V::input(1)},
        {op,V::node(0),V::input(0)}};
    {
        task::ArrayGraphPlan graph(ctx,nodes,inputs,y);
        check(graph.intermediate_bytes_per_slot()==matrix);
        check(field(ctx.diagnostics(),"device_reserved_bytes")==budget);
        for (unsigned rep=0;rep<4;++rep) {
            for (unsigned k=0;k<n*n;++k) data<float>(x)[k]=int((k+rep)%13)-6;
            check(graph.try_execute(inputs,y)==AXON_OK && y.generation()==rep+1);
            for (unsigned i=0;i<n;++i) for (unsigned j=0;j<n;++j) {
                const auto k=i*n+j;
                check(data<float>(y)[k]==diag[i*n+i]*data<float>(x)[k]*diag[j*n+j]);
            }
        }
        const auto info=graph.diagnostics();
        check(field(info,"shared_workspace_per_slot")==workspace);
        check(field(info,"capture_failures")==0);
        check(field(info,"chained_calls")== (mode==Mode::replay ? 1u : 4u));
        check(field(info,"replay_calls")== (mode==Mode::replay ? 3u : 0u));
        check(field(ctx.diagnostics(),"device_peak_bytes")==budget);
    }
    check(field(ctx.diagnostics(),"device_reserved_bytes")==matrix);
}

void bulk_chunks(const Runtime& rt) {
    // Two 64 KiB chunks in each direction. Reuse the same resident matrix
    // twice and verify that the second node sees the first node's result.
    constexpr unsigned n=128;
    auto ctx=rt.arrays({.device=0,.chunk_bytes=65536,.chunks_per_wait=2,.graph_mode=Mode::replay});
    std::vector<double> diag(n*n);
    for (unsigned k=0;k<n;++k) diag[k*n+k]=k%2 ? 2 : -3;
    auto a=ctx.constant(ctx.borrow({diag.data(),diag.size()*sizeof(double),n,n,n,64,0,-1,0}));
    auto x=ctx.empty({nullptr,0,n,n,n,64,0,-1,1},true);
    auto y=ctx.empty(x.descriptor(),true);
    auto op=numeric_options(AXON_NUMERIC_MATMUL,64,n);
    op.m=op.k=n;
    const Array inputs[]{a,x};
    const task::ArrayNode nodes[]{
        {op,V::input(0),V::input(1)},
        {op,V::node(0),V::input(0)}};
    task::ArrayGraphPlan graph(ctx,nodes,inputs,y,1,true);
    const auto before=field(ctx.diagnostics(),"bulk_chunks");
    for (int rep=0;rep<3;++rep) {
        for (unsigned k=0;k<n*n;++k) data<double>(x)[k]=int(k%13)-rep;
        check(graph.try_execute(inputs,y)==AXON_OK);
        for (unsigned i=0;i<n;++i) for (unsigned j=0;j<n;++j) {
            const auto k=i*n+j;
            check(data<double>(y)[k]==diag[i*n+i]*data<double>(x)[k]*diag[j*n+j]);
        }
    }
    check(field(ctx.diagnostics(),"bulk_chunks")==before+12);
    check(field(graph.diagnostics(),"replay_calls")==0);
}

#ifdef AXON_HAS_CUDA_OPS
void prepared_operators(const Runtime& rt) {
    auto ctx=rt.arrays({.device=0});
    std::array<float,4> source{-2,3,4,-5};
    auto x=ctx.empty({nullptr,0,2,2,2,32,0,0,1});
    auto y=ctx.empty(x.descriptor());
    auto host=ctx.borrow({source.data(),sizeof(source),2,2,2,32,0,-1,1});
    ctx.copy(host,x);
    OperatorNode sum=AXON_OPERATOR_NODE_INIT;
    sum.op=AXON_OP_ADD;
    sum.b=0;
    OperatorNode relu=AXON_OPERATOR_NODE_INIT;
    relu.op=AXON_OP_RELU;
    relu.a=1;
    const OperatorNode nodes[]{sum,relu};
    const Array inputs[]{x};
    auto expect_error=[](int status,auto f) {
        try { f(); }
        catch (const NumericError& e) { check(e.status==status); return; }
        check(false);
    };
    expect_error(AXON_ALIAS,[&]{ (void)ctx.prepare_operators(nodes,inputs,x); });
    auto plan=ctx.prepare_operators(nodes,inputs,y,true);
    {
        auto reader=y.try_read();
        check(bool(reader));
        expect_error(AXON_NUMERIC_BUSY,[&]{plan.execute();});
        check(y.generation()==0);
    }
    const auto before=ctx.diagnostics();
    for (int i=0;i<3;++i) plan.execute();
    check(y.generation()==3 && field(plan.diagnostics(),"completion_waits")==3);
    check(field(plan.diagnostics(),"replay_calls")==2);
    auto copy=plan;
    std::exception_ptr error;
    std::jthread worker;
    StreamGate gate(reinterpret_cast<CUstream>(ctx.stream(0,false)));
    worker=std::jthread([&] {
        try {
            // Polling the output below may briefly acquire a read lease.
            for (;;) {
                try { copy.execute(); break; }
                catch (const NumericError& e) {
                    if (e.status!=AXON_NUMERIC_BUSY || gate.release) throw;
                    std::this_thread::yield();
                }
            }
        } catch (...) { error=std::current_exception(); }
    });
    const auto deadline=StreamGate::Clock::now()+std::chrono::seconds(2);
    while (y.try_read()) {
        check(StreamGate::Clock::now()<deadline);
        std::this_thread::yield();
    }
    check(y.generation()==3);
    expect_error(AXON_NUMERIC_BUSY,[&]{ plan.execute(); });
    expect_error(AXON_NUMERIC_BUSY,[&]{ ctx.copy(host,x); });
    gate.open();
    worker.join();
    if (error) std::rethrow_exception(error);
    check(!gate.timed_out && y.generation()==4);
    const auto after=ctx.diagnostics();
    check(field(after,"calls")==field(before,"calls")+8);
    for (auto key : {"h2d_bytes","d2h_bytes","d2d_bytes","device_peak_bytes"})
        check(field(after,key)==field(before,key));
    ctx.to_host(y,host);
    check(source==std::array<float,4>{0,6,8,0});
}
#endif

int run() {
    const auto rc=cuInit(0);
    if (rc==CUDA_ERROR_NO_DEVICE) return 77;
    check(rc==CUDA_SUCCESS);
    int count{};
    check(cuDeviceGetCount(&count)==CUDA_SUCCESS);
    if (!count) return 77;
    CUdevice gpu{};
    int integrated{},can_map{},unified{};
    check(cuDeviceGet(&gpu,0)==CUDA_SUCCESS);
    check(cuDeviceGetAttribute(&integrated,CU_DEVICE_ATTRIBUTE_INTEGRATED,gpu)==CUDA_SUCCESS);
    check(cuDeviceGetAttribute(&can_map,CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY,gpu)==CUDA_SUCCESS);
    check(cuDeviceGetAttribute(&unified,CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING,gpu)==CUDA_SUCCESS);
    const bool capable=integrated && can_map && unified;
    RuntimeOptions opts;
    opts.numeric_only=true;
    opts.calibration_budget_bytes=0;
    opts.managed_budget=std::make_shared<memory::MemoryBudget>(64u<<20);
    Runtime rt(opts);
    rt.initialize();
    for (auto mode:{Mode::staged,Mode::chained,Mode::replay}) {
        spectrum<float>(rt,mode,false,capable);
        spectrum<double>(rt,mode,true,capable);
    }
    concurrent_slots(rt);
#ifdef AXON_HAS_CUDA_OPS
    prepared_operators(rt);
#endif
    real_offset<float>(rt,capable);
    real_offset<double>(rt,capable);
    inverse_real(rt,capable);
    pageable(rt);
    exchange(rt);
    shared_gemm_workspace(rt,Mode::chained);
    shared_gemm_workspace(rt,Mode::replay);
    bulk_chunks(rt);
    return 0;
}
} // namespace

int main() try {
    return run();
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
