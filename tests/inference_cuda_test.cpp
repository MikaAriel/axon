// Compare full CPU-computed outputs on changed bindings. Hardware is opt-in.
#include "inference_detail.hpp"

#include <algorithm>
#include <array>
#include <barrier>
#include <cmath>
#include <cstdlib>
#include <future>
#include <iostream>
#include <source_location>
#include <stdexcept>
#include <string_view>
#include <unistd.h>

namespace {
using namespace axon::inference;
using namespace axon::inference::detail;
using namespace axon::cuda_options;
constexpr auto none=UINT64_MAX;

void check(bool ok, std::source_location where=std::source_location::current()) {
    if (!ok) throw std::runtime_error("CUDA inference check failed at line "+std::to_string(where.line()));
}

void pointwise() {
    Model m;
    m.shapes.assign(6,{3,5});
    m.nodes={{AXON_OP_TANH,1,0,none,none,1e-5,1},
             {AXON_OP_SIGMOID,1,0,none,none,1e-5,1},
             {AXON_OP_MUL,1,1,2,none,1e-5,1},
             {AXON_OP_SOFTPLUS,1,0,none,none,1e-5,1},
             {AXON_OP_ADD,1,3,4,none,1e-5,1}};
    auto plan=make_cuda(m,{.device=0,.replay=true,.profile_cuda=true});
    std::vector<float> x(15),y(15);
    check(plan->arena_bytes()==3*x.size()*sizeof(float));
    for (int r=0; r<3; ++r) {
        for (int i=0; i<15; ++i) x[i]=float(i-7)*0.5f+r;
        x.front()=-100;
        x.back()=100;
        plan->run(x,y);
        for (std::size_t i=0; i<x.size(); ++i) {
            const double a=x[i];
            const double ref=std::tanh(a)/(1+std::exp(-a))+(a>20 ? a : std::log1p(std::exp(a)));
            check(std::abs(y[i]-ref)<1e-5);
        }
    }
    const auto diag=plan->diagnostics();
    check(diag.contains("\"replay_calls\":2,"));
    check(diag.contains("\"last_stream_intervals_ns\":{\"h2d\":"));
    check(diag.contains("\"h2d_bytes\":180,") && diag.contains("\"d2h_bytes\":180,"));
    try {
        (void)make_cuda(m,{.device=0,.arena_limit=0});
        check(false);
    } catch (const std::length_error&) {}
}

void linear() {
    Model m;
    m.shapes={{2,2},{2,2},{1,2},{2,2},{2,2},{2,2},{2,2}};
    m.weights={{2,1,3,4},{10,20}};
    m.nodes={{AXON_OP_BATCH_MATMUL_T,1,0,1,none,1e-5,1},
             {AXON_OP_ADD_BIAS,1,3,2,none,1e-5,1},
             {AXON_OP_ADD,1,4,0,none,1e-5,1},
             {AXON_OP_LAYER_NORM,1,5,none,none,0.25,1}};
    auto plan=make_cuda(m,{.device=0,.replay=true,.flags=fuse_add_norm | fuse_linear_bias});
    m.weights.clear(); // snapshots must be self-contained
    std::vector<float> x{1,4,2,5}, y(4);
    for (int r=0; r<3; ++r) {
        x[1]-=4;
        plan->run(x,y);
        for (int i : {0,2}) {
            const double delta=(3*x[i]+x[i+1]+10 - (3*x[i]+5*x[i+1]+20))/2;
            const double expected=delta/std::sqrt(delta*delta+0.25);
            check(std::abs(y[i]-expected)<1e-5 && std::abs(y[i+1]+expected)<1e-5);
        }
    }
    const auto diag=plan->diagnostics();
    check(diag.contains("\"add_layer_norm_rounded\""));
    check(diag.contains("\"h2d_bytes\":72,") && diag.contains("\"d2h_bytes\":48,"));
}

Model product_model() {
    Model m;
    m.shapes={{4,2},{2,3},{4,3}};
    m.weights={{1,0,2,0,1,3}};
    m.nodes={{AXON_OP_BATCH_MATMUL,1,0,1,none,1e-5,1}};
    return m;
}

void product() {
    auto m=product_model();
    for (const auto& opts : {Options{.device=0},Options{.device=0,.lanes=true},
                             Options{.device=0,.flags=blas_lt},Options{.device=0,.duplex=true},
                             Options{.device=0,.flags=blas_lt,.lt_slot=1,.lt_workspace_mib=0}}) {
        std::unique_ptr<Backend> plan;
        try {
            plan=make_cuda(m,opts);
        } catch (const std::runtime_error& error) {
            if (opts.flags!=blas_lt || std::string_view(error.what())!="required cuBLASLt algorithm unavailable")
                throw;
#ifdef AXON_INFERENCE_MOCK
            check(!opts.lt_slot);
#endif
            std::cout << "cuBLASLt unavailable for this shape, checked explicit rejection\n";
            continue;
        }
        std::vector<float> x{1,2,3,4,5,6,7,8},y(12);
        for (int r=0; r<3; ++r) {
            for (auto& a : x) ++a;
            plan->run(x,y);
            for (int i=0; i<4; ++i) {
                check(y[3*i]==x[2*i] && y[3*i+1]==x[2*i+1]);
                check(y[3*i+2]==2*x[2*i]+3*x[2*i+1]);
            }
        }
        const auto diag=plan->diagnostics();
        if (opts.duplex) {
            check(diag.contains("\"transfer\":\"duplex\"") && diag.contains("\"weight_h2d_bytes\":24,"));
        } else {
            check(diag.contains("\"h2d_bytes\":120,") && diag.contains("\"d2h_bytes\":144,"));
            if (opts.flags==blas_lt) {
                check(diag.contains("\"gemm\":{\"backend\":\"cublaslt\""));
#ifdef AXON_INFERENCE_MOCK
                check(opts.lt_slot==1);
#endif
                if (opts.lt_slot) check(diag.contains("\"slot\":1,") && diag.contains("\"budget_bytes\":0"));
            }
            if (opts.lanes) check(diag.contains("\"bulk_plan\":null"));
        }
    }
    for (const auto& opts : {Options{.device=0,.duplex=true,.device_bytes=1},
                             Options{.device=0,.duplex=true,.pinned_bytes=1}}) {
        try {
            (void)make_cuda(m,opts);
            check(false);
        } catch (const std::length_error&) {}
    }
    for (const auto& opts : {Options{.device=0,.replay=true,.duplex=true},
                             Options{.device=0,.duplex=true,.profile_cuda=true},
                             Options{.device=0,.flags=blas_lt | fuse_linear_bias},
                             Options{.device=0,.flags=~0u}}) {
        try {
            (void)make_cuda(m,opts);
            check(false);
        } catch (const std::invalid_argument&) {}
    }
}

std::size_t field(std::string_view json, const std::string& name) {
    const auto key="\""+name+"\":";
    const auto at=json.find(key);
    check(at!=json.npos);
    return std::stoull(std::string(json.substr(at+key.size())));
}

void shared_lanes(unsigned sms) {
    auto m=product_model();
    const auto page=std::size_t(std::max<long>(4096,sysconf(_SC_PAGESIZE)));
    constexpr std::size_t workspace=4u<<20;
    constexpr std::size_t required=24 + 2*(32+48+workspace);
    Options o{.device=0,.device_bytes=required,.pinned_bytes=4*page,.latency_sms=sms,
              .chunk_bytes=16,.chunks_per_wait=2,.latency_polls=5,.bulk_polls=0,.background=true};
    if (!sms) {
        for (bool pin : {false,true}) {
            auto limited=o;
            --(pin ? limited.pinned_bytes : limited.device_bytes);
            try {
                (void)make_cuda(m,limited);
                check(false);
            } catch (const std::bad_alloc&) {}
        }
    }
    auto plan=make_cuda(m,o);
    m.weights.clear();
    std::barrier start(2);
    auto run=[&](bool bulk) {
        std::array<float,8> x;
        std::array<float,12> y;
        start.arrive_and_wait();
        for (int pass=0; pass<8; ++pass) {
            for (unsigned i=0; i<x.size(); ++i) x[i]=float(i+pass)*(bulk ? -1.f : 1.f);
            if (bulk) plan->background(x,y);
            else plan->run(x,y);
            for (int i=0; i<4; ++i) {
                check(y[3*i]==x[2*i] && y[3*i+1]==x[2*i+1]);
                check(y[3*i+2]==2*x[2*i]+3*x[2*i+1]);
            }
        }
    };
    auto task=std::async(std::launch::async,run,true);
    run(false);
    task.get();
    const auto diag=plan->diagnostics();
    check(diag.contains("\"kind\":\"cuda_lanes\""));
    check(diag.contains("\"bulk\":false") && diag.contains("\"bulk\":true"));
    check(field(diag,"requested_latency_sms")==sms && field(diag,"chunks_per_wait")==2);
#ifdef AXON_INFERENCE_MOCK
    check(diag.contains("\"mock\":true"));
#else
    check(diag.contains(sms ? "\"green\":true" : "\"green\":false"));
    if (sms) {
        check(field(diag,"latency_sms")>=sms && field(diag,"bulk_sms")>0);
        check(field(diag,"latency_sms")+field(diag,"bulk_sms")==field(diag,"total_sms"));
    }
#endif
    check(field(diag,"device_reserved_bytes")==required && field(diag,"pinned_reserved_bytes")==4*page);
    check(field(diag,"latency_polls")==5 && field(diag,"bulk_polls")==0);
    check(field(diag,"latency_chunks")==17 && field(diag,"bulk_chunks")==40);
    check(field(diag,"h2d_bytes")==24+16*32 && field(diag,"d2h_bytes")==16*48);
}

void strict_replay() {
    axon::RuntimeOptions o;
    o.numeric_only=true;
    o.calibration_budget_bytes=0;
    axon::Runtime rt(o);
    rt.initialize();
    // A chunked context cannot capture. The required replay must fail
    // before an ordinary launch could publish another output generation.
    auto ctx=rt.arrays({.device=0,.chunk_bytes=16});
    const axon::Array inputs[]{ctx.device_zeros({nullptr,0,1,4,4,32,0,0,1})};
    auto out=ctx.empty(inputs[0].descriptor());
    const axon::OperatorNode nodes[]{{AXON_OP_RELU,1,0,none,none,1e-5,1}};
    auto plan=ctx.prepare_operators(nodes,inputs,out,true);
    plan.execute();
    const auto generation=out.generation();
    try {
        plan.execute_replay();
        check(false);
    } catch (const axon::NumericError& e) { check(e.status==AXON_NUMERIC_UNAVAILABLE); }
    check(out.generation()==generation);
    const auto diag=plan.diagnostics();
    check(field(diag,"capture_failures")==1 && field(diag,"replay_calls")==0 && field(diag,"chained_calls")==1);
}
} // namespace

int main() try {
#ifndef AXON_INFERENCE_MOCK
    const auto* enabled=std::getenv("AXON_TEST_CUDA");
    if (!enabled || std::string_view(enabled)!="1") return 77;
#endif
    pointwise();
    linear();
    product();
    strict_replay();
    shared_lanes(0);
    shared_lanes(2);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
