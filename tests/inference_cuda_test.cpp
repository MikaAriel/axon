// Opt-in only. Compare full CPU-computed outputs on changed CUDA bindings.
#include "inference_detail.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <source_location>
#include <stdexcept>
#include <string_view>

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

void product() {
    Model m;
    m.shapes={{4,2},{2,3},{4,3}};
    m.weights={{1,0,2,0,1,3}};
    m.nodes={{AXON_OP_BATCH_MATMUL,1,0,1,none,1e-5,1}};
    for (const auto& opts : {Options{.device=0},Options{.device=0,.flags=blas_lt},Options{.device=0,.duplex=true}}) {
        auto plan=make_cuda(m,opts);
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
            if (opts.flags==blas_lt) check(diag.contains("\"gemm\":{\"backend\":\"cublas"));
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
} // namespace

int main() try {
    const auto* enabled=std::getenv("AXON_TEST_CUDA");
    if (!enabled || std::string_view(enabled)!="1") return 77;
    pointwise();
    linear();
    product();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
