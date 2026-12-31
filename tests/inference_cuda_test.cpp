// Compare full CPU-computed outputs on changed bindings. Hardware is opt-in.
#include "inference_detail.hpp"
#include "../benchmarks/inference/trt_resident.hpp"

#include <algorithm>
#include <array>
#include <barrier>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <future>
#include <iostream>
#include <limits>
#include <source_location>
#include <stdexcept>
#include <string_view>
#include <unistd.h>
#ifdef AXON_INFERENCE_MOCK
#include "inference_session_detail.hpp"
#include <openssl/sha.h>
#include <cstring>
#include <fstream>
namespace axon::detail { extern thread_local unsigned exchange_fault; }
#endif

namespace {
using namespace axon::inference;
using namespace axon::inference::detail;
using namespace axon::cuda_options;
constexpr auto none=UINT64_MAX;

void check(bool ok, std::source_location where=std::source_location::current()) {
    if (!ok) throw std::runtime_error("CUDA inference check failed at line "+std::to_string(where.line()));
}

void pointwise(unsigned flags, bool single_wait=false) {
    Model m;
    m.shapes.assign(6,{3,5});
    m.nodes={{AXON_OP_TANH,1,0,none,none,1e-5,1},
             {AXON_OP_SIGMOID,1,0,none,none,1e-5,1},
             {AXON_OP_MUL,1,1,2,none,1e-5,1},
             {AXON_OP_SOFTPLUS,1,0,none,none,1e-5,1},
             {AXON_OP_ADD,1,3,4,none,1e-5,1}};
    auto plan=make_cuda(m,{.device=0,.replay=true,.profile_cuda=true,.flags=flags,.single_wait=single_wait});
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
    if (flags) check(diag.contains(R"("compact_tanh","compact_sigmoid","compact_mul","compact_softplus","compact_add")"));
    else check(!diag.contains("compact_"));
    check(diag.contains("\"replay_calls\":2,"));
    check(diag.contains("\"last_stream_intervals_ns\":{\"h2d\":"));
    check(diag.contains("\"h2d_bytes\":180,") && diag.contains("\"d2h_bytes\":180,"));
    check(diag.contains(single_wait ? "\"pinned_exchanges\":3," : "\"pinned_exchanges\":0,"));
#ifdef AXON_INFERENCE_MOCK
    check(diag.contains(single_wait ? "\"mock_finishes\":3," : "\"mock_finishes\":0,"));
    check(diag.contains(single_wait ? "\"mock_waits\":0," : "\"mock_waits\":9,"));
#endif
    try {
        (void)make_cuda(m,{.device=0,.arena_limit=0});
        check(false);
    } catch (const std::length_error&) {}
}

void compact_rows() {
    constexpr Shape s{17,19}; // cross row and block boundaries with a partial final block
    Model m;
    m.shapes={s,{1,s.cols},s,s};
    m.weights={std::vector<float>(s.cols)};
    for (std::size_t i=0; i<s.cols; ++i) m.weights[0][i]=float(i)*.125f;
    m.nodes={{AXON_OP_ADD_BIAS,1,0,1,none,1e-5,1},
             {AXON_OP_SILU,1,2,none,none,1e-5,1}};
    const Options options{.device=0,.replay=true,.flags=compact_pointwise};
    auto compact=make_cuda(m,options);
    auto baseline=make_cuda(m,{.device=0});
    std::vector<float> x(s.size()),y(s.size()),z(s.size());
    for (int pass=0; pass<3; ++pass) {
        for (std::size_t i=0; i<x.size(); ++i) x[i]=float(int(i%47)-23+pass)*.25f;
        baseline->run(x,z);
        compact->run(x,y);
        for (std::size_t i=0; i<x.size(); ++i) {
            const double v=x[i]+m.weights[0][i%s.cols];
            check(std::abs(y[i]-v/(1+std::exp(-v)))<1e-5 && std::abs(y[i]-z[i])<1e-5);
        }
    }
    check(compact->diagnostics().contains(R"("compact_add_bias","compact_silu")"));
    Model r;
    r.shapes={{1,5},{1,5}};
    r.nodes={{AXON_OP_RELU,1,0,none,none,1e-5,1}};
    auto relu=make_cuda(r,options);
    check(relu->diagnostics().contains("\"compact_relu\""));
    std::array<float,5> a{-0.f,0.f,-1.f,2.f,std::numeric_limits<float>::quiet_NaN()},b{};
    relu->run(a,b);
    check(b[0]==0 && std::signbit(b[0]) && b[1]==0 && !std::signbit(b[1]));
    check(b[2]==0 && b[3]==2 && std::isnan(b[4]));
}

void linear() {
    Model m;
    m.shapes={{2,2},{2,2},{1,2},{2,2},{2,2},{2,2},{2,2}};
    m.weights={{2,1,3,4},{10,20}};
    m.nodes={{AXON_OP_BATCH_MATMUL_T,1,0,1,none,1e-5,1},
             {AXON_OP_ADD_BIAS,1,3,2,none,1e-5,1},
             {AXON_OP_ADD,1,4,0,none,1e-5,1},
             {AXON_OP_LAYER_NORM,1,5,none,none,0.25,1}};
    Options options{.device=0,.replay=true,.flags=fuse_add_norm | fuse_linear_bias};
#ifdef AXON_INFERENCE_MOCK
    // Input, output, one live intermediate and two weights. A speculative
    // BLAS reservation would exceed this exact scratch-free budget.
    options.device_bytes=3*16+16+8;
#endif
    auto plan=make_cuda(m,options);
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
#ifdef AXON_INFERENCE_MOCK
    check(diag.contains("\"fused_biases\":1,") && diag.contains("\"shared_blas_bytes\":0,"));
    check(diag.contains("\"device_reserved_bytes\":72,"));
#endif
}

#ifdef AXON_INFERENCE_MOCK
// A second shape has the same element count and probe answers, but a
// different payload. The loader must check both the digest and data.
std::string write_relu(const std::filesystem::path& path, unsigned rows, unsigned cols) {
    std::array<unsigned char,64+2*12+48> bytes{};
    std::memcpy(bytes.data(),"AXONIR1",8);
    std::size_t off=8;
    auto put=[&](auto v) {
        check(off+sizeof(v)<=bytes.size());
        std::memcpy(bytes.data()+off,&v,sizeof(v));
        off+=sizeof(v);
    };
    put(1u); put(32u); put(0u); put(1u); put(std::uint64_t(0));
    off=64;
    for (int i=0; i<2; ++i) { put(rows); put(cols); put(cols); }
    put(unsigned(AXON_OP_RELU)); put(1u); put(std::uint64_t(0));
    put(none); put(none); put(1e-5); put(1.);
    check(off==bytes.size() && SHA256(bytes.data()+64,off-64,bytes.data()+32));
    std::ofstream file(path,std::ios::binary);
    file.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
    file.close();
    check(bool(file));
    std::string digest;
    for (unsigned i=32; i<64; ++i) {
        constexpr char hex[]="0123456789abcdef";
        digest+=hex[bytes[i]>>4];
        digest+=hex[bytes[i]&15];
    }
    return digest;
}

template<class Error> void rejects(auto run) {
    try { run(); }
    catch (const Error&) { return; }
    throw std::runtime_error("missing CUDA reference check");
}

void checked_session(const std::filesystem::path& path,const std::string& digest,
                     std::span<const float> expected) {
    auto reject=[&](Goal goal,std::string binding,std::span<const float> probes) {
        rejects<std::invalid_argument>([&] {
            (void)Session::prepare_cuda_checked(path,goal,binding,probes);
        });
    };
    reject({},digest,expected);
    Goal goal{.warmup=1,.samples=4,.cuda_idle=true};
    reject(goal,"",expected);
    reject(goal,std::string(64,'0'),expected);
    reject(goal,digest,expected.first(4));
    auto invalid=goal;
    invalid.background=true;
    reject(invalid,digest,expected);
    invalid.background=false;
    invalid.background_period_ns=1000;
    reject(invalid,digest,expected);

    // Exercise both candidate modes with a synthetic capability record. No
    // physical device discovery or CPU reference engine is needed here.
    const auto bytes=read_file(path);
    const auto model=parse(bytes);
    Machine h{};
    h.cuda=true;
    h.major=8; h.minor=6; h.sms=48; h.free_bytes=2u<<30;
    for (bool queued : {false,true}) {
        goal.async=queued;
        const auto menu=enumerate(model,goal,h,true);
        check(!menu.candidates.empty());
        for (const auto& candidate:menu.candidates) {
            check(candidate.options.device==0 && !candidate.options.background);
            check(bool(candidate.slots)==queued);
        }
        auto& route=menu.candidates.front();
        Prepared engine(bytes,route,goal,0,expected);
        check(engine.diagnostics().contains("\"external_cuda_probes\":true"));
        for (unsigned r=0;r<2;++r) {
            std::array<float,4> x;
            fill_probe(x,r);
            check(measure(engine,route,goal,x,expected.subspan(4*r,4),false).seen==goal.samples);
        }
        auto bad=std::vector<float>(expected.begin(),expected.end());
        bad.back()+=1;
        rejects<std::runtime_error>([&]{ Prepared rejected(bytes,route,goal,0,std::span<const float>(bad)); });
    }

    // No visible device means fixed arrivals cannot qualify. Inspect the
    // actual public failure report and ensure even probe 2 affects the key.
    const char* visible=std::getenv("CUDA_VISIBLE_DEVICES");
    if (visible && *visible) return;
    goal.period_ns=1000000;
    goal.deadline_ns=1000000;
    auto key=[&](std::span<const float> probes) {
        try { (void)Session::prepare_cuda_checked(path,goal,digest,probes); }
        catch (const NotQualified& e) {
            const auto& report=e.explain();
            check(report.contains("\"external_cuda_probes\":true,\"reference_sha256\":\""));
            check(report.contains("\"selected\":null") && report.contains("\"candidates\":[]"));
            auto at=report.find("\"key\":\"");
            check(at!=std::string::npos);
            return report.substr(at+7,64);
        }
        throw std::runtime_error("missing rejection for unavailable CUDA device");
    };
    auto changed=std::vector<float>(expected.begin(),expected.end());
    changed.back()+=1;
    const auto previous=key(expected);
    check(previous!=key(changed));
    goal.require_key=previous;
    goal.require_route="cuda-chain-q1";
    reject(goal,digest,changed);
}

void external_references() {
    auto name=(std::filesystem::temp_directory_path()/"axon-probes-XXXXXX").string();
    check(mkdtemp(name.data()));
    struct Scratch {
        std::filesystem::path root;
        ~Scratch() { std::error_code ec; std::filesystem::remove_all(root,ec); }
    } scratch{name};
    const auto path=scratch.root/"model.axir", other=scratch.root/"other.axir";
    const auto digest=write_relu(path,2,2);
    check(write_relu(other,1,4)!=digest);
    // ReLU of the two deterministic four-element preparation inputs.
    constexpr std::array<float,8> expected{0,0,24.f/64,0,0,0,37.f/64,0};
    checked_session(path,digest,expected);
    const Options o{.device=0,.replay=true,.expected_payload_sha256=digest};
    auto invalid=[&](Options options,std::span<const float> values) {
        rejects<std::invalid_argument>([&]{ (void)Engine::load_cuda_checked(path,options,values); });
    };
    invalid({.expected_payload_sha256=digest},expected);
    invalid({.device=0},expected);
    invalid({.device=0,.expected_payload_sha256=std::string(64,'0')},expected);
    invalid(o,{});
    invalid(o,std::span(expected).first(7));
    invalid(o,std::array<float,9>{});
    for (auto v : {std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity()}) {
        auto bad=expected;
        bad.back()=v;
        invalid(o,bad);
    }
    rejects<std::invalid_argument>([&]{ (void)Engine::load_cuda_checked(other,o,expected); });
    rejects<std::runtime_error>([&]{
        (void)Engine::load_cuda_checked(scratch.root/"missing.axir",o,expected);
    });
    auto limited=o;
    limited.pool=std::make_shared<ResourcePool>(0,1,o.device_bytes,o.pinned_bytes);
    for (int i : {2,6}) {
        auto bad=expected;
        bad[i]+=1;
        rejects<std::runtime_error>([&]{ (void)Engine::load_cuda_checked(path,limited,bad); });
        check(limited.pool->usage().instance_credits==0);
    }
    auto reference=expected;
    auto engine=Engine::load_cuda_checked(path,limited,reference);
    reference.fill(-1);
    check(engine.input()==Shape{2,2} && engine.output()==engine.input());
    const auto diag=engine.diagnostics();
    check(diag.contains(digest) && diag.contains("\"external_cuda_probes\":true"));
    check(diag.contains("\"parity_probes\":2,") && diag.contains("\"replay_calls\":1,"));
    std::array<float,4> y{};
    engine.run(std::array<float,4>{1,-2,-3,4},y);
    check(y==std::array<float,4>{1,0,0,4});
    check(Engine::load(path,o).diagnostics().contains("\"external_cuda_probes\":false"));
}

void linear_workspace() {
    // The mock Lt selection for width 2 requires no scratch. Keep the
    // reservation if a later plain product or a width-3 Lt plan needs it.
    for (bool mixed : {false,true}) {
        const std::size_t n=mixed ? 2 : 3;
        Model m;
        m.shapes={{1,2},{n,2},{1,n},{1,n},{1,n}};
        m.weights={std::vector<float>(2*n,1),std::vector<float>(n,2)};
        m.nodes={{AXON_OP_BATCH_MATMUL_T,1,0,1,none,1e-5,1},
                 {AXON_OP_ADD_BIAS,1,3,2,none,1e-5,1}};
        if (mixed) {
            m.shapes.push_back({1,2});
            m.nodes.push_back({AXON_OP_BATCH_MATMUL,1,4,1,none,1e-5,1});
        }
        const Options o{.device=0,.flags=fuse_linear_bias,.require_linear_bias=true};
        const auto plan=make_cuda(m,o);
        std::vector<float> x{1,3},y(n);
        plan->run(x,y);
        check(y==std::vector<float>(n,mixed ? 12.f : 6.f));
        check(plan->diagnostics().contains("\"shared_blas_bytes\":4194304,"));
    }
}
#endif

void packed() {
    Model m;
    m.shapes={{3,3},{3,1},{2,3},{1,3},{12,3},{12,3},{12,3},{12,3},
              {12,3},{6,6},{6,5},{4,5},{2,10},{1,10}};
    m.weights={{1,2,3},{1,2,3,10,20,30},{1,0,-1}};
    m.nodes={{AXON_OP_REPEAT_ROWS,4,0,none,none,1e-5,1},
             {AXON_OP_BROADCAST_MUL,2,4,1,none,1e-5,1},
             {AXON_OP_BROADCAST_ADD,3,5,2,none,1e-5,1},
             {AXON_OP_WHERE_COLS,1,6,4,3,1e-5,1},
             {AXON_OP_SWAP_GROUPS,3,7,none,none,1e-5,1},
             {AXON_OP_BATCH_TRANSPOSE,2,8,none,none,1e-5,1},
             {AXON_OP_SLICE_COLS,5,9,none,none,1e-5,1},
             {AXON_OP_SLICE_ROWS,4,10,none,none,1e-5,1},
             {AXON_OP_RESHAPE,10,11,none,none,1e-5,1},
             {AXON_OP_GROUP_SUM,2,12,none,none,1e-5,1}};
    auto plan=make_cuda(m,{.device=0,.replay=true});
    // Tabulated dense reference after [3,4,3] -> [4,3,3], [2,6,3]
    // -> [2,3,6], cropping rows [1,5) and columns [1,6), then summing.
    const std::array<float,10> expected[]{{7,30,17,13,33,50,26,11,62,44},
                                           {9,34,20,15,37,54,29,13,66,47},
                                           {11,38,23,17,41,58,32,15,70,50}};
    std::array<float,9> x{};
    std::array<float,10> y{};
    for (int t=0; t<3; ++t) {
        for (int i=0; i<9; ++i) x[i]=float(i+t+1);
        plan->run(x,y);
        check(y==expected[t]);
    }
    const auto diag=plan->diagnostics();
    check(diag.contains("\"replay_calls\":2,") && diag.contains("\"shared_blas_bytes\":0,"));
    check(diag.contains("\"swap_groups\",\"batch_transpose\""));
    m.nodes[6].scale=2; // [2,7) exceeds the input width of 6.
    try {
        (void)make_cuda(m,{.device=0});
        check(false);
    } catch (const axon::NumericError& e) { check(e.status==AXON_BAD_LAYOUT); }
}

void reshape_lifetimes() {
    const Shape s{2,3}, t{3,2};
    const Options views{.device=0,.replay=true,.flags=packed_views};
    Model m;
    m.shapes={s,s,t,s,s,s,s,t};
    // The ReLU storage has two readers. Its second reader is reached
    // through two views, after a product could have recycled the slot.
    m.nodes={{AXON_OP_RELU,1,0,none,none,1e-5,1},
             {AXON_OP_RESHAPE,2,1,none,none,1e-5,1},
             {AXON_OP_RESHAPE,3,2,none,none,1e-5,1},
             {AXON_OP_MUL,1,1,0,none,1e-5,1},
             {AXON_OP_MUL,1,4,4,none,1e-5,1},
             {AXON_OP_ADD,1,3,5,none,1e-5,1},
             {AXON_OP_RESHAPE,2,6,none,none,1e-5,1}};
    auto plan=make_cuda(m,views);
    auto baseline=make_cuda(m,{.device=0});
    std::array<float,6> x{-3,2,4,0,-2,1},y{},z{};
    for (int pass=0; pass<3; ++pass) {
        baseline->run(x,z);
        plan->run(x,y);
        check(y==z);
        for (std::size_t i=0; i<x.size(); ++i) {
            const float v=std::max(0.f,x[i]);
            check(y[i]==v+v*v*v*v);
            x[i]+=1;
        }
    }
    const auto diag=plan->diagnostics();
    check(diag.contains("\"reshape_views\":2,") && diag.contains("\"operators\":5,"));
    check(diag.contains("\"replay_calls\":2,") && diag.contains("\"reshape\"]"));
    check(baseline->diagnostics().contains("\"reshape_views\":0,"));

    // An external view requires no arena, even with a materialized result.
    Model pair;
    pair.shapes={s,t,s};
    pair.nodes={{AXON_OP_RESHAPE,2,0,none,none,1e-5,1},
                {AXON_OP_RESHAPE,3,1,none,none,1e-5,1}};
    auto copy=make_cuda(pair,views);
    copy->run(x,y);
    check(x==y && copy->arena_bytes()==0);
    check(copy->diagnostics().contains("\"operator_kernels\":[\"reshape\"]"));
    check(make_cuda(pair,{.device=0})->arena_bytes()==x.size()*sizeof(float));
    pair.nodes[0].batches=4;
    try {
        (void)make_cuda(pair,views);
        check(false);
    } catch (const axon::NumericError& e) { check(e.status==AXON_BAD_LAYOUT); }

    // Folding extends the RHS lifetime to the GEMM. Propagate this extension
    // through the view before the elementwise product takes a scratch slot.
    Model product;
    product.shapes={s,s,t,s,t,t,{3,3}};
    product.nodes={{AXON_OP_RELU,1,0,none,none,1e-5,1},
                   {AXON_OP_RESHAPE,2,1,none,none,1e-5,1},
                   {AXON_OP_TRANSPOSE,1,2,none,none,1e-5,1},
                   {AXON_OP_RESHAPE,2,0,none,none,1e-5,1},
                   {AXON_OP_MUL,1,4,4,none,1e-5,1},
                   {AXON_OP_BATCH_MATMUL,1,5,3,none,1e-5,1}};
    auto folded=make_cuda(product,{.device=0,.flags=packed_views | fold_transpose});
    std::array<float,9> result{};
    folded->run(x,result);
    check(folded->diagnostics().contains("\"removed_transposes\":1,"));
    for (int i=0; i<3; ++i)
        for (int j=0; j<3; ++j) {
            float value=0;
            for (int k=0; k<2; ++k)
                value+=x[2*i+k]*x[2*i+k]*std::max(0.f,x[2*j+k]);
            check(result[3*i+j]==value);
        }
}

void batched() {
    for (unsigned op : {AXON_OP_BATCH_MATMUL,AXON_OP_BATCH_MATMUL_T}) {
        Model m;
        m.shapes={{4,2},{4,2},{4,2}};
        m.weights={{1,2,3,4,5,6,7,8}};
        m.nodes={{op,2,0,1,none,1e-5,1}};
        const auto plan=make_cuda(m,{.device=0});
        std::vector<float> x{1,0,0,1,2,0,0,2},y(8);
        plan->run(x,y);
        check(y==(op==AXON_OP_BATCH_MATMUL ? std::vector<float>{1,2,3,4,10,12,14,16}
                                           : std::vector<float>{1,3,2,4,10,14,12,16}));
    }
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

#ifdef AXON_INFERENCE_MOCK
void array_comparison() {
    axon::RuntimeOptions opts;
    opts.numeric_only=true;
    opts.expected_calls=100;
    opts.profile=axon::Profile::latency;
    auto ctx=axon::Runtime::start(opts).arrays();
    std::array<float,5> x{1,2,999,3,4};
    const std::array<float,4> identity{1,0,0,1};
    std::array<float,4> y{-1,-1,-1,-1};
    auto a=ctx.borrow({x.data(),sizeof(x),2,2,3,32,0,-1,0});
    auto b=ctx.constant(ctx.borrow_host(identity,2));
    auto out=ctx.borrow_host(y,2);
    auto op=axon::numeric_options(AXON_NUMERIC_MATMUL,32,2);
    op.m=op.k=2;
    auto p=ctx.prepare_tuned(op,a,b,out,false,0,3);
    auto diag=p.diagnostics();
    check(diag.contains("measured_comparison") && diag.contains("synthetic_host_fp64_sum"));
    check(diag.contains("\"calibration_statistic\":\"maximum\""));
    check(field(diag,"calibration_rounds")==3 && field(diag,"validation_rounds")==3);
    check(field(diag,"validation_ns")<=field(diag,"calibration_ns"));
    // Each window runs four pairs and uploads a fresh constant only once.
    const auto traffic=ctx.diagnostics();
    check(field(traffic,"h2d_bytes")==10*sizeof(y) && field(traffic,"d2h_bytes")==8*sizeof(y));
    auto cached=ctx.prepare_tuned(op,a,b,out,false,0,3);
    check(cached.calibration_reused() && cached.diagnostics().contains("cached_comparison"));
    check(field(cached.diagnostics(),"validation_ns")==0);
    check(field(ctx.diagnostics(),"h2d_bytes")==10*sizeof(y) && field(ctx.diagnostics(),"d2h_bytes")==8*sizeof(y));
    check(out.generation()==0 && y[0]==-1 && x[2]==999);
    cached.execute(a,b,out);
    check(y==std::array<float,4>{1,2,3,4});
}
#endif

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

void pinned_chain() {
    axon::RuntimeOptions o;
    o.numeric_only=true;
    o.calibration_budget_bytes=0;
    axon::Runtime rt(o);
    rt.initialize();
    auto ctx=rt.arrays({.device=0});
    auto x=ctx.empty_host<float>(2,4,true), y=ctx.empty_host<float>(2,4,true);
    auto dx=ctx.empty({nullptr,0,2,4,4,32,0,0,1}), dy=ctx.empty(dx.descriptor());
    const axon::Array inputs[]{dx};
    const axon::OperatorNode nodes[]{{AXON_OP_RELU,1,0,none,none,1e-5,1}};
    auto chain=ctx.prepare_operators(nodes,inputs,dy,true);
    auto final=ctx.empty(dx.descriptor());
    auto next=ctx.prepare_operators(nodes,std::span(&dy,1),final,true);
    auto reject=[&](int error, auto&& run) {
        try { run(); check(false); }
        catch (const axon::NumericError& e) { check(e.status==error); }
    };
    reject(AXON_BAD_LAYOUT,[&]{ chain.run_pinned(x,y); });
    reject(AXON_BAD_LAYOUT,[&]{ next.run_to_pinned(y); });
    int status;
    auto fill=[&](axon::Array& a,float base) {
        auto write=a.try_write(status);
        check(bool(write));
        for (int j=0;j<8;++j) static_cast<float*>(write.data())[j]=base+j;
        write.commit();
    };
    auto verify=[&](const axon::Array& a,float base) {
        auto read=a.try_read(status);
        check(bool(read));
        const auto* data=reinterpret_cast<const float*>(read.bytes().data());
        for (int j=0;j<8;++j) check(data[j]==std::max(0.f,base+j));
    };
    fill(x,-3);
    auto page=ctx.empty_host<float>(2,4);
    auto wrong=ctx.empty_host<float>(1,8,true);
    auto foreign=rt.arrays({.device=0}).empty_host<float>(2,4,true);
    reject(AXON_BAD_LAYOUT,[&]{ chain.run_pinned(x,page); });
    reject(AXON_BAD_LAYOUT,[&]{ chain.run_pinned(x,wrong); });
    reject(AXON_BAD_LAYOUT,[&]{ chain.run_pinned(x,foreign); });
    reject(AXON_ALIAS,[&]{ chain.run_pinned(x,x); });
    reject(AXON_NUMERIC_UNAVAILABLE,[&]{ chain.run_pinned(x,y,true); });
    check(!dx.generation() && !dy.generation() && !y.generation());
    chain.run_pinned(x,y);
    verify(y,-3);
    check(dx.generation()==1 && dy.generation()==1 && y.generation()==1);
    {
        auto hold=y.try_read();
        reject(AXON_NUMERIC_BUSY,[&]{ chain.run_pinned(x,y,true); });
        check(y.generation()==1 && dy.generation()==1);
    }
    {
        auto hold=dx.try_read();
        reject(AXON_NUMERIC_BUSY,[&]{ chain.run_pinned(x,y,true); });
    }
    // Change both pinned endpoints during capture and subsequent replay.
    auto alternate=ctx.empty_host<float>(2,4,true);
    fill(alternate,10.f);
    chain.run_pinned(alternate,x,true);
    verify(x,10.f);
    verify(y,-3);
    fill(x,-6.f);
    chain.run_pinned(x,y,true);
    verify(y,-6.f);
    chain.execute_replay();
    check(dx.generation()==3 && dy.generation()==4 && y.generation()==2);
    check(field(chain.diagnostics(),"pinned_exchanges")==3);
    check(field(ctx.diagnostics(),"h2d_bytes")==96 && field(ctx.diagnostics(),"d2h_bytes")==96);
    auto keep=ctx.empty_host<float>(2,4,true);
    ctx.to_host(dy,keep);
    verify(keep,-6.f);
    for (int pass=0;pass<2;++pass) {
        fill(x,-4.f+pass);
        chain.run_from_pinned(x,true);
        next.run_to_pinned(y,pass!=0);
        verify(y,-4.f+pass);
    }
    check(field(ctx.diagnostics(),"h2d_bytes")==160 && field(ctx.diagnostics(),"d2h_bytes")==192);
#ifdef AXON_INFERENCE_MOCK
    for (unsigned fault:{1,2}) {
        axon::detail::exchange_fault=fault;
        const auto gen=y.generation();
        bool failed=false;
        try { chain.run_pinned(x,y); }
        catch (const std::runtime_error&) { failed=true; }
        check(failed && !axon::detail::exchange_fault && y.generation()==gen && !y.try_read());
        check(!dy.try_read() && !dx.try_read());
        if (fault==1) {
            chain.run_pinned(x,y);
            verify(y,-3.f);
        } else {
            check(!x.try_write(status) && !y.try_write(status) && !dy.try_write(status));
            check(x.try_host_view().empty() && !x.try_read());
            check(ctx.diagnostics().contains("\"mock_poisoned\":true"));
        }
    }
#endif
}

void whole_exchange_bindings() {
    axon::RuntimeOptions o;
    o.numeric_only=true;
    o.calibration_budget_bytes=0;
    axon::Runtime rt(o);
    rt.initialize();
    auto ctx=rt.arrays({.device=0});
    auto x=ctx.empty_host<float>(2,4,true), y=ctx.empty_host<float>(2,4,true);
    auto dx=ctx.empty({nullptr,0,2,4,4,32,0,0,1}), dy=ctx.empty(dx.descriptor());
    auto w=ctx.device_zeros(dx.descriptor());
    auto make_plan=[&](const axon::Array& a,const axon::Array& b) {
        const axon::Array args[]{a,b};
        const axon::OperatorNode nodes[]{{AXON_OP_ADD,1,0,1,none,1e-5,1}};
        return ctx.prepare_operators(nodes,args,dy);
    };
    auto pair=make_plan(dx,w);
    auto reject=[&](auto&& run) {
        const auto written=y.generation(), computed=dy.generation();
        try { run(); check(false); }
        catch (const axon::NumericError& e) { check(e.status==AXON_BAD_LAYOUT); }
        check(y.generation()==written && dy.generation()==computed);
    };
    std::array<float,8> data{1,2,3,4,5,6,7,8};
    auto host=ctx.borrow_host(data,4);
    auto partial=[&](axon::Array& array) {
        auto row=array.rows(0,1);
        ctx.copy(host.rows(0,1),row);
        check(array.generation()>0);
    };
    partial(x);
    reject([&]{ pair.run_pinned(x,y); });
    ctx.copy(host,x);
    pair.run_pinned(x,y);
    partial(x); // even the latest generation of an initialized parent is partial
    reject([&]{ pair.run_pinned(x,y); });
    ctx.copy(host,x);
    partial(dx);
    reject([&]{ pair.run_to_pinned(y); });
    pair.run_pinned(x,y); // whole upload repairs the first binding
    partial(w);
    reject([&]{ pair.run_pinned(x,y); });
    ctx.copy(host,w);
    pair.run_to_pinned(y);
    // A sibling slice shares the write count, but has never been written.
    auto shared=ctx.empty_host<float>(4,4,true);
    auto first=shared.rows(0,2), last=shared.rows(2,2);
    ctx.copy(host,first);
    check(last.generation()==1);
    reject([&]{ pair.run_pinned(last,y); });
    reject([&]{ pair.run_pinned(x,last); });
    auto large=ctx.device_zeros({nullptr,0,4,4,4,32,0,0,1});
    auto fragment=make_plan(dx,large.rows(2,2));
    reject([&]{ fragment.run_pinned(x,y); });
    // A borrowed handle can describe exactly the same valid device range.
    // It has no allocation owned by this chain's CUDA engine.
    auto borrowed=ctx.borrow(w.descriptor());
    ctx.copy(host,borrowed);
    auto external=make_plan(dx,borrowed);
    reject([&]{ external.run_pinned(x,y); });
    external.execute(); // ordinary resident callers keep their previous API
}

// Exercise the actual benchmark wiring with an ordinary device sigmoid in
// place of TensorRT. Works on the CPU driver mock and opt-in CUDA runner.
void resident_pipeline() {
    struct Slot {
        axon::ArrayContext ctx;
        axon::Array x,y;
        axon::OperatorChain plan;
        auto arrays() const { return ctx; }
        auto input() const { return x; }
        auto output() const { return y; }
        void run() { plan.execute(); }
        void run_pinned(const axon::Array& in,axon::Array& out) { plan.run_pinned(in,out); }
    };
    axon::RuntimeOptions o;
    o.numeric_only=true;
    o.calibration_budget_bytes=0;
    axon::Runtime rt(o);
    rt.initialize();
    auto ctx=rt.arrays({.device=0});
    auto x=ctx.empty({nullptr,0,1,8,8,32,0,0,1}),y=ctx.empty(x.descriptor());
    const axon::OperatorNode nodes[]{{AXON_OP_SIGMOID,1,0,none,none,1e-5,1}};
    Slot slot{ctx,x,y,ctx.prepare_operators(nodes,std::span(&x,1),y)};
    axon::bench::ResidentPipeline pipeline(slot);
    auto raw=ctx.empty_host<float>(1,8,true),out=ctx.empty_host<float>(1,8,true);
    for (unsigned i=0;i<6;++i) {
        int status;
        auto write=raw.try_write(status);
        check(bool(write));
        for (int j=0;j<8;++j) static_cast<float*>(write.data())[j]=(j-5+int(i))*.5f;
        write.commit();
        if (i%2) pipeline.resident(raw,out);
        else pipeline.staged(raw,out);
        auto view=out.try_read();
        check(bool(view) && out.generation()==i+1);
        const auto* values=reinterpret_cast<const float*>(view.bytes().data());
        for (int j=0;j<8;++j) {
            const double v=std::max(0,j-5+int(i))*.5;
            check(std::abs(values[j]-std::tanh(1/(1+std::exp(-v))))<1e-5);
        }
    }
    check(field(ctx.diagnostics(),"h2d_bytes")==384 && field(ctx.diagnostics(),"d2h_bytes")==384);
}

void linear_relu() {
    Model m;
    m.shapes={{2,2},{2,2},{1,2},{2,2},{2,2},{2,2}};
    m.weights={{2,1,3,4},{-1,2}};
    m.nodes={{AXON_OP_BATCH_MATMUL_T,1,0,1,none,1e-5,1},
             {AXON_OP_ADD_BIAS,1,3,2,none,1e-5,1},
             {AXON_OP_RELU,1,4,none,none,1e-5,1}};
    const Options options{.device=0,.replay=true,.flags=fuse_linear_bias|fuse_mlp,
                          .require_linear_bias=true,.single_wait=true};
    std::unique_ptr<Backend> fused;
    try { fused=make_cuda(m,options); }
    catch (const axon::NumericError& e) {
#ifdef AXON_INFERENCE_MOCK
        throw;
#else
        check(e.status==AXON_NUMERIC_UNAVAILABLE);
        std::cout<<"ReLU+bias epilogue unavailable, checked explicit rejection\n";
#endif
    }
    if (fused) {
        check(fused->arena_bytes()==0);
        check(fused->diagnostics().contains(R"("operator_kernels":["cublaslt_relu_bias"])"));
        std::array<float,4> x{3,-1,-2,1},y{};
        for (int p=0;p<4;++p) {
            x[0]-=1;
            fused->run(x,y);
            for (int i:{0,2}) {
                check(y[i]==std::max(0.f,2*x[i]+x[i+1]-1));
                check(y[i+1]==std::max(0.f,3*x[i]+4*x[i+1]+2));
            }
        }
    }
    // A one-column product cannot use the Lt epilogue. A separately
    // lowered bias + ReLU must not satisfy this compound request.
    m.shapes={{2,2},{1,2},{1,1},{2,1},{2,1},{2,1}};
    m.weights={{2,1},{-1}};
    try { (void)make_cuda(m,options); check(false); }
    catch (const axon::NumericError& e) { check(e.status==AXON_NUMERIC_UNAVAILABLE); }
}

void mlp_fusions() {
    constexpr Shape s{5,64}; // last CTA has just one live warp
    Model m;
    m.shapes={s,{1,64},{1,64},{1,64},s,s,s,s};
    m.weights.assign(3,std::vector<float>(64));
    for (unsigned j=0;j<64;++j) {
        m.weights[0][j]=float(int(j%5)-2)*.25f;
        m.weights[1][j]=1.125f+.25f*float(j%4);
        m.weights[2][j]=-.25f*float(j%7);
    }
    m.nodes={{AXON_OP_ADD_BIAS,1,0,1,none,1e-5,1},
             {AXON_OP_RELU,1,4,none,none,1e-5,1},
             {AXON_OP_ADD,1,0,5,none,1e-5,1},
             {AXON_OP_LAYER_NORM,1,6,2,3,1e-5,1}};
    auto control=make_cuda(m,{.device=0});
    for (bool replay : {false,true}) {
        auto fused=make_cuda(m,{.device=0,.replay=replay,.flags=fuse_mlp|compact_pointwise,.single_wait=true});
        check(fused->arena_bytes()==s.size()*sizeof(float));
        check(fused->diagnostics().contains(R"("bias_relu","residual_norm64")"));
        std::vector<float> x(s.size()),y(s.size()),z(s.size());
        for (int pass=0;pass<4;++pass) {
            for (unsigned i=0;i<s.size();++i) x[i]=float(int((i*31+pass)%53)-26)*.12345f;
            if (pass==1) std::fill_n(x.begin(),64,0x1p+90f);
            if (pass==2) std::fill_n(x.begin(),64,-0.f);
            control->run(x,y);
            fused->run(x,z);
            for (unsigned i=0;i<s.size();++i)
                check(std::abs(y[i]-z[i])<=1e-5f+1e-4f*std::abs(y[i]));
        }
        check(field(fused->diagnostics(),"replay_calls")==unsigned(replay ? 3 : 0));
    }
    // A single-row residual can be used as both the value and gamma.
    // Fusing that add would remove a still-live operand.
    Model alias;
    alias.shapes.assign(3,{1,64});
    alias.nodes={{AXON_OP_ADD,1,0,0,none,1e-5,1},{AXON_OP_LAYER_NORM,1,1,1,none,1e-5,1}};
    bool rejected=false;
    try { (void)make_cuda(alias,{.device=0,.flags=fuse_mlp}); }
    catch (const std::runtime_error&) { rejected=true; }
    check(rejected);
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
#include "inference_specialized.inc"
} // namespace

int main(int argc, char** argv) try {
#ifndef AXON_INFERENCE_MOCK
    const auto* enabled=std::getenv("AXON_TEST_CUDA");
    if (!enabled || std::string_view(enabled)!="1") return 77;
#endif
    check(argc==1 || (argc==2 && std::string_view(argv[1])=="--specialized-only"));
    specialized_rows_test();
#ifdef AXON_INFERENCE_MOCK
    specialized_contracts();
#endif
    if (argc==2) return 0;
    pointwise(0);
    pointwise(compact_pointwise);
    pointwise(compact_pointwise,true);
    pinned_chain();
    whole_exchange_bindings();
    resident_pipeline();
    linear_relu();
    mlp_fusions();
    compact_rows();
    linear();
#ifdef AXON_INFERENCE_MOCK
    array_comparison();
    external_references();
    linear_workspace();
#endif
    packed();
    reshape_lifetimes();
    batched();
    product();
    strict_replay();
    shared_lanes(0);
    shared_lanes(2);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
