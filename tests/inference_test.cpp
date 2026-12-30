// Standalone consumer. The same source also builds against the relocated SDK.
#include <axon/inference.hpp>
#include <axon/hardware.hpp>
#include <axon/array.h>
#include <openssl/sha.h>
#if !defined(__SANITIZE_THREAD__) && !defined(__SANITIZE_ADDRESS__)
#include "periodic_allocations.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <source_location>
#include <stdexcept>
#include <vector>

namespace {
using namespace axon::inference;
using Bytes=std::vector<std::byte>;
using Floats=std::vector<float>;
constexpr auto none=UINT64_MAX;
void require(bool ok, std::source_location line=std::source_location::current()) {
    if (!ok) throw std::runtime_error("inference test line "+std::to_string(line.line()));
}
void rejects(auto f) {
    try { f(); }
    catch (const std::invalid_argument&) { return; }
    catch (const std::length_error&) { return; }
    throw std::runtime_error("expected validation failure");
}

void put(Bytes& bytes, std::size_t offset, auto value) {
    require(offset+sizeof(value)<=bytes.size());
    std::memcpy(bytes.data()+offset,&value,sizeof(value));
}
void sign(Bytes& bytes) {
    require(SHA256(reinterpret_cast<unsigned char*>(bytes.data()+64),bytes.size()-64,
                   reinterpret_cast<unsigned char*>(bytes.data()+32)));
}
Bytes fixture(std::vector<Shape> shapes, std::vector<axon_operator_node> nodes, Floats weights={}) {
    const auto count=shapes.size()-nodes.size()-1;
    Bytes data(64+shapes.size()*12+nodes.size()*48+weights.size()*4);
    std::memcpy(data.data(),"AXONIR1",8);
    put(data,8,1u);
    put(data,12,32u);
    put(data,16,std::uint32_t(count));
    put(data,20,std::uint32_t(nodes.size()));
    put(data,24,std::uint64_t(weights.size()*4));
    std::size_t off=64;
    auto add=[&](auto x){ put(data,off,x); off+=sizeof(x); };
    for (auto [r,c] : shapes) { add(std::uint32_t(r)); add(std::uint32_t(c)); add(std::uint32_t(c)); }
    for (const auto& n : nodes) {
        add(n.op); add(n.batches); add(n.a); add(n.b); add(n.c); add(n.epsilon); add(n.scale);
    }
    for (float x : weights) add(x);
    sign(data);
    return data;
}
axon_operator_node op(unsigned code, std::uint64_t a, std::uint64_t b=none, std::uint64_t c=none,
                      unsigned batches=1, double scale=1) {
    return {code,batches,a,b,c,1e-5,scale};
}

void malformed() {
    auto data=fixture({{2,3},{1,3},{2,3}}, {op(AXON_OP_ADD_BIAS,0,1)}, {1,2,3});
    for (std::size_t n=0; n<data.size(); ++n)
        rejects([&]{ (void)Engine::from_bytes(std::span(data).first(n)); });
    auto invalid=[&](auto mutate, bool resign=true) {
        auto copy=data;
        mutate(copy);
        if (resign) sign(copy);
        rejects([&]{ (void)Engine::from_bytes(copy); });
    };
    invalid([](auto& d){ d.back()^=std::byte{1}; },false);
    invalid([](auto& d){ d.push_back(std::byte{}); });
    for (auto at : {0,8,12,16,20,24,64,68,72,76,80,88,92,96,100,104,108,116})
        invalid([&](auto& d){ put(d,at,UINT32_MAX); });
    invalid([](auto& d){ put(d,100,19u); }); // invalid attention
    invalid([](auto& d){ put(d,108,std::uint64_t(2)); }); // self edge
    invalid([](auto& d){ put(d,124,std::uint64_t(1)); });
    invalid([](auto& d){ put(d,132,std::numeric_limits<double>::quiet_NaN()); });
    invalid([](auto& d){ put(d,140,2.0); });
    invalid([](auto& d){ put(d,148,std::numeric_limits<float>::infinity()); });
    invalid([](auto& d){ put(d,64,0u); });
    invalid([](auto& d){ put(d,100,unsigned(AXON_OP_SOFTMAX)); }); // extra b
    invalid([](auto& d){ put(d,100,unsigned(AXON_OP_BATCH_MATMUL)); });
    rejects([&]{ (void)Engine::from_bytes(data,{.device=-2}); });
    rejects([&]{ (void)Engine::from_bytes(data,{.replay=true}); });
    rejects([&]{ (void)Engine::from_bytes(data,{.tune=true}); });
    rejects([&]{ (void)Engine::from_bytes(fixture({{1,3},{1,3},{1,3}},
        {op(AXON_OP_RELU,0),op(AXON_OP_RELU,0)})); });
}

void packed() {
    // Reshape, slice and repeat must respect the original matrix order.
    auto data=fixture({{4,2},{2,4},{2,2},{4,2},{4,2},{4,2},{2,2},{1,2}},
        {op(AXON_OP_RESHAPE,0,none,none,4),op(AXON_OP_SLICE_COLS,1,none,none,2,1),
         op(AXON_OP_REPEAT_ROWS,2,none,none,2),op(AXON_OP_BATCH_TRANSPOSE,3,none,none,2),
         op(AXON_OP_SWAP_GROUPS,4,none,none,2),op(AXON_OP_SLICE_ROWS,5,none,none,2,1),
         op(AXON_OP_GROUP_SUM,6,none,none,2)});
    auto engine=Engine::from_bytes(data);
    auto y=engine.make_output();
    require(y.size()==2);
    engine.run(Floats{1,2,3,4,5,6,7,8},y);
    require(y==Floats{5,13});
    auto sum=Engine::from_bytes(fixture({{3,2},{1,2}},{op(AXON_OP_GROUP_SUM,0,none,none,3)}));
    sum.run(Floats{16777216,1,1,2,-16777216,3},y);
    require(y==Floats{1,6});

    // Hold the product live until WHERE. Each pair of rows shares an RHS
    // and the pattern repeats after two such pairs.
    auto select=Engine::from_bytes(fixture({{8,2},{2,1},{2,2},{1,2},{8,2},{8,2},{8,2}},
        {op(AXON_OP_BROADCAST_MUL,0,1,none,2),op(AXON_OP_BROADCAST_ADD,4,2,none,2),
         op(AXON_OP_WHERE_COLS,5,4,3)}, {2,3,4,5,6,7,0,-1}));
    y.resize(16);
    select.run(Floats(16,1),y);
    require(y==Floats{2,7,2,7,3,10,3,10,2,7,2,7,3,10,3,10});

    auto invalid=[](axon_operator_node node, Shape result) {
        rejects([&]{ (void)Engine::from_bytes(fixture({{6,4},result},{node})); });
    };
    for (double offset : {-1.,.5,3.,std::numeric_limits<double>::quiet_NaN(),
                          std::numeric_limits<double>::infinity()}) {
        invalid(op(AXON_OP_SLICE_COLS,0,none,none,2,offset),{6,2});
        invalid(op(AXON_OP_SLICE_ROWS,0,none,none,4,offset),{4,4});
    }
    for (auto code : {AXON_OP_BATCH_TRANSPOSE,AXON_OP_SWAP_GROUPS,AXON_OP_GROUP_SUM}) {
        invalid(op(code,0,none,none,0),{6,4});
        invalid(op(code,0,none,none,4),{6,4});
    }
    invalid(op(AXON_OP_RESHAPE,0,none,none,5),{4,5});
    invalid(op(AXON_OP_RESHAPE,0,none,none,6),{6,4});
    invalid(op(AXON_OP_REPEAT_ROWS,0,none,none,UINT32_MAX),{6,4});
    invalid(op(AXON_OP_BROADCAST_ADD,0,0,none,2),{6,4});
    invalid(op(AXON_OP_WHERE_COLS,0,0,0),{6,4});
    invalid(op(AXON_OP_BATCH_MATMUL_T,0,0,none,0),{6,4});
    invalid(op(AXON_OP_BATCH_MATMUL_T,0,0,none,4),{6,4});
    invalid(op(AXON_OP_BATCH_MATMUL,0,0,none,2),{6,4});
}

void batched_products() {
    const Shape s{4,2};
    const Floats x{1,2,3,4,1,1,1,-1};
    Floats y(8);
    // A single unbatched GraphPlan would mix the two independent products.
    auto cubes=Engine::from_bytes(fixture({s,s,s},
        {op(AXON_OP_BATCH_MATMUL,0,0,none,2),op(AXON_OP_BATCH_MATMUL,1,0,none,2)}));
    cubes.run(x,y);
    require(y==Floats{37,54,81,118,2,2,2,-2});
    auto self=fixture({s,s},{op(AXON_OP_BATCH_MATMUL_T,0,0,none,2)});
    auto gram=Engine::from_bytes(self,{.arena_limit=16});
    gram.run(x,y);
    require(y==Floats{5,11,11,25,2,0,0,2});
    rejects([&]{ (void)Engine::from_bytes(self,{.arena_limit=15}); });

    // One constant has two different logical transpose layouts.
    auto shared=Engine::from_bytes(fixture({s,s,{4,4},s,s},
        {op(AXON_OP_BATCH_MATMUL_T,0,1),op(AXON_OP_SLICE_COLS,2,none,none,2,0),
         op(AXON_OP_BATCH_MATMUL_T,3,1,none,2)}, {1,0,0,1,0,2,3,0}));
    shared.run(x,y);
    require(y==Floats{1,2,3,4,2,3,-2,3});

    // The whole output fits the CPU tile geometry, each panel needs its own RHS.
    Floats weights(48,1);
    std::fill_n(weights.begin()+16,16,-1.f);
    auto fast=Engine::from_bytes(fixture({{4,1},{2,16},{1,16},{4,16},{4,16},{4,16}},
        {op(AXON_OP_BATCH_MATMUL,0,1,none,2),op(AXON_OP_ADD_BIAS,3,2),op(AXON_OP_RELU,4)},
        weights),{.fuse_cpu=true});
    y.resize(64);
    fast.run(Floats{1,2,3,4},y);
    for (unsigned i=0; i<64; ++i) require(y[i]==(i<16 ? 2 : i<32 ? 3 : 0));
}

void resources() {
    auto data=fixture({{2,2},{2,2},{2,2}}, {op(AXON_OP_BATCH_MATMUL,0,1)}, {1,0,0,2});
    std::string digest;
    for (auto b : std::span(data).subspan(32,32)) {
        constexpr char digits[]="0123456789abcdef";
        auto v=std::to_integer<unsigned>(b);
        digest+=digits[v/16]; digest+=digits[v%16];
    }
    rejects([]{ ResourcePool pool(-1,0,0,0); });
    auto pool=std::make_shared<ResourcePool>(-1,1,0,0);
    auto opts=Options{.background=true,.pool=pool,.expected_payload_sha256=digest};
    auto changed=data;
    put(changed,changed.size()-4,3.0f);
    sign(changed);
    rejects([&]{ (void)Engine::from_bytes(changed,opts); });
    require(!pool->usage().instance_credits);
    auto no_capacity=[](auto load) {
        try { load(); }
        catch (const std::bad_alloc&) { return; }
        throw std::runtime_error("expected admission failure");
    };
    {
        auto a=Engine::from_bytes(data,opts);
        auto b=std::move(a);
        require(pool->usage().instance_credits==1 && !b.replay_requested());
        no_capacity([&]{ (void)Engine::from_bytes(data,opts); });
        Floats x{3,4,5,6}, y(4);
        rejects([&]{ b.background(x,x); });
        b.background(x,y);
        require(y==Floats{3,8,5,12});
        require(b.diagnostics().contains("\"pool_instance_credits\":1"));
    }
    require(!pool->usage().instance_credits);
    auto e=Engine::from_bytes(data,{.pool=pool});
    Floats x(4),y(4);
    rejects([&]{ e.background(x,y); });
    // Fail after reserving the device credits, before any provider call.
    auto gpu=std::make_shared<ResourcePool>(0,2,32768,4095);
    rejects([&]{ (void)Engine::from_bytes(data,{.pool=gpu}); });
    no_capacity([&]{ (void)Engine::from_bytes(data,{.device=0,.device_bytes=32768,.pinned_bytes=4096,
                                                      .latency_sms=2,.pool=gpu}); });
    auto u=gpu->usage();
    require(!u.instance_credits && !u.device_bytes && !u.pinned_bytes);
}

void lifetime() {
    // A residual stays live across three unrelated results. Dropping
    // that reader or recycling the current operand changes the answer.
    const Shape shape{2,3};
    auto data=fixture(std::vector<Shape>(6,shape),
        {op(AXON_OP_RELU,0),op(AXON_OP_ADD,1,0),op(AXON_OP_MUL,2,2),
         op(AXON_OP_ADD,3,0),op(AXON_OP_ADD,1,4)});
    auto engine=Engine::from_bytes(data);
    require(engine.input()==shape && engine.output()==shape);
    require(engine.arena_bytes()==3*shape.size()*sizeof(float));
    rejects([&]{ (void)Engine::from_bytes(data,{.arena_limit=engine.arena_bytes()-1}); });
    Floats input{-2,1,3,-4,2,3}, output(6,-1);
    rejects([&]{ engine.run(input,input); });
    Floats overlap(7);
    rejects([&]{ engine.run(std::span(overlap).first(6),std::span(overlap).last(6)); });
    rejects([&]{ engine.run(std::span(overlap).last(6),std::span(overlap).first(6)); });
    rejects([&]{ engine.run(std::span(input).first(5),output); });
    rejects([&]{ engine.run(input,overlap); });
    require(output==Floats(6,-1));
    for (int pass=0; pass<3; ++pass) {
        engine.run(input,output);
        for (std::size_t i=0; i<input.size(); ++i) {
            const float x=input[i], r=std::max(0.f,x);
            require(output[i]==r+(r+x)*(r+x)+x);
            input[i]-=2;
        }
    }
}

void reshape_views() {
    const Shape s{2,3}, t{3,2};
    const Floats x{-2,1,3,-4,2,3}, other{4,-5,7,-1,0,8};
    Floats y(s.size()), z(s.size());
    // Rebind the entire input chain each run, even after the parity probes.
    // The final reshape must write the caller's buffer on every invocation.
    auto chain=fixture({s,t,s,t},{op(AXON_OP_RESHAPE,0,none,none,2),
        op(AXON_OP_RESHAPE,1,none,none,3),op(AXON_OP_RESHAPE,2,none,none,2)});
    auto base=Engine::from_bytes(chain);
    auto fast=Engine::from_bytes(chain,{.fuse_cpu=true});
    require(base.diagnostics().contains("\"reshape_views\":0") && base.arena_bytes()==2*s.size()*sizeof(float));
    require(fast.diagnostics().contains("\"reshape_views\":2") && !fast.arena_bytes());
    require(fast.output()==t);
    fast.run(x,y);
    fast.run(other,z);
    require(y==x && z==other);
    rejects([&]{ fast.run(y,y); });

    // The folded bias + ReLU result feeds both a view chain and a direct
    // reader. Its storage must survive the later independent square.
    auto branch=fixture({s,{1,3},s,s,t,s,s,s,s,t},
        {op(AXON_OP_ADD_BIAS,0,1),op(AXON_OP_RELU,2),
         op(AXON_OP_RESHAPE,3,none,none,2),op(AXON_OP_RESHAPE,4,none,none,3),
         op(AXON_OP_MUL,3,0),op(AXON_OP_MUL,6,6),op(AXON_OP_ADD,5,7),
         op(AXON_OP_RESHAPE,8,none,none,2)}, {1,-2,3});
    auto ref=Engine::from_bytes(branch);
    auto fused=Engine::from_bytes(branch,{.fuse_cpu=true});
    require(fused.diagnostics().contains("\"reshape_views\":2"));
    require(fused.diagnostics().contains("\"fused_pairs\":1"));
    require(fused.arena_bytes()==3*s.size()*sizeof(float));
    for (auto in : {&x,&other}) {
        ref.run(*in,y);
        fused.run(*in,z);
        require(y==z);
    }

    // A view of a constant keeps its logical shape and the owned storage.
    auto bias=Engine::from_bytes(fixture({s,{3,1},{1,3},s},
        {op(AXON_OP_RESHAPE,1,none,none,3),op(AXON_OP_ADD_BIAS,0,2)},
        {1,-2,3}),{.fuse_cpu=true});
    bias.run(x,y);
    require(!bias.arena_bytes() && y==Floats({-1,-1,6,-3,0,6}));
}

void tiled() {
    const Shape shape{8,32};
    Floats weights(32*32+32), x(shape.size()), y(x.size()), z(x.size());
    for (std::size_t i=0; i<weights.size(); ++i) weights[i]=float(int(i*31%127)-63)/64;
    auto data=fixture({shape,{32,32},{1,32},shape,shape,shape,shape,shape},
        {op(AXON_OP_BATCH_MATMUL_T,0,1),op(AXON_OP_ADD_BIAS,3,2),op(AXON_OP_RELU,4),
         op(AXON_OP_BATCH_MATMUL,5,1),op(AXON_OP_ADD_BIAS,6,2)},weights);
    auto base=Engine::from_bytes(data);
    auto fused=Engine::from_bytes(data,{.fuse_cpu=true});
    for (int pass=0; pass<4; ++pass) {
        for (std::size_t i=0; i<x.size(); ++i) x[i]=float(int((i+pass)*23%47)-20)/32;
        base.run(x,y);
        fused.run(x,z);
        require(y==z);
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        require(fused.diagnostics().contains("\"tiled_linear\":2"));
        require(fused.arena_bytes()==shape.size()*sizeof(float));
    }
#endif
}

void row_blocks() {
    // Reuse both the input and a transposed constant at two different
    // instructions. A one-row tail exercises the original-weight vector path.
    constexpr Shape s{17,8};
    Floats w(8*8+8);
    for (std::size_t i=0;i<w.size();++i) w[i]=float(int(i%7)-3)/8;
    const auto data=fixture({s,{8,8},{1,8},s,s,s,s,s},
        {op(AXON_OP_BATCH_MATMUL_T,0,1),op(AXON_OP_ADD_BIAS,3,2),
         op(AXON_OP_BATCH_MATMUL_T,4,1),op(AXON_OP_ADD_BIAS,5,2),op(AXON_OP_ADD,6,0)},w);
    auto control=Engine::from_bytes(data);
    const auto threads=axon::hardware::detect().worker_limit()>1 ? 2u : 1u;
    Options options{.fuse_cpu=true,.cpu_tile_rows=4,.cpu_threads=threads};
    auto engine=Engine::from_bytes(data,options);
    require(engine.diagnostics().contains("\"tail_rows\":1"));
    require(engine.arena_bytes()<control.arena_bytes());
    Floats a(s.size()), b(a.size()), ref(a.size()), y(a.size());
    for (int call=0;call<64;++call) {
        auto& x=call%2 ? a : b;
        for (std::size_t i=0;i<x.size();++i) x[i]=float(int((i+call)%13)-6)/16;
        control.run(x,ref);
#if !defined(__SANITIZE_THREAD__) && !defined(__SANITIZE_ADDRESS__)
        const auto before=cpp_allocations.load();
#endif
        engine.run(x,y);
#if !defined(__SANITIZE_THREAD__) && !defined(__SANITIZE_ADDRESS__)
        require(cpp_allocations.load()==before);
#endif
        require(y==ref);
        rejects([&]{engine.run(x,x);});
    }
    // Whole-graph reference scratch is still required during preparation.
    options.arena_limit=control.arena_bytes()-1;
    rejects([&]{(void)Engine::from_bytes(data,options);});
    const auto single=fixture({{1,8},{8,8},{1,8},{1,8},{1,8}},
        {op(AXON_OP_BATCH_MATMUL_T,0,1),op(AXON_OP_ADD_BIAS,3,2)},w);
    auto vector=Engine::from_bytes(single,{.fuse_cpu=true});
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        require(vector.diagnostics().contains("\"vector_linear\":1"));
        require(vector.diagnostics().contains("\"packed_weight_bytes\":0"));
    }
#endif
}

void long_rows() {
    const Shape s{1,65536};
    auto softmax=Engine::from_bytes(fixture({s,s},{op(AXON_OP_SOFTMAX,0)}));
    Floats x(s.size(),-17.f), y(s.size());
    x[0]=0;
    softmax.run(x,y);
    require(std::abs(y[0]-1/(1+65535*std::exp(-17.)))<1e-6);
    auto mean=Engine::from_bytes(fixture({s,{1,1}},{op(AXON_OP_MEAN,0)}));
    std::ranges::fill(x,1.f);
    x[0]=16777216.f;
    mean.run(x,std::span(y).first(1));
    require(y[0]==float((16777216.+65535.)/65536.));
}

void prepared() {
    auto data=fixture({{2,2},{2,2},{1,2},{2,2},{2,2},{2,2},{2,2},{2,2}},
        {op(AXON_OP_BATCH_MATMUL_T,0,1),op(AXON_OP_ADD_BIAS,3,2),op(AXON_OP_RELU,4),
         op(AXON_OP_ADD,5,0),op(AXON_OP_LAYER_NORM,6)}, {1,2,3,4,5,-6});
    auto base=Engine::from_bytes(data);
    auto fast=Engine::from_bytes(data,{.fuse_cpu=true});
    auto tuned=Engine::from_bytes(data,{.fuse_cpu=true,.tune=true});
    require(fast.diagnostics().contains("\"fused_pairs\":2"));
    require(tuned.diagnostics().contains("\"pairs\":20"));
    std::ranges::fill(data,std::byte{}); // no reads from caller's model storage
    Floats a{1,3,-7,2}, b(4), c(4);
    for (int pass=0; pass<3; ++pass) {
        base.run(a,b);
        fast.run(a,c);
        require(b==c);
        tuned.run(a,c);
        require(b==c);
        for (unsigned i : {0,2}) {
            const float x=a[i]+std::max(0.f,a[i]+2*a[i+1]+5);
            const float y=a[i+1]+std::max(0.f,3*a[i]+4*a[i+1]-6);
            const float d=(x-y)/2;
            require(std::abs(b[i]-d/std::sqrt(d*d+1e-5f))<1e-6 && b[i]==-b[i+1]);
        }
        for (auto& x : a) x-=1;
    }
    auto dynamic=Engine::from_bytes(fixture({{2,2},{2,2}}, {op(AXON_OP_BATCH_MATMUL_T,0,0)}));
    dynamic.run(Floats{1,2,3,4},b);
    require(b==Floats({5,11,11,25}));
    auto graph=Engine::from_bytes(fixture(std::vector<Shape>(3,{2,2}),
        {op(AXON_OP_BATCH_MATMUL,0,0),op(AXON_OP_BATCH_MATMUL,1,0)}));
    graph.run(Floats{1,2,3,4},b);
    require(b==Floats({37,54,81,118}) && graph.diagnostics().contains("graph_plan"));
    auto attention=Engine::from_bytes(fixture(std::vector<Shape>(4,{2,2}),
        {op(19,0,1,2)}, {1,0,0,1,2,3,0,1}));
    attention.run(Floats(4),b);
    require(b==Floats({1,2,1,2}));
}
} // namespace
int main() {
    malformed();
    packed();
    batched_products();
    resources();
    lifetime();
    reshape_views();
    tiled();
    row_blocks();
    long_rows();
    prepared();
}
