// Check the optional kernels against independent, full host outputs,
// including boundary tiles, NaN masks, budget denial and replay.
#include <axon/array.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace axon;

void check(bool ok, std::source_location where=std::source_location::current()) {
    if (!ok) throw std::runtime_error("CUDA row check failed at line "+std::to_string(where.line()));
}

template<class T>
Array device_input(const ArrayContext& ctx, std::vector<T>& x, std::size_t width) {
    return ctx.constant(ctx.borrow({x.data(),x.size()*sizeof(T),x.size()/width,width,width,
                                    8*sizeof(T),0,-1,0}));
}

template<class T>
std::vector<T> read(const ArrayContext& ctx, const Array& a) {
    auto d=a.descriptor();
    std::vector<T> x(d.rows*d.columns);
    d.data=x.data();
    d.device=-1;
    auto host=ctx.borrow(d);
    ctx.to_host(a,host);
    return x;
}

template<class T>
void transpose(const ArrayContext& ctx, unsigned m, unsigned n) {
    const bool tiled=m>=32 && n>=32;
    std::vector<T> a(m*n), expected(m*n);
    for (unsigned i=0;i<a.size();++i) a[i]=T(i)-T(1000);
    a[0]=-T(0);
    a.back()=std::numeric_limits<T>::quiet_NaN();
    for (unsigned i=0;i<m;++i)
        for (unsigned j=0;j<n;++j) expected[j*m+i]=a[i*n+j];
    auto x=device_input(ctx,a,n);
    auto y=ctx.empty({nullptr,0,n,m,m,8*sizeof(T),0,0,1});
    auto verify=[&] {
        const auto actual=read<T>(ctx,y);
        check(std::memcmp(actual.data(),expected.data(),expected.size()*sizeof(T))==0);
    };
    ctx.cuda_operator(AXON_OP_TRANSPOSE,x,{},{},y);
    verify();
    const OperatorNode nodes[]{{AXON_OP_TRANSPOSE,1,0,UINT64_MAX,UINT64_MAX,1e-5,1}};
    const Array inputs[]{x};
    auto plan=ctx.prepare_operators(nodes,inputs,y,true);
    check(plan.diagnostics().contains("\"transpose_tiled\"")==tiled);
    for (int i=0;i<3;++i) { plan.execute(); verify(); }
    check(plan.diagnostics().contains("\"replay_calls\":2"));
    auto old=ctx.prepare_operators(nodes,inputs,y,false,0);
    check(old.diagnostics().contains("\"transpose\""));
    old.execute();
    verify();
    try {
        (void)ctx.prepare_operators(nodes,inputs,y,false,4u);
        check(false);
    } catch (const NumericError& e) { check(e.status==AXON_BAD_LAYOUT); }
}

template<class T>
void pool(const ArrayContext& ctx, unsigned n, unsigned width, bool parallel) {
    constexpr unsigned m=10;
    constexpr T scale=T(0.375);
    constexpr auto nan=std::numeric_limits<T>::quiet_NaN();
    std::vector<T> scores(m*n), mask(m*n), values(m*n*width), expected(m*width);
    for (unsigned i=0;i<m;++i) {
        long double high=-std::numeric_limits<long double>::infinity();
        for (unsigned j=0;j<n;++j) {
            const auto k=i*n+j;
            scores[k]=T(int(j%31)-15)/8;
            mask[k]=j%3 ? T(-1) : T(0);
            if (i==0) mask[k]=0;
            if (i==2) mask[k]=j==n-1 ? T(1) : T(0);
            if (i==3 && j==1) scores[k]=nan;
            if (i==5 && j==1) scores[k]=T(-50000);
            if (i==6) {
                mask[k]=(j==0 || j==n-1) ? T(1) : T(0);
                scores[k]=0;
            }
            if (i==7 && j==1) scores[k]=std::numeric_limits<T>::infinity();
            if (i==8 || (i==9 && j==1)) scores[k]=-std::numeric_limits<T>::infinity();
            if (!mask[k]) scores[k]=nan;
            else high=std::max(high,static_cast<long double>(scores[k]*scale));
            for (unsigned d=0;d<width;++d) {
                T value=T(int((k+d)%19)-9)/7;
                if (i==6) value=std::numeric_limits<T>::max()*T(0.875);
                if (!mask[k] || (i==4 && d==0 && j==1) || ((i==5 || i==9) && j==1)) value=nan;
                values[k*width+d]=value;
            }
        }
        if (!i) continue; // all masked
        long double denom=0;
        for (unsigned k=i*n;k<(i+1)*n;++k)
            if (mask[k]) denom+=std::exp(scores[k]*scale-high);
        for (unsigned d=0;d<width;++d) {
            long double sum=0;
            for (unsigned k=i*n;k<(i+1)*n;++k) {
                if (!mask[k]) continue;
                const auto weight=std::exp(scores[k]*scale-high)/denom;
                if (weight!=0) sum+=weight*values[k*width+d];
            }
            expected[i*width+d]=T(sum);
        }
    }
    const Array inputs[]{device_input(ctx,scores,n),device_input(ctx,mask,n),device_input(ctx,values,width)};
    auto out=ctx.empty({nullptr,0,m,width,width,8*sizeof(T),0,0,1});
    const OperatorNode nodes[]{{AXON_OP_MASKED_POOL,1,0,1,2,1e-5,scale}};
    auto plan=ctx.prepare_operators(nodes,inputs,out,true);
    auto old=ctx.prepare_operators(nodes,inputs,out,false,0);
    check(plan.diagnostics().contains("\"masked_pool_parallel\"")==parallel);
    check(plan.diagnostics().contains("\"pool_scratch_bytes\":0")==!parallel);
    check(old.diagnostics().contains("\"masked_pool\""));
    auto verify=[&] {
        const auto actual=read<T>(ctx,out);
        for (std::size_t i=0;i<actual.size();++i) {
            if (i<width) check(actual[i]==0);
            else if (std::isnan(expected[i])) check(std::isnan(actual[i]));
            else check(std::abs(actual[i]-expected[i]) <= (sizeof(T)==4 ? 2e-5 : 2e-12)*
                       std::max(T(1),std::abs(expected[i])));
        }
    };
    ctx.cuda_operator(AXON_OP_MASKED_POOL,inputs[0],inputs[1],inputs[2],out,1,1e-5,scale);
    verify();
    for (int i=0;i<3;++i) {
        old.execute();
        verify();
        plan.execute();
        verify();
    }
    check(plan.diagnostics().contains("\"replay_calls\":2"));
    for (unsigned flag : {cuda_options::fused_pool_64, cuda_options::fused_pool_128,
                          cuda_options::fused_pool_256}) {
        const unsigned tokens=flag*4;
        auto fused=ctx.prepare_operators(nodes,inputs,out,true,flag);
        const auto scratch=parallel ? m*(2+((n+tokens-1)/tokens)*width)*sizeof(T) : 0;
        const auto diag=fused.diagnostics();
        check(diag.contains("\"pool_scratch_bytes\":"+std::to_string(scratch)+","));
        check(diag.contains(parallel ? "\"masked_pool_fused_"+std::to_string(tokens)+"\"" :
                                       "\"masked_pool\""));
        for (int i=0;i<3;++i) {
            fused.execute();
            verify();
        }
        check(fused.diagnostics().contains("\"replay_calls\":2"));
    }
    for (unsigned flags : {cuda_options::fused_pool_64 | cuda_options::parallel_pool,
                           cuda_options::fused_pool_64 | cuda_options::fused_pool_128}) {
        try {
            (void)ctx.prepare_operators(nodes,inputs,out,false,flags);
            check(false);
        } catch (const NumericError& e) { check(e.status==AXON_BAD_LAYOUT); }
    }
}

template<class T>
void folded_norm(const Runtime& runtime) {
    constexpr auto none=UINT64_MAX;
    constexpr unsigned m=4,n=513;
    auto ctx=runtime.arrays({.device=0,.optimization_flags=cuda_options::fuse_add_norm});
    std::vector<T> x(m*n), b(m*n);
    for (unsigned i=0;i<x.size();++i) {
        // Half-ulp additions would yield different results if a fused
        // kernel kept the residual in higher precision than the source ADD.
        x[i]=T(16777216);
        b[i]=T(int(i%17)-8)/4;
    }
    const Array in[]{device_input(ctx,x,n),device_input(ctx,b,n)};
    auto y=ctx.empty({nullptr,0,m,n,n,8*sizeof(T),0,0,1});
    auto z=ctx.empty({nullptr,0,n,m,m,8*sizeof(T),0,0,1});
    auto compare=[&](std::span<const OperatorNode> nodes, Array& dest, bool eligible,
                     std::span<const Array> inputs) {
        auto base=ctx.prepare_operators(nodes,inputs,dest,false,0);
        base.execute();
        const auto ref=read<T>(ctx,dest);
        auto optimized=ctx.prepare_operators(nodes,inputs,dest,true);
        check(optimized.diagnostics().contains("\"add_layer_norm_rounded\"")==eligible);
        for (int i=0;i<3;++i) {
            optimized.execute();
            const auto result=read<T>(ctx,dest);
            check(std::memcmp(ref.data(),result.data(),ref.size()*sizeof(T))==0);
        }
        check(optimized.diagnostics().contains("\"replay_calls\":2"));
        return optimized.diagnostics();
    };
    const OperatorNode pair[]{{AXON_OP_ADD,1,0,1,none,1e-5,1},
                              {AXON_OP_LAYER_NORM,1,2,none,none,0.25,1}};
    check(compare(pair,y,true,in).contains("\"intermediate_bytes\":0,"));
    const OperatorNode explicit_norm[]{{AXON_OP_ADD_LAYER_NORM,1,0,1,none,0.25,1}};
    compare(explicit_norm,y,false,in);
    const OperatorNode branched[]{pair[0],pair[1],{AXON_OP_ADD,1,2,3,none,1e-5,1}};
    compare(branched,y,false,in);
    std::vector<T> gamma(n,T(2));
    const Array with_gamma[]{in[0],in[1],device_input(ctx,gamma,n)};
    const OperatorNode affine[]{{AXON_OP_ADD,1,0,1,none,1e-5,1},
                                {AXON_OP_LAYER_NORM,1,3,2,none,0.25,1}};
    compare(affine,y,false,with_gamma);
    const OperatorNode embedded[]{{AXON_OP_RELU,1,0,none,none,1e-5,1},
                                  {AXON_OP_ADD,1,2,1,none,1e-5,1},
                                  {AXON_OP_LAYER_NORM,1,3,none,none,0.25,1},
                                  {AXON_OP_TRANSPOSE,1,4,none,none,1e-5,1}};
    check(compare(embedded,z,true,in).contains("\"intermediate_buffers\":2,"));
}

template<class T>
void packed_reuse(const ArrayContext& ctx) {
    constexpr unsigned m=5,n=253;
    constexpr auto none=UINT64_MAX;
    std::vector<T> x(m*n), expected(n);
    for (unsigned i=0;i<x.size();++i) {
        x[i]=T(int(i%13)-6);
        expected[i%n]+=std::max(T(0),x[i]);
    }
    const Array inputs[]{device_input(ctx,x,n)};
    auto out=ctx.empty({nullptr,0,1,n,n,8*sizeof(T),0,0,1});
    // RELU's (m,n) capacity is reusable by SUM's (n,1) result. Its
    // original dimensions must never reach the final transpose.
    const OperatorNode chain[]{{AXON_OP_RELU,1,0,none,none,1e-5,1},
                               {AXON_OP_TRANSPOSE,1,1,none,none,1e-5,1},
                               {AXON_OP_SUM,1,2,none,none,1e-5,1},
                               {AXON_OP_TRANSPOSE,1,3,none,none,1e-5,1}};
    auto plan=ctx.prepare_operators(chain,inputs,out,true);
    check(plan.diagnostics().contains("\"intermediate_buffers\":2,"));
    check(plan.diagnostics().contains("\"intermediate_bytes\":"+std::to_string(2*m*n*sizeof(T))+","));
    for (int i=0;i<3;++i) {
        plan.execute();
        check(read<T>(ctx,out)==expected);
    }
}

template<class T>
void linear(const ArrayContext& ctx) {
    constexpr auto none=UINT64_MAX;
    constexpr auto fold=cuda_options::fold_transpose;
    constexpr auto fuse=fold | cuda_options::fuse_linear_bias;
    std::vector<T> x{1, 4, 2, 5}, weight{2, 1, 3, 4}, bias{10, 20};
    const Array inputs[]{device_input(ctx,x,2),device_input(ctx,weight,2),device_input(ctx,bias,2)};
    auto y=ctx.empty({nullptr,0,2,2,2,8*sizeof(T),0,0,1});
    const OperatorNode chain[]{{AXON_OP_TRANSPOSE,1,1,none,none,1e-5,1},
                               {AXON_OP_BATCH_MATMUL,1,0,3,none,1e-5,1},
                               {AXON_OP_ADD_BIAS,1,4,2,none,1e-5,1}};
    for (unsigned flags : {0u,fold,fuse}) {
        auto plan=ctx.prepare_operators(chain,inputs,y,true,flags);
        const auto diag=plan.diagnostics();
        const bool fused=diag.contains("\"cublaslt_bias\"");
        check(!fused || flags==fuse);
        check(diag.contains(flags ? "\"removed_transposes\":1," : "\"removed_transposes\":0,"));
        check(diag.contains(fused ? "\"intermediate_bytes\":0," :
                            flags ? "\"intermediate_buffers\":1," : "\"intermediate_buffers\":2,"));
        for (int i=0;i<3;++i) {
            plan.execute();
            check(read<T>(ctx,y)==std::vector<T>{16,39,19,46});
        }
        check(plan.diagnostics().contains("\"replay_calls\":2"));
    }

    // A row slice is scalar-aligned but may not meet Lt's bias alignment.
    std::vector<T> odd_weight{2,1,3,4,5,6}, odd_bias{1,1,1,10,20,30};
    const Array offset[]{inputs[0], device_input(ctx,odd_weight,2),
                         device_input(ctx,odd_bias,3).rows(1,1)};
    auto wide=ctx.empty({nullptr,0,2,3,3,8*sizeof(T),0,0,1});
    auto separate=ctx.prepare_operators(chain,offset,wide,false,fuse);
    check(separate.diagnostics().contains("\"fused_biases\":0,"));
    separate.execute();
    check(read<T>(ctx,wide)==std::vector<T>{16,39,59,19,46,70});

    // The original product must survive if it is also read without bias.
    const OperatorNode residual[]{chain[0], chain[1], chain[2],
                                  {AXON_OP_ADD,1,5,4,none,1e-5,1}};
    auto branched=ctx.prepare_operators(residual,inputs,y,false,fuse);
    check(branched.diagnostics().contains("\"fused_biases\":0,"));
    branched.execute();
    check(read<T>(ctx,y)==std::vector<T>{22,58,28,72});

    // One multiply reads the same transpose twice. A last-use index
    // alone would misidentify this transpose as a disposable operand.
    const Array single[]{inputs[1]};
    const OperatorNode square[]{{AXON_OP_TRANSPOSE,1,0,none,none,1e-5,1},
                                {AXON_OP_BATCH_MATMUL,1,1,1,none,1e-5,1}};
    auto repeated=ctx.prepare_operators(square,single,y,false,fuse);
    check(repeated.diagnostics().contains("\"removed_transposes\":0,"));
    repeated.execute();
    check(read<T>(ctx,y)==std::vector<T>{7,18,6,19});

    // An intervening step can otherwise reuse the folded weight's
    // temporary, overwriting the right operand before the multiply.
    const Array two[]{inputs[0],inputs[1]};
    const OperatorNode delayed[]{{AXON_OP_RELU,1,1,none,none,1e-5,1},
                                 {AXON_OP_TRANSPOSE,1,2,none,none,1e-5,1},
                                 {AXON_OP_RELU,1,0,none,none,1e-5,1},
                                 {AXON_OP_BATCH_MATMUL,1,4,3,none,1e-5,1}};
    auto delayed_plan=ctx.prepare_operators(delayed,two,y,false,fold);
    check(delayed_plan.diagnostics().contains("\"removed_transposes\":1,"));
    delayed_plan.execute();
    check(read<T>(ctx,y)==std::vector<T>{6,19,9,26});

    // A full transpose of a vertically stacked weight is not a
    // transpose within each batch.
    std::vector<T> stacked{2,3,4,5,6,7,8,9};
    const Array batch[]{inputs[0],device_input(ctx,stacked,4)};
    const OperatorNode stacked_chain[]{{AXON_OP_TRANSPOSE,1,1,none,none,1e-5,1},
                                       {AXON_OP_BATCH_MATMUL,2,0,2,none,1e-5,1}};
    auto stacked_plan=ctx.prepare_operators(stacked_chain,batch,y,false,fold);
    check(stacked_plan.diagnostics().contains("\"removed_transposes\":0,"));
    stacked_plan.execute();
    check(read<T>(ctx,y)==std::vector<T>{14,34,33,61});

    const OperatorNode sibling[]{{AXON_OP_TRANSPOSE,1,1,none,none,1e-5,1},
                                 {AXON_OP_BATCH_MATMUL,1,0,2,none,1e-5,1},
                                 {AXON_OP_ADD,1,3,2,none,1e-5,1}};
    auto shared=ctx.prepare_operators(sibling,two,y,false,fold);
    check(shared.diagnostics().contains("\"removed_transposes\":0,"));
    shared.execute();
    check(read<T>(ctx,y)==std::vector<T>{8,22,10,30});
}

template<class T>
void run(const Runtime& runtime) {
    constexpr auto flags=cuda_options::parallel_pool | cuda_options::tiled_transpose;
    auto ctx=runtime.arrays({.device=0,.optimization_flags=flags});
    transpose<T>(ctx,31,49);
    transpose<T>(ctx,64,32);
    transpose<T>(ctx,97,65);
    pool<T>(ctx,511,32,false);
    pool<T>(ctx,512,1,true);
    pool<T>(ctx,1024,64,true);
    pool<T>(ctx,2945,33,true);
    pool<T>(ctx,513,257,false);
    auto limited=runtime.arrays({.device=0,.device_bytes=1u<<20,.optimization_flags=flags});
    pool<T>(limited,512,16,false);
    folded_norm<T>(runtime);
    packed_reuse<T>(ctx);
    linear<T>(ctx);
}

void shared_workspace(const Runtime& runtime) {
    // A prepared fallback must remain stable even if another chain on
    // the same lane later obtains the workspace. Change the resident mask
    // on every replay to catch stale weights and partial results.
    constexpr unsigned m=32, n=512, width=33;
    auto ctx=runtime.arrays({.device=0,.device_bytes=8u<<20});
    std::vector<float> scores(m*n), mask(m*n), values(m*n*width), eye(width*width);
    for (unsigned i=0;i<values.size();++i) values[i]=float(i);
    for (unsigned i=0;i<width;++i) eye[i*width+i]=1;
    auto device_mask=ctx.empty({nullptr,0,m,n,n,32,0,0,1});
    auto host_mask=ctx.borrow({mask.data(),mask.size()*sizeof(float),m,n,n,32,0,-1,0});
    const Array inputs[]{device_input(ctx,scores,n),device_mask,device_input(ctx,values,width)};
    auto y=ctx.empty({nullptr,0,width,m,m,32,0,0,1});
    const OperatorNode original[]{{AXON_OP_MASKED_POOL,1,0,1,2,1e-5,1},
                                  {AXON_OP_TRANSPOSE,1,3,UINT64_MAX,UINT64_MAX,1e-5,1}};
    constexpr auto flags=cuda_options::parallel_pool | cuda_options::tiled_transpose;
    auto fallback=[&] {
        auto pressure=ctx.empty({nullptr,0,3,1u<<18,1u<<18,32,0,0,1});
        return ctx.prepare_operators(original,inputs,y,true,flags);
    }();
    check(fallback.diagnostics().contains("[\"masked_pool\",\"transpose_tiled\"]"));
    const Array mixed[]{inputs[0],inputs[1],inputs[2],device_input(ctx,eye,width)};
    const OperatorNode nodes[]{original[0],{AXON_OP_BATCH_MATMUL,1,4,3,UINT64_MAX,1e-5,1},
                               {AXON_OP_TRANSPOSE,1,5,UINT64_MAX,UINT64_MAX,1e-5,1}};
    auto plan=ctx.prepare_operators(nodes,mixed,y,true,flags);
    check(plan.diagnostics().contains("[\"masked_pool_parallel\",\"strided_batched\",\"transpose_tiled\"]"));
    auto fused=ctx.prepare_operators(nodes,mixed,y,true,cuda_options::fused_pool_64 | cuda_options::tiled_transpose);
    check(fused.diagnostics().contains("[\"masked_pool_fused_64\",\"strided_batched\",\"transpose_tiled\"]"));
    for (unsigned token : {0u,127u,128u,n-1}) {
        std::fill(mask.begin(),mask.end(),0);
        for (unsigned i=0;i<m;++i) mask[i*n+token]=1;
        ctx.copy(host_mask,device_mask);
        for (auto* p : {&plan,&fallback,&fused}) {
            p->execute();
            const auto actual=read<float>(ctx,y);
            for (unsigned j=0;j<width;++j)
                for (unsigned i=0;i<m;++i) check(actual[j*m+i]==values[(i*n+token)*width+j]);
        }
    }
    check(plan.diagnostics().contains("\"replay_calls\":3"));
    check(fallback.diagnostics().contains("\"replay_calls\":3"));
}
} // namespace

int main() try {
    const char* enabled=std::getenv("AXON_TEST_CUDA");
    if (!enabled || std::string_view(enabled)!="1") return 77;
    axon::RuntimeOptions options;
    options.numeric_only=true;
    options.calibration_budget_bytes=0;
    axon::Runtime runtime(options);
    runtime.initialize();
    run<float>(runtime);
    run<double>(runtime);
    shared_workspace(runtime);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
