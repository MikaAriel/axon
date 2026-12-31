#include "inference_detail.hpp"
#include "inference_linear.hpp"
#include "numeric_panels.hpp"
#include "packed_shape.hpp"
#include <axon/task/graph.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <sstream>

namespace axon::inference::detail {
namespace {
using Input = std::span<const float>;
using Output = std::span<float>;
using Index = std::size_t;
constexpr auto mm = AXON_OP_BATCH_MATMUL, linear = AXON_OP_BATCH_MATMUL_T;

// Use the compact numeric snapshot layout. Transposed constants are packed
// directly from [N,K], without an additional temporary K-by-N matrix.
void pack_panel(Input weights, Output packed, Shape left, Index n, Index width, bool transposed) {
    const Index k=left.cols;
    if (transposed) {
        for (Index j=0; j<n; j+=width)
            for (Index p=0; p<k; ++p)
                for (Index lane=0; lane<width; ++lane)
                    packed[j*k+p*width+lane]=weights[(j+lane)*k+p];
    } else {
        auto spec=numeric_options(AXON_NUMERIC_MATMUL,32,n);
        spec.k=k;
        spec.ldb=n;
        axon::detail::PanelLayout layout{width,k,axon::detail::PanelMode::snapshot,packed.data()};
        layout.snapshot(spec,weights.data());
    }
}

NumericPlan product(Runtime& rt, Shape a, Shape result) {
    auto spec=numeric_options(AXON_NUMERIC_MATMUL,32,result.cols);
    spec.m=a.rows;
    spec.k=a.cols;
    spec.axon_only=1;
    return rt.prepare_numeric(spec);
}

void transpose(Input a, Shape s, Output y) {
    for (Index i=0; i<s.rows; ++i)
        for (Index j=0; j<s.cols; ++j) y[j*s.rows+i]=a[i*s.cols+j];
}

void batch_transpose(Input a, Shape s, Index groups, Output y) {
    const Shape panel{s.rows/groups,s.cols};
    for (Index i=0; i<a.size(); i+=panel.size())
        transpose(a.subspan(i,panel.size()),panel,y.subspan(i,panel.size()));
}

// The loader checked all extents and offsets. Only materialized steps reach
// this function, including reshapes into the caller's output.
void packed_transform(const OperatorNode& n, Shape x, Shape rhs, Input a, Input b, Input c, Output y) {
    const Index k=n.batches;
    switch (n.op) {
    case AXON_OP_RESHAPE:
        std::ranges::copy(a,y.begin());
        break;
    case AXON_OP_SLICE_COLS:
        for (Index i=0; i<x.rows; ++i)
            std::copy_n(a.data()+i*x.cols+Index(n.scale),k,y.data()+i*k);
        break;
    case AXON_OP_SLICE_ROWS:
        std::copy_n(a.data()+Index(n.scale)*x.cols,y.size(),y.data());
        break;
    case AXON_OP_REPEAT_ROWS:
        for (Index i=0; i<k; ++i) std::ranges::copy(a,y.data()+i*a.size());
        break;
    case AXON_OP_BATCH_TRANSPOSE:
        batch_transpose(a,x,k,y);
        break;
    case AXON_OP_SWAP_GROUPS: {
        const Index rows=x.rows/k;
        for (Index i=0; i<k; ++i)
            for (Index j=0; j<rows; ++j)
                std::copy_n(a.data()+(i*rows+j)*x.cols,x.cols,y.data()+(j*k+i)*x.cols);
        break;
    }
    case AXON_OP_BROADCAST_MUL: case AXON_OP_BROADCAST_ADD:
        for (Index i=0; i<x.rows; ++i) {
            const auto* row=b.data()+(i/k%rhs.rows)*rhs.cols;
            for (Index j=0; j<x.cols; ++j) {
                const Index at=i*x.cols+j;
                const float v=row[rhs.cols==1 ? 0 : j];
                y[at]=n.op==AXON_OP_BROADCAST_MUL ? a[at]*v : a[at]+v;
            }
        }
        break;
    case AXON_OP_WHERE_COLS:
        for (Index i=0; i<x.rows; ++i)
            for (Index j=0; j<x.cols; ++j) {
                const Index at=i*x.cols+j;
                y[at]=c[j]!=0 ? a[at] : b[at];
            }
        break;
    case AXON_OP_GROUP_SUM:
        for (Index i=0; i<x.rows; i+=k)
            for (Index j=0; j<x.cols; ++j) {
                double sum=0;
                for (Index t=0; t<k; ++t) sum+=a[(i+t)*x.cols+j];
                y[i/k*x.cols+j]=float(sum);
            }
        break;
    default: throw std::logic_error("invalid packed operator");
    }
}

float activate(unsigned op, float x) {
    switch (op) {
    case AXON_OP_RELU: return x<0 ? 0 : x;
    case AXON_OP_SILU: return x/(1+std::exp(-x));
    case AXON_OP_GELU: return .5f*x*(1+std::erf(x*.7071067811865475f));
    case AXON_OP_SIGMOID: return 1/(1+std::exp(-x));
    case AXON_OP_TANH: return std::tanh(x);
    case AXON_OP_SOFTPLUS: return x>20 ? x : std::log1p(std::exp(x));
    default: throw std::logic_error("invalid activation");
    }
}

void normalize(Input a, Input residual, Input gamma, Input beta, float eps, Output y) {
    // The residual sum is rounded in FP32 just like a materialized ADD.
    auto value=[&](Index j) -> double { return residual.empty() ? a[j] : a[j]+residual[j]; };
    const double anchor=value(0);
    double mean=0, square=0;
    for (Index j=0; j<a.size(); ++j) mean+=value(j)-anchor;
    mean/=a.size();
    for (Index j=0; j<a.size(); ++j) {
        const double x=value(j)-anchor-mean;
        square+=x*x;
    }
    const double inv=1/std::sqrt(square/a.size()+eps);
    for (Index j=0; j<a.size(); ++j) {
        double x=(value(j)-anchor-mean)*inv;
        if (!gamma.empty()) x*=gamma[j];
        if (!beta.empty()) x+=beta[j];
        y[j]=float(x);
    }
}

void reduce(unsigned op, Input x, Output y) {
    if (op==AXON_OP_SOFTMAX) {
        const auto high=*std::ranges::max_element(x);
        // A float accumulator can lose every small term after one large
        // logit. Keep the denominator wide, then round each probability.
        double sum=0;
        for (Index j=0; j<x.size(); ++j) sum+=(y[j]=std::exp(x[j]-high));
        for (auto& v : y) v=float(v/sum);
    } else if (op==AXON_OP_MAX || op==AXON_OP_MIN) {
        float v=x.front();
        for (float a : x) if (std::isnan(a) || (op==AXON_OP_MAX ? a>v : a<v)) v=a;
        y[0]=v;
    } else {
        const double sum=std::accumulate(x.begin(),x.end(),0.);
        y[0]=float(op==AXON_OP_MEAN ? sum/x.size() : sum);
    }
}

// Pure matrix DAGs can delegate planning, compact storage and execution
// directly to AXON. Mixed DAGs use the same prepared numeric plans per GEMM.
struct Cpu final : Backend {
    struct Step {
        OperatorNode node;
        Index result;
        Index offset{};
        std::optional<NumericPlan> gemm;
        std::optional<OperatorNode> tail;
        bool relu{}, vector{}, grouped{};
        Input packed_rhs{};
        Index panel_depth{};
    };
    const Model& model;
    std::vector<Shape> shapes;
    std::vector<Input> values;
    std::vector<Index> input_views;
    std::vector<Step> steps;
    std::shared_ptr<CpuPacked> packed;
    std::vector<float> arena, scratch;
    std::optional<task::GraphPlan> graph;
    Index fused{}, packed_bytes{}, tiled{}, vectors{}, grouped{}, reshape_views{};
    Index panel_width{}, panel_bytes{}, panel_count{};

    Cpu(const Model& m, const Options& options, Index rows, std::shared_ptr<CpuPacked> cache)
        : model(m), shapes(m.shapes), values(m.shapes.size()), packed(std::move(cache)),
          panel_width(options.cpu_panel) {
        if (panel_width && (!options.fuse_cpu || !cpu_panel_available(options.cpu_panel)))
            throw std::invalid_argument("unavailable CPU panel width or ISA");
        if (rows) {
            shapes[0].rows=rows;
            for (Index i=m.weights.size()+1; i<shapes.size(); ++i) shapes[i].rows=rows;
        }
        for (Index i=0; i<m.weights.size(); ++i) values[i+1]=m.weights[i];
        const auto first=m.weights.size()+1;
        std::optional<Runtime> rt;
        if (std::ranges::any_of(m.nodes, [](auto& n){ return n.op==mm || n.op==linear; })) {
            RuntimeOptions config;
            config.optimization=Optimization::manual;
            config.backend=Parallel::serial;
            config.max_threads=1;
            config.numeric_only=true;
            rt.emplace(config);
            rt->initialize();
        }
        if (!panel_width && m.nodes.size()>1 &&
            std::ranges::all_of(m.nodes, [](auto& n){return n.op==mm && n.batches==1;})) {
            std::vector<task::GraphNode> nodes;
            auto ref=[&](Index id) { return id<first ? task::GraphValue::input(id) :
                                                      task::GraphValue::node(id-first); };
            for (const auto& n : m.nodes)
                nodes.push_back({product(*rt,shapes[n.a],shapes[first+nodes.size()]),ref(n.a),ref(n.b)});
            auto budget=std::make_shared<memory::MemoryBudget>(options.arena_limit);
            graph.emplace(nodes,1,budget,task::GraphLayout::compact);
            return;
        }

        struct Slot { Index offset, capacity, last; };
        std::vector<Slot> slots;
        std::vector<unsigned> uses(m.shapes.size());
        std::vector<unsigned> packed_groups(first);
        for (const auto& n : m.nodes)
            for (auto id : {n.a,n.b,n.c}) if (id!=UINT64_MAX) ++uses[id];
        // Packed reshape preserves all elements in order. Keep the producer
        // live through every reader, including readers of chained views.
        auto as_view=[&](Index i) {
            return options.fuse_cpu && i+1<m.nodes.size() && m.nodes[i].op==AXON_OP_RESHAPE;
        };
        std::vector<Index> last, views;
        if (options.fuse_cpu) for (Index i=m.nodes.size(); i>0; --i) {
            if (!as_view(i-1)) continue;
            if (last.empty()) last=m.last_use;
            const auto src=m.nodes[i-1].a;
            last[src]=std::max(last[src],last[first+i-1]);
        }
        Index size=0, work=0;
        Index limit=options.arena_limit/sizeof(float);
        for (Index i=0; i<m.nodes.size(); ++i) {
            const auto birth=first+i;
            const auto& n=m.nodes[i];
            if (as_view(i)) {
                views.push_back(birth);
                continue;
            }
            Step step{n,birth,0,{},{}};
            if (options.fuse_cpu && uses[birth]==1 && i+1<m.nodes.size()) {
                const auto& next=m.nodes[i+1];
                const bool act=next.op==AXON_OP_RELU || next.op==AXON_OP_SILU || next.op==AXON_OP_GELU;
                if (next.a==birth && ((n.op==AXON_OP_ADD && next.op==AXON_OP_LAYER_NORM) ||
                                      (n.op==AXON_OP_ADD_BIAS && act))) {
                    step.tail=next;
                    ++step.result;
                    ++i;
                    ++fused;
                }
            }
            if (n.op==mm || n.op==linear) {
                auto panel=shapes[n.a];
                panel.rows/=n.batches;
                step.grouped=options.fuse_cpu && n.op==linear && (!n.b || n.b>=first) &&
                    direct_grouped_supported(n.batches,panel.rows,panel.cols,shapes[birth].cols);
                const auto dst=shapes[birth];
                // Test the original row count so the tiled plan's short final
                // block always shares its siblings' exact weight layout.
                if (panel_width && n.batches==1 && n.b && n.b<first &&
                    m.shapes[birth].rows>=2 && dst.cols%panel_width==0) {
                    const auto l1=rt->plan().hardware.l1d_bytes;
                    const auto depth=std::clamp<Index>((l1 ? l1/2 : 16384)/(sizeof(float)*panel_width),16,256);
                    step.panel_depth=dst.rows<=8 ? panel.cols : std::min(depth,panel.cols);
                    // One cache per engine and panel width. A weight may be
                    // interpreted as both [K,N] and [N,K] by different nodes.
                    auto& b=(*packed)[n.b+(n.op==mm ? first : 2*first)];
                    if (b.empty()) {
                        const auto count=values[n.b].size();
                        if (count>limit-size) throw std::length_error("CPU panel arena limit");
                        limit-=count;
                        b.resize(count);
                        pack_panel(values[n.b],b,panel,dst.cols,panel_width,n.op==linear);
                        panel_bytes+=count*sizeof(float);
                    }
                    step.packed_rhs=b;
                    ++panel_count;
                } else if (step.grouped) ++grouped;
                else step.gemm=product(*rt,panel,shapes[birth]);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                const bool gemv=!step.panel_depth && n.op==linear && dst.rows==1 && panel.cols%8==0;
                if (n.batches==1 && options.fuse_cpu && uses[birth]==1 && i+1<m.nodes.size() &&
                    m.nodes[i+1].op==AXON_OP_ADD_BIAS && m.nodes[i+1].a==birth &&
                    (gemv || dst.cols%8==0) &&
                    __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
                    step.tail=m.nodes[++i];
                    ++step.result;
                    step.vector=gemv;
                    if (gemv) ++vectors;
                    else ++tiled;
                    if (uses[step.result]==1 && i+1<m.nodes.size() &&
                        m.nodes[i+1].op==AXON_OP_RELU && m.nodes[i+1].a==step.result) {
                        step.relu=true;
                        ++step.result;
                        ++i;
                        ++fused;
                    }
                }
#endif
                if (n.op==linear && !step.vector && !step.grouped && !step.panel_depth) {
                    const auto shape=shapes[n.b];
                    // The same constant may be interpreted with different
                    // batch counts. Cache one layout and use a single panel
                    // of bounded scratch for other layouts and dynamic RHS.
                    if (n.b && n.b<first && (!packed_groups[n.b] || packed_groups[n.b]==n.batches)) {
                        auto& b=(*packed)[n.b];
                        if (b.empty()) {
                            b.resize(shape.size());
                            batch_transpose(values[n.b],shape,n.batches,b);
                            packed_groups[n.b]=n.batches;
                            packed_bytes+=b.size()*sizeof(float);
                        }
                        step.packed_rhs=b;
                    } else work=std::max(work,shape.size()/n.batches);
                }
            }
            if (step.result+1<m.shapes.size()) {
                // Inclusive last-use. Never recycle an operand of this step,
                // including an operand read only by the fused second operator.
                const auto need=shapes[step.result].size();
                Slot* best=nullptr;
                for (auto& s : slots)
                    if (s.last<birth && s.capacity>=need && (!best || best->capacity>s.capacity)) best=&s;
                if (!best) {
                    if (need>limit-size) throw std::length_error("CPU arena limit");
                    best=&slots.emplace_back(Slot{size,need,0});
                    size+=need;
                }
                best->last=(last.empty() ? m.last_use : last)[step.result];
                step.offset=best->offset;
            }
            steps.push_back(std::move(step));
        }
        if (panel_width && !panel_count) throw std::invalid_argument("no eligible constant CPU panel");
        if (work>limit-size) throw std::length_error("CPU transpose scratch limit");
        arena.resize(size);
        scratch.resize(work);
        for (auto& s : steps) if (s.result+1<m.shapes.size())
            values[s.result]=Input(arena).subspan(s.offset,shapes[s.result].size());
        // Resolve spans in topological order. Every validated tensor is
        // nonempty, so only the caller's input and its views are unbound.
        reshape_views=views.size();
        for (auto id : views) {
            values[id]=values[m.nodes[id-first].a];
            if (values[id].empty()) input_views.push_back(id);
        }
    }

    void run(Input input, Output output) override {
        values[0]=input;
        for (auto id : input_views) values[id]=input;
        if (graph) {
            if (!graph->execute<float>({clock::time_point::max()},
                    std::span(values).first(model.weights.size()+1),output))
                throw std::runtime_error("inference GraphPlan failed");
            return;
        }
        auto get=[&](std::uint64_t id){ return id==UINT64_MAX ? Input{} : values[id]; };
        for (const auto& s : steps) {
            const auto& n=s.node;
            const auto shape=shapes[n.a], result=shapes[s.result];
            const auto a=get(n.a), b=get(n.b);
            auto out=s.result+1==values.size() ? output : Output(arena).subspan(s.offset,result.size());
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (s.panel_depth) {
                const auto* bias=s.tail ? get(s.tail->b).data() : nullptr;
#ifdef AXON_WITH_AVX512
                if (panel_width==64)
                    linear_panels64(a.data(),s.packed_rhs.data(),bias,out.data(),
                                    shape.rows,shape.cols,result.cols,s.relu,s.panel_depth);
                else if (panel_width==32)
                    linear_panels32(a.data(),s.packed_rhs.data(),bias,out.data(),
                                    shape.rows,shape.cols,result.cols,s.relu,s.panel_depth);
                else
#endif
                    linear_panels16(a.data(),s.packed_rhs.data(),bias,out.data(),
                                    shape.rows,shape.cols,result.cols,s.relu,s.panel_depth);
                continue;
            }
            if (s.grouped) {
                direct_grouped(a,b,out,n.batches,shape.rows/n.batches,shape.cols,result.cols);
                continue;
            }
            if (s.vector) {
                linear_vector(a.data(),b.data(),get(s.tail->b).data(),out.data(),shape.cols,result.cols,s.relu);
                continue;
            }
#endif
            if (s.gemm) {
                const Index left=a.size()/n.batches, right=b.size()/n.batches, dst=out.size()/n.batches;
                for (Index g=0; g<n.batches; ++g) {
                    auto rhs=(s.packed_rhs.empty() ? b : s.packed_rhs).subspan(g*right,right);
                    if (n.op==linear && s.packed_rhs.empty()) {
                        transpose(rhs,{result.cols,shape.cols},scratch);
                        rhs=Input(scratch).first(right);
                    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                    if (s.tail) {
                        linear_tiles(a.data(),rhs.data(),get(s.tail->b).data(),out.data(),
                                     shape.rows,shape.cols,result.cols,s.relu);
                        continue;
                    }
#endif
                    const int status=s.gemm->execute(a.data()+g*left,left,rhs.data(),right,out.data()+g*dst,dst);
                    if (status!=AXON_OK) throw NumericError(status,"inference matrix product failed");
                }
            } else if (axon::detail::packed_op(n.op)) {
                packed_transform(n,shape,b.empty() ? Shape{} : shapes[n.b],a,b,get(n.c),out);
            } else if (n.op==AXON_OP_TRANSPOSE) {
                transpose(a,shape,out);
            } else if (n.op==AXON_OP_LAYER_NORM || (s.tail && n.op==AXON_OP_ADD)) {
                const auto& norm=s.tail ? *s.tail : n;
                for (Index i=0; i<a.size(); i+=shape.cols)
                    normalize(a.subspan(i,shape.cols),s.tail ? b.subspan(i,shape.cols) : Input{},
                              get(norm.b),get(norm.c),float(norm.epsilon),out.subspan(i,shape.cols));
            } else if (n.op==AXON_OP_ADD_BIAS) {
                for (Index i=0; i<a.size(); i+=shape.cols)
                    for (Index j=0; j<shape.cols; ++j) {
                        const float x=a[i+j]+b[j];
                        out[i+j]=s.tail ? activate(s.tail->op,x) : x;
                    }
            } else if (n.op==AXON_OP_ADD) {
                for (Index i=0; i<a.size(); ++i) out[i]=a[i]+b[i];
            } else if (n.op==AXON_OP_MUL) {
                for (Index i=0; i<a.size(); ++i) out[i]=a[i]*b[i];
            } else if (n.op<=AXON_OP_SOFTMAX) {
                for (Index i=0; i<shape.rows; ++i)
                    reduce(n.op,a.subspan(i*shape.cols,shape.cols),out.subspan(i*result.cols,result.cols));
            } else {
                for (Index i=0; i<a.size(); ++i) out[i]=activate(n.op,a[i]);
            }
        }
    }

    std::size_t arena_bytes() const override {
        return graph ? graph->workspace_bytes_per_slot() : (arena.size()+scratch.size())*sizeof(float)+panel_bytes;
    }
    std::string diagnostics() const override {
        std::ostringstream out;
        out << R"({"kind":")" << (graph ? "graph_plan" : "cpu") << R"(","fused_pairs":)" << fused
            << R"(,"tiled_linear":)" << tiled
            << R"(,"vector_linear":)" << vectors
            << R"(,"direct_grouped":)" << grouped
            << R"(,"reshape_views":)" << reshape_views
            << R"(,"panel_columns":)" << panel_width
            << R"(,"panel_linear":)" << panel_count
            << R"(,"packed_panel_bytes":)" << panel_bytes
            << R"(,"packed_weight_bytes":)" << packed_bytes+panel_bytes << "}";
        return out.str();
    }
};
} // namespace

std::unique_ptr<Backend> make_cpu_block(const Model& m, const Options& o, Index rows,
                                        std::shared_ptr<CpuPacked> cache) {
    return std::make_unique<Cpu>(m,o,rows,std::move(cache));
}
} // namespace axon::inference::detail
