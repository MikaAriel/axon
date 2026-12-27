// Included by array.cpp to share storage leases and context accounting.
#ifdef AXON_HAS_CUDA_OPS
namespace {
bool batched_product(unsigned op) {
    return op==AXON_OP_BATCH_MATMUL || op==AXON_OP_BATCH_MATMUL_T;
}
void check_operator_layout(const Desc& x, const Desc& v) {
    require(x.device>=0 && v.device==x.device && !v.complex_data &&
            v.precision==x.precision && v.columns==v.stride &&
            v.rows<=INT_MAX-256 && v.columns<=INT_MAX-256, "expected packed real CUDA matrices");
}

// Infer and check the same shape for direct calls and prepared operators.
// An empty descriptor (zero rows) denotes an absent operand.
Desc operator_shape(const OperatorNode& node, const Desc& x, const Desc& b, const Desc& c) {
    const auto [op,batches,ai,bi,ci,eps,scale] = node;
    require(op>=AXON_OP_SUM && op<=AXON_OP_BATCH_MATMUL_T, "invalid CUDA operator");
    const auto rows=x.rows, cols=x.columns;
    auto shape = [](const Desc& v, std::uint64_t r, std::uint64_t n) {
        return v.rows==r && v.columns==n;
    };
    const bool batched=batched_product(op);
    require(std::isfinite(scale) && std::isfinite(eps) && eps>0 &&
            (x.precision==64 || (std::isfinite(float(scale)) && std::isfinite(float(eps)) &&
             float(eps)>0)) && (batched || batches==1), "invalid CUDA operator parameters");
    Desc y{nullptr,0,rows,cols,cols,x.precision,0,x.device,1};
    if (batched) {
        require(b.rows && !c.rows && batches && batches<=INT_MAX && rows%batches==0 &&
                (op==AXON_OP_BATCH_MATMUL ? b.rows==cols*batches
                                          : b.rows%batches==0 && b.columns==cols),
                "invalid batched matrix shape");
        y.columns=op==AXON_OP_BATCH_MATMUL ? b.columns : b.rows/batches;
    } else if (op==AXON_OP_TRANSPOSE) {
        require(!b.rows && !c.rows, "transpose shape");
        std::swap(y.rows,y.columns);
    } else if (op==AXON_OP_MASKED_POOL) {
        require(shape(b,rows,cols) && c.rows==rows*cols, "pool shape");
        y.columns=c.columns;
    } else {
        if (op<=AXON_OP_MIN) y.columns=1;
        if (op==AXON_OP_ADD || op==AXON_OP_MASKED_SOFTMAX || op==AXON_OP_ADD_LAYER_NORM)
            require(shape(b,rows,cols) && !c.rows, "expected matching second operand");
        else if (op==AXON_OP_LAYER_NORM || op==AXON_OP_RMS_NORM)
            require((!b.rows || shape(b,1,cols)) && (!c.rows || shape(c,1,cols)), "affine parameter shape");
        else require(!b.rows && !c.rows, "unexpected operand");
    }
    y.stride=y.columns;
    y.bytes=extent(y);
    return y;
}

// Both entry points serialize use of the shared cuBLAS handle and its
// workspace on lane zero. Never reserve workspace from a capture callback.
void prepare_batch_workspace(detail::ArrayState& state) {
    if (!state.blas_workspace.data)
        state.blas_workspace=state.allocate(detail::operator_workspace_bytes,false);
}
void submit_operator(detail::ArrayState& state, const OperatorNode& node,
                     const Desc& x, const Desc& b, const Desc& c, const Desc& y) {
    state.engine->apply(node.op,x.data,b.data,c.data,y.data,x.precision,
                        int(x.rows),int(x.columns),int(y.columns),int(node.batches),
                        node.epsilon,node.scale,state.blas_workspace.data.get());
}
} // namespace
#endif

void ArrayContext::cuda_operator(unsigned op, const Array& a, const Array& b, const Array& c,
                                 Array& out, unsigned batches, double eps, double scale) const {
#ifndef AXON_HAS_CUDA_OPS
    (void)op; (void)a; (void)b; (void)c; (void)out; (void)batches; (void)eps; (void)scale;
    throw NumericError(AXON_NUMERIC_UNAVAILABLE, "build with AXON_WITH_CUDA_OPS=ON");
#else
    require(!state_->realtime && !state_->config.latency_sms, "CUDA operators require a normal stream");
    require(a && out && a.desc_.device>=0 && out.desc_.writable && !out.immutable(),
            "expected CUDA input and writable output");
    const auto& x = a.desc_;
    const auto& y = out.desc_;
    for (const Array* v : {&a,&b,&c,static_cast<const Array*>(&out)}) {
        if (!*v) continue;
        require(v->storage_->state==state_,"foreign CUDA array");
        check_operator_layout(x,v->desc_);
    }
    require(!overlap(x,y) && !overlap(b.desc_,y) && !overlap(c.desc_,y),
            "CUDA operator aliases output",AXON_ALIAS);
    const OperatorNode node{op,batches,0,0,0,eps,scale};
    require(same_shape(operator_shape(node,x,b.desc_,c.desc_),y),"operator output shape");
    Access ra(a.storage_.get(),false), rb(b.storage_.get(),false), rc(c.storage_.get(),false);
    Access write(out.storage_.get(),true,y.bytes);
    auto& engine = state_->cuda(x.device);
    std::lock_guard guard(state_->lane[0]);
    if (batched_product(op)) prepare_batch_workspace(*state_);
    try {
        submit_operator(*state_,node,x,b.desc_,c.desc_,y);
        engine.synchronize(false);
    } catch (...) {
        out.storage_->valid=false;
        throw;
    }
    ++state_->traffic.calls;
    write.publish();
#endif
}

#ifdef AXON_HAS_CUDA_OPS
struct OperatorChain::Storage {
    template<class T> using List = std::vector<T,memory::BudgetAllocator<T>>;
    struct Step {
        OperatorNode node;
        Desc a, b, c, y;
    };
    std::shared_ptr<detail::ArrayState> state;
    List<Array> inputs, buffers;
    List<ArrayRead> leases;
    List<Step> steps;
    Array output;
    std::atomic_flag active{};
    std::size_t bytes{};
    bool batched{}, requested{}, disabled{};
    std::atomic<std::uint64_t> captures{}, capture_failures{}, chained{}, replays{};
    // Destroy the executable before releasing memory referenced by its nodes.
    std::unique_ptr<detail::CudaReplay> replay;

    Storage(const ArrayContext& ctx, std::span<const OperatorNode> nodes,
            std::span<const Array> external, const Array& out, bool record)
        : state(ctx.state_), inputs(memory::BudgetAllocator<Array>{state->host}),
          buffers(memory::BudgetAllocator<Array>{state->host}),
          leases(memory::BudgetAllocator<ArrayRead>{state->host}),
          steps(memory::BudgetAllocator<Step>{state->host}), output(out), requested(record) {
        require(!state->realtime && !state->config.latency_sms,"CUDA operators require a normal stream");
        require(!nodes.empty() && !external.empty() && output && output.desc_.writable &&
                !output.immutable() && output.storage_->state==state,"invalid operator chain endpoints");
        const auto& y=output.desc_;
        check_operator_layout(y,y);
        for (const auto& v : external) {
            require(v && v.storage_->state==state,"foreign operator chain input");
            check_operator_layout(y,v.desc_);
            require(v.storage_!=output.storage_ && !overlap(v.desc_,y),"input aliases output",AXON_ALIAS);
        }
        const auto n=external.size();
        require(nodes.size()<=SIZE_MAX-n,"operator count overflow",AXON_OVERFLOW);
        // Validate the entire DAG before charging any device allocation.
        List<std::size_t> last(n+nodes.size(),0,memory::BudgetAllocator<std::size_t>{state->host});
        List<Desc> values{memory::BudgetAllocator<Desc>{state->host}};
        values.reserve(last.size());
        for (const auto& v : external) values.push_back(v.desc_);
        for (const auto& node : nodes) {
            auto get=[&](std::uint64_t id, bool optional=false) -> Desc {
                if (optional && id==UINT64_MAX) return {};
                require(id<values.size(),"invalid operator reference");
                last[id]=values.size();
                return values[id];
            };
            auto a=get(node.a), b=get(node.b,true), c=get(node.c,true);
            values.push_back(operator_shape(node,a,b,c));
            batched|=batched_product(node.op);
        }
        require(std::all_of(last.begin(),last.end()-1,[](auto v){return v!=0;}),
                "unused operator input or intermediate");
        require(same_shape(values.back(),y),"operator chain output shape");

        inputs.assign(external.begin(),external.end());
        leases.resize(n);
        steps.reserve(nodes.size());
        // Every slot owns its intermediate arrays. Reuse a shape only after
        // the previous value's final reader, never as an in-place operand.
        List<std::size_t> busy_until{memory::BudgetAllocator<std::size_t>{state->host}};
        for (std::size_t i=0;i<nodes.size();++i) {
            const auto& node=nodes[i];
            auto& dst=values[n+i];
            if (i+1==nodes.size()) dst=y;
            else {
                std::size_t slot=0;
                while (slot<buffers.size() && (busy_until[slot]>=n+i ||
                       !same_shape(buffers[slot].desc_,dst))) ++slot;
                if (slot==buffers.size()) {
                    require(dst.bytes<=SIZE_MAX-bytes,"operator scratch overflow",AXON_OVERFLOW);
                    bytes+=dst.bytes;
                    buffers.push_back(ctx.empty(dst));
                    busy_until.push_back(0);
                }
                busy_until[slot]=last[n+i];
                dst=buffers[slot].desc_;
            }
            auto value=[&](auto id) { return id==UINT64_MAX ? Desc{} : values[id]; };
            steps.push_back({node,values[node.a],value(node.b),value(node.c),dst});
        }
        if (batched) {
            std::lock_guard guard(state->lane[0]);
            prepare_batch_workspace(*state);
        }
    }

    void enqueue() {
        for (const auto& s : steps) submit_operator(*state,s.node,s.a,s.b,s.c,s.y);
    }
    void execute() {
        if (active.test_and_set(std::memory_order_acquire))
            throw NumericError(AXON_NUMERIC_BUSY,"operator chain busy");
        struct Release {
            Storage& plan;
            ~Release() {
                for (auto& lease : plan.leases) lease=ArrayRead{};
                plan.active.clear(std::memory_order_release);
            }
        } release{*this};
        for (std::size_t i=0;i<inputs.size();++i) {
            int status;
            leases[i]=inputs[i].try_read(status);
            require(bool(leases[i]),"cannot lease operator input",status);
        }
        Access write(output.storage_.get(),true,output.desc_.bytes);
        std::lock_guard guard(state->lane[0]);
        auto& gpu=*state->engine;
        try {
            // Warm the exact shape once for lazy cuBLAS and PTX loading.
            if (requested && !disabled && !replay && chained.load()) {
                replay=gpu.capture(false,[](void* ptr){static_cast<Storage*>(ptr)->enqueue();},this);
                if (replay) ++captures;
                else { disabled=true; ++capture_failures; }
            }
            if (replay) replay->launch();
            else enqueue();
            gpu.synchronize(false);
        } catch (...) {
            output.storage_->valid=false;
            disabled=true;
            auto failed=std::move(replay);
            gpu.synchronize(false);
            throw;
        }
        state->traffic.calls+=steps.size();
        write.publish();
        if (replay) ++replays;
        else ++chained;
    }
};
#endif

OperatorChain ArrayContext::prepare_operators(std::span<const OperatorNode> nodes,
        std::span<const Array> inputs, Array& out, bool replay) const {
#ifdef AXON_HAS_CUDA_OPS
    using Storage=OperatorChain::Storage;
    return OperatorChain(std::allocate_shared<Storage>(memory::BudgetAllocator<Storage>{state_->host},
                                                       *this,nodes,inputs,out,replay));
#else
    (void)nodes; (void)inputs; (void)out; (void)replay;
    throw NumericError(AXON_NUMERIC_UNAVAILABLE,"build with AXON_WITH_CUDA_OPS=ON");
#endif
}

void OperatorChain::execute() const {
#ifdef AXON_HAS_CUDA_OPS
    storage_->execute();
#else
    throw NumericError(AXON_NUMERIC_UNAVAILABLE,"operators disabled");
#endif
}

std::string OperatorChain::diagnostics() const {
#ifdef AXON_HAS_CUDA_OPS
    auto& s=*storage_;
    auto replay=s.replays.load(), chained=s.chained.load();
    std::ostringstream out;
    out << "{\"device\":" << s.output.desc_.device << ",\"operators\":" << s.steps.size()
        << ",\"replay_requested\":" << (s.requested ? "true" : "false")
        << ",\"intermediate_bytes\":" << s.bytes << ",\"intermediate_buffers\":" << s.buffers.size()
        << ",\"shared_blas_bytes\":" << (s.batched ? detail::operator_workspace_bytes : 0)
        << ",\"captures\":" << s.captures << ",\"capture_failures\":" << s.capture_failures
        << ",\"chained_calls\":" << chained << ",\"replay_calls\":" << replay
        << ",\"completion_waits\":" << chained+replay << '}';
    return out.str();
#else
    throw NumericError(AXON_NUMERIC_UNAVAILABLE,"operators disabled");
#endif
}
