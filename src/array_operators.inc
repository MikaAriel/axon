// Included by array.cpp to share storage leases and context accounting.
#ifdef AXON_HAS_CUDA_OPS
namespace {
static_assert(cuda_options::compact_pointwise==detail::compact_mask);
static_assert(cuda_options::warp_rows==detail::warp_rows_mask);
static_assert(cuda_options::specialized_rows==detail::specialized_mask);
static_assert(cuda_options::fuse_mlp==detail::mlp_mask);
static_assert(!(detail::lowered_bias_relu & detail::row_mask));
static_assert(!(detail::lowered_bias_silu & detail::row_mask));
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
    if (detail::packed_op(op)) {
        const auto result=detail::packed_shape(node,{x.rows,x.columns},{b.rows,b.columns},{c.rows,c.columns});
        require(x.precision==32 && result.rows,"invalid packed FP32 operator");
        Desc y{nullptr,0,result.rows,result.cols,result.cols,x.precision,0,x.device,1};
        y.bytes=extent(y);
        return y;
    }
    require((op>=AXON_OP_SUM && op<=AXON_OP_ADD_BIAS) ||
            (op>=AXON_OP_TANH && op<=AXON_OP_SOFTPLUS), "invalid CUDA operator");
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
        if (op==AXON_OP_ADD || op==AXON_OP_MUL || op==AXON_OP_MASKED_SOFTMAX || op==AXON_OP_ADD_LAYER_NORM)
            require(shape(b,rows,cols) && !c.rows, "expected matching second operand");
        else if (op==AXON_OP_ADD_BIAS)
            require(shape(b,1,cols) && !c.rows, "expected one bias per output column");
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
// Pooling is optional. The original fused path needs no external storage.
// Keep driver and execution errors visible, even when the budget permits
// the extra reservation. Both operators share the lane and its stream.
bool prepare_pool_workspace(detail::ArrayState& state) {
    if (state.blas_workspace.data) return true;
    const auto budget = state.device->stats();
    if (detail::operator_workspace_bytes > budget.limit_bytes - budget.reserved_bytes) return false;
    try {
        prepare_batch_workspace(state);
        return true;
    } catch (const std::bad_alloc&) {
        return false;
    }
}
std::size_t pool_bytes(unsigned flags, const Desc& a, const Desc& y) {
    return detail::pool_workspace(flags,a.rows,a.columns,y.columns,a.precision,
                                  detail::operator_workspace_bytes);
}
void submit_operator(detail::ArrayState& state, const OperatorNode& node,
                     const Desc& x, const Desc& b, const Desc& c, const Desc& y, unsigned flags) {
    state.engine->apply(node.op,x.data,b.data,c.data,y.data,x.precision,
                        int(x.rows),int(x.columns),int(y.columns),int(node.batches),
                        node.epsilon,node.scale,state.blas_workspace.data.get(),flags,
                        int(b.rows),int(b.columns),int(y.rows));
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
    // A direct ADD_LAYER_NORM always uses its declared FP64 addition.
    const auto flags = state_->config.optimization_flags & detail::row_mask & ~cuda_options::fuse_add_norm;
    if (op==AXON_OP_MASKED_POOL && pool_bytes(flags,x,y)) prepare_pool_workspace(*state_);
    try {
        submit_operator(*state_,node,x,b.desc_,c.desc_,y,flags);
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
        bool folded{}, residual64{};
        unsigned activation{};
        Desc gamma{}, beta{};
        std::unique_ptr<detail::CudaKernel> linear;
    };
    std::shared_ptr<detail::ArrayState> state;
    List<Array> inputs, buffers;
    List<ArrayRead> leases;
    List<Step> steps;
    Array output;
    std::atomic_flag active{};
    std::size_t bytes{}, pool_scratch{}, removed_transposes{}, fused_biases{}, reshape_views{};
    std::size_t fused_repeats{}, fused_silus{}, fused_relus{}, fused_residuals{};
    unsigned flags{};
    bool needs_blas_workspace{}, requested{}, disabled{};
    std::atomic<std::uint64_t> captures{}, capture_failures{}, chained{}, replays{}, exchanges{};
    // Destroy the executable before releasing memory referenced by its nodes.
    std::unique_ptr<detail::CudaReplay> replay;

    Storage(const ArrayContext& ctx, std::span<const OperatorNode> nodes,
            std::span<const Array> external, const Array& out, bool record, unsigned options)
        : state(ctx.state_), inputs(memory::BudgetAllocator<Array>{state->host}),
          buffers(memory::BudgetAllocator<Array>{state->host}),
          leases(memory::BudgetAllocator<ArrayRead>{state->host}),
          steps(memory::BudgetAllocator<Step>{state->host}), output(out), flags(options), requested(record) {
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
        // Count operands, not just distinct consuming nodes. A square
        // transpose can occur on both sides of the same multiplication.
        List<unsigned char> uses{memory::BudgetAllocator<unsigned char>{state->host}};
        if (flags & (cuda_options::fold_transpose | cuda_options::fuse_linear_bias | cuda_options::fuse_mlp))
            uses.resize(last.size());
        List<Desc> values{memory::BudgetAllocator<Desc>{state->host}};
        values.reserve(last.size());
        for (const auto& v : external) values.push_back(v.desc_);
        for (const auto& node : nodes) {
            auto get=[&](std::uint64_t id, bool optional=false) -> Desc {
                if (optional && id==UINT64_MAX) return {};
                require(id<values.size(),"invalid operator reference");
                last[id]=values.size();
                if (!uses.empty() && uses[id]<2) ++uses[id];
                return values[id];
            };
            auto a=get(node.a), b=get(node.b,true), c=get(node.c,true);
            values.push_back(operator_shape(node,a,b,c));
            if (node.op==AXON_OP_MASKED_POOL)
                pool_scratch=std::max(pool_scratch,pool_bytes(flags,a,values.back()));
        }
        require(std::all_of(last.begin(),last.end()-1,[](auto v){return v!=0;}),
                "unused operator input or intermediate");
        require(same_shape(values.back(),y),"operator chain output shape");

        if (flags & cuda_options::fold_transpose) {
            // Vertical stacking followed by a full transpose is not a
            // per-batch transpose. Keep the latter case out of this rewrite.
            // Retain original value IDs, marking only eliminated results
            // with zero uses, and extend the source lifetime before packing.
            for (std::size_t i=0;i<nodes.size();++i) {
                const auto& mat=nodes[i];
                if (mat.op!=AXON_OP_BATCH_MATMUL || mat.batches!=1 || mat.b<n || uses[mat.b]!=1) continue;
                const auto& rhs=nodes[mat.b-n];
                if (rhs.op!=AXON_OP_TRANSPOSE) continue;
                auto lowered=mat;
                lowered.op=AXON_OP_BATCH_MATMUL_T;
                lowered.b=rhs.a;
                require(same_shape(operator_shape(lowered,values[mat.a],values[rhs.a],{}),values[n+i]),
                        "invalid folded transpose shape");
                uses[mat.b]=0;
                last[rhs.a]=std::max(last[rhs.a],n+i);
                ++removed_transposes;
            }
        }

        // Propagate the latest consumer through chains of packed views after
        // transpose folding. A terminal reshape still writes the caller's
        // independent output, so only earlier reshapes share storage.
        if (flags & cuda_options::packed_views) {
            for (std::size_t i=nodes.size()-1;i>0;--i) {
                const auto& node=nodes[i-1];
                if (node.op==AXON_OP_RESHAPE)
                    last[node.a]=std::max(last[node.a],last[n+i-1]);
            }
        }

        inputs.assign(external.begin(),external.end());
        leases.resize(n);
        steps.reserve(nodes.size());
        // Only packed capacity whose previous value has no remaining
        // readers can be reused. Never alias this step's inputs.
        List<std::size_t> busy_until{memory::BudgetAllocator<std::size_t>{state->host}};
        for (std::size_t i=0;i<nodes.size();++i) {
            const auto birth=n+i;
            auto node=nodes[i];
            if ((flags & cuda_options::packed_views) && node.op==AXON_OP_RESHAPE && i+1<nodes.size()) {
                // operator_shape already validated equal packed extents. Keep
                // the new row stride and borrow only the original address.
                values[birth].data=values[node.a].data;
                values[birth].writable=0;
                ++reshape_views;
                continue;
            }
            if (removed_transposes) {
                if (node.op==AXON_OP_TRANSPOSE && !uses[birth] && i+1<nodes.size()) continue;
                if (node.op==AXON_OP_BATCH_MATMUL && !uses[node.b]) {
                    node.op=AXON_OP_BATCH_MATMUL_T;
                    node.b=nodes[node.b-n].a;
                }
            }
            std::unique_ptr<detail::CudaKernel> linear;
            unsigned activation=0;
            // Bind the bias address only for a stable external vector.
            // Native leases keep this storage alive through CUDA replay.
            if ((flags & cuda_options::fuse_linear_bias) && node.op==AXON_OP_BATCH_MATMUL_T &&
                node.batches==1 && i+1<nodes.size() && uses[birth]==1 &&
                nodes[i+1].op==AXON_OP_ADD_BIAS && nodes[i+1].a==birth && nodes[i+1].b<n) {
                const auto& bias=values[nodes[i+1].b];
                auto op=numeric_options(AXON_NUMERIC_MATMUL,y.precision,values[birth].columns);
                op.m=values[node.a].rows;
                op.k=op.lda=op.ldb=values[node.a].columns;
                const bool relu=(flags & cuda_options::fuse_mlp) && y.precision==32 &&
                                i+2<nodes.size() && uses[birth+1]==1 &&
                                nodes[i+2].op==AXON_OP_RELU && nodes[i+2].a==birth+1;
                std::lock_guard guard(state->lane[0]);
                linear=state->engine->prepare_linear(op,bias.data,relu);
                require(!relu || bool(linear), "cuBLASLt ReLU+bias epilogue unavailable",
                        AXON_NUMERIC_UNAVAILABLE);
                if (linear) {
                    ++fused_biases;
                    ++i;
                    if (relu) {
                        activation=detail::lowered_bias_relu;
                        ++fused_relus;
                        ++i;
                    }
                }
            }
            // A single row can also serve as the following norm's gamma or
            // beta. Require one operand use, not just one consuming node.
            const bool mlp=!linear && (flags & cuda_options::fuse_mlp) && y.precision==32 &&
                           i+1<nodes.size() && uses[birth]==1 && last[birth]==birth+1 &&
                           nodes[i+1].a==birth;
            const bool residual64=mlp && node.op==AXON_OP_ADD && nodes[i+1].op==AXON_OP_LAYER_NORM &&
                                  values[birth].columns==64 && values[birth].rows<=UINT_MAX/64;
            const bool folded=!residual64 && (flags & cuda_options::fuse_add_norm) && node.op==AXON_OP_ADD &&
                i+1<nodes.size() && last[birth]==birth+1 && nodes[i+1].op==AXON_OP_LAYER_NORM &&
                nodes[i+1].a==birth && nodes[i+1].b==UINT64_MAX && nodes[i+1].c==UINT64_MAX;
            if (residual64) {
                node.epsilon=nodes[++i].epsilon;
                ++fused_residuals;
            } else if (folded) {
                node.op=AXON_OP_ADD_LAYER_NORM;
                node.epsilon=nodes[++i].epsilon;
            } else if (mlp && node.op==AXON_OP_ADD_BIAS && nodes[i+1].op==AXON_OP_RELU &&
                       values[birth].rows<=UINT_MAX/values[birth].columns) {
                activation=detail::lowered_bias_relu;
                ++fused_relus;
                ++i;
            }
            // Keep birth at the producer so neither source is recycled into
            // its own destination. No new externally addressable op codes.
            if ((flags & cuda_options::specialized_rows) && !linear && !folded && !residual64 && !activation &&
                y.precision==32 && i+1<nodes.size() && last[birth]==birth+1) {
                const auto& next=nodes[i+1];
                const auto& shape=values[node.a];
                if (node.op==AXON_OP_ADD_BIAS && next.op==AXON_OP_SILU && next.a==birth &&
                    shape.rows<=UINT_MAX/shape.columns) {
                    activation=detail::lowered_bias_silu;
                    ++fused_silus;
                    ++i;
                } else if (node.op==AXON_OP_REPEAT_ROWS && next.a==birth && next.b!=birth &&
                           (next.op==AXON_OP_BROADCAST_MUL || next.op==AXON_OP_BROADCAST_ADD) &&
                           detail::packed_kernel(flags,32,next.op,shape.rows,shape.columns,values[birth].rows)) {
                    const auto source=node.a;
                    node=next;
                    node.a=source;
                    ++fused_repeats;
                    ++i;
                }
            }
            auto& dst=values[n+i];
            if (i+1==nodes.size()) dst=y;
            else {
                auto slot=buffers.size();
                for (std::size_t candidate=0;candidate<buffers.size();++candidate) {
                    const auto& capacity=buffers[candidate].desc_;
                    if (busy_until[candidate]<birth && detail::region_fits(capacity,dst) &&
                        (slot==buffers.size() || capacity.bytes<buffers[slot].desc_.bytes))
                        slot=candidate;
                }
                if (slot==buffers.size()) {
                    require(dst.bytes<=SIZE_MAX-bytes,"operator scratch overflow",AXON_OVERFLOW);
                    bytes+=dst.bytes;
                    buffers.push_back(ctx.empty(dst));
                    busy_until.push_back(0);
                }
                busy_until[slot]=last[n+i];
                dst.data=buffers[slot].desc_.data;
                dst.writable=1;
                dst.bytes=extent(dst);
            }
            auto value=[&](auto id) { return id==UINT64_MAX ? Desc{} : values[id]; };
            // The selected Lt algorithms may all require zero workspace.
            // Plain batched GEMM still installs the full shared reservation.
            needs_blas_workspace |= linear ? linear->workspace_bytes()!=0 : batched_product(node.op);
            steps.push_back({node,values[node.a],value(node.b),value(node.c),dst,folded,residual64,activation,
                             residual64 ? value(nodes[i].b) : Desc{},residual64 ? value(nodes[i].c) : Desc{},
                             std::move(linear)});
        }
        if (needs_blas_workspace || pool_scratch) {
            std::lock_guard guard(state->lane[0]);
            if (needs_blas_workspace) prepare_batch_workspace(*state);
            else if (!prepare_pool_workspace(*state)) {
                // Freeze this decision before capture. A later operation
                // reserving workspace must not alter this plan's launches.
                flags &= ~detail::pool_mask;
                pool_scratch = 0;
            }
        }
    }

    void enqueue() {
        for (const auto& s : steps) {
            if (s.linear)
                s.linear->execute(s.a.data,s.b.data,s.y.data,state->blas_workspace.data.get());
            else if (s.residual64)
                state->engine->residual_norm64(s.a.data,s.b.data,s.gamma.data,s.beta.data,
                                               s.y.data,int(s.a.rows),s.node.epsilon);
            else {
                auto launch_flags=s.folded ? flags : flags & ~cuda_options::fuse_add_norm;
                launch_flags|=s.activation;
                submit_operator(*state,s.node,s.a,s.b,s.c,s.y,launch_flags);
            }
        }
    }
    void execute(bool require_replay=false, const detail::OperatorExchange* exchange=nullptr) {
        if (active.test_and_set(std::memory_order_acquire))
            throw NumericError(AXON_NUMERIC_BUSY,"operator chain busy");
        struct Release {
            Storage& plan;
            ~Release() {
                for (auto& lease : plan.leases) lease=ArrayRead{};
                plan.active.clear(std::memory_order_release);
            }
        } release{*this};
        require(!require_replay || (requested && !disabled && chained.load()),
                "CUDA replay was not requested, warmed, or available", AXON_NUMERIC_UNAVAILABLE);
        const Array* source=exchange ? exchange->input : nullptr;
        Array* destination=exchange ? exchange->output : nullptr;
        auto& dynamic=inputs.front();
        if (exchange) {
            const auto owned=[&](const Array& a) {
                return a && a.storage_->state==state && a.storage_->gpu.data &&
                       a.desc_.stride==a.desc_.columns && a.desc_.bytes==a.storage_->full_bytes &&
                       a.desc_.data==a.storage_->gpu.data.get();
            };
            require(!state->config.copy_never && (source || destination) && owned(output) &&
                    std::ranges::all_of(inputs,owned), "expected whole AXON-owned exchange bindings");
            if (source) {
                require(dynamic.desc_.writable && !dynamic.immutable() && owned(*source) &&
                        source->pinned() && same_shape(source->desc_,dynamic.desc_),
                        "expected matching packed pinned chain input and writable device input");
                for (std::size_t i=1;i<inputs.size();++i)
                    require(inputs[i].storage_!=dynamic.storage_ && !overlap(inputs[i].desc_,dynamic.desc_),
                            "changing chain input aliased", AXON_ALIAS);
            }
            if (destination)
                require(owned(*destination) && destination->pinned() && destination->desc_.writable &&
                        !destination->immutable() && same_shape(destination->desc_,output.desc_),
                        "expected matching packed pinned chain output");
            if (source && destination)
                require(source->storage_!=destination->storage_ && !overlap(source->desc_,destination->desc_),
                        "pinned chain endpoints share storage", AXON_ALIAS);
        }
        Access read(source ? source->storage_.get() : nullptr,false);
        require(!source || (source->generation() && source->storage_->full_generation),
                "unwritten or partially published pinned chain input");
        Access upload(source ? dynamic.storage_.get() : nullptr,true,dynamic.desc_.bytes);
        Access download(destination ? destination->storage_.get() : nullptr,true,
                        destination ? destination->desc_.bytes : 0);
        for (std::size_t i=source ? 1 : 0;i<inputs.size();++i) {
            int status;
            leases[i]=inputs[i].try_read(status);
            require(bool(leases[i]),"cannot lease operator input",status);
            require(!exchange || (inputs[i].generation() && inputs[i].storage_->full_generation),
                    "unwritten or partially published resident chain input");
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
            require(!require_replay || bool(replay), "required CUDA graph capture failed",
                    AXON_NUMERIC_UNAVAILABLE);
            // Capture fixes only the computation. Callers may rotate pinned
            // endpoints or execute directly on the resident arrays next.
            if (source) {
                exchange->mark(0);
                gpu.copy(dynamic.desc_.data,source->desc_.data,dynamic.desc_.bytes,Transfer::h2d,false);
                exchange->mark(1);
            }
            if (replay) replay->launch();
            else enqueue();
            if (exchange) {
                exchange->mark(2);
                if (destination)
                    gpu.copy(destination->desc_.data,output.desc_.data,output.desc_.bytes,Transfer::d2h,false);
                exchange->mark(3);
                gpu.finish_exchange(false);
            } else gpu.synchronize(false);
        } catch (...) {
            output.storage_->valid=false;
            if (source) dynamic.storage_->valid=false;
            if (destination) destination->storage_->valid=false;
            disabled=true;
            auto failed=std::move(replay);
            try { gpu.synchronize(false); }
            catch (...) {
                // A failed drain may leave the stream reading the source or
                // writing the destination. Do not let any alias recycle them.
                gpu.quarantine();
                output.storage_->quarantined=true;
                for (auto& x:inputs) x.storage_->quarantined=true;
                if (source) source->storage_->quarantined=true;
                if (destination) destination->storage_->quarantined=true;
                throw;
            }
            throw;
        }
        state->traffic.calls+=steps.size();
        if (source) {
            state->traffic.h2d+=dynamic.desc_.bytes;
            upload.publish();
        }
        if (destination) {
            state->traffic.d2h+=output.desc_.bytes;
            download.publish();
        }
        if (exchange) ++exchanges;
        write.publish();
        if (replay) ++replays;
        else ++chained;
    }
};
#endif

OperatorChain ArrayContext::prepare_operators(std::span<const OperatorNode> nodes,
        std::span<const Array> inputs, Array& out, bool replay) const {
    return prepare_operators(nodes,inputs,out,replay,state_->config.optimization_flags & detail::row_mask);
}

OperatorChain ArrayContext::prepare_operators(std::span<const OperatorNode> nodes,
        std::span<const Array> inputs, Array& out, bool replay, unsigned flags) const {
#ifdef AXON_HAS_CUDA_OPS
    require(!(flags & ~detail::row_mask) && std::popcount(flags & detail::pool_mask)<=1,
            "unknown or conflicting CUDA operator flags");
    using Storage=OperatorChain::Storage;
    return OperatorChain(std::allocate_shared<Storage>(memory::BudgetAllocator<Storage>{state_->host},
                                                       *this,nodes,inputs,out,replay,flags));
#else
    (void)nodes; (void)inputs; (void)out; (void)replay; (void)flags;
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

void OperatorChain::execute_replay() const {
#ifdef AXON_HAS_CUDA_OPS
    storage_->execute(true);
#else
    throw NumericError(AXON_NUMERIC_UNAVAILABLE,"operators disabled");
#endif
}

void detail::OperatorExchange::run(const OperatorChain& chain, bool require_replay) const {
#ifdef AXON_HAS_CUDA_OPS
    require(bool(chain.storage_), "empty operator chain");
    chain.storage_->execute(require_replay,this);
#else
    (void)chain; (void)require_replay;
    throw NumericError(AXON_NUMERIC_UNAVAILABLE,"operators disabled");
#endif
}

void OperatorChain::run_pinned(const Array& input, Array& output, bool require_replay) const {
    detail::OperatorExchange{&input,&output}.run(*this,require_replay);
}

void OperatorChain::run_from_pinned(const Array& input, bool require_replay) const {
    detail::OperatorExchange{&input,nullptr}.run(*this,require_replay);
}

void OperatorChain::run_to_pinned(Array& output, bool require_replay) const {
    detail::OperatorExchange{nullptr,&output}.run(*this,require_replay);
}

std::size_t OperatorChain::intermediate_bytes() const noexcept {
#ifdef AXON_HAS_CUDA_OPS
    return storage_ ? storage_->bytes : 0;
#else
    return 0;
#endif
}

std::size_t OperatorChain::fused_biases() const noexcept {
#ifdef AXON_HAS_CUDA_OPS
    return storage_ ? storage_->fused_biases : 0;
#else
    return 0;
#endif
}

std::size_t OperatorChain::fused_mlp() const noexcept {
#ifdef AXON_HAS_CUDA_OPS
    return storage_ ? storage_->fused_relus + storage_->fused_residuals : 0;
#else
    return 0;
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
        << ",\"shared_blas_bytes\":" << (s.needs_blas_workspace || s.pool_scratch ? detail::operator_workspace_bytes : 0)
        << ",\"pool_scratch_bytes\":" << s.pool_scratch
        << ",\"removed_transposes\":" << s.removed_transposes
        << ",\"reshape_views\":" << s.reshape_views
        << ",\"specialized_rows\":" << (s.flags & cuda_options::specialized_rows ? "true" : "false")
        << ",\"fused_repeats\":" << s.fused_repeats << ",\"fused_silus\":" << s.fused_silus
        << ",\"fused_relus\":" << s.fused_relus << ",\"fused_residuals\":" << s.fused_residuals
        << ",\"fused_biases\":" << s.fused_biases
        << ",\"operator_kernels\":[";
    for (std::size_t i=0;i<s.steps.size();++i) {
        const auto& step=s.steps[i];
        const auto op=step.node.op;
        const char* name=batched_product(op) ? "strided_batched" : "rows";
        if (op==AXON_OP_TRANSPOSE)
            name=detail::tiled_transpose(s.flags,step.a.rows,step.a.columns) ?
                 "transpose_tiled" : "transpose";
        if (step.folded) name="add_layer_norm_rounded";
        if (step.linear) name="cublaslt_bias";
        if (op==AXON_OP_ADD_BIAS) name="add_bias";
        if (const auto* compact=detail::compact_kernel(s.flags,step.a.precision,op)) name=compact;
        if (const auto* warp=detail::warp_kernel(s.flags,step.a.precision,op,step.a.columns)) name=warp;
        if (detail::packed_op(op)) {
            static constexpr const char* packed_names[]{
                "reshape","slice_cols","repeat_rows","batch_transpose","swap_groups",
                "broadcast_mul","broadcast_add","where_cols","slice_rows","group_sum"};
            static_assert(std::size(packed_names)==AXON_OP_GROUP_SUM-AXON_OP_RESHAPE+1);
            name=packed_names[op-AXON_OP_RESHAPE];
            if (const auto* packed=detail::packed_kernel(s.flags,step.a.precision,op,
                                                         step.a.rows,step.a.columns,step.y.rows))
                name=packed;
        }
        if (step.activation==detail::lowered_bias_silu) name="bias_silu";
        if (step.activation==detail::lowered_bias_relu)
            name=step.linear ? "cublaslt_relu_bias" : "bias_relu";
        if (step.residual64) name="residual_norm64";
        if (op==AXON_OP_MASKED_POOL) {
            name="masked_pool";
            if (pool_bytes(s.flags,step.a,step.y)) {
                if (s.flags & cuda_options::fused_pool_64) name="masked_pool_fused_64";
                else if (s.flags & cuda_options::fused_pool_128) name="masked_pool_fused_128";
                else if (s.flags & cuda_options::fused_pool_256) name="masked_pool_fused_256";
                else name="masked_pool_parallel";
            }
        }
        if (i) out << ',';
        out << '"' << name << '"';
    }
    out << "],\"linear_algorithms\":[";
    bool first=true;
    for (const auto& step : s.steps) {
        if (!step.linear) continue;
        if (!first) out << ',';
        first=false;
        out << step.linear->optimization();
    }
    out << ']'
        << ",\"pinned_exchanges\":" << s.exchanges
        << ",\"captures\":" << s.captures << ",\"capture_failures\":" << s.capture_failures
        << ",\"chained_calls\":" << chained << ",\"replay_calls\":" << replay
        << ",\"completion_waits\":" << chained+replay << '}';
    return out.str();
#else
    throw NumericError(AXON_NUMERIC_UNAVAILABLE,"operators disabled");
#endif
}
