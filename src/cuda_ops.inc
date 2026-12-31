// One lazily loaded module and one strided-batched BLAS handle per engine.
// The caller holds ArrayState::lane[0] through synchronous completion.
CUfunction transpose_functions[2]{}, partial_functions[2]{}, finish_functions[2]{};
CUfunction stats_functions[2]{}, weighted_functions[2]{};
CUfunction packed_function{}, repeat_grid{}, add_rows{}, mul_rows{}, bias_silu_function{};
CUfunction bias_relu_function{}, residual_norm64_function{};
CUfunction compact_functions[AXON_OP_SOFTPLUS+1]{};
CUfunction warp_functions[AXON_OP_LAYER_NORM+1]{};
CUfunction subwarp_functions[AXON_OP_LAYER_NORM+1]{};
CUfunction warp_fp32_norm{};
void load_ops() {
    if (!ops_module) {
        static const char ptx[] =
#include "axon_cuda_ops.inc"
        ;
        check(cuModuleLoadData(&ops_module,ptx),"load AXON operators");
    }
}
void residual_norm64(const void* a,const void* residual,const void* gamma,const void* beta,
                     void* y,int rows,double eps) override {
    submit(false,[&](Lane& lane) {
        require(rows>0 && unsigned(rows)<=UINT_MAX/64 && eps>0 && float(eps)>0 &&
                eps<=std::numeric_limits<float>::max(), "invalid residual norm shape or epsilon");
        const auto row_bytes=64*sizeof(float), bytes=row_bytes*rows;
        auto valid=[&](const void* v,std::size_t n) {
            return contains(v,n) && !(address(v)%alignof(float)) && !overlap(v,n,y,bytes);
        };
        require(contains(y,bytes) && !(address(y)%alignof(float)) &&
                valid(a,bytes) && valid(residual,bytes) && (!gamma || valid(gamma,row_bytes)) &&
                (!beta || valid(beta,row_bytes)), "invalid residual norm binding");
        load_ops();
        auto& fn=residual_norm64_function;
        if (!fn) check(cuModuleGetFunction(&fn,ops_module,"residual_norm64"),"load residual norm");
        float tolerance=float(eps);
        void* params[]{&a,&residual,&gamma,&beta,&y,&rows,&tolerance};
        check(cuLaunchKernel(fn,1+(rows-1)/4,1,1,128,1,1,0,lane.stream,params,nullptr),
              "launch residual norm");
    });
}
void apply(unsigned op, const void* a, const void* b, const void* c, void* y,
           unsigned precision, int rows, int cols, int width, int batches,
           double eps, double scale, void* scratch, unsigned flags,
           int b_rows, int b_cols, int out_rows) override {
    submit(false,[&](Lane& lane) {
        if (op==AXON_OP_BATCH_MATMUL || op==AXON_OP_BATCH_MATMUL_T) {
            if (!batch_handle) {
                check(cublasCreate(&batch_handle), "create batched BLAS");
                try {
                    check(cublasSetStream(batch_handle,lane.stream),"set batch stream");
                    check(cublasSetMathMode(batch_handle,CUBLAS_PEDANTIC_MATH),"set batch precision");
                    check(cublasSetWorkspace(batch_handle,scratch,operator_workspace_bytes),"set batch workspace");
                } catch (...) {
                    cublasDestroy(std::exchange(batch_handle,nullptr));
                    throw;
                }
            }
            const auto trans = op==AXON_OP_BATCH_MATMUL_T ? CUBLAS_OP_T : CUBLAS_OP_N;
            auto multiply = [&]<class T>(T one, auto gemm) {
                const T zero=0;
                const long long height=rows/batches;
                // Row-major Y = A B is column-major Y^T = B^T A^T.
                check(gemm(batch_handle,trans,CUBLAS_OP_N,width,int(height),cols,&one,
                           static_cast<const T*>(b),trans==CUBLAS_OP_N ? width : cols,
                           static_cast<long long>(width)*cols,
                           static_cast<const T*>(a),cols,height*cols,&zero,
                           static_cast<T*>(y),width,height*width,batches),"batched GEMM");
            };
            if (precision==32) multiply(1.0f,cublasSgemmStridedBatched);
            else multiply(1.0,cublasDgemmStridedBatched);
            return;
        }
        load_ops();
        if (const auto* name=warp_kernel(flags,precision,op,cols)) {
            constexpr auto limit=std::numeric_limits<float>::max();
            require(rows>0 && cols>0 && batches==1 && out_rows==rows &&
                    width==(op==AXON_OP_SUM ? 1 : cols) && unsigned(rows)<=UINT_MAX/unsigned(cols) &&
                    eps>0 && eps<=limit && float(eps)>0 && scale>=-limit && scale<=limit,
                    "invalid warp row parameters");
            const auto in_bytes=size_t(rows)*cols*sizeof(float);
            const auto out_bytes=size_t(rows)*width*sizeof(float);
            const auto affine_bytes=size_t(cols)*sizeof(float);
            auto affine_ok=[&](const void* v) {
                return !v || (op==AXON_OP_LAYER_NORM && contains(v,affine_bytes) &&
                              !overlap(v,affine_bytes,y,out_bytes));
            };
            require(contains(a,in_bytes) && contains(y,out_bytes) &&
                    !((address(a)|address(b)|address(c)|address(y))%alignof(float)) &&
                    !overlap(a,in_bytes,y,out_bytes) && affine_ok(b) && affine_ok(c),
                    "invalid warp row binding");
            // Distinct entries can be prepared on the same context in either order.
            const bool narrow=subwarp(flags,precision,op,cols);
            auto& fn=narrow ? subwarp_functions[op] :
                     (op==AXON_OP_LAYER_NORM && (flags & fp32_moments_mask))
                     ? warp_fp32_norm : warp_functions[op];
            if (!fn) check(cuModuleGetFunction(&fn,ops_module,name),"load warp row operator");
            float tolerance=float(eps), multiplier=float(scale);
            void* params[]{&a,&b,&c,&y,&rows,&cols,&tolerance,&multiplier};
            check(cuLaunchKernel(fn,1+(rows-1)/(narrow ? 16 : 4),1,1,128,1,1,0,lane.stream,params,nullptr),
                  "launch warp row operator");
            return;
        }
        if (const auto* name=compact_kernel(flags,precision,op)) {
            require(rows>0 && cols>0 && width==cols && out_rows==rows &&
                    unsigned(rows)<=UINT_MAX/unsigned(cols),"invalid compact pointwise count");
            unsigned count=unsigned(rows)*unsigned(cols);
            const auto bytes=size_t(count)*sizeof(float);
            const bool bias=op==AXON_OP_ADD_BIAS;
            const bool binary=bias || op==AXON_OP_ADD || op==AXON_OP_MUL;
            const auto rhs_bytes=bias ? size_t(cols)*sizeof(float) : bytes;
            require(contains(a,bytes) && contains(y,bytes) && !c &&
                    !((address(a)|address(b)|address(y))%alignof(float)) &&
                    !overlap(a,bytes,y,bytes) &&
                    (binary ? b_rows==(bias ? 1 : rows) && b_cols==cols &&
                              contains(b,rhs_bytes) && !overlap(b,rhs_bytes,y,bytes) : !b),
                    "invalid compact pointwise binding");
            auto& fn=(flags & lowered_bias_silu) ? bias_silu_function :
                     (flags & lowered_bias_relu) ? bias_relu_function : compact_functions[op];
            if (!fn) check(cuModuleGetFunction(&fn,ops_module,name),"load compact pointwise operator");
            constexpr unsigned block=128;
            void* params[]{&a,&b,&y,&count,&cols};
            check(cuLaunchKernel(fn,1+(count-1)/block,1,1,block,1,1,0,lane.stream,params,nullptr),
                  "launch compact pointwise operator");
            return;
        }
        if (packed_op(op)) {
            if (const auto* name=packed_kernel(flags,precision,op,rows,cols,out_rows)) {
                const bool repeating=op==AXON_OP_REPEAT_ROWS;
                const auto copies=out_rows/rows;
                // A folded broadcast receives the original, shorter matrix.
                // Revalidate both the input extent and the expanded output.
                const auto in_bytes=size_t(rows)*cols*sizeof(float);
                const auto out_bytes=in_bytes*copies;
                const auto rhs_bytes=size_t(b_rows)*b_cols*sizeof(float);
                require(width==cols && batches>0 && !c &&
                        !((address(a)|address(b)|address(y))%alignof(float)) &&
                        contains(a,in_bytes) && contains(y,out_bytes) && !overlap(a,in_bytes,y,out_bytes) &&
                        (repeating ? !b && batches==copies :
                         b_rows>0 && b_rows<=out_rows/batches && out_rows%(b_rows*batches)==0 &&
                         (b_cols==1 || b_cols==cols) && contains(b,rhs_bytes) &&
                         !overlap(b,rhs_bytes,y,out_bytes)), "invalid specialized packed binding");
                auto& fn=repeating ? repeat_grid : (op==AXON_OP_BROADCAST_MUL ? mul_rows : add_rows);
                if (!fn) check(cuModuleGetFunction(&fn,ops_module,name),"load specialized packed operator");
                if (repeating) {
                    int count=rows*cols;
                    void* params[]{&a,&y,&count};
                    check(cuLaunchKernel(fn,1+(count-1)/128,copies,1,128,1,1,0,lane.stream,params,nullptr),
                          "launch repeat rows grid");
                } else {
                    void* params[]{&a,&b,&y,&cols,&batches,&b_rows,&b_cols};
                    const unsigned block=cols<=32 ? 32 : cols<=64 ? 64 : 128;
                    check(cuLaunchKernel(fn,rows,copies,1,block,1,1,0,lane.stream,params,nullptr),
                          "launch row broadcast");
                }
                return;
            }
            require((op!=AXON_OP_BROADCAST_ADD && op!=AXON_OP_BROADCAST_MUL) || rows==out_rows,
                    "expanded broadcast requires a specialized grid");
            // packed_shape validated every matrix and the integer offset
            // before narrowing. No operation addresses more than 2^28 items.
            if (!packed_function)
                check(cuModuleGetFunction(&packed_function,ops_module,"packed32"),"load packed FP32 operator");
            int count=out_rows*width, offset=int(scale);
            void* params[]{&op,&a,&b,&c,&y,&count,&rows,&cols,&width,&batches,&offset,&b_rows,&b_cols};
            check(cuLaunchKernel(packed_function,(count+255)/256,1,1,256,1,1,0,lane.stream,params,nullptr),
                  "launch packed FP32 operator");
            return;
        }
        auto load = [&](CUfunction (&functions)[2], const char* fp32, const char* fp64) {
            auto& fn = functions[precision==64];
            if (!fn) check(cuModuleGetFunction(&fn,ops_module,precision==32?fp32:fp64),"load CUDA operator");
            return fn;
        };
        if (op==AXON_OP_TRANSPOSE && tiled_transpose(flags,rows,cols)) {
            auto transpose = load(transpose_functions,"transpose32","transpose64");
            const auto tiles = ((rows+31LL)/32)*((cols+31LL)/32);
            void* params[]{&a,&y,&rows,&cols};
            check(cuLaunchKernel(transpose,unsigned(std::min(tiles,65535LL)),1,1,32,8,1,0,
                                 lane.stream,params,nullptr),"launch tiled transpose");
            return;
        }
        const bool parallel = op==AXON_OP_MASKED_POOL && scratch &&
            pool_workspace(flags,rows,cols,width,precision,operator_workspace_bytes);
        const bool fused = parallel && (flags & fused_pool_mask);
        auto fn = fused ? load(stats_functions,"stats32","stats64") :
                          load(row_functions,"rows32","rows64");
        CUfunction partial{}, finish{};
        if (parallel) {
            partial = fused ? load(weighted_functions,"weighted32","weighted64") :
                              load(partial_functions,"partial32","partial64");
            finish = load(finish_functions,"finish32","finish64");
        }
        auto launch = [&](auto tolerance, auto multiplier) {
            unsigned kind = parallel ? unsigned(AXON_OP_MASKED_SOFTMAX) : op;
            int stride = parallel ? cols : width;
            void* result = parallel ? scratch : y;
            int rounded = (flags & 128u) != 0;
            void* params[]{&kind,&a,&b,&c,&result,&rows,&cols,&stride,&tolerance,&multiplier,&rounded};
            void* stats[]{&a,&b,&scratch,&cols,&multiplier};
            check(cuLaunchKernel(fn,rows,1,1,256,1,1,0,lane.stream,fused ? stats : params,nullptr),
                  "launch AXON rows");
        };
        if (precision==32) launch(float(eps),float(scale));
        else launch(eps,scale);
        if (parallel) {
            int tokens = pool_tile_tokens(flags);
            int tiles = (cols-1)/tokens+1;
            unsigned groups = (width+31)/32;
            void* sums = static_cast<char*>(scratch)+size_t(rows)*pool_prefix(flags,cols)*(precision/8);
            float multiplier=float(scale);
            // The first seven parameters are common to both partial kernels.
            void* first[]{&scratch,&c,&sums,&cols,&width,&tiles,&tokens,&a,&b,
                          precision==32 ? static_cast<void*>(&multiplier) : static_cast<void*>(&scale)};
            void* last[]{&sums,&y,&width,&tiles};
            check(cuLaunchKernel(partial,rows*tiles,groups,1,256,1,1,0,lane.stream,first,nullptr),
                  "launch masked pool partial sums");
            check(cuLaunchKernel(finish,rows,groups,1,256,1,1,0,lane.stream,last,nullptr),
                  "launch masked pool reduction");
        }
    });
}
