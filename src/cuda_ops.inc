// One lazily loaded module and one strided-batched BLAS handle per engine.
// The caller holds ArrayState::lane[0] through synchronous completion.
CUfunction transpose_functions[2]{}, partial_functions[2]{}, finish_functions[2]{};
CUfunction stats_functions[2]{}, weighted_functions[2]{};
void apply(unsigned op, const void* a, const void* b, const void* c, void* y,
           unsigned precision, int rows, int cols, int width, int batches,
           double eps, double scale, void* scratch, unsigned flags) override {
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
        if (!ops_module) {
            static const char ptx[] =
#include "axon_cuda_ops.inc"
            ;
            check(cuModuleLoadData(&ops_module,ptx),"load AXON operators");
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
