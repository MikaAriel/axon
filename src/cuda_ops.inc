// One lazily loaded module and one strided-batched BLAS handle per engine.
// The caller holds ArrayState::lane[0] through synchronous completion.
void apply(unsigned op, const void* a, const void* b, const void* c, void* y,
           unsigned precision, int rows, int cols, int width, int batches,
           double eps, double scale, void* scratch) override {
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
        auto& fn = row_functions[precision==64];
        if (!fn) check(cuModuleGetFunction(&fn,ops_module,precision==32?"rows32":"rows64"),"load row function");
        auto launch = [&](auto tolerance, auto multiplier) {
            void* params[]{&op,&a,&b,&c,&y,&rows,&cols,&width,&tolerance,&multiplier};
            check(cuLaunchKernel(fn,rows,1,1,256,1,1,0,lane.stream,params,nullptr),"launch AXON rows");
        };
        if (precision==32) launch(float(eps),float(scale));
        else launch(eps,scale);
    });
}
