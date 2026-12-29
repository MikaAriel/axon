// Synchronous CPU stand-ins for the small inference fixtures. Exercise the
// real storage, lane selection and capture error paths without a CUDA driver.
// No hardware ordering, SM partition or latency assertion comes from here.
#include "cuda_driver_stubs.hpp"
#include "cuda_engine.hpp"
#include <axon/array.hpp>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <sstream>

extern "C" {
CUresult cuEventElapsedTime(float* ms, CUevent, CUevent) {
    *ms=0;
    return CUDA_SUCCESS;
}
CUresult cuStreamGetCtx(CUstream, CUcontext* ctx) {
    *ctx=reinterpret_cast<CUcontext>(1);
    return CUDA_SUCCESS;
}
}

namespace axon::detail {
namespace {
void product(const float* a, const float* b, float* y, int m, int k, int n, bool transpose) {
    for (int i=0; i<m; ++i) {
        for (int j=0; j<n; ++j) {
            float sum=0;
            for (int p=0; p<k; ++p)
                sum+=a[i*k+p]*b[transpose ? j*k+p : p*n+j];
            y[i*n+j]=sum;
        }
    }
}

struct Product final : CudaKernel {
    NumericOptions options;
    bool lt;
    Product(NumericOptions o, unsigned flags) : options(o),
        // Inject a single available algorithm, slot 1 with zero workspace.
        lt(flags==(cuda_options::blas_lt | 1u<<8 | 1u<<16)) {}
    std::size_t workspace_bytes() const override { return lt ? 0 : operator_workspace_bytes; }
    bool uses_blas_lt() const noexcept override { return lt; }
    std::string optimization() const override {
        return lt ? R"({"backend":"cublaslt","slot":1,"budget_bytes":0})" : R"({"backend":"cublas"})";
    }
    void execute(const void* a, const void* b, void* y, void* workspace, unsigned) override {
        if (lt==bool(workspace)) throw std::runtime_error("unexpected mock workspace");
        product(static_cast<const float*>(a),static_cast<const float*>(b),static_cast<float*>(y),
                options.m,options.k,options.n,false);
    }
};

struct Replay final : CudaReplay {
    void (*call)(void*);
    void* arg;
    Replay(void (*fn)(void*), void* ptr) : call(fn),arg(ptr) {}
    void launch() override { call(arg); }
};

struct HostEngine final : CudaEngine {
    CudaConfig config;
    std::atomic<unsigned> chunks[2]{};
    explicit HostEngine(CudaConfig c) : config(c) {}
    std::shared_ptr<void> allocate(std::size_t bytes, bool) override {
        return std::shared_ptr<unsigned char[]>(new unsigned char[bytes]());
    }
    std::unique_ptr<CudaKernel> prepare(const NumericOptions& op, bool, unsigned flags) override {
        return std::make_unique<Product>(op,flags);
    }
    void copy(void* d, const void* s, std::size_t n, Transfer, bool bulk) override {
        chunks[bulk]+=bulk && config.chunk_bytes ? 1+(n-1)/config.chunk_bytes : 1;
        std::memcpy(d,s,n);
    }
    void synchronize(bool) override {}
    std::uintptr_t stream(bool bulk) const override { return bulk ? 1 : 2; }
    std::string diagnostics() const override {
        std::ostringstream out;
        out << R"({"mock":true,"requested_latency_sms":)" << config.latency_sms
            << R"(,"latency_polls":)" << config.latency_polls
            << R"(,"bulk_polls":)" << config.bulk_polls
            << R"(,"chunks_per_wait":)" << config.chunks_per_wait
            << R"(,"latency_chunks":)" << chunks[0].load()
            << R"(,"bulk_chunks":)" << chunks[1].load() << '}';
        return out.str();
    }
    const std::string& uuid_bytes() const noexcept override { static std::string s; return s; }
    bool owns(const void*, std::size_t) const override { return true; }
    bool mapped_io() const noexcept override { return false; }
    std::unique_ptr<CudaReplay> capture(bool, void (*fn)(void*), void* arg) override {
        if (config.chunk_bytes || config.latency_sms) return {};
        return std::make_unique<Replay>(fn,arg);
    }
    void apply(unsigned op, const void* aa, const void* bb, const void*, void* yy, unsigned,
               int m, int k, int n, int, double eps, double, void*, unsigned) override {
        const auto* a=static_cast<const float*>(aa);
        const auto* b=static_cast<const float*>(bb);
        auto* y=static_cast<float*>(yy);
        if (op==AXON_OP_BATCH_MATMUL || op==AXON_OP_BATCH_MATMUL_T) {
            product(a,b,y,m,k,n,op==AXON_OP_BATCH_MATMUL_T);
            return;
        }
        for (int i=0; i<m*n; ++i) {
            switch (op) {
            case AXON_OP_RELU: y[i]=std::max(0.f,a[i]); break;
            case AXON_OP_TANH: y[i]=std::tanh(a[i]); break;
            case AXON_OP_SIGMOID: y[i]=1/(1+std::exp(-a[i])); break;
            case AXON_OP_SOFTPLUS: y[i]=a[i]>20 ? a[i] : std::log1p(std::exp(a[i])); break;
            case AXON_OP_ADD: y[i]=a[i]+b[i]; break;
            case AXON_OP_ADD_BIAS: y[i]=a[i]+b[i%n]; break;
            case AXON_OP_MUL: y[i]=a[i]*b[i]; break;
            case AXON_OP_ADD_LAYER_NORM: {
                if (n!=2) throw std::runtime_error("expected two-column mock residual");
                const double delta=((a[i]+b[i])-(a[i^1]+b[i^1]))/2;
                y[i]=delta/std::sqrt(delta*delta+eps);
                break;
            }
            default: throw std::runtime_error("unsupported mock operator");
            }
        }
    }
};
} // namespace

std::shared_ptr<CudaEngine> make_cuda_engine(const CudaConfig& config) {
    return std::make_shared<HostEngine>(config);
}
} // namespace axon::detail
