// Synchronous CPU stand-ins for the small inference fixtures. Exercise the
// real storage, lane selection and capture error paths without a CUDA driver.
// No hardware ordering, SM partition or latency assertion comes from here.
#include "cuda_driver_stubs.hpp"
#include "cuda_engine.hpp"
#include "packed_shape.hpp"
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
// Faults apply to the next exchange on this caller only.
thread_local unsigned exchange_fault{};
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

struct Linear final : CudaKernel {
    NumericOptions op;
    const float* bias;
    bool relu;
    Linear(NumericOptions o, const void* p, bool active)
        : op(o), bias(static_cast<const float*>(p)), relu(active) {}
    // Exercise both scratch-free and workspace-dependent selections.
    std::size_t workspace_bytes() const override { return op.n==2 ? 0 : 1024; }
    void execute(const void* a, const void* b, void* out, void* work, unsigned) override {
        if (workspace_bytes() && !work) throw std::runtime_error("missing mock linear workspace");
        auto* y=static_cast<float*>(out);
        product(static_cast<const float*>(a),static_cast<const float*>(b),y,op.m,op.k,op.n,true);
        for (std::size_t i=0; i<op.m*op.n; ++i) {
            y[i]+=bias[i%op.n];
            if (relu && y[i]<0) y[i]=0;
        }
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
    std::atomic<unsigned> waits{}, finishes{};
    std::atomic<bool> poisoned{};
    explicit HostEngine(CudaConfig c) : config(c) {}
    std::shared_ptr<void> allocate(std::size_t bytes, bool) override {
        return std::shared_ptr<unsigned char[]>(new unsigned char[bytes]());
    }
    std::unique_ptr<CudaKernel> prepare(const NumericOptions& op, bool, unsigned flags) override {
        return std::make_unique<Product>(op,flags);
    }
    std::unique_ptr<CudaKernel> prepare_linear(const NumericOptions& op, const void* bias, bool relu) override {
        if (relu && op.n==1) return {};
        return std::make_unique<Linear>(op,bias,relu);
    }
    void copy(void* d, const void* s, std::size_t n, Transfer kind, bool bulk) override {
        chunks[bulk]+=bulk && config.chunk_bytes ? 1+(n-1)/config.chunk_bytes : 1;
        std::memcpy(d,s,n);
        if (kind==Transfer::d2h && exchange_fault==1) {
            exchange_fault=0;
            throw std::runtime_error("injected D2H failure");
        }
    }
    void synchronize(bool) override {
        ++waits;
        if (exchange_fault==2) {
            exchange_fault=0;
            throw std::runtime_error("injected drain failure");
        }
    }
    void finish_exchange(bool) override {
        ++finishes;
        if (exchange_fault==2) throw std::runtime_error("injected finish failure");
    }
    void quarantine() noexcept override { poisoned=true; }
    std::uintptr_t stream(bool bulk) const override { return bulk ? 1 : 2; }
    std::string diagnostics() const override {
        std::ostringstream out;
        out << R"({"mock":true,"requested_latency_sms":)" << config.latency_sms
            << R"(,"latency_polls":)" << config.latency_polls
            << R"(,"bulk_polls":)" << config.bulk_polls
            << R"(,"chunks_per_wait":)" << config.chunks_per_wait
            << R"(,"mock_poisoned":)" << (poisoned ? "true" : "false")
            << R"(,"mock_waits":)" << waits.load() << R"(,"mock_finishes":)" << finishes.load()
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
    void residual_norm64(const void* aa,const void* rr,const void* gg,const void* bb,
                         void* yy,int rows,double eps) override {
        const auto* a=static_cast<const float*>(aa);
        const auto* residual=static_cast<const float*>(rr);
        const auto* gamma=static_cast<const float*>(gg);
        const auto* beta=static_cast<const float*>(bb);
        auto* y=static_cast<float*>(yy);
        for (int r=0;r<rows;++r) {
            const auto at=std::size_t(r)*64;
            double values[64]{},mean{},square{};
            for (int j=0;j<64;++j) {
                values[j]=a[at+j]+residual[at+j];
                mean+=values[j]/64;
            }
            for (double v:values) square+=(v-mean)*(v-mean);
            const double inv=1/std::sqrt(square/64+float(eps));
            for (int j=0;j<64;++j)
                y[at+j]=float((values[j]-mean)*inv*(gamma ? gamma[j] : 1)+(beta ? beta[j] : 0));
        }
    }
    void apply(unsigned op, const void* aa, const void* bb, const void* cc, void* yy, unsigned,
               int m, int k, int n, int groups, double eps, double scale, void* scratch, unsigned flags,
               int b_rows, int b_cols, int out_rows) override {
        const auto* a=static_cast<const float*>(aa);
        const auto* b=static_cast<const float*>(bb);
        const auto* c=static_cast<const float*>(cc);
        auto* y=static_cast<float*>(yy);
        if (op==AXON_OP_BATCH_MATMUL || op==AXON_OP_BATCH_MATMUL_T) {
            if (!scratch) throw std::runtime_error("missing mock GEMM workspace");
            const int height=m/groups;
            for (int g=0; g<groups; ++g)
                product(a+g*height*k,b+g*k*n,y+g*height*n,height,k,n,op==AXON_OP_BATCH_MATMUL_T);
            return;
        }
        if (op==AXON_OP_SUM || op==AXON_OP_SOFTMAX || op==AXON_OP_LAYER_NORM) {
            for (int r=0; r<m; ++r) {
                const auto* row=a+r*k;
                double sum=0;
                for (int j=0; j<k; ++j) sum+=row[j];
                if (op==AXON_OP_SUM) y[r]=float(sum);
                else if (op==AXON_OP_SOFTMAX) {
                    double high=-INFINITY, denom=0;
                    for (int j=0; j<k; ++j) high=std::max(high,row[j]*scale);
                    for (int j=0; j<k; ++j) denom+=std::exp(row[j]*scale-high);
                    for (int j=0; j<k; ++j) y[r*k+j]=float(std::exp(row[j]*scale-high)/denom);
                } else {
                    const auto mean=sum/k;
                    double sq=0;
                    for (int j=0; j<k; ++j) sq+=(row[j]-mean)*(row[j]-mean);
                    for (int j=0; j<k; ++j)
                        y[r*k+j]=float((row[j]-mean)/std::sqrt(sq/k+eps)*(b ? b[j] : 1)+(c ? c[j] : 0));
                }
            }
            return;
        }
        if (packed_op(op)) {
            for (int r=0; r<out_rows; ++r) for (int j=0; j<n; ++j) {
                const int i=r*n+j;
                switch (op) {
                case AXON_OP_RESHAPE: y[i]=a[i]; break;
                case AXON_OP_SLICE_COLS: y[i]=a[r*k+int(scale)+j]; break;
                case AXON_OP_SLICE_ROWS: y[i]=a[(r+int(scale))*k+j]; break;
                case AXON_OP_REPEAT_ROWS: y[i]=a[(r%m)*k+j]; break;
                case AXON_OP_BATCH_TRANSPOSE: y[i]=a[(r/k*n+j)*k+r%k]; break;
                case AXON_OP_SWAP_GROUPS: y[i]=a[(r%groups*(m/groups)+r/groups)*k+j]; break;
                case AXON_OP_BROADCAST_MUL: y[i]=a[(r%m)*k+j]*b[(r/groups%b_rows)*b_cols+j%b_cols]; break;
                case AXON_OP_BROADCAST_ADD: y[i]=a[(r%m)*k+j]+b[(r/groups%b_rows)*b_cols+j%b_cols]; break;
                case AXON_OP_WHERE_COLS: y[i]=c[j]!=0 ? a[i] : b[i]; break;
                case AXON_OP_GROUP_SUM: {
                    double sum=0;
                    for (int g=0; g<groups; ++g) sum+=a[(r*groups+g)*k+j];
                    y[i]=float(sum);
                    break;
                }
                default: throw std::runtime_error("unsupported mock packed operator");
                }
            }
            return;
        }
        for (int i=0; i<m*n; ++i) {
            switch (op) {
            case AXON_OP_RELU: y[i]=a[i]<0 ? 0.f : a[i]; break;
            case AXON_OP_SILU: y[i]=a[i]/(1+std::exp(-a[i])); break;
            case AXON_OP_TANH: y[i]=std::tanh(a[i]); break;
            case AXON_OP_SIGMOID: y[i]=1/(1+std::exp(-a[i])); break;
            case AXON_OP_SOFTPLUS: y[i]=a[i]>20 ? a[i] : std::log1p(std::exp(a[i])); break;
            case AXON_OP_ADD: y[i]=a[i]+b[i]; break;
            case AXON_OP_ADD_BIAS: {
                const float z=a[i]+b[i%n];
                y[i]=(flags & lowered_bias_silu) ? z/(1.f+std::exp(-z)) :
                     ((flags & lowered_bias_relu) && z<0.f ? 0.f : z);
                break;
            }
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
