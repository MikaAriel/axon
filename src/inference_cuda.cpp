#include "inference_detail.hpp"

#include <axon/cuda_pipeline.hpp>
#include <cuda.h>
#include <array>
#include <chrono>
#include <cstring>
#include <optional>
#include <stdexcept>

namespace axon::inference::detail {
namespace {
using Pipeline = experimental::CudaGemmPipeline;

void check(CUresult code, const char* operation) {
    if (code == CUDA_SUCCESS) return;
    const char* error{};
    cuGetErrorName(code, &error);
    throw std::runtime_error(std::string(operation) + ": " + (error ? error : std::to_string(code)));
}

// Optional instrumentation on this engine's private stream. Intervals span
// synchronous AXON calls and can include host submission and wake-up gaps.
struct StreamTiming {
    struct Current {
        explicit Current(CUcontext ctx) { check(cuCtxPushCurrent(ctx), "push timing context"); }
        ~Current() {
            CUcontext previous{};
            cuCtxPopCurrent(&previous);
        }
        Current(const Current&) = delete;
    };
    CUstream stream{};
    CUcontext context{};
    std::array<CUevent,4> events{};
    std::array<std::uint64_t,3> last{};
    bool measured{};

    explicit StreamTiming(std::uintptr_t handle) : stream(reinterpret_cast<CUstream>(handle)) {
        check(cuStreamGetCtx(stream, &context), "query timing context");
        Current current(context);
        try {
            for (auto& event : events) check(cuEventCreate(&event, CU_EVENT_BLOCKING_SYNC), "create timing event");
        } catch (...) {
            destroy();
            throw;
        }
    }
    StreamTiming(const StreamTiming&) = delete;
    void destroy() noexcept {
        for (auto event : events) if (event) cuEventDestroy(event);
    }
    ~StreamTiming() {
        if (cuCtxPushCurrent(context) != CUDA_SUCCESS) return;
        destroy();
        CUcontext previous{};
        cuCtxPopCurrent(&previous);
    }
    void mark(unsigned index) {
        check(cuEventRecord(events[index], stream), "record timing event");
    }
    void finish() {
        mark(3);
        check(cuEventSynchronize(events[3]), "wait for timing event");
        for (unsigned i=0; i<last.size(); ++i) {
            float ms{};
            check(cuEventElapsedTime(&ms, events[i], events[i+1]), "read timing event");
            last[i]=std::uint64_t(double(ms)*1e6);
        }
        measured=true;
    }
    std::string diagnostics() const {
        if (!measured) return "null";
        return "{\"h2d\":" + std::to_string(last[0]) + ",\"operators\":" + std::to_string(last[1]) +
               ",\"d2h\":" + std::to_string(last[2]) + "}";
    }
};

ArrayContext context(const Options& options) {
    RuntimeOptions config;
    config.optimization=Optimization::manual;
    config.backend=Parallel::serial;
    config.max_threads=1;
    config.numeric_only=true;
    config.calibration_budget_bytes=0;
    config.profile=options.profile;
    Runtime runtime(config);
    runtime.initialize();
    return runtime.arrays({.device=options.device, .pinned_bytes=options.pinned_bytes,
                           .device_bytes=options.device_bytes});
}

ArrayDescriptor descriptor(Shape shape, int device) {
    return {nullptr,0,shape.rows,shape.cols,shape.cols,32,0,device,1};
}

// ArrayContext snapshots the constants once and owns all transfer endpoints.
// The addresses bound by OperatorChain remain fixed through graph replay.
class Resident final : public Backend {
    ArrayContext ctx;
    Array input, output, upload, download, rhs;
    std::optional<OperatorChain> chain;
    std::optional<ArrayPlan> product;
    std::optional<StreamTiming> timing;

public:
    Resident(const Model& model, const Options& options)
        : ctx(context(options)),
          input(ctx.empty(descriptor(model.shapes.front(), options.device))),
          output(ctx.empty(descriptor(model.shapes.back(), options.device))) {
        std::vector<Array> inputs{input};
        for (const auto& weight : model.weights) {
            auto d=descriptor(model.shapes[inputs.size()], -1);
            d.data=const_cast<float*>(weight.data());
            d.bytes=weight.size()*sizeof(float);
            d.writable=0;
            inputs.push_back(ctx.constant(ctx.borrow(d)));
        }
        if (options.flags == cuda_options::blas_lt) {
            rhs=inputs[1];
            product.emplace(ctx.prepare_matmul(input,rhs,output,options.flags));
        } else {
            chain.emplace(ctx.prepare_operators(model.nodes,inputs,output,options.replay,options.flags));
            if (arena_bytes()>options.arena_limit)
                throw std::length_error("CUDA intermediates exceed inference arena limit");
        }
        upload=ctx.empty(descriptor(model.shapes.front(),-1),true);
        download=ctx.empty(descriptor(model.shapes.back(),-1),true);
        if (options.profile_cuda) timing.emplace(ctx.stream(options.device));
    }

    void run(std::span<const float> x, std::span<float> y) override {
        // Engine checks caller extents, disjointness and exclusive access.
        std::memcpy(upload.descriptor().data,x.data(),x.size_bytes());
        std::optional<StreamTiming::Current> current;
        if (timing) {
            current.emplace(timing->context);
            timing->mark(0);
        }
        ctx.copy(upload,input);
        if (timing) timing->mark(1);
        if (chain) chain->execute();
        else product->execute(input,rhs,output);
        if (timing) timing->mark(2);
        ctx.to_host(output,download);
        if (timing) timing->finish();
        std::memcpy(y.data(),download.descriptor().data,y.size_bytes());
    }

    std::size_t arena_bytes() const override { return chain ? chain->intermediate_bytes() : 0; }
    std::string diagnostics() const override {
        return "{\"kind\":\"cuda\",\"context\":" + ctx.diagnostics() +
               ",\"plan\":" + (chain ? chain->diagnostics() : product->diagnostics()) +
               ",\"last_stream_intervals_ns\":" + (timing ? timing->diagnostics() : "null") + "}";
    }
};

// A single X @ W can be split into two independent equal row panels without
// changing the exported shape. No such assumption is made for a general DAG.
class Duplex final : public Backend {
    std::unique_ptr<Pipeline> pipeline;
    std::size_t device_bytes{};
public:
    Duplex(const Model& model, const Options& options) {
        const auto [rows,k]=model.shapes.front();
        const auto n=model.shapes.back().cols;
        const auto peak=Pipeline::required_bytes(rows/2,k,n,2);
        // required_bytes checked both copies of W and all four panel pairs.
        const auto io=(model.shapes.front().size()+model.shapes.back().size())*sizeof(float);
        device_bytes=peak - io - model.weights.front().size()*sizeof(float);
        if (device_bytes>options.device_bytes) throw std::length_error("duplex device budget exceeded");
        pipeline=std::make_unique<Pipeline>(options.device,rows/2,k,n,model.weights.front(),2,
            peak+io,options.pinned_bytes,std::make_shared<memory::MemoryBudget>(options.pinned_bytes));
        pipeline->reserve_async(2,options.pinned_bytes,Pipeline::TransferMode::duplex);
        if (pipeline->transfer_mode()!=Pipeline::TransferMode::duplex)
            throw std::runtime_error("duplex pinned storage unavailable");
    }

    void run(std::span<const float> x, std::span<float> y) override {
        const auto ticket=pipeline->submit(x);
        try {
            const auto result=pipeline->wait(ticket);
            const auto start=std::chrono::steady_clock::now();
            std::memcpy(y.data(),result.data(),y.size_bytes());
            const auto elapsed=std::chrono::steady_clock::now()-start;
            pipeline->publish(ticket,std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count(),0);
        } catch (...) {
            pipeline->release(ticket);
            throw;
        }
    }
    std::size_t arena_bytes() const override { return 0; }
    std::string diagnostics() const override {
        return "{\"kind\":\"cuda_duplex\",\"device_bytes\":" + std::to_string(device_bytes) +
               ",\"pipeline\":" + pipeline->diagnostics() + "}";
    }
};
} // namespace

std::unique_ptr<Backend> make_cuda(const Model& model, const Options& options) {
    using namespace cuda_options;
    constexpr unsigned chain_flags=fuse_add_norm | fuse_linear_bias | fold_transpose | tiled_transpose;
    const bool product=model.nodes.size()==1 && model.nodes[0].op==AXON_OP_BATCH_MATMUL &&
                       model.nodes[0].a==0 && model.nodes[0].b==1 && model.weights.size()==1;
    if (options.device<0 || options.host_tokens || options.fuse_cpu)
        throw std::invalid_argument("invalid CUDA inference options");
    if (options.duplex) {
        if (!product || model.shapes.front().rows%2 || options.replay || options.flags || options.profile_cuda)
            throw std::invalid_argument("duplex requires an even-row X @ W alone, without replay, flags or timing");
        return std::make_unique<Duplex>(model,options);
    }
    if (options.flags & blas_lt) {
        if (!product || model.shapes.back().cols==1 || options.replay || options.flags!=blas_lt)
            throw std::invalid_argument("blas_lt requires a standalone multi-column X @ W without replay or other flags");
    } else if (options.flags & ~chain_flags) {
        throw std::invalid_argument("unsupported CUDA inference flag");
    }
    return std::make_unique<Resident>(model,options);
}
} // namespace axon::inference::detail
