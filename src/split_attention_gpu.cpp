#ifdef AXON_HAS_CUDA_OPS
#include <axon/split_attention.hpp>
#include "cuda_engine.hpp"
#include <cuda.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace axon::experimental {
namespace {
using std::size_t;
using Buffer = std::shared_ptr<void>;
using Algorithm = AttentionPlacement::Algorithm;
using detail::Transfer;

void check(CUresult result, const char* what) {
    if (result == CUDA_SUCCESS) return;
    const char* name{};
    cuGetErrorName(result, &name);
    throw std::runtime_error(std::string(what) + ": " + (name ? name : std::to_string(result)));
}

struct Current {
    explicit Current(CUcontext context) { check(cuCtxPushCurrent(context), "attention context"); }
    ~Current() {
        CUcontext previous{};
        cuCtxPopCurrent(&previous);
    }
    Current(const Current&) = delete;
};

float* at(const Buffer& buffer, size_t offset = 0) {
    return static_cast<float*>(buffer.get()) + offset;
}
} // namespace

struct SplitAttention::Device::Data {
    std::shared_ptr<detail::CudaEngine> engine;
    std::unique_ptr<detail::CudaKernel> gemv;
    CUcontext context{};
    CUstream stream{};
    CUmodule module{};
    CUfunction stats{}, weighted{}, finish{}, fused{};
    CUevent begin{}, end{};
    Buffer host_kv, host_q, host_summary, host_mask;
    Buffer kv, q, summary, mask, scores, unit, sums, workspace;
    size_t count{}, group_rows{}, kv_elements{}, result_size{};
    Algorithm algorithm{};
    std::unique_ptr<detail::CudaReplay> graph;
    int n{}, width{}, tiles{}, tile = detail::pool_tile_tokens(32u);
    float scale{};

    ~Data() {
        graph.reset(); // release graph references before unloading its kernels
        if (!context || cuCtxPushCurrent(context) != CUDA_SUCCESS) return;
        if (begin) cuEventDestroy(begin);
        if (end) cuEventDestroy(end);
        if (module) cuModuleUnload(module);
        CUcontext previous{};
        cuCtxPopCurrent(&previous);
    }

    // All DMA endpoints belong to this object. On failure stop using the
    // plan and quarantine storage if completion cannot be established.
    static void fail(std::unique_ptr<Data>& owner) noexcept {
        try {
            owner->engine->synchronize(false);
            owner.reset();
        } catch (...) {
            (void)owner.release();
        }
    }

    void upload_kv() {
        engine->copy(kv.get(), host_kv.get(), 2 * kv_elements * sizeof(float), Transfer::h2d, false);
    }

    // All buffers are private to this plan and remain bound through completion.
    // The head groups form contiguous batches with the same K and V strides.
    void dense() {
        auto *queries=at(q), *keys=at(kv), *values=at(kv,kv_elements), *out=at(summary);
        const auto rows=int(count);
        if (algorithm==Algorithm::fused || algorithm==Algorithm::warp) {
            auto height=int(group_rows);
            void* args[]{&queries,&keys,&values,&out,&n,&height};
            const unsigned threads=algorithm==Algorithm::warp ? 32u : 256u;
            check(cuLaunchKernel(fused,rows,1,1,threads,1,1,0,stream,args,nullptr),
                  "attention dense kernel");
            return;
        }
        const auto groups=int(count/group_rows);
        auto* logits=at(scores);
        engine->apply(AXON_OP_BATCH_MATMUL_T,queries,keys,nullptr,logits,32,rows,width,n,groups,
                      0.,1.,workspace.get(),0,groups*n,width,rows);
        // Checked attention softmax operates in place. Only the split path
        // needs a visibility mask and separate statistics.
        float *no_mask{}, *no_stats{};
        void* args[]{&logits,&no_mask,&no_stats,&n,&scale};
        check(cuLaunchKernel(stats,rows,1,1,256,1,1,0,stream,args,nullptr),
              "attention dense softmax");
        engine->apply(AXON_OP_BATCH_MATMUL,logits,values,nullptr,out,32,rows,n,width,groups,
                      0.,1.,workspace.get(),0,groups*n,width,rows);
    }

    void prepare(AttentionShape s, AttentionPlacement p, std::span<const float> k,
                 std::span<const float> v, std::span<const std::uint8_t> visibility) {
        count = s.batches * s.query_heads * s.queries;
        algorithm = p.algorithm;
        group_rows = s.queries * (s.query_heads / s.kv_heads);
        n = int(s.tokens - p.host_tokens);
        width = int(s.width);
        tiles = (n - 1) / tile + 1;
        scale = 1.f / std::sqrt(float(width));
        const size_t stride = size_t(n) * width;
        kv_elements = s.batches * s.kv_heads * stride;
        stream = reinterpret_cast<CUstream>(engine->stream(false));
        check(cuStreamGetCtx(stream, &context), "attention stream context");
        Current current(context);
        check(cuEventCreate(&begin, CU_EVENT_DEFAULT), "attention start event");
        check(cuEventCreate(&end, CU_EVENT_DEFAULT), "attention end event");
        auto allocate = [&](size_t floats, bool pinned = false) {
            return engine->allocate(floats * sizeof(float), pinned);
        };
        result_size = count * (width + (algorithm == Algorithm::standard ? 2 : 0));
        host_kv = allocate(2 * kv_elements, true);
        host_q = allocate(count * width, true);
        host_summary = allocate(result_size, true);
        kv = allocate(2 * kv_elements);
        q = allocate(count * width);
        summary = allocate(result_size);
        for (size_t h = 0; h < s.batches * s.kv_heads; ++h) {
            const auto offset = (h * s.tokens + p.host_tokens) * width;
            auto* dst = at(host_kv, h * stride);
            if (algorithm == Algorithm::warp) {
                // Adjacent lanes read a group of four channels from adjacent
                // tokens. Pack in the upload buffer once, without padding.
                for (size_t d=0; d<64; d+=4)
                    for (size_t t=0; t<s.tokens; ++t)
                        std::copy_n(k.data()+offset+t*64+d,4,dst+d*s.tokens+t*4);
            } else {
                std::copy_n(k.data() + offset, stride, dst);
            }
            std::copy_n(v.data() + offset, stride, at(host_kv, kv_elements + h * stride));
        }
        static const char ptx[] =
#include "axon_cuda_ops.inc"
        ;
        check(cuModuleLoadData(&module, ptx), "attention row module");
        if (algorithm == Algorithm::standard || algorithm == Algorithm::batched)
            check(cuModuleGetFunction(&stats,module,"attention_softmax32"), "attention statistics kernel");
        if (algorithm != Algorithm::standard) {
            if (algorithm == Algorithm::warp || algorithm == Algorithm::fused) {
                const auto* symbol=algorithm == Algorithm::warp ? "attention_warp64" : "attention_dense64";
                check(cuModuleGetFunction(&fused,module,symbol), "attention dense kernel");
            } else {
                workspace = engine->allocate(detail::operator_workspace_bytes,false);
                scores = allocate(count * n);
            }
            upload_kv();
            // Run on the allocated, zero-filled Q before capture. This also
            // creates the private cuBLAS handle outside the request loop.
            dense();
            engine->synchronize(false);
            host_kv.reset();
            if (p.replay) {
                graph = engine->capture(false,[](void* d){ static_cast<Data*>(d)->dense(); },this);
                if (!graph) throw std::runtime_error("required attention CUDA Graph capture failed");
            }
            return;
        }
        auto op = numeric_options(AXON_NUMERIC_MATMUL, 32, 1);
        op.m = n;
        op.k = width;
        gemv = engine->prepare(op, false);
        if (gemv->workspace_bytes() != detail::operator_workspace_bytes)
            throw std::runtime_error("attention workspace estimate changed");
        workspace = engine->allocate(gemv->workspace_bytes(), false);
        host_mask = allocate(count * n, true);
        mask = allocate(count * n);
        scores = allocate(n);
        unit = allocate(2);
        sums = allocate(size_t(tiles) * width);
        for (size_t r = 0; r < count; ++r)
            std::copy_n(visibility.data() + r * s.tokens + p.host_tokens, n, at(host_mask, r * n));
        check(cuModuleGetFunction(&weighted, module, "weighted32"), "attention tile kernel");
        check(cuModuleGetFunction(&finish, module, "finish32"), "attention reduction kernel");

        const bool streaming = p.tail == AttentionPlacement::Tail::streaming;
        if (!streaming) upload_kv();
        engine->copy(mask.get(), host_mask.get(), count * n * sizeof(float), Transfer::h2d, false);
        check(cuMemsetD32Async(reinterpret_cast<CUdeviceptr>(at(unit, 1)),
                               std::bit_cast<unsigned>(1.f), 1, stream), "attention unit denominator");
        engine->synchronize(false);
        if (!streaming) host_kv.reset();
        host_mask.reset();
    }

    void row(size_t r) {
        const size_t offset = (r / group_rows) * n * width;
        auto* result = at(summary, r * (width + 2));
        auto* key_mask = at(mask, r * n);
        auto* logits = at(scores);
        gemv->execute(at(kv, offset), at(q, r * width), logits, workspace.get());
        void* stats_args[]{&logits, &key_mask, &result, &n, &scale};
        check(cuLaunchKernel(stats, 1, 1, 1, 256, 1, 1, 0, stream, stats_args, nullptr),
              "attention statistics");

        // Preserve [m,l] in the result. Supply [m,1] to AXON's fused pooling
        // tile so it produces unnormalized exp(score-m)*V. No round-trip of
        // scores, probabilities or per-tile state. One scratch row per stream.
        engine->copy(unit.get(), result, sizeof(float), Transfer::d2d, false);
        auto* pair = at(unit);
        auto* values = at(kv, kv_elements + offset);
        auto* scratch = at(sums);
        auto* z = result + 2;
        const unsigned groups = (width + 31) / 32;
        void* args[]{&pair, &values, &scratch, &n, &width, &tiles, &tile, &logits, &key_mask, &scale};
        check(cuLaunchKernel(weighted, tiles, groups, 1, 256, 1, 1, 0, stream, args, nullptr),
              "attention weighted tiles");
        void* reduce_args[]{&scratch, &z, &width, &tiles};
        check(cuLaunchKernel(finish, 1, groups, 1, 256, 1, 1, 0, stream, reduce_args, nullptr),
              "attention tile reduction");
    }
};

SplitAttention::Device::Device(AttentionShape s, AttentionPlacement p, std::span<const float> k,
                               std::span<const float> v, std::span<const std::uint8_t> mask)
    : data(std::make_unique<Data>()) {
    data->engine = detail::make_cuda_engine({.device = p.device});
    try {
        data->prepare(s, p, k, v, mask);
    } catch (...) {
        Data::fail(data);
        throw;
    }
}

SplitAttention::Device::~Device() = default;

void SplitAttention::Device::submit(std::span<const float> query) {
    if (!data) throw std::runtime_error("attention plan unavailable after CUDA failure");
    auto& d = *data;
    try {
        Current current(d.context);
        std::memcpy(d.host_q.get(), query.data(), query.size_bytes());
        check(cuEventRecord(d.begin, d.stream), "attention start");
        if (d.host_kv) d.upload_kv();
        d.engine->copy(d.q.get(), d.host_q.get(), query.size_bytes(), Transfer::h2d, false);
        if (d.graph) d.graph->launch();
        else if (d.algorithm!=Algorithm::standard) d.dense();
        else for (size_t r = 0; r < d.count; ++r) d.row(r);
        d.engine->copy(d.host_summary.get(), d.summary.get(), d.result_size * sizeof(float),
                       Transfer::d2h, false);
        check(cuEventRecord(d.end, d.stream), "attention end");
    } catch (...) {
        Data::fail(data);
        throw;
    }
}

std::span<const float> SplitAttention::Device::wait(std::uint64_t& elapsed_ns) {
    auto& d = *data;
    try {
        d.engine->finish_exchange(false);
        Current current(d.context);
        float ms{};
        check(cuEventElapsedTime(&ms, d.begin, d.end), "attention elapsed time");
        elapsed_ns = std::llround(double(ms) * 1e6);
        return {at(d.host_summary), d.result_size};
    } catch (...) {
        Data::fail(data);
        throw;
    }
}

} // namespace axon::experimental
#endif
