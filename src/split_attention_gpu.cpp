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
    CUfunction stats{}, weighted{}, finish{};
    CUevent begin{}, end{};
    Buffer host_kv, host_q, host_summary, host_mask;
    Buffer kv, q, summary, mask, scores, unit, sums, workspace;
    size_t count{}, group_rows{}, kv_elements{};
    int n{}, width{}, tiles{}, tile = detail::pool_tile_tokens(32u);
    float scale{};

    ~Data() {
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

    void prepare(AttentionShape s, AttentionPlacement p, std::span<const float> k,
                 std::span<const float> v, std::span<const std::uint8_t> visibility) {
        count = s.batches * s.query_heads * s.queries;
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
        auto op = numeric_options(AXON_NUMERIC_MATMUL, 32, 1);
        op.m = n;
        op.k = width;
        gemv = engine->prepare(op, false);
        if (gemv->workspace_bytes() != detail::operator_workspace_bytes)
            throw std::runtime_error("attention workspace estimate changed");
        workspace = engine->allocate(gemv->workspace_bytes(), false);
        auto allocate = [&](size_t floats, bool pinned = false) {
            return engine->allocate(floats * sizeof(float), pinned);
        };
        host_kv = allocate(2 * kv_elements, true);
        host_q = allocate(count * width, true);
        host_summary = allocate(count * (width + 2), true);
        host_mask = allocate(count * n, true);
        kv = allocate(2 * kv_elements);
        q = allocate(count * width);
        summary = allocate(count * (width + 2));
        mask = allocate(count * n);
        scores = allocate(n);
        unit = allocate(2);
        sums = allocate(size_t(tiles) * width);
        for (size_t h = 0; h < s.batches * s.kv_heads; ++h) {
            const auto offset = (h * s.tokens + p.host_tokens) * width;
            std::copy_n(k.data() + offset, stride, at(host_kv, h * stride));
            std::copy_n(v.data() + offset, stride, at(host_kv, kv_elements + h * stride));
        }
        for (size_t r = 0; r < count; ++r)
            std::copy_n(visibility.data() + r * s.tokens + p.host_tokens, n, at(host_mask, r * n));

        static const char ptx[] =
#include "axon_cuda_ops.inc"
        ;
        check(cuModuleLoadData(&module, ptx), "attention row module");
        check(cuModuleGetFunction(&stats, module, "stats32"), "attention stats kernel");
        check(cuModuleGetFunction(&weighted, module, "weighted32"), "attention tile kernel");
        check(cuModuleGetFunction(&finish, module, "finish32"), "attention reduction kernel");
        check(cuEventCreate(&begin, CU_EVENT_DEFAULT), "attention start event");
        check(cuEventCreate(&end, CU_EVENT_DEFAULT), "attention end event");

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
        for (size_t r = 0; r < d.count; ++r) d.row(r);
        d.engine->copy(d.host_summary.get(), d.summary.get(), d.count * (d.width + 2) * sizeof(float),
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
        return {at(d.host_summary), d.count * (d.width + 2)};
    } catch (...) {
        Data::fail(data);
        throw;
    }
}

} // namespace axon::experimental
#endif
