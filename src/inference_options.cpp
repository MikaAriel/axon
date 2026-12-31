#include "inference_detail.hpp"
#include <algorithm>

namespace axon::inference {
unsigned detail::lt_flags(const Options& o) {
    constexpr int limits[]{-1, 0, 1, 4, 16, 32};
    const auto found=std::ranges::find(limits,o.lt_workspace_mib);
    if (o.flags!=cuda_options::blas_lt || o.lt_slot>8 || found==std::end(limits))
        throw std::invalid_argument("invalid cuBLASLt candidate or workspace budget");
    // Only the internal ArrayPlan encoding uses the upper bits. OperatorChain
    // assigns those bits to graph transforms, so never accept raw Lt flags.
    return o.flags | (o.lt_slot<<8) | (unsigned(found-limits)<<16);
}

namespace {
void validate_device(const Options& o, bool polling) {
    if (o.device < -1)
        throw std::invalid_argument("device must be -1 for CPU or a nonnegative CUDA ordinal");
    if (o.device<0 && (o.flags || o.replay || o.duplex || o.profile_cuda || o.host_tokens ||
                       o.latency_sms || o.lanes || o.chunk_bytes || polling))
        throw std::invalid_argument("CUDA execution options require an explicit CUDA device");
    if (o.device>=0 && o.fuse_cpu)
        throw std::invalid_argument("fuse_cpu requires the CPU device");
    if (o.device>=0 && (!o.device_bytes || !o.pinned_bytes))
        throw std::invalid_argument("CUDA requires positive device_bytes and pinned_bytes");
    if (o.tune && !o.fuse_cpu && !o.cpu_tile_rows)
        throw std::invalid_argument("tune requires fuse_cpu or cpu_tile_rows");
    if (o.profile<Profile::balanced || o.profile>Profile::throughput)
        throw std::invalid_argument("invalid inference profile");
}

void validate_transfers(const Options& o) {
    if (o.chunk_bytes>PTRDIFF_MAX)
        throw std::invalid_argument("chunk_bytes exceeds PTRDIFF_MAX");
    if (!o.chunks_per_wait || o.chunks_per_wait>64)
        throw std::invalid_argument("chunks_per_wait must be 1..64");
    if (!o.chunk_bytes && o.chunks_per_wait!=1)
        throw std::invalid_argument("multiple chunks_per_wait require positive chunk_bytes");
    if (o.latency_polls < -1 || o.latency_polls>256 || o.bulk_polls < -1 || o.bulk_polls>256)
        throw std::invalid_argument("latency_polls and bulk_polls must be -1 or 0..256");
    if (!o.background && (o.bulk_polls!=-1 || o.chunk_bytes))
        throw std::invalid_argument("bulk_polls and chunk_bytes require a background lane");
}
} // namespace

// This is also run on CPU-only builds, before any CUDA API or parity probe.
void detail::validate_options(const Model& model, const Options& o) {
    using namespace cuda_options;
    if (!o.expected_payload_sha256.empty() && o.expected_payload_sha256!=model.digest)
        throw std::invalid_argument("unexpected AXIR payload for resource contract");
    if ((o.flags & fp32_moments) && !(o.flags & warp_rows))
        throw std::invalid_argument("FP32 moments require the warp row candidate");
    if (o.require_linear_bias && !(o.flags & fuse_linear_bias))
        throw std::invalid_argument("required linear bias fusion needs a CUDA fusion request");
    if (o.lt_slot || o.lt_workspace_mib!=-1) (void)lt_flags(o);
    if (!o.cpu_threads || o.cpu_threads>16 || (!o.cpu_tile_rows && o.cpu_threads!=1))
        throw std::invalid_argument("CPU threads must be 1..16 and parallel plans need row tiles");
    if (o.cpu_tile_rows && (o.device>=0 || o.background || !cpu_rows_supported(model) ||
                           model.shapes.front().rows/o.cpu_tile_rows<o.cpu_threads))
        throw std::invalid_argument("CPU tiles require independent rows and a full tile per thread");
    const auto& n=model.nodes.front();
    const bool product=model.nodes.size()==1 && n.op==AXON_OP_BATCH_MATMUL && n.batches==1 &&
                       n.a==0 && n.b==1 && model.weights.size()==1;
    const bool polling=o.latency_polls!=-1 || o.bulk_polls!=-1;
    validate_device(o,polling);
    validate_transfers(o);
    if (o.cpu_panel && ((o.cpu_panel!=16 && o.cpu_panel!=32 && o.cpu_panel!=64) || !o.fuse_cpu ||
                        o.device>=0 || o.background || model.shapes.front().rows<2 || o.cpu_tile_rows==1))
        throw std::invalid_argument("cpu_panel requires 16, 32 or 64 and fused CPU rows >= 2");
    if (o.single_wait && (o.device<0 || o.latency_sms || o.lanes || o.background || o.duplex ||
                          n.op==attention || (o.flags & blas_lt)))
        throw std::invalid_argument("single_wait requires a foreground CUDA OperatorChain");
    const auto algo=o.attention_algorithm;
    if (n.op!=attention && algo!=AttentionAlgorithm::standard)
        throw std::invalid_argument("attention algorithm requires attention");
    if (o.latency_sms || o.background || o.lanes) {
        if (!product || o.replay || o.duplex || o.flags || o.profile_cuda || o.host_tokens || o.fuse_cpu)
            throw std::invalid_argument("isolated lanes require standalone X @ W without replay or accelerator flags");
        return;
    }
    if (n.op==attention) {
        const bool resident=algo==AttentionAlgorithm::batched || algo==AttentionAlgorithm::fused ||
                            algo==AttentionAlgorithm::warp;
        const bool host=algo==AttentionAlgorithm::blocked || algo==AttentionAlgorithm::vectorized;
        if (algo!=AttentionAlgorithm::standard && ((!resident && !host) ||
                resident!=(o.device>=0) || o.host_tokens ||
                (algo!=AttentionAlgorithm::batched &&
                 (model.shapes.front().cols!=64 || model.shapes[n.b].rows>128))))
            throw std::invalid_argument("incompatible attention algorithm, device, prefix or shape");
        if (polling || o.profile_cuda || o.flags || o.duplex || (o.replay && !resident) || o.fuse_cpu ||
            (o.device>=0 && o.host_tokens>=model.shapes[n.b].rows))
            throw std::invalid_argument("unsupported attention options");
        return;
    }
    if (o.host_tokens) throw std::invalid_argument("host_tokens requires attention");
    if (o.duplex && (!product || model.shapes.front().rows%2 || o.replay || o.flags || o.profile_cuda || polling))
        throw std::invalid_argument("duplex requires even-row X @ W without replay, polls, flags or timing");
    if (o.flags & blas_lt) {
        if (!product || model.shapes.back().cols==1 || o.replay || o.flags!=blas_lt)
            throw std::invalid_argument("blas_lt requires a standalone multi-column X @ W without replay or other flags");
    } else if (o.flags & ~(fuse_add_norm | fuse_linear_bias | fold_transpose | tiled_transpose | compact_pointwise |
                           warp_rows | packed_views | fp32_moments | specialized_rows | fuse_mlp)) {
        throw std::invalid_argument("unsupported CUDA inference flag");
    }
}

} // namespace axon::inference
