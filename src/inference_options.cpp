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
    if (o.device < -1 || (o.device<0 && (o.flags || o.replay || o.duplex || o.profile_cuda ||
        o.host_tokens || o.latency_sms || o.lanes || o.chunk_bytes || polling)) ||
        (o.device>=0 && (o.fuse_cpu || !o.device_bytes || !o.pinned_bytes)) ||
        (o.tune && !o.fuse_cpu && !o.cpu_tile_rows) || o.profile<Profile::balanced || o.profile>Profile::throughput)
        throw std::invalid_argument("invalid inference device or execution options");
    if (o.chunk_bytes>PTRDIFF_MAX || !o.chunks_per_wait || o.chunks_per_wait>64 || (!o.chunk_bytes && o.chunks_per_wait!=1) ||
        o.latency_polls < -1 || o.latency_polls>256 || o.bulk_polls < -1 || o.bulk_polls>256 ||
        (!o.background && (o.bulk_polls!=-1 || o.chunk_bytes)))
        throw std::invalid_argument("invalid transfer credits or poll budget");
    if (o.latency_sms || o.background || o.lanes) {
        if (!product || o.replay || o.duplex || o.flags || o.profile_cuda || o.host_tokens || o.fuse_cpu)
            throw std::invalid_argument("isolated lanes require standalone X @ W without replay or accelerator flags");
        return;
    }
    if (n.op==attention) {
        if (polling || o.profile_cuda || o.flags || o.duplex || o.replay || o.fuse_cpu ||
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
                           warp_rows | packed_views | fp32_moments)) {
        throw std::invalid_argument("unsupported CUDA inference flag");
    }
}

} // namespace axon::inference
