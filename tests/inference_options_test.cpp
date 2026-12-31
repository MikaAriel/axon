// Host-only validation of the device-independent preparation contract.
#include "inference_detail.hpp"
#include "cuda_row_layout.hpp"
#include <source_location>

namespace {
using namespace axon::inference;
using namespace axon::inference::detail;
using namespace axon::cuda_options;
constexpr auto none=UINT64_MAX;

void check(bool result, std::source_location line=std::source_location::current()) {
    if (!result) throw std::logic_error("wrong route at line "+std::to_string(line.line()));
}
void rejected(const Model& m, Options options,
              std::string_view reason={},
              std::source_location line=std::source_location::current()) {
    try { validate_options(m,options); }
    catch (const std::invalid_argument& e) {
        check(std::string_view(e.what()).contains(reason),line);
        return;
    }
    check(false,line);
}
} // namespace

int main() {
    using axon::detail::packed_kernel;
    using axon::detail::subwarp;
    static_assert(!subwarp(0,32,AXON_OP_SUM,8));
    static_assert(!subwarp(specialized_rows,64,AXON_OP_SUM,8));
    static_assert(!subwarp(specialized_rows,32,AXON_OP_SUM,0));
    static_assert(!subwarp(specialized_rows,32,AXON_OP_SOFTMAX,9));
    static_assert(!subwarp(specialized_rows,32,AXON_OP_MASKED_SOFTMAX,8));
    static_assert(subwarp(specialized_rows,32,AXON_OP_LAYER_NORM,8));
    static_assert(!subwarp(specialized_rows|warp_rows|fp32_moments,32,AXON_OP_LAYER_NORM,8));
    static_assert(!packed_kernel(specialized_rows,32,AXON_OP_REPEAT_ROWS,1,127,2));
    static_assert(packed_kernel(specialized_rows,32,AXON_OP_REPEAT_ROWS,1,128,65535));
    static_assert(!packed_kernel(specialized_rows,32,AXON_OP_REPEAT_ROWS,1,128,65536));
    static_assert(!packed_kernel(specialized_rows,32,AXON_OP_BROADCAST_ADD,3,32,4));
    static_assert(!packed_kernel(specialized_rows,32,AXON_OP_BROADCAST_ADD,1,31,1));
    static_assert(!packed_kernel(specialized_rows,32,AXON_OP_BROADCAST_MUL,1,1025,1));
    static_assert(packed_kernel(specialized_rows,32,AXON_OP_BROADCAST_MUL,4,32,8));
    static_assert(!packed_kernel(specialized_rows,32,AXON_OP_BROADCAST_MUL,1,UINT64_MAX,1));
    static_assert(!packed_kernel(specialized_rows,32,AXON_OP_REPEAT_ROWS,1,1u<<28,2));
    Model p;
    p.shapes={{4,2},{2,3},{4,3}};
    p.nodes={{AXON_OP_BATCH_MATMUL,1,0,1,none,1e-5,1}};
    p.weights.resize(1);
    validate_options(p,{.cpu_tile_rows=2,.cpu_threads=2});
    rejected(p,{.cpu_threads=0});
    rejected(p,{.cpu_threads=2});
    rejected(p,{.cpu_tile_rows=1,.cpu_threads=17});
    rejected(p,{.cpu_tile_rows=3,.cpu_threads=2});
    rejected(p,{.device=0,.cpu_tile_rows=1});
    rejected(p,{.background=true,.cpu_tile_rows=1});
    validate_options(p,{.device=0,.replay=true});
    validate_options(p,{.device=0,.lanes=true});
    validate_options(p,{.device=0,.latency_sms=8,.chunk_bytes=8,.chunks_per_wait=64,
                        .latency_polls=256,.bulk_polls=0,.background=true});
    validate_options(p,{.background=true});
    const Options indexed{.device=0,.flags=blas_lt,.lt_slot=8,.lt_workspace_mib=32};
    validate_options(p,indexed);
    validate_options(p,{.device=0,.flags=warp_rows|fp32_moments});
    rejected(p,{.device=0,.flags=fp32_moments});
    validate_options(p,{.device=0,.flags=specialized_rows});
    validate_options(p,{.device=0,.replay=true,.flags=specialized_rows|compact_pointwise|warp_rows});
    rejected(p,{.flags=specialized_rows});
    rejected(p,{.device=0,.flags=specialized_rows|fp32_moments});
    rejected(p,{.device=0,.flags=65536});
    rejected(p,{.cpu_panel=16});
    rejected(p,{.fuse_cpu=true,.cpu_panel=24});
    rejected(p,{.single_wait=true});
    rejected(p,{.device=0,.latency_sms=2,.single_wait=true});
    rejected(p,{.device=0,.duplex=true,.single_wait=true});
    rejected(p,{.device=0,.flags=blas_lt,.single_wait=true});
    validate_options(p,{.device=0,.replay=true,.flags=fuse_mlp,.single_wait=true});
    rejected(p,{.attention_algorithm=AttentionAlgorithm::blocked});
    rejected(p,{.device=0,.flags=1u<<31});
    rejected(p,{.flags=compact_pointwise|packed_views|warp_rows});
    check(lt_flags(indexed)==(blas_lt|(8u<<8)|(5u<<16)));
    check(lt_flags({.flags=blas_lt,.lt_workspace_mib=0})==(blas_lt|(1u<<16)));
    rejected(p,{.device=0,.replay=true,.latency_sms=2});
    rejected(p,{.device=0,.replay=true,.chunk_bytes=8,.background=true});
    rejected(p,{.device=0,.replay=true,.lanes=true});
    rejected(p,{.device=0,.replay=true,.flags=blas_lt});
    rejected(p,{.device=0,.duplex=true,.latency_sms=2});
    rejected(p,{.device=0,.duplex=true,.latency_polls=0});
    rejected(p,{.device=0,.profile_cuda=true,.background=true});
    rejected(p,{.device=0,.pinned_bytes=0},"pinned_bytes");
    rejected(p,{.device=0,.device_bytes=0});
    rejected(p,{.device=0,.chunk_bytes=8},"background");
    rejected(p,{.device=0,.chunk_bytes=SIZE_MAX,.background=true});
    rejected(p,{.device=0,.chunks_per_wait=0},"chunks_per_wait must be 1..64");
    rejected(p,{.device=0,.chunk_bytes=8,.chunks_per_wait=65,.background=true});
    rejected(p,{.device=0,.chunks_per_wait=2,.background=true});
    rejected(p,{.device=0,.latency_polls=257});
    rejected(p,{.device=0,.bulk_polls=0});
    rejected(p,{.device=0,.bulk_polls=-2,.background=true});
    rejected(p,{.latency_sms=1});
    rejected(p,{.latency_polls=1});
    rejected(p,{.lanes=true});
    rejected(p,{.device=0,.flags=blas_lt,.latency_sms=8});
    rejected(p,{.device=0,.flags=blas_lt,.lt_slot=9});
    rejected(p,{.device=0,.flags=blas_lt,.lt_workspace_mib=3});
    rejected(p,{.device=0,.flags=blas_lt | fold_transpose});
    rejected(p,{.device=0,.lt_slot=1});
    p.nodes[0].batches=2;
    p.shapes[1].rows=4;
    rejected(p,{.cpu_tile_rows=2});
    validate_options(p,{.device=0,.replay=true});
    rejected(p,{.device=0,.duplex=true});
    rejected(p,{.device=0,.flags=blas_lt});
    rejected(p,{.device=0,.lanes=true});
    rejected(p,{.device=0,.latency_sms=4});
    rejected(p,{.background=true});
    p.nodes[0].batches=1;
    p.shapes[1].rows=2;
    p.nodes[0].op=AXON_OP_BATCH_MATMUL_T;
    rejected(p,{.background=true});
    rejected(p,{.device=0,.latency_sms=1});
    p.nodes[0].op=attention;
    rejected(p,{.device=0,.single_wait=true});
    rejected(p,{.attention_algorithm=AttentionAlgorithm::batched});
    rejected(p,{.device=0,.attention_algorithm=AttentionAlgorithm::blocked});
    rejected(p,{.device=0,.attention_algorithm=AttentionAlgorithm::fused});
    rejected(p,{.device=0,.attention_algorithm=AttentionAlgorithm::warp});
    rejected(p,{.attention_algorithm=AttentionAlgorithm::vectorized});
    auto short_model=p;
    short_model.shapes={{8,64},{16,64},{16,64},{8,64}};
    validate_options(short_model,{.attention_algorithm=AttentionAlgorithm::vectorized});
    validate_options(short_model,{.device=0,.replay=true,.attention_algorithm=AttentionAlgorithm::warp});
    rejected(short_model,{.attention_algorithm=AttentionAlgorithm::warp});
    rejected(short_model,{.device=0,.attention_algorithm=AttentionAlgorithm::vectorized});
    rejected(short_model,{.device=0,.host_tokens=1,.attention_algorithm=AttentionAlgorithm::warp});
    rejected(short_model,{.attention_algorithm=static_cast<AttentionAlgorithm>(99)});
    rejected(p,{.device=0,.host_tokens=1,.attention_algorithm=AttentionAlgorithm::batched});
    validate_options(p,{.device=0,.replay=true,.attention_algorithm=AttentionAlgorithm::batched});
    rejected(p,{.cpu_tile_rows=2});
    rejected(p,{.device=0,.latency_polls=1});
    rejected(p,{.device=0,.replay=true});
}
