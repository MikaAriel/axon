#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace axon::experimental {

// Packed Q/output [batch,query_head,query,width], K,V [batch,kv_head,token,width].
// Optional binary visibility mask [batch,query_head,query,token]. A causal
// query i includes keys up to and including causal_start + i. Contiguous
// groups of query_heads / kv_heads share one K,V head. Scale = 1/sqrt(width).
struct AttentionShape {
    std::size_t batches{1}, query_heads{1}, kv_heads{1}, queries{1}, tokens{}, width{};
    std::optional<std::size_t> causal_start{};
};

struct AttentionPlacement {
    enum class Tail { cpu, resident, streaming };
    // Dense candidates require unmasked, unsplit attention with nonempty K/V.
    // blocked (AVX2 CPU), vectorized (AVX-512F CPU), fused and warp
    // (CUDA) target width 64, up to 128 tokens.
    // batched (CUDA) uses two strided GEMMs with an in-place softmax.
    enum class Algorithm { standard, blocked, batched, fused, vectorized, warp };
    std::size_t host_tokens{};  // prefix on CPU, remaining tokens on tail
    Tail tail{Tail::cpu};
    int device{};
    std::size_t budget_bytes{256u << 20};  // host + peak pinned + device payload
    Algorithm algorithm{Algorithm::standard};
    bool replay{}; // Required compute-only CUDA Graph on batched/fused/warp.
};

struct AttentionStorage {
    std::size_t host_bytes{}, pinned_bytes{}, peak_pinned_bytes{}, device_bytes{};
    std::size_t prepare_h2d_bytes{}, h2d_bytes{}, d2h_bytes{};
};

struct AttentionTiming {
    // Wall durations except gpu_ns, which is the stream event interval
    // from before H2D until after D2H. These intervals can overlap.
    std::uint64_t submit_ns{}, cpu_ns{}, gpu_ns{}, wait_ns{}, merge_ns{};
};

// Opt-in FP32 scaled dot-product attention. Construction snapshots the fixed
// K,V and mask. Only Q changes between calls. CPU and resident plans send no
// K,V at run time. Streaming is an explicit all-GPU comparison.
// Visible inputs must be finite and intermediate sums representable in FP32.
// Empty or completely masked rows return zero. Ignored tokens may contain NaNs.
class SplitAttention {
public:
    static bool vectorized_available() noexcept;
    static AttentionStorage storage(AttentionShape, AttentionPlacement);
    SplitAttention(AttentionShape, AttentionPlacement, std::span<const float> keys,
                   std::span<const float> values, std::span<const std::uint8_t> mask = {});
    ~SplitAttention();
    SplitAttention(const SplitAttention&) = delete;
    SplitAttention& operator=(const SplitAttention&) = delete;

    // One caller per instance. Synchronous host result. Concurrent mode
    // submits the GPU tail first, then evaluates the CPU prefix before waiting.
    // Discard the result on any exception. Discard this plan on CUDA failure.
    enum class Schedule { sequential, concurrent };
    AttentionTiming run(std::span<const float> query, std::span<float> output,
                        Schedule schedule = Schedule::sequential);

private:
    struct State;
    std::unique_ptr<State> state_;
    struct Device {
        struct Data;
        std::unique_ptr<Data> data;
        Device(AttentionShape, AttentionPlacement, std::span<const float>,
               std::span<const float>, std::span<const std::uint8_t>);
        ~Device();
        void submit(std::span<const float>);
        std::span<const float> wait(std::uint64_t& elapsed_ns);
    };
};

// Independent, unsplit double-precision verification, outside timed calls.
std::vector<double> attention_reference(AttentionShape, std::span<const float> query,
                                        std::span<const float> keys, std::span<const float> values,
                                        std::span<const std::uint8_t> mask = {});

} // namespace axon::experimental
