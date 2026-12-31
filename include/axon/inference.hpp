#pragma once

#include "core/profile.hpp"
#include "memory/budget.hpp"
#include "split_attention.hpp"
#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace axon::inference {

struct Shape {
    std::size_t rows{}, cols{};
    [[nodiscard]] std::size_t size() const noexcept { return rows * cols; }
    bool operator==(const Shape&) const = default;
};

// An admission domain shared explicitly by model replicas on one ordinal.
// Charges each engine's ceilings before allocating the prepared plans.
// A split engine occupies all instance credits in this domain.
class ResourcePool {
public:
    ResourcePool(int device, std::size_t instances, std::size_t device_bytes, std::size_t pinned_bytes);
    struct Usage {
        std::size_t instance_credits, device_bytes, pinned_bytes;
    };
    [[nodiscard]] Usage usage() const;
private:
    friend class Engine;
    const int device_;
    const memory::MemoryBudget instances_, device_budget_, pinned_budget_;
};

using AttentionAlgorithm = experimental::AttentionPlacement::Algorithm;

struct Options {
    int device = -1;  // CPU or an explicit CUDA ordinal. No automatic device selection.
    bool replay{}, duplex{}, profile_cuda{};
    unsigned flags{}; // CUDA candidates from cuda_options, checked at preparation
    std::size_t device_bytes = 1u << 30, pinned_bytes = 256u << 20;
    std::size_t arena_limit = 1u << 30;
    std::size_t host_tokens{}; // optional CPU prefix for resident CUDA attention
    bool fuse_cpu{}; // request checked bias + activation and residual + norm passes
    bool tune{};     // also require paired timings to win the selected profile
    Profile profile = Profile::balanced;
    unsigned latency_sms{}; // positive = mandatory Green Context minimum
    std::size_t chunk_bytes{};
    unsigned chunks_per_wait{1};
    int latency_polls{-1}, bulk_polls{-1};
    bool background{}; // reserve a second execution lane for X @ W
    bool lanes{};      // same CUDA ArrayPlan without requiring a split
    unsigned lt_slot{}; // 0 for automatic within Lt, 1..8 for a specific heuristic
    int lt_workspace_mib{-1}; // -1 legacy reservation, or 0, 1, 4, 16, 32
    std::shared_ptr<ResourcePool> pool{};
    std::string expected_payload_sha256{}; // optional exact AXIR payload binding
    bool require_linear_bias{}; // require at least one actual fused CUDA bias
    std::size_t cpu_tile_rows{}; // 0 = whole graph, otherwise independent row blocks
    unsigned cpu_threads{1};    // includes the caller, requires blocks for >1
    // Nonzero caps concurrent backend arenas, including the unfused reference.
    // Zero preserves the per-backend arena_limit during verification.
    std::size_t prepare_arena_limit{};
    // Explicit candidates. Engine rejects an unsupported request at prepare time.
    unsigned cpu_panel{};   // 16 = AVX2, 32/64 = AVX-512, immutable FP32 RHS
    bool single_wait{};     // one completion for H2D, OperatorChain, D2H
    AttentionAlgorithm attention_algorithm{AttentionAlgorithm::standard};
};

// One synchronous caller per lane. The packed FP32 input and output must
// exactly match the declared extents and be disjoint. Discard output on error.
class Engine {
public:
    static Engine load(const std::filesystem::path&, Options = {});
    // For applications with a CUDA-only reference model. Bind the payload
    // digest and supply both expected FP32 outputs in probe order. The
    // reference is consumed during preparation and is never retained.
    static Engine load_cuda_checked(const std::filesystem::path&, Options,
                                    std::span<const float> reference);
    static Engine from_bytes_cuda_checked(std::span<const std::byte>, Options,
                                          std::span<const float> reference);
    static Engine from_bytes(std::span<const std::byte>, Options = {});
    ~Engine();
    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;
    [[nodiscard]] Shape input() const;
    [[nodiscard]] Shape output() const;
    // Allocate once during setup, then pass this buffer to each run().
    [[nodiscard]] std::vector<float> make_output() const {
        return std::vector<float>(output().size());
    }
    [[nodiscard]] std::size_t arena_bytes() const;
    [[nodiscard]] std::size_t prepare_arena_bytes() const;
    [[nodiscard]] std::string diagnostics() const;
    [[nodiscard]] bool replay_requested() const noexcept;
    void run(std::span<const float> input, std::span<float> output);
    // Optional bulk lane. Keep caller buffers disjoint across concurrent calls.
    void background(std::span<const float> input, std::span<float> output);
private:
    void execute(std::span<const float>, std::span<float>, bool bulk);
    struct State;
    std::unique_ptr<State> state_;
    explicit Engine(std::unique_ptr<State>);
};

} // namespace axon::inference
