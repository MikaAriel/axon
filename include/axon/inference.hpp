#pragma once

#include "core/profile.hpp"
#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <string>

namespace axon::inference {

struct Shape {
    std::size_t rows{}, cols{};
    [[nodiscard]] std::size_t size() const noexcept { return rows * cols; }
    bool operator==(const Shape&) const = default;
};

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
};

// One synchronous caller per engine. The packed FP32 input and output must
// exactly match the declared extents and be disjoint. Discard output on error.
class Engine {
public:
    static Engine load(const std::filesystem::path&, Options = {});
    static Engine from_bytes(std::span<const std::byte>, Options = {});
    ~Engine();
    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;
    [[nodiscard]] Shape input() const;
    [[nodiscard]] Shape output() const;
    [[nodiscard]] std::size_t arena_bytes() const;
    [[nodiscard]] std::string diagnostics() const;
    void run(std::span<const float> input, std::span<float> output);
private:
    struct State;
    std::unique_ptr<State> state_;
    explicit Engine(std::unique_ptr<State>);
};

} // namespace axon::inference
