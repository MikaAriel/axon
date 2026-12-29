#pragma once
#include "array.hpp"
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>

namespace axon::inference {

// Optional native TensorRT 10 executor. Load only trusted local plans whose
// SHA-256 was pinned independently. One context, one stream, one live request.
// CUDA_VISIBLE_DEVICES must identify a single authorized idle physical GPU.
class TensorRTSlot {
    struct State;
    struct Dispose { void operator()(State*) const noexcept; };
    std::unique_ptr<State,Dispose> state_;
    explicit TensorRTSlot(State*) noexcept;
public:
    static TensorRTSlot load(const std::filesystem::path& plan, std::string_view sha256,
                             std::size_t device_bytes=1u<<30, std::size_t pinned_bytes=256u<<20);
    TensorRTSlot(TensorRTSlot&&) noexcept = default;
    TensorRTSlot& operator=(TensorRTSlot&&) noexcept = default;
    [[nodiscard]] ArrayContext arrays() const;
    [[nodiscard]] Array input() const;
    [[nodiscard]] Array output() const;
    // Produce input() through the same ArrayContext before calling run().
    // Hold an ArrayRead on output() while consuming it to prevent reuse.
    void run();
    // Both buffers must be packed, pinned FP32 arrays from arrays().
    void run_pinned(const Array& pinned_x,Array& pinned_y);
    [[nodiscard]] std::string diagnostics() const;
};

} // namespace axon::inference
