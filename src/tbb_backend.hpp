#pragma once
#include <cstddef>

// Private module interface. Neither STL nor oneTBB objects cross by value.
namespace axon::detail {
using Piece = void (*)(void*, std::size_t, std::size_t) noexcept;
struct Backend {
    const char* version;
    void* (*create)(int) noexcept;
    void (*destroy)(void*) noexcept;
    bool (*run)(void*, unsigned, std::size_t, Piece, void*) noexcept;
};
using Query = const Backend* (*)() noexcept;
} // namespace axon::detail
