#pragma once

// This header belongs to the single-translation-unit periodic benchmark only.
// Count C++ allocations on both threads, including aligned and array new.
// Direct malloc, vendor allocators and kernel allocations are outside its scope.
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <new>

namespace {
#ifdef AXON_PERIODIC_THREAD_ALLOCATIONS
// Separate producer counts from a non-RT CUDA helper's library allocations.
thread_local std::atomic<std::size_t> cpp_allocations{};
#else
std::atomic<std::size_t> cpp_allocations{};
#endif
[[gnu::noinline]] void release_allocation(void* ptr) noexcept { std::free(ptr); }
}

void* operator new(std::size_t bytes) {
    cpp_allocations.fetch_add(1, std::memory_order_relaxed);
    if (auto* ptr = std::malloc(bytes ? bytes : 1)) return ptr;
    throw std::bad_alloc{};
}
void* operator new(std::size_t bytes, std::align_val_t alignment) {
    cpp_allocations.fetch_add(1, std::memory_order_relaxed);
    void* ptr{};
    const auto a = std::max(sizeof(void*), static_cast<std::size_t>(alignment));
    if (::posix_memalign(&ptr, a, bytes ? bytes : 1)) throw std::bad_alloc{};
    return ptr;
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* ptr) noexcept { release_allocation(ptr); }
void operator delete[](void* ptr) noexcept { release_allocation(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { release_allocation(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { release_allocation(ptr); }
void operator delete(void* ptr, std::align_val_t) noexcept { release_allocation(ptr); }
void operator delete[](void* ptr, std::align_val_t) noexcept { release_allocation(ptr); }
void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept { release_allocation(ptr); }
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept { release_allocation(ptr); }
