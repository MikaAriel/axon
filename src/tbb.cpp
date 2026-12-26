#include "tbb_backend.hpp"

#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/task_arena.h>
#include <oneapi/tbb/version.h>

namespace {
namespace tbb = oneapi::tbb;
using Arena = tbb::task_arena;

void* create(int limit) noexcept try {
    return new Arena(limit);
} catch (...) { return nullptr; }

void destroy(void* arena) noexcept { delete static_cast<Arena*>(arena); }

bool run(void* arena, unsigned tasks, std::size_t n, axon::detail::Piece piece, void* ctx) noexcept try {
    static_cast<Arena*>(arena)->execute([&] {
        tbb::parallel_for(0u, tasks, [&](unsigned i) {
            // Split by quotient and remainder to avoid large n * i products.
            auto offset = [=](unsigned k) {
                return (n / tasks) * k + std::min<std::size_t>(k, n % tasks);
            };
            piece(ctx, offset(i), offset(i + 1));
        }, tbb::static_partitioner{});
    });
    return true;
} catch (...) { return false; }
} // namespace

extern "C" const axon::detail::Backend* axon_tbb_backend_v1() noexcept {
    static const axon::detail::Backend api{TBB_runtime_version(), create, destroy, run};
    return &api;
}
