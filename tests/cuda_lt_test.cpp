#include "../src/cuda_engine.hpp"
#include <cuda.h>

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <limits>
#include <source_location>
#include <stdexcept>
#include <string>

namespace {
using namespace axon;
using namespace axon::detail;

void expect(bool value, std::source_location where = std::source_location::current()) {
    if (!value) throw std::runtime_error("CUDA GEMM check failed at line " + std::to_string(where.line()));
}

struct Launch {
    CudaKernel& kernel;
    void *a, *b, *c, *scratch;
    static void submit(void* data) {
        auto& x = *static_cast<Launch*>(data);
        x.kernel.execute(x.a, x.b, x.c, x.scratch);
    }
};

template<class T>
bool exercise(CudaEngine& engine, bool padded) {
    const unsigned m = padded ? 97 : 256, n = padded ? 83 : 256, k = padded ? 71 : 256;
    const unsigned lda = k + (padded ? 6 : 0), ldb = n + (padded ? 2 : 0);
    auto op = numeric_options(AXON_NUMERIC_MATMUL, sizeof(T) * 8, n);
    op.m = m;
    op.k = k;
    op.lda = lda;
    op.ldb = ldb;
    auto plan = engine.prepare(op, padded);
    const auto info = plan->optimization();
    std::cout << op.precision << ' ' << m << 'x' << n << 'x' << k << ' ' << info << '\n';
    const bool active = info.contains(R"("backend":"cublaslt")");
    expect(active || info.contains(R"("backend":"cublas")"));
    expect(active != info.contains(R"("algorithm":-1)"));
    expect(plan->workspace_bytes() == 4 * 1024 * 1024);
    auto scratch = engine.allocate(plan->workspace_bytes(), false);
    const unsigned count = m * lda + k * ldb + m * n + 132;
    const auto bytes = count * sizeof(T);
    auto host = engine.allocate(bytes, true), resident = engine.allocate(bytes, false);
    auto* ptr = static_cast<T*>(host.get());
    auto* dev = static_cast<T*>(resident.get());

    auto value = [=](unsigned row, unsigned col) {
        return T{1} + T(2 * (row * n + col) + 1) * std::numeric_limits<T>::epsilon();
    };
    // Dense operands start aligned. Rebind the same plan to scalar-aligned slices.
    for (unsigned offset : {0u, 1u}) {
        const unsigned ai = offset, bi = ai + m * lda + 64, ci = bi + k * ldb + 64;
        Launch launch{*plan, dev + ai, dev + bi, dev + ci, scratch.get()};
        std::unique_ptr<CudaReplay> replay;
        for (unsigned pass : {0u, 1u}) {
            std::fill_n(ptr, count, T{-29});
            // A selects one row of B exactly. Every value exercises mantissa
            // bits that would disappear with a lower-precision input format.
            for (unsigned i = 0; i < m; ++i) {
                std::fill_n(ptr + ai + i * lda, k, T{0});
                ptr[ai + i * lda + (i * 13 + pass) % k] = T{1};
            }
            for (unsigned i = 0; i < k; ++i)
                for (unsigned j = 0; j < n; ++j)
                    ptr[bi + i * ldb + j] = value(i, j);
            engine.copy(resident.get(), host.get(), bytes, Transfer::h2d, padded);
            if (pass) replay = engine.capture(padded, Launch::submit, &launch);
            if (replay) replay->launch();
            else Launch::submit(&launch);
            engine.copy(host.get(), resident.get(), bytes, Transfer::d2h, padded);
            engine.synchronize(padded);
            for (unsigned i = 0; i < m; ++i)
                for (unsigned j = 0; j < n; ++j)
                    expect(ptr[ci + i * n + j] == value((i * 13 + pass) % k, j));
            expect(ptr[ci - 1] == T{-29} && ptr[ci + m * n] == T{-29});
            expect(plan->optimization() == info);
        }
        std::cout << "offset=" << offset << " replay=" << bool(replay) << '\n';
    }
    if (active) {
        // Reuse a single arena for all candidates. The same indexed
        // request must return an identical descriptor, including tile,
        // split-K, stages and the opaque configuration.
        unsigned checked{};
        for (unsigned budget : {0u, 1u, 2u}) {
            for (unsigned rank = 1; rank <= 8; ++rank) {
                const unsigned fixed = padded ? 0u : (8u << 20);
                const unsigned flags = 4u | (rank << 8) | (budget << 16) | fixed;
                auto selected = engine.prepare(op, padded, flags);
                auto diagnostics = selected->optimization();
                if (diagnostics.contains(R"("backend":"cublas")")) {
                    expect(diagnostics.contains(R"("slot":0,)"));
                    if (diagnostics.contains("candidate_unavailable")) break;
                    continue;
                }
                expect(diagnostics.contains("\"slot\":" + std::to_string(rank) + ","));
                expect(diagnostics.contains(R"("reason":"indexed")"));
                expect(!diagnostics.contains(R"("config_key":"")"));
                expect(diagnostics == engine.prepare(op, padded, flags)->optimization());
                const auto limit = budget == 1 ? 0 : budget == 2 ? 1024 * 1024 : 4 * 1024 * 1024;
                expect(selected->workspace_bytes() <= std::size_t(limit));
                const auto offset = padded ? 1u : 0u;
                const auto ai = offset, bi = ai + m * lda + 64, ci = bi + k * ldb + 64;
                std::fill_n(ptr, count, T{-29});
                for (unsigned i = 0; i < m; ++i) {
                    std::fill_n(ptr + ai + i * lda, k, T{0});
                    ptr[ai + i * lda + (i * 13 + rank) % k] = T{1};
                }
                for (unsigned i = 0; i < k; ++i)
                    for (unsigned j = 0; j < n; ++j)
                        ptr[bi + i * ldb + j] = value(i, j);
                engine.copy(resident.get(), host.get(), bytes, Transfer::h2d, padded);
                auto* work = selected->workspace_bytes() ? scratch.get() : nullptr;
                if (!padded && rank == 1) {
                    bool rejected = false;
                    try { selected->execute(dev + ai + 1, dev + bi, dev + ci, work); }
                    catch (const std::invalid_argument&) { rejected = true; }
                    expect(rejected);
                }
                selected->execute(dev + ai, dev + bi, dev + ci, work);
                engine.copy(host.get(), resident.get(), bytes, Transfer::d2h, padded);
                engine.synchronize(padded);
                for (unsigned i = 0; i < m; ++i)
                    for (unsigned j = 0; j < n; ++j)
                        expect(ptr[ci + i * n + j] == value((i * 13 + rank) % k, j));
                expect(ptr[ci - 1] == T{-29} && ptr[ci + m * n] == T{-29});
                ++checked;
            }
        }
        expect(checked > 0);
        std::cout << "indexed checks=" << checked << '\n';
    }
    return active;
}
} // namespace

int main() try {
    const auto init = cuInit(0);
    if (init == CUDA_ERROR_NO_DEVICE) return 77;
    expect(init == CUDA_SUCCESS);
    int count{};
    expect(cuDeviceGetCount(&count) == CUDA_SUCCESS);
    if (!count) return 77;
    auto op = numeric_options(AXON_NUMERIC_MATMUL, 32, 128);
    op.m = op.k = 128;
    auto standard = make_cuda_engine({});
    expect(standard->prepare(op, false)->optimization().contains(R"("reason":"disabled")"));
    auto engine = make_cuda_engine({.optimization_flags = 4u});
    expect(engine->prepare(op, false, 0)->optimization().contains(R"("reason":"disabled")"));
    expect(!standard->prepare(op, false, 4u)->optimization().contains(R"("reason":"disabled")"));
    op.n = 1;
    expect(engine->prepare(op, false)->optimization() == "{}");
    unsigned active{};
    for (bool padded : {false, true}) {
        active += exercise<float>(*engine, padded);
        active += exercise<double>(*engine, padded);
    }
    std::cout << "cuBLASLt selected for " << active << "/4 layouts\n";
    // A build with only the cuBLAS headers may intentionally lack Lt.
    return active ? 0 : 77;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
