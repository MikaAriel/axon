// Benchmark-only in-process binding. Each handle belongs to one synchronous caller.
#include <axon/inference.hpp>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <utility>

namespace {
using axon::inference::Engine;
thread_local char message[512];
template <class F> int checked(F op) noexcept {
    try {
        op();
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(message, sizeof message, "%s", e.what());
    } catch (...) {
        std::snprintf(message, sizeof message, "unexpected exception");
    }
    return -1;
}
} // namespace
extern "C" {
const char *metal_error() noexcept {
    return message;
}
int metal_load(Engine **out, const char *model, int device, int replay, int fused, std::size_t rows,
               std::size_t width, std::size_t output) noexcept {
    return checked([&] {
        if (!out || *out || !model || !*model || !rows || !width || !output || device < -1 ||
            (replay != 0 && replay != 1) || (fused != 0 && fused != 1))
            throw std::invalid_argument("invalid benchmark handle");
        auto engine =
            Engine::load(model, {.device = device, .replay = replay != 0, .fuse_cpu = fused != 0});
        if (engine.input() != axon::inference::Shape{rows, width} ||
            engine.output() != axon::inference::Shape{rows, output})
            throw std::invalid_argument("benchmark shape mismatch");
        *out = new Engine(std::move(engine));
    });
}
int metal_run(Engine *engine, const float *x, std::size_t n, float *y, std::size_t k) noexcept {
    return checked([&] {
        if (!engine || !x || !y || n != engine->input().size() || k != engine->output().size())
            throw std::invalid_argument("invalid benchmark spans");
        // Reject malformed pointer ranges before constructing spans. The
        // synchronous Engine additionally checks overlap and slot ownership.
        const auto a = reinterpret_cast<std::uintptr_t>(x);
        const auto b = reinterpret_cast<std::uintptr_t>(y);
        if (a % alignof(float) || b % alignof(float) || n > (UINTPTR_MAX - a) / sizeof(float) ||
            k > (UINTPTR_MAX - b) / sizeof(float))
            throw std::invalid_argument("invalid benchmark addresses");
        engine->run({x, n}, {y, k});
    });
}
void metal_free(Engine *engine) noexcept {
    delete engine;
}
}
