// One process per TensorRT route. Invoke through trt_pair_run.py on trusted plans.
// Timing begins with an already-filled pinned buffer. The separate resident
// diagnostic uploads each new input before timing and downloads after timing.
#include <NvInferRuntime.h>
#include <axon/inference_tensorrt.hpp>
#include <cuda.h>
#include <openssl/sha.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <vector>

namespace {
using Ns = std::uint64_t;
using Clock = std::chrono::steady_clock;
using namespace nvinfer1;
using namespace std::literals;

Ns elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}
void check(bool ok, const char *msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
std::size_t number(std::string_view s, std::size_t min, std::size_t max) {
    std::size_t n{};
    auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    check(ec == std::errc{} && end == s.data() + s.size() && min <= n && n <= max,
          "invalid extent or repetition count");
    return n;
}
template <class T> std::vector<T> read(const std::filesystem::path &path, std::size_t count) {
    check(std::filesystem::is_regular_file(path) && count && count <= ((1u << 30) / sizeof(T)) &&
              std::filesystem::file_size(path) == count * sizeof(T),
          "bad file size");
    std::vector<T> data(count);
    std::ifstream f(path, std::ios::binary);
    check(f.read(reinterpret_cast<char *>(data.data()), count * sizeof(T)) && f.peek() == EOF,
          "cannot read fixture");
    return data;
}
void verify(std::span<const unsigned char> data, std::string_view digest) {
    unsigned char hash[32]{};
    check(digest.size() == 64 && SHA256(data.data(), data.size(), hash), "missing trusted digest");
    constexpr auto hex = "0123456789abcdef";
    for (unsigned i = 0; i < 32; ++i)
        check(hex[hash[i] >> 4] == digest[2 * i] && hex[hash[i] & 15] == digest[2 * i + 1],
              "plan digest mismatch");
}

struct Bank {
    std::size_t batch, inputs, outputs;
    std::vector<float> x, y;
    Bank(const std::filesystem::path &dir, std::size_t b, std::size_t in, std::size_t out)
        : batch(b), inputs(in), outputs(out), x(read<float>(dir / "x.f32", 32 * in)),
          y(read<float>(dir / "y.f32", 32 * out)) {
        auto finite = [](float v) { return std::isfinite(v); };
        check(std::ranges::all_of(x, finite) && std::ranges::all_of(y, finite), "nonfinite fixture");
        x.resize(64 * in);
        y.resize(64 * out);
        std::copy_n(x.data(), 32 * in, x.data() + 32 * in);
        std::copy_n(y.data(), 32 * out, y.data() + 32 * out);
    }
    std::size_t h2d() const { return batch * inputs * sizeof(float); }
    std::size_t d2h() const { return batch * outputs * sizeof(float); }
};

struct Logger final : ILogger {
    void log(Severity s, const char *) noexcept override {
        if (s <= Severity::kERROR)
            std::fputs("TensorRT reported an error\n", stderr);
    }
};
void cuda(CUresult rc) {
    check(rc == CUDA_SUCCESS, "CUDA driver call failed");
}

// Minimal independent C++ control. No AXON context, memory or submission API.
struct Direct {
    Logger logger;
    CUdevice device{};
    CUcontext ctx{};
    CUstream stream{};
    CUdeviceptr dx{}, dy{};
    void *px{}, *py{};
    std::unique_ptr<IRuntime> runtime;
    std::unique_ptr<ICudaEngine> engine;
    std::unique_ptr<IExecutionContext> run;

    Direct(const char *file, const char *sha, const Bank &bank) {
        auto plan = read<unsigned char>(file, std::filesystem::file_size(file));
        verify(plan, sha);
        cuda(cuInit(0));
        int count{};
        cuda(cuDeviceGetCount(&count));
        check(count == 1, "expected one GPU");
        cuda(cuDeviceGet(&device, 0));
        cuda(cuDevicePrimaryCtxRetain(&ctx, device));
        cuda(cuCtxSetCurrent(ctx));
        cuda(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
        runtime.reset(createInferRuntime(logger));
        check(bool(runtime), "TensorRT runtime failure");
        engine.reset(runtime->deserializeCudaEngine(plan.data(), plan.size()));
        check(engine && engine->getNbIOTensors() == 2 && engine->getNbOptimizationProfiles() == 1 &&
                  engine->getNbAuxStreams() == 0 && !engine->getStreamableWeightsSize(),
              "unsupported TensorRT plan");
        run.reset(engine->createExecutionContext());
        check(bool(run), "TensorRT context failure");
        for (int i = 0; i < 2; ++i) {
            auto name = engine->getIOTensorName(i);
            check(name, "missing tensor");
            auto dims = engine->getTensorShape(name), stride = run->getTensorStrides(name);
            bool in = engine->getTensorIOMode(name) == TensorIOMode::kINPUT;
            auto &ptr = in ? dx : dy;
            const auto cols = in ? bank.inputs : bank.outputs;
            check(!ptr && (in || engine->getTensorIOMode(name) == TensorIOMode::kOUTPUT) &&
                      dims.nbDims == 2 && stride.nbDims == 2 && dims.d[0] == std::int64_t(bank.batch) &&
                      dims.d[1] == std::int64_t(cols) && stride.d[0] == dims.d[1] && stride.d[1] == 1 &&
                      engine->getTensorDataType(name) == DataType::kFLOAT &&
                      engine->getTensorFormat(name) == TensorFormat::kLINEAR &&
                      engine->getTensorLocation(name) == TensorLocation::kDEVICE &&
                      engine->getTensorVectorizedDim(name) == -1 && !engine->isShapeInferenceIO(name),
                  "wrong binding");
            cuda(cuMemAlloc(&ptr, in ? bank.h2d() : bank.d2h()));
            check(run->setTensorAddress(name, reinterpret_cast<void *>(ptr)), "bind failed");
        }
        cuda(cuMemHostAlloc(&px, bank.h2d(), 0));
        cuda(cuMemHostAlloc(&py, bank.d2h(), 0));
    }
    ~Direct() {
        // The process exits on errors. Never reclaim buffers after an uncertain submission.
        if (cuStreamSynchronize(stream) != CUDA_SUCCESS)
            std::_Exit(1);
        run.reset();
        engine.reset();
        runtime.reset();
        cuMemFreeHost(px);
        cuMemFreeHost(py);
        cuMemFree(dx);
        cuMemFree(dy);
        cuStreamDestroy(stream);
        cuDevicePrimaryCtxRelease(device);
    }
    template <class Consume>
    Ns step(const Bank &bank, const float *src, bool resident, Consume consume) {
        std::memcpy(px, src, bank.h2d());
        auto begin = Clock::now();
        cuda(cuMemcpyHtoDAsync(dx, px, bank.h2d(), stream));
        if (resident) {
            cuda(cuStreamSynchronize(stream));
            begin = Clock::now();
        }
        check(run->enqueueV3(stream), "enqueue failed");
        Ns ns{};
        if (resident) {
            cuda(cuStreamSynchronize(stream));
            ns = elapsed(begin);
        }
        cuda(cuMemcpyDtoHAsync(py, dy, bank.d2h(), stream));
        cuda(cuStreamSynchronize(stream));
        return consume(static_cast<float *>(py), begin, ns);
    }
};

struct Managed {
    axon::inference::TensorRTSlot slot;
    axon::ArrayContext ctx;
    axon::Array dx, dy, px, py;
    bool segmented;
    axon::Array pin(const axon::Array &device, std::size_t batch, std::size_t cols) {
        auto d = device.descriptor();
        check(d.precision == 32 && d.rows == batch && d.columns == cols && d.stride == cols &&
                  d.bytes == batch * cols * sizeof(float) && !d.complex_data,
              "wrong slot shape");
        d.device = -1;
        return ctx.empty(d, true);
    }
    Managed(const char *file, const char *sha, const Bank &bank, bool split)
        : slot(axon::inference::TensorRTSlot::load(file, sha)), ctx(slot.arrays()), dx(slot.input()),
          dy(slot.output()), px(pin(dx, bank.batch, bank.inputs)),
          py(pin(dy, bank.batch, bank.outputs)), segmented(split) {}
    template <class Consume>
    Ns step(const Bank &bank, const float *src, bool resident, Consume consume) {
        int status;
        auto write = px.try_write(status);
        check(bool(write), "input busy");
        std::memcpy(write.data(), src, bank.h2d());
        write.commit();
        const auto generation = py.generation(), produced = dy.generation();
        auto begin = Clock::now();
        Ns ns{};
        if (segmented || resident) {
            ctx.copy(px, dx);
            if (resident)
                begin = Clock::now();
            slot.run();
            if (resident)
                ns = elapsed(begin);
            ctx.copy(dy, py);
        } else
            slot.run_pinned(px, py);
        auto lease = py.try_read();
        check(lease && lease.bytes().size() == bank.d2h(), "invalid output");
        auto result = consume(reinterpret_cast<const float *>(lease.bytes().data()), begin, ns);
        check(py.generation() == generation + 1 && dy.generation() == produced + 1, "stale output");
        return result;
    }
};

void measure(auto &route, const Bank &bank, std::string_view name, Ns prepare, std::size_t warmup,
             std::size_t repeats) {
    const bool resident = name.ends_with("-resident");
    double checksum{}, max_error{};
    std::vector<Ns> times;
    times.reserve(repeats);
    auto step = [&](std::size_t trial) {
        auto row = trial == 2 ? 0 : trial >= 3 ? (trial - 1) % 32 : trial;
        auto count = bank.batch * bank.outputs;
        return route.step(bank, bank.x.data() + row * bank.inputs, resident,
                          [&](const float *y, Clock::time_point start, Ns ns) {
                              checksum = std::accumulate(y, y + count, 0.);
                              if (!resident)
                                  ns = elapsed(start);
                              check(std::isfinite(checksum), "nonfinite checksum");
                              auto ref = bank.y.data() + row * bank.outputs;
                              const bool image = bank.outputs == 1000;
                              for (std::size_t i = 0; i < count; ++i) {
                                  const auto error = std::abs(double(y[i]) - ref[i]);
                                  check(std::isfinite(error) &&
                                            error <= (image ? 2e-4 : 2e-5) + 1e-4 * std::abs(ref[i]),
                                        "logit mismatch");
                                  max_error = std::max(max_error, error);
                              }
                              if (image)
                                  for (std::size_t i = 0; i < count; i += bank.outputs) {
                                      auto best = [&](const float *v) {
                                          return std::max_element(v + i, v + i + bank.outputs) - v;
                                      };
                                      check(best(y) == best(ref), "top-1 mismatch");
                                  }
                              return ns;
                          });
    };
    const auto first = step(0);
    for (std::size_t i = 1; i <= warmup; ++i)
        step(i);
    for (std::size_t i = 0; i < repeats; ++i)
        times.push_back(step(1 + warmup + i));
    std::sort(times.begin(), times.end());
    auto q = [&](std::size_t p) { return times[(p * repeats - 1) / 1000]; };
    rusage memory{};
    check(!getrusage(RUSAGE_SELF, &memory), "RSS unavailable");
    std::cout << std::setprecision(17) << "{\"route\":\"" << name << "\",\"scope\":\""
              << (resident ? "resident_run_and_sync" : "pinned_to_fp64_sum")
              << "\",\"prepare_ns\":" << prepare << ",\"first_ns\":" << first
              << ",\"p50_ns\":" << q(500) << ",\"p95_ns\":" << q(950) << ",\"p99_ns\":" << q(990)
              << ",\"p999_ns\":" << q(999) << ",\"max_ns\":" << times.back()
              << ",\"h2d_bytes\":" << (resident ? 0 : bank.h2d())
              << ",\"d2h_bytes\":" << (resident ? 0 : bank.d2h()) << ",\"samples\":" << repeats
              << ",\"verified_calls\":" << 1 + warmup + repeats << ",\"checksum\":" << checksum
              << ",\"max_abs_error\":" << max_error << ",\"process_peak_rss_kib\":" << memory.ru_maxrss
              << "}\n";
}
} // namespace

int main(int argc, char **argv) try {
    check(argc == 11 && argv[10] == "--cuda-idle"sv,
          "usage: trt_pair ROUTE PLAN SHA256 BANK BATCH IN OUT WARMUP REPEATS --cuda-idle");
    std::string_view name = argv[1];
    check(name == "direct" || name == "axon" || name == "segmented" || name == "direct-resident" ||
              name == "axon-resident",
          "invalid route");
    const auto warmup = number(argv[8], 0, 100000), repeats = number(argv[9], 1, 1000000);
    check(warmup + repeats >= 32, "insufficient samples for alternating inputs");
    const auto visible = std::getenv("CUDA_VISIBLE_DEVICES"), enabled = std::getenv("AXON_TEST_CUDA");
    check(enabled && enabled == "1"sv && visible && std::string_view(visible).starts_with("GPU-") &&
              std::strlen(visible) == 40 && !std::strchr(visible, ','),
          "single authorized GPU UUID required");
    Bank bank(argv[4], number(argv[5], 1, 32), number(argv[6], 1, 150528), number(argv[7], 1, 1000));
    auto start = Clock::now();
    if (name.starts_with("direct")) {
        Direct route(argv[2], argv[3], bank);
        measure(route, bank, name, elapsed(start), warmup, repeats);
    } else {
        Managed route(argv[2], argv[3], bank, name == "segmented");
        measure(route, bank, name, elapsed(start), warmup, repeats);
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
