// One process per run, identical host input bank and host consumer to metal.py.
#include <algorithm>
#include <axon/inference_session.hpp>
#include <axon/array.hpp>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace axon::inference;
using Data = std::vector<float>;
using Tick = std::int64_t;
extern "C" double metal_consume(const float *, std::size_t) noexcept;
static Tick now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
static Data read_input() {
    std::ifstream file("x.bin", std::ios::binary | std::ios::ate);
    const auto bytes = static_cast<std::streamoff>(file.tellg());
    if (bytes <= 0 || bytes % 128 || bytes > (1LL << 29))
        throw std::runtime_error("invalid input bank");
    Data data(bytes / 4);
    if (!file.seekg(0).read(reinterpret_cast<char *>(data.data()), bytes))
        throw std::runtime_error("incomplete input bank");
    return data;
}

static void measure(auto &engine, const Data &bank, Tick epoch, Tick prepared, int repeats,
                    std::string_view route, Shape x, Shape y) {
    const auto n = engine.input().size();
    if (engine.input() != x || engine.output() != y || n * 32 != bank.size())
        throw std::runtime_error("model/input shape mismatch");
    auto output = engine.make_output();
    const auto ready = now();
    auto call = [&](int i) {
        engine.run({bank.data() + (i % 32) * n, n}, output);
        return metal_consume(output.data(), output.size());
    };
    const auto flag = std::getenv("METAL_AUDIT_ORDER");
    const bool audit = flag && std::string_view(flag) == "1";
    std::vector<double> order(audit ? 4196 + repeats : 0);
    std::size_t position{};
    auto step = [&](int i) {
        const double value = call(i);
        if (audit)
            order[position++] = value;
        return value;
    };
    const auto first = step(0);
    const auto done = now();
    double checksum = first;
    std::vector<Tick> elapsed{done - epoch};
    for (int i = 1; i < 4096; ++i) {
        checksum += step(i);
        if (i == 15 || i == 127 || i == 1023 || i == 4095)
            elapsed.push_back(now() - epoch);
    }
    // Separate measured segment after the un-warmed cumulative run.
    for (int i = 0; i < 100; ++i)
        checksum += step(i);
    std::vector<Tick> samples(repeats);
    for (int i = 0; i < repeats; ++i) {
        auto start = now();
        checksum += step(i);
        samples[i] = now() - start;
    }
    if (!std::isfinite(checksum))
        throw std::runtime_error("nonfinite output");
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line) && !line.starts_with("VmHWM:")) {
    }
    const auto rss = std::stoll(line.substr(6));
    if (audit) {
        std::ofstream file("order.bin", std::ios::binary);
        file.write(reinterpret_cast<const char *>(order.data()), order.size() * sizeof(double));
        file.close();
        if (!file || position != order.size())
            throw std::runtime_error("order trace write failed");
    }
    std::ofstream check("got.bin", std::ios::binary);
    for (int i = 0; i <= 32; ++i) {
        call(i);
        check.write(reinterpret_cast<const char *>(output.data()), output.size() * sizeof(float));
    }
    check.close();
    if (!check)
        throw std::runtime_error("validation output write failed");
    std::cout << std::setprecision(17) << R"({"route":")" << route << R"(","prepare_ns":)"
              << ready - prepared << R"(,"first_ns":)" << done - ready << R"(,"rss_kib":)" << rss
              << R"(,"checksum":)" << checksum << R"(,"elapsed_ns":[)";
    for (size_t i = 0; i < elapsed.size(); ++i)
        std::cout << (i ? "," : "") << elapsed[i];
    std::cout << R"(],"samples":[)";
    for (int i = 0; i < repeats; ++i)
        std::cout << (i ? "," : "") << samples[i];
    std::cout << "]}\n";
}
int main(int argc, char **argv) try {
    if (argc != 10)
        throw std::runtime_error(
            "metal_native cpu|cuda MODE EPOCH_NS REPEATS THREADS XROWS XCOLS YROWS YCOLS");
    const std::string_view device = argv[1], mode = argv[2];
    const auto epoch = std::stoll(argv[3]);
    const int repeats = std::stoi(argv[4]);
    const unsigned threads = std::stoul(argv[5]);
    const auto rows = std::stoul(argv[6]);
    const Shape x{rows, std::stoul(argv[7])}, y{std::stoul(argv[8]), std::stoul(argv[9])};
    if ((device != "cuda" && device != "cpu") || repeats < 1 || repeats > 1000000 ||
        (threads != 1 && threads != 4) || epoch <= 0 || epoch > now())
        throw std::runtime_error("invalid measurement parameters");
    auto data = read_input();
    const auto start = now();
    if (mode == "session") {
        Goal goal;
        goal.input = x;
        goal.cpu_threads = threads;
        goal.cuda_idle = device == "cuda";
        goal.auto_device = goal.cuda_idle;
        goal.samples = 16;
        goal.expected_calls = 1024;
        auto plan = Session::prepare_family("model.axir", {data.data(), data.size() / 16}, goal);
        measure(plan, data, epoch, start, repeats, plan.selected_route(), x, y);
    } else {
        Options o;
        o.device = device == "cuda" ? 0 : -1;
        if (device == "cpu" && (mode == "fused" || mode == "panel16" || mode == "panel32" || mode == "panel64")) {
            o.fuse_cpu = true;
            o.cpu_panel = mode == "panel16" ? 16 : mode == "panel32" ? 32 : mode == "panel64" ? 64 : 0;
        } else if (device == "cpu" && (mode == "blocked" || mode == "vectorized")) {
            o.attention_algorithm = mode == "blocked" ? AttentionAlgorithm::blocked
                                                      : AttentionAlgorithm::vectorized;
        } else if (device == "cuda" && (mode == "single" || mode == "single-replay" ||
                                       mode == "mlp-replay" || mode == "lt-replay" || mode == "replay")) {
            o.single_wait = mode != "replay";
            o.replay = mode != "single";
            if (mode == "mlp-replay")
                o.flags = axon::cuda_options::fuse_mlp;
            if (mode == "lt-replay") {
                o.flags = axon::cuda_options::fuse_mlp | axon::cuda_options::fuse_linear_bias;
                o.require_linear_bias = true;
            }
        } else if (device == "cuda" && (mode == "batched" || mode == "batched-replay" ||
                                       mode == "warp" || mode == "warp-replay" ||
                                       mode == "dense" || mode == "dense-replay")) {
            o.attention_algorithm = mode.starts_with("batched") ? AttentionAlgorithm::batched
                                    : mode.starts_with("warp") ? AttentionAlgorithm::warp
                                                               : AttentionAlgorithm::fused;
            o.replay = mode.ends_with("-replay");
        } else if (mode != "axon") {
            throw std::runtime_error("unsupported benchmark device/path");
        }
        if (threads > 1 && rows >= threads) {
            o.cpu_tile_rows = rows / threads;
            o.cpu_threads = threads;
        }
        auto engine = Engine::load("model.axir", o);
        measure(engine, data, epoch, start, repeats, mode, x, y);
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
