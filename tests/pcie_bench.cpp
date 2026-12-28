// Explicit invocation only. Never probe hardware from default tests.
#include <axon/pcie.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <iostream>
#include <sched.h>
#include <stdexcept>
#include <string_view>
#include <time.h>
#include <vector>

namespace {
using namespace axon::pcie;
using Clock = std::chrono::steady_clock;
constexpr std::size_t capacity = 4194304;
constexpr std::array paths{"staged","pinned","mapped","batch","gdr","avx2","avx512","movdir64b"};
constexpr std::array directions{"h2d","d2h","ping"};
void require(bool ok, const char* error) { if (!ok) throw std::runtime_error(error); }
std::uint64_t cpu_time() {
    timespec ts{};
    require(!clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts), "thread clock");
    return ts.tv_sec * 1000000000ULL + ts.tv_nsec;
}
std::vector<Path> routes(const Info& info, std::size_t n, Direction dir) {
    std::vector<Path> list{Path::staged, Path::pinned};
    if (info.mapped) list.push_back(Path::mapped);
    if (info.batch) list.push_back(Path::batch);
    if (info.gdr_ready && dir != Direction::d2h && n <= 65536) {
        list.push_back(Path::gdr);
        if (!(n % 64)) {
            if (info.avx2) list.push_back(Path::avx2);
            if (info.avx512) list.push_back(Path::avx512);
            if (info.movdir64b) list.push_back(Path::movdir64b);
        }
    }
    return list;
}
struct Times { std::uint64_t submit, complete, cpu; };
Times trial(Slot& slot, Direction dir, Path path, std::span<const std::byte> pattern, bool fallback=false) {
    const auto n = pattern.size();
    // All producers supply identical bytes, and D2H always starts on device.
    const auto src = dir == Direction::d2h ? Path::pinned : path;
    std::memcpy(slot.input(src).data(), pattern.data(), n);
    if (dir == Direction::d2h) slot.seed_device(n);
    const auto before = slot.traffic();
    const auto start = cpu_time();
    const auto sample = slot.execute(dir, path, n);
    const auto cpu = cpu_time() - start;
    require(sample.actual == (fallback ? Path::pinned : path), "unexpected route");
    if (dir == Direction::h2d) slot.inspect_result(n);
    const auto result = slot.output(dir == Direction::h2d ? Path::pinned : path);
    require(std::memcmp(pattern.data(), result.data(), n) == 0, "byte verification");
    const auto after = slot.traffic();
    const auto bytes = dir == Direction::ping ? 2 * n : n;
    require(after.h2d_bytes-before.h2d_bytes == (dir == Direction::d2h ? 0 : n) &&
            after.d2h_bytes-before.d2h_bytes == (dir == Direction::h2d ? 0 : n) &&
            after.mapped_bytes-before.mapped_bytes == (sample.actual == Path::mapped ? bytes : 0) &&
            after.gdr_bytes-before.gdr_bytes == (sample.actual >= Path::gdr ? n : 0) &&
            after.host_bytes-before.host_bytes == (path == Path::staged ? bytes : 0) &&
            after.fallbacks-before.fallbacks == fallback, "traffic accounting");
    return {sample.submit_ns, sample.completion_ns, cpu};
}
void pattern(std::span<std::byte> data, unsigned serial) {
    // Change every byte on every trial, including the tail.
    for (std::size_t j=0; j<data.size(); ++j) data[j]=std::byte((j*37 + (j>>8) + serial*53) & 255);
}
void checks(Slot& slot) {
    std::vector<std::byte> buf(65537);
    auto reject_read = [&](std::size_t n) {
        try { slot.execute(Direction::d2h, Path::pinned, n); }
        catch (const std::length_error&) {
            try { slot.inspect_result(n); }
            catch (const std::length_error&) { return; }
        }
        throw std::runtime_error("uninitialized read accepted");
    };
    reject_read(1);
    slot.seed_device(4);
    reject_read(5);
    slot.execute(Direction::h2d, Path::pinned, 2);
    reject_read(3);
    if (slot.info().mapped) {
        slot.execute(Direction::ping, Path::mapped, 2);
        reject_read(1);
    }
    unsigned k=0;
    for (auto n : {1,3,4,7,15,16,17,31,63,64,65,127,2047,2048,2049,65535,65536,65537}) {
        auto payload = std::span(buf).first(n);
        for (auto dir : {Direction::h2d,Direction::d2h,Direction::ping}) {
            for (auto p : routes(slot.info(), n, dir)) {
                pattern(payload, ++k);
                trial(slot, dir, p, payload);
            }
        }
    }
    for (auto p : {Path::gdr,Path::avx2,Path::avx512,Path::movdir64b}) {
        pattern(buf, ++k);
        trial(slot, Direction::ping, p, buf, true);
    }
    pattern(buf, ++k);
    if (!slot.info().gdr_ready) trial(slot, Direction::h2d, Path::gdr, std::span(buf).first(4), true);
    pattern(buf, ++k);
    if (!slot.info().batch) trial(slot, Direction::ping, Path::batch, buf, true);
    for (std::size_t n : {std::size_t(0),capacity+1}) {
        try { slot.execute(Direction::ping,Path::pinned,n); }
        catch (const std::length_error&) { continue; }
        throw std::runtime_error("size accepted");
    }
    pattern(buf, ++k);
    trial(slot, Direction::d2h, Path::gdr, buf, true);
    slot.close();
    slot.close();
    try { slot.execute(Direction::ping,Path::pinned,1); }
    catch (const std::logic_error&) { return; }
    throw std::runtime_error("closed accepted");
}

void benchmark(Slot& slot, unsigned session, bool mixed, bool adaptive, std::uint64_t setup, std::string_view tag) {
    const auto& m = slot.info();
    std::cout << std::boolalpha << R"({"device":")" << m.name << tag
              << R"(","driver":)" << m.driver << R"(,"headers":)" << m.headers
              << R"(,"session":)" << session << R"(,"mode":")" << (mixed ? "mixed" : adaptive ? "adaptive" : "solo")
              << R"(","cpu":)" << sched_getcpu() << R"(,"cc":)" << m.cc
              << R"(,"setup_ns":)" << setup << R"(,"gdr_setup_ns":)" << m.gdr_setup_ns
              << R"(,"gdr":")" << m.gdr << R"(","gdr_ready":)" << m.gdr_ready
              << R"(,"batch":)" << m.batch << R"(,"mapped":)" << m.mapped
              << R"(,"avx2":)" << m.avx2 << R"(,"avx512":)" << m.avx512
              << R"(,"movdir64b":)" << m.movdir64b << "}\n";
    std::vector<std::byte> buf(capacity);
    for (std::size_t n : {4,16,64,256,1024,4096,16384,65536,262144,1048576,4194304}) {
        if (mixed && n!=64 && n!=4096 && n!=1048576) continue;
        if (adaptive && n!=4 && n!=4096 && n!=65536 && n!=1048576 && n!=4194304) continue;
        const unsigned rounds = adaptive ? (n <= 65536 ? 128 : 32) : n <= 16384 ? 1024 : n <= 262144 ? 256 : 64;
        auto payload = std::span(buf).first(n);
        for (auto dir : {Direction::h2d,Direction::d2h,Direction::ping}) {
            auto list = routes(m,n,dir);
            if (adaptive)
                std::erase_if(list, [](Path p){return p>Path::gdr || p==Path::batch;});
            std::vector<std::vector<Times>> data(list.size(), std::vector<Times>(rounds+1));
            for (unsigned i=0; i<=rounds; ++i) {
                for (unsigned j=0; j<list.size(); ++j) {
                    const auto k = (i+j+session)%list.size();
                    // Each path sees the same steady input set, rotated to
                    // prevent a skipped operation passing on stale data.
                    const unsigned value = i ? (i-1 + 11*k) % rounds : 201 + 5*k;
                    pattern(payload, value + session*7);
                    data[k][i] = trial(slot,dir,list[k],payload);
                }
            }
            for (std::size_t k=0; k<list.size(); ++k) {
                std::cout << R"({"direction":")" << directions[int(dir)] << R"(","path":")"
                          << paths[int(list[k])] << R"(","bytes":)" << n << R"(,"verified":)"
                          << rounds+1 << R"(,"samples":[)";
                bool first=true;
                for (const auto& t : data[k]) {
                    if (!first) std::cout << ',';
                    std::cout << '[' << t.submit << ',' << t.complete << ',' << t.cpu << ']';
                    first=false;
                }
                std::cout << "]}\n";
            }
        }
    }
    slot.close();
    require(bool(std::cout.flush()), "capture write");
}
} // namespace

int main(int argc,char** argv) try {
    using namespace std::literals;
    if (argc < 2 || (argv[1] != "--check"sv && argv[1] != "--run"sv)) {
        std::cerr << "Explicit --check or --run SESSION solo|mixed|adaptive [device-tag] required\n";
        return 2;
    }
    const bool run = argv[1] == "--run"sv;
    const std::string_view tag = argc==5 ? argv[4] : "";
    if (run) require((argc==4 || argc==5) && std::string_view(argv[2]).size()==1 &&
                     argv[2][0]>='1' && argv[2][0]<='3' && (argv[3]=="solo"sv || argv[3]=="mixed"sv || argv[3]=="adaptive"sv) &&
                     tag.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-")==tag.npos,
                     "invalid arguments");
    const bool mixed = run && argv[3]=="mixed"sv;
    const bool adaptive = run && argv[3]=="adaptive"sv;
    Options opt{0,capacity,2*capacity+(mixed ? 262144 : 0),3*capacity,65536,!adaptive,mixed};
    if (!run) {
        for (auto invalid : {Options{}, Options{0,1,0,capacity}, Options{0,1,2,3}}) {
            try { Slot ignored(invalid); }
            catch (const std::invalid_argument&) { continue; }
            catch (const std::length_error&) { continue; }
            throw std::runtime_error("invalid budget accepted");
        }
    }
    const auto start = Clock::now();
    Slot slot(opt);
    const auto setup = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
    if (run) benchmark(slot,argv[2][0]-'0',mixed,adaptive,setup,tag);
    else {
        checks(slot);
        std::cout << slot.info().name << " checks passed, mapped=" << slot.info().mapped
                  << " batch=" << slot.info().batch << " gdr=" << slot.info().gdr << '\n';
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
