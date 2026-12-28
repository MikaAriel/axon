#include <axon/shard_planner.hpp>

#include <array>
#include <limits>
#include <source_location>
#include <stdexcept>
#include <string>

#ifdef AXON_HAS_LOCAL
#include <axon/math/numeric.hpp>
#include <axon/net/local.hpp>
#include <bit>
#include <chrono>
#include <iostream>
#include <memory>
#include <sstream>
#endif

namespace {
using namespace axon;
using namespace axon::shard;

void check(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok) throw std::runtime_error("shard planner line " + std::to_string(at.line()));
}

void planner_test() {
    Descriptor d{7, 9, 128, 128, 32768, 512};
    Profile local{true, true, {true}, 100, 500, 1e9};
    auto peer = local;
    peer.resident = d;
    peer.rtt_ns = 3000;
    std::array profiles{local, peer};
    auto plan = [&] { return choose(d, profiles, Input::may_stage).value(); };
    check(plan().index == 1 && plan().resident && plan().transfer_bytes == 512);
    check(plan().estimated_ns == 12800 + 3000 + 512);
    profiles[1].rtt_ns = 1e6;
    check(plan().index == 0 && !plan().resident && plan().transfer_bytes == 33280);
    check(choose(d, profiles, Input::resident_only)->index == 1);
    profiles[1].rtt_ns = 3000;
    profiles[1].bytes_per_second = 1e3;
    check(plan().index == 0);
    profiles[1] = peer;
    profiles[1].resident->version++;
    check(!choose(d, profiles, Input::resident_only));
    profiles[1] = peer;
    profiles[1].resident->first_row++;
    check(!choose(d, profiles, Input::resident_only));
    profiles[1] = peer;
    profiles[1].trusted = false;
    check(plan().index == 0);
    profiles[1].trusted = true;
    profiles[1].verified = {false, true, true, true};
    check(plan().index == 0);
    profiles[1] = peer;
    check(!peer.verified.nccl && !peer.verified.nixl && !peer.verified.gpudirect);
    profiles[1].ns_per_row = std::numeric_limits<double>::quiet_NaN();
    check(plan().index == 0);
    profiles[1] = peer;
    profiles[1].ready = false;
    check(plan().index == 0);
    profiles[1] = peer;
    check(fallback(d, profiles, 1, {status::unavailable, delivery::not_sent})->index == 0);
    check(!fallback(d, profiles, 1, {status::cancelled, delivery::not_sent}));
    for (auto sent : {delivery::uncertain, delivery::replied}) {
        const auto no_retry = fallback(d, profiles, 1, {status::unavailable, sent});
        check(!no_retry && no_retry.error().sent == sent);
    }
    d.input_bytes = UINT64_MAX;
    check(choose(d, profiles, Input::may_stage).error().reason == status::invalid);
}

#ifdef AXON_HAS_LOCAL
// Fixed, bounded wire protocol for trusted stdin/stdout only. No listener.
// Each session pins at most two row ranges. Each may be installed once.
constexpr std::size_t rows = 128, cols = 256, elements = rows * cols;
using Matrix = std::array<float, elements>;
using Output = std::array<float, rows>;
struct Slot {
    std::unique_ptr<const Matrix> input;
    std::uint64_t version{}, last_sequence{};
};

void product(const Matrix& a, Output& out) {
    static constexpr auto x = [] {
        std::array<float, cols> v{};
        for (std::size_t i = 0; i < cols; ++i) v[i] = float(i % 13 + 1);
        return v;
    }();
    check(math::gemv<float>({a, rows, cols}, x, out) == AXON_OK);
}

void placement(std::istream& in, std::ostream& out, std::size_t i, std::uint64_t version,
               const Slot& slot) {
    const Descriptor d{1, version, rows * i, rows, elements, rows * 4};
    std::array<Profile, 2> profiles{};
    bool peer_staged{};
    in >> peer_staged;
    for (auto& p : profiles) {
        in >> p.ns_per_row >> p.rtt_ns >> p.bytes_per_second;
        p.verified.cpu = p.trusted = p.ready = true;
    }
    check(in.good());
    if (slot.input && slot.version == version) profiles[0].resident = d;
    profiles[1].ready = peer_staged;
    if (i == 1 && peer_staged) profiles[1].resident = d;
    // Explicit partition experiment. Also report the unconstrained decision.
    const auto placed = (i == 1 && !peer_staged)
        ? fallback(d, profiles, 1, {status::unavailable, delivery::not_sent})
        : choose(d, profiles, Input::resident_only);
    const auto fastest = choose(d, profiles, Input::may_stage).value();
    const auto chosen = placed.value();
    out << chosen.index << ' ' << chosen.resident << ' ' << chosen.transfer_bytes << ' '
        << chosen.estimated_ns << ' ' << fastest.index << ' ' << fastest.estimated_ns << '\n';
}

void worker(std::istream& in, std::ostream& out) {
    using namespace std::chrono;
    std::array<Slot, 2> slots{};
    Output result{};
    bulk::Config cfg;
    cfg.target = "shard";
    cfg.queue_slots = 1;
    cfg.trace_transfers = true;
    bulk::LocalPeer peer(cfg, [&](context, bulk::Bytes bytes) {
        const auto i = std::to_integer<unsigned>(bytes.front());
        product(*slots.at(i).input, result);
        return rows;
    });
    out << "axon-shard-1 " << math::matmul_path<float>(rows, 1, cols) << '\n' << std::flush;
    std::string op;
    while (in >> op) {
        if (op == "ping") {
            out << "pong\n";
        } else if (op == "probe") {
            std::array<char, elements> payload{};
            check(in.get() == '\n' && in.read(payload.data(), elements));
            out << "ok\n";
        } else if (op == "sample") {
            Matrix calibration{};
            calibration.fill(1);
            const auto start = axon::clock::now();
            product(calibration, result);
            out << duration_cast<nanoseconds>(axon::clock::now() - start).count() << '\n';
        } else {
            std::size_t i{};
            std::uint64_t version{};
            check((in >> i >> version) && i < slots.size() && version);
            auto& slot = slots[i];
            if (op == "plan") {
                placement(in, out, i, version, slot);
            } else if (op == "put") {
                std::array<unsigned char, elements> bytes{};
                check(!slot.input && in.get() == '\n' &&
                      in.read(reinterpret_cast<char*>(bytes.data()), bytes.size()));
                auto a = std::make_unique<Matrix>();
                for (std::size_t j = 0; j < elements; ++j) (*a)[j] = bytes[j];
                slot.input = std::move(a);
                slot.version = version;
                out << "stored " << i << ' ' << version << '\n';
            } else {
                std::uint64_t seq{};
                check(op == "run" && slot.input && slot.version == version &&
                      (in >> seq) && seq > slot.last_sequence);
                // Reserve the sequence before submission, including on error.
                slot.last_sequence = seq;
                const auto start = axon::clock::now();
                auto frame = peer.prepare(1, [i](auto bytes) { bytes.front() = std::byte(i); });
                auto pending = peer.ask(context::for_timeout(5s), std::move(frame)).value();
                const auto receipt = pending.get().value();
                const auto elapsed = duration_cast<nanoseconds>(axon::clock::now() - start).count();
                check(receipt.path == net::route::view && receipt.reply == rows);
                const auto stats = peer.diagnostics();
                check(stats.local == stats.dispatched && !stats.failed);
                out << i << ' ' << version << ' ' << seq << ' ' << elapsed << ' ' << stats.local << '\n';
                for (float y : result) {
                    const auto bits = std::bit_cast<std::uint32_t>(y);
                    for (unsigned shift = 0; shift < 32; shift += 8)
                        out.put(static_cast<char>(bits >> shift));
                }
            }
        }
        out.flush();
        check(out.good());
    }
}

void worker_test() {
    const auto staged = "put 1 7\n" + std::string(elements, '\1');
    for (const auto& suffix : {std::string("put 1 7\n"), std::string("run 1 8 1\n"),
                               std::string("run 1 7 1\nrun 1 7 1\n")}) {
        std::istringstream in(staged + suffix);
        std::ostringstream out;
        bool failed = false;
        try { worker(in, out); }
        catch (const std::runtime_error&) { failed = true; }
        check(failed);
        const auto text = out.str();
        check(text.contains("stored 1 7\n"));
        check(text.contains("1 7 1 ") == suffix.starts_with("run 1 7"));
    }
}
#endif
}  // namespace

int main(int argc, char** argv) {
#ifdef AXON_HAS_LOCAL
    if (argc == 2 && std::string_view(argv[1]) == "--worker") {
        try { worker(std::cin, std::cout); }
        catch (...) { return 2; }
        return 0;
    }
    worker_test();
#else
    (void)argv;
#endif
    if (argc != 1) return 2;
    planner_test();
}
