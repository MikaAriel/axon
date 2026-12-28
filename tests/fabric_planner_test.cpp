#include <axon/fabric_planner.hpp>

#include <array>
#include <charconv>
#include <iomanip>
#include <iostream>
#include <limits>
#include <source_location>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace axon;
using namespace axon::fabric;
using enum Device;

void check(bool ok, std::source_location line = std::source_location::current()) {
    if (!ok) throw std::runtime_error("fabric planner line " + std::to_string(line.line()));
}

Profile profile(Device kind, Count worker, double ns) {
    Profile p;
    p.kind = kind;
    p.trusted = p.ready = true;
    p.threads = 1;
    p.measured = p.current = {worker, worker, 1, 1};
    p.measured_at_ns = 10;
    p.ttl_ns = 10;
    p.compute_per_row = {ns, ns};
    if (kind == remote_cpu || kind == remote_gpu) p.rtt = {10, 10};
    return p;
}

Request job() { return {{7, 2, 32, 128, 4096, 512}, 1, 11, 1, {}}; }

void single() {
    auto work = job();
    std::array p{profile(local_cpu, 1, 20), profile(local_cpu, 1, 8),
                 profile(local_gpu, 1, 3), profile(remote_gpu, 2, 2)};
    p[1].threads = 4;
    p[2].setup = {1500, 1500};
    p[3].setup = {1000, 1000};
    const auto d = FabricPlanner::choose(work, p).value();
    check(d.baseline.parts[0].index == 1 && d.selected == d.baseline);
    check(d.reason == Reason::missing_holdout && d.candidate->parts[0].index == 3);
    check(d.candidate->call.p50_ns == 266 && d.break_even_calls == 2);
    work.repeats = 100;
    check(FabricPlanner::choose(work, p)->baseline.parts[0].index == 2);

    auto& gpu = p[3];
    gpu.setup = {2, 3};
    gpu.compute_per_row = {2, 3};
    gpu.rtt = {10, 20};
    gpu.queue = {4, 5};
    gpu.stage_bytes_per_row = 8;
    gpu.call_bytes_per_row = 4;
    gpu.fixed_bytes_per_call = 32;
    gpu.bytes_per_second = 1e9;
    gpu.tail_bytes_per_second = 5e8;
    const auto cost = FabricPlanner::choose(work, p)->candidate.value();
    check(cost.stage_bytes == 1024 && cost.call_bytes == 544);
    check(cost.setup == Time{1036, 2071} && cost.call == Time{814, 1497});
    check(!FabricPlanner::choose(work, p)->break_even_calls);
    gpu.stage_bytes_per_row = UINT64_MAX;
    check(!FabricPlanner::choose(work, p)->candidate);
}

void layouts() {
    auto work = job();
    work.data.rows = 1025;
    work.merge = {3, 5};
    std::array p{profile(local_cpu, 1, 4), profile(remote_cpu, 2, 2),
                 profile(remote_gpu, 3, 2), profile(remote_gpu, 4, 1)};
    for (auto limit : {1U, 2U, 4U}) {
        work.worker_limit = limit;
        const auto plan = FabricPlanner::choose(work, p)->candidate.value();
        check(plan.count == limit);
        Count first = work.data.first_row;
        double slowest = 0;
        for (std::size_t i = 0; i < plan.count; ++i) {
            const auto& part = plan.parts[i];
            check(part.first_row == first && part.rows > 0);
            first += part.rows;
            slowest = std::max(slowest, part.call.p50_ns);
        }
        check(first == work.data.first_row + work.data.rows);
        check(plan.call.p50_ns == slowest + (limit > 1 ? 3 : 0));
        if (limit == 4) check(plan.parts[3].rows > 3 * plan.parts[0].rows);
    }
    p[3].measured.worker = p[3].current.worker = 3;
    check(FabricPlanner::choose(work, p)->candidate->count <= 2);
    work.data.rows = 1;
    check(FabricPlanner::choose(work, p)->candidate->count == 1);
    work.data.first_row = UINT64_MAX;
    check(!FabricPlanner::choose(work, p));
}

void holdout() {
    auto work = job();
    std::array p{profile(local_cpu, 1, 4), profile(remote_gpu, 2, 1)};
    const auto initial = FabricPlanner::choose(work, p).value();
    Holdout h{initial.baseline, initial.candidate.value(), {100, {100, 150}}, {160, {100, 150}}, true};
    auto decide = [&] { return FabricPlanner::choose(work, p, &h).value(); };
    check(decide().selected == h.candidate);
    h.fabric.throughput = 159;
    check(decide().reason == Reason::missed_goal && decide().selected == h.baseline);
    h.fabric.latency.p50_ns = 80;
    check(decide().reason == Reason::accepted);
    h.fabric.latency.p99_ns = 151;
    check(decide().reason == Reason::worse_tail && decide().selected == h.baseline);
    h.fabric.latency.p99_ns = 150;
    h.matched_and_correct = false;
    check(decide().reason == Reason::unmatched_holdout);
    h.matched_and_correct = true;
    ++work.data.version;
    check(decide().reason == Reason::unmatched_holdout);
    --work.data.version;
    ++p[1].current.link;
    check(decide().reason == Reason::no_candidate);
    ++p[1].measured.link;
    check(decide().reason == Reason::unmatched_holdout);
}

void invalidation() {
    auto work = job();
    auto peer = profile(remote_gpu, 2, 1);
    peer.bytes_per_second = peer.tail_bytes_per_second = 1e9;
    const auto issue = [](const Profile& p) { return FabricPlanner::exclude(p, 11); };
    check(FabricPlanner::exclude(peer, 20) == Exclusion::expired);
    check(FabricPlanner::exclude(peer, 9) == Exclusion::expired);
    auto bad = peer;
    ++bad.current.device;
    check(issue(bad) == Exclusion::changed_device);
    bad = peer;
    ++bad.current.version;
    check(issue(bad) == Exclusion::changed_version);
    bad = peer;
    ++bad.current.link;
    check(issue(bad) == Exclusion::changed_link);
    bad = peer;
    bad.ready = false;
    check(issue(bad) == Exclusion::unavailable);
    bad = peer;
    bad.queue.p99_ns = std::numeric_limits<double>::quiet_NaN();
    check(issue(bad) == Exclusion::invalid);
    bad = peer;
    bad.trusted = false;
    check(issue(bad) == Exclusion::untrusted);
    check(classify(bad, 11, Link::lan, 16, 50) == LanguageWork::unavailable);
    check(classify(peer, 11, Link::lan, 16, 50) == LanguageWork::pipeline_candidate);
    check(classify(peer, 11, Link::lan, 16, 25) == LanguageWork::independent_only);
    check(classify(peer, 11, Link::wan, 16, 50) == LanguageWork::independent_only);
    std::array p{profile(local_cpu, 1, 3), peer, bad};
    check(FabricPlanner::choose(work, p)->exclusions[2] == Exclusion::untrusted);
    auto recover = [&](delivery sent, unsigned started = 0) {
        return FabricPlanner::fallback(work, p, 1, started, {status::unavailable, sent});
    };
    check(recover(delivery::not_sent)->parts[0].index == 0);
    check(!recover(delivery::uncertain) && !recover(delivery::replied));
    check(recover(delivery::not_sent, 1).error().sent == delivery::uncertain);
    p[0].ready = false;
    check(!recover(delivery::not_sent) && !FabricPlanner::choose(work, p));
}

constexpr std::array kinds{"local_cpu", "local_gpu", "remote_cpu", "remote_gpu"};
constexpr std::array reasons{"no_candidate", "missing_holdout", "unmatched_holdout",
                             "missed_goal", "worse_tail", "accepted"};
constexpr std::array exclusions{"none", "untrusted", "unavailable", "expired",
                                "changed_device", "changed_version", "changed_link", "invalid"};

Count integer(std::istream& in) {
    std::string token;
    Count n{};
    check(bool(in >> token));
    const auto end = token.data() + token.size();
    const auto parsed = std::from_chars(token.data(), end, n);
    check(parsed.ec == std::errc{} && parsed.ptr == end);
    return n;
}

bool more(std::istream& in) {
    check(!in.fail());
    return !in.eof() && !(in >> std::ws).eof();
}

std::istringstream line(std::istream& in) {
    std::string text;
    check(bool(std::getline(in >> std::ws, text)));
    return std::istringstream(text);
}

Profile read_profile(std::istream& in) {
    auto row = line(in);
    std::string kind;
    Profile p;
    row >> kind >> p.trusted >> p.ready;
    const auto threads = integer(row);
    check(threads <= std::numeric_limits<unsigned>::max());
    p.threads = static_cast<unsigned>(threads);
    std::size_t index = 0;
    while (index < kinds.size() && kind != kinds[index]) ++index;
    check(index < kinds.size());
    p.kind = static_cast<Device>(index);
    row >> p.setup.p50_ns >> p.setup.p99_ns >> p.compute_per_row.p50_ns >> p.compute_per_row.p99_ns
        >> p.queue.p50_ns >> p.queue.p99_ns >> p.rtt.p50_ns >> p.rtt.p99_ns
        >> p.bytes_per_second >> p.tail_bytes_per_second;
    p.stage_bytes_per_row = integer(row);
    p.call_bytes_per_row = integer(row);
    p.fixed_bytes_per_call = integer(row);
    const auto worker = more(row) ? integer(row) : (index < 2 ? 1 : 2);
    p.measured = p.current = {worker, index + 1, 1, 1};
    p.measured_at_ns = p.ttl_ns = 1;
    if (more(row)) {
        p.measured_at_ns = integer(row);
        p.ttl_ns = integer(row);
        p.measured = {worker, integer(row), integer(row), integer(row)};
        p.current = {worker, integer(row), integer(row), integer(row)};
    }
    check(!more(row));
    return p;
}

void timings(std::ostream& out, Time t, const char* name) {
    out << ",\"" << name << "50_ns\":" << t.p50_ns << ",\"" << name << "99_ns\":" << t.p99_ns;
}

void print(std::ostream& out, const Plan& plan) {
    out << "{\"count\":" << plan.count << ",\"stage_bytes\":" << plan.stage_bytes
        << ",\"call_bytes\":" << plan.call_bytes;
    timings(out, plan.setup, "setup");
    timings(out, plan.call, "call");
    timings(out, plan.amortized, "amortized");
    out << ",\"parts\":[";
    for (std::size_t i = 0; i < plan.count; ++i) {
        const auto& part = plan.parts[i];
        if (i) out << ',';
        out << "{\"index\":" << part.index << ",\"kind\":\"" << kinds[unsigned(part.profile.kind)]
            << "\",\"worker\":" << part.profile.current.worker << ",\"threads\":" << part.profile.threads
            << ",\"first_row\":" << part.first_row << ",\"rows\":" << part.rows
            << ",\"stage_bytes\":" << part.stage_bytes << ",\"call_bytes\":" << part.call_bytes;
        timings(out, part.setup, "setup");
        timings(out, part.call, "call");
        out << '}';
    }
    out << "]}";
}

void cli(std::istream& in, std::ostream& out) {
    auto header = line(in);
    Request request;
    request.data = {1, 1, 0, integer(header)};
    request.repeats = integer(header);
    const auto capacity = integer(header);
    check(capacity <= max_workers);
    request.worker_limit = capacity;
    header >> request.merge.p50_ns >> request.merge.p99_ns;
    const auto count = integer(header);
    check(count <= max_profiles);
    request.now_ns = 1;
    if (more(header)) {
        request.data.dataset = integer(header);
        request.data.version = integer(header);
        request.now_ns = integer(header);
    }
    check(!more(header));
    std::vector<Profile> profiles;
    for (Count i = 0; i < count; ++i) profiles.push_back(read_profile(in));
    auto d = FabricPlanner::choose(request, profiles).value();
    if (more(in)) {
        auto receipt = line(in);
        Holdout h;
        std::string tag;
        receipt >> tag >> h.local.throughput >> h.fabric.throughput
                >> h.local.latency.p50_ns >> h.fabric.latency.p50_ns
                >> h.local.latency.p99_ns >> h.fabric.latency.p99_ns;
        check(tag == "holdout" && d.candidate.has_value());
        h.matched_and_correct = true;
        if (more(receipt)) receipt >> h.matched_and_correct;
        check(!more(receipt) && !more(in));
        h.baseline = d.baseline;
        h.candidate = *d.candidate;
        d = FabricPlanner::choose(request, profiles, &h).value();
    }
    out << std::setprecision(17) << "{\"reason\":\"" << reasons[unsigned(d.reason)]
        << "\",\"break_even_calls\":" << (d.break_even_calls ? std::to_string(*d.break_even_calls) : "null")
        << ",\"exclusions\":[";
    for (std::size_t i = 0; i < count; ++i)
        out << (i ? ",\"" : "\"") << exclusions[unsigned(d.exclusions[i])] << '"';
    out << "],\"baseline\":";
    print(out, d.baseline);
    out << ",\"candidate\":";
    if (d.candidate) print(out, *d.candidate);
    else out << "null";
    out << ",\"selected\":";
    print(out, d.selected);
    out << "}\n";
}

void cli_test() {
    std::istringstream input("128 100 2 2 3 2\n"
        "local_cpu 1 1 4 0 0 10 15 0 0 0 0 0 0 0 0 0\n"
        "remote_gpu 1 1 0 1 2 2 3 1 2 10 12 1e9 1e9 0 4 8\n"
        "holdout 50 80 200 180 300 300 1\n");
    std::ostringstream output;
    cli(input, output);
    check(output.str().contains("\"reason\":\"accepted\""));
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--plan") {
        try { cli(std::cin, std::cout); }
        catch (const std::exception&) {
            std::cerr << "invalid calibration input or no usable local baseline\n";
            return 1;
        }
        return 0;
    }
    if (argc != 1) return 2;
    single();
    layouts();
    holdout();
    invalidation();
    cli_test();
}
