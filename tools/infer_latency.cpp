// Closed-loop host requests. Deadlines are observations, not scheduler guarantees.
#include <axon/array.hpp>
#include <axon/inference_rt.hpp>
#include <axon/task/thread.hpp>

#include "inference_cli.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <optional>

namespace {
using namespace axon::inference;
using Clock = axon::clock;
using Ns = std::chrono::nanoseconds;
using U64 = std::uint64_t;
using Buffer = std::vector<float>;

struct Config {
    Options engine;
    bool service{};
    int samples{2000}, warmup{50}, slots{1};
    Ns deadline{100000}, period{};
    U64 admission{};
    std::string bg_input, bg_output;
};

constexpr std::string_view usage=R"(usage: axon_infer_latency MODEL.axir INPUT.f32 OUTPUT.f32 [options]
  Closed-loop benchmark. For fixed arrivals use axon_infer_session --help.
  Use new output files. Results include the host checksum.

  --device cpu|cuda:N   Default cpu. Check GPU reservations and idleness first.
  --samples N           Timed requests (default 2000)
  --warmup N            Untimed requests (default 50)
  --deadline-ns N       Deadline in nanoseconds (default 100000)
  --service [--queue N] [--admission-ns N]
  --mixed BG_INPUT.f32 BG_OUTPUT.f32 [--background-period-ns N]
  --payload-sha256 HEX
CUDA
  --lanes  --latency-sms N  --latency-polls N  --bulk-polls N
  --chunk-bytes N  --chunks-per-wait N  --device-bytes N  --pinned-bytes N
  --blas-lt [--lt-slot N --lt-workspace-mib N]  --replay
)";

Config parse(int argc, char** argv) {
    if (argc<4) throw std::invalid_argument(std::string(usage));
    Config c;
    auto& o=c.engine;
    cli::Arguments args(argc,argv,4);
    while (args.next()) {
        const auto key=args.key();
        if (args.flag("--service")) c.service=true;
        else if (key=="--samples") c.samples=args.number(1,1000000);
        else if (key=="--warmup") c.warmup=args.number(0,100000);
        else if (key=="--queue") c.slots=args.number(1,256);
        else if (key=="--deadline-ns") c.deadline=Ns(args.number(1,1000000000));
        else if (key=="--admission-ns") c.admission=args.number(0,1000000000);
        else if (key=="--mixed") {
            o.background=true;
            c.bg_input=args.value();
            c.bg_output=args.value();
        } else if (key=="--background-period-ns") c.period=Ns(args.number(0,1000000000));
        else if (key=="--device") o.device=args.device(1023);
        else if (key=="--payload-sha256") o.expected_payload_sha256=args.digest();
        else if (args.flag("--lanes")) o.lanes=true;
        else if (args.flag("--blas-lt")) o.flags=axon::cuda_options::blas_lt;
        else if (key=="--lt-slot") o.lt_slot=args.number(0,8);
        else if (key=="--lt-workspace-mib") o.lt_workspace_mib=args.number(-1,32);
        else if (args.flag("--replay")) o.replay=true;
        else if (key=="--latency-sms") o.latency_sms=args.number(0,65535);
        else if (key=="--latency-polls") o.latency_polls=args.number(-1,256);
        else if (key=="--bulk-polls") o.bulk_polls=args.number(-1,256);
        else if (key=="--chunk-bytes") o.chunk_bytes=args.number(0,INT_MAX);
        else if (key=="--chunks-per-wait") o.chunks_per_wait=args.number(1,64);
        else if (key=="--device-bytes") o.device_bytes=args.number(0,INT_MAX);
        else if (key=="--pinned-bytes") o.pinned_bytes=args.number(0,INT_MAX);
        else args.unknown();
    }
    if (!c.service && (c.slots!=1 || c.admission))
        throw std::invalid_argument("options --queue and --admission-ns require --service");
    if (c.service && o.replay)
        throw std::invalid_argument("option --replay conflicts with --service");
    if (!o.background && c.period.count())
        throw std::invalid_argument("option --background-period-ns requires --mixed");
    if (std::filesystem::exists(argv[3]) || (o.background &&
        (std::filesystem::exists(c.bg_output) || std::filesystem::weakly_canonical(argv[3])==
                                                 std::filesystem::weakly_canonical(c.bg_output))))
        throw std::invalid_argument("use distinct new output files");
    return c;
}

Buffer load(const std::string& path, std::size_t size) {
    Buffer x(size);
    std::ifstream f(path,std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(x.data()),size*sizeof(float)) || f.peek()!=EOF)
        throw std::invalid_argument("input extent mismatch");
    return x;
}

void save(const std::string& path, const Buffer& x) {
    std::ofstream f(path,std::ios::binary|std::ios::noreplace);
    f.write(reinterpret_cast<const char*>(x.data()),x.size()*sizeof(float));
    f.close();
    if (!f) throw std::runtime_error("output write failed");
}

std::size_t peak_rss() {
    std::ifstream status("/proc/self/status");
    std::string key;
    while (status >> key) {
        std::size_t value{};
        if (key=="VmHWM:" && status >> value) return value;
        status.ignore(std::numeric_limits<std::streamsize>::max(),'\n');
    }
    throw std::runtime_error("VmHWM unavailable");
}

U64 nanos(Clock::duration d) { return std::chrono::duration_cast<Ns>(d).count(); }

void distribution(std::vector<U64>& values) {
    if (values.empty()) { std::cout << "null"; return; }
    std::ranges::sort(values);
    auto q=[&](U64 permille) { return values[(values.size()*permille-1)/1000]; };
    std::cout << R"({"p50":)" << q(500) << R"(,"p95":)" << q(950)
              << R"(,"p99":)" << q(990) << R"(,"p999":)" << q(999)
              << R"(,"max":)" << values.back() << '}';
}

// All sample, ticket and output storage exists before the timed window.
struct Stats {
    struct Pending { axon::task::SlotTicket ticket; Clock::time_point start; };
    std::vector<Pending> pending;
    std::vector<U64> delivered, queue, execution, decisions;
    unsigned submitted{}, taken{}, misses{}, late{}, uncertain{}, expired{}, denied{}, busy{}, failed{};
    double checksum{};
    explicit Stats(unsigned n) : pending(n) {
        for (auto v : {&delivered,&queue,&execution,&decisions}) v->reserve(n);
    }
    void reject(axon::status reason, Clock::time_point start) {
        decisions.push_back(nanos(Clock::now()-start));
        ++misses;
        switch (reason) {
        case axon::status::expired: ++expired; break;
        case axon::status::denied: ++denied; break;
        case axon::status::busy: ++busy; break;
        default: ++failed;
        }
    }
    void consume(std::span<const float> data, Buffer& output, Clock::time_point start, Ns deadline) {
        const double value=std::accumulate(data.begin(),data.end(),0.);
        const auto elapsed=Clock::now()-start;
        if (!std::isfinite(value) || (!delivered.empty() && value!=checksum) || data.size()!=output.size())
            throw std::runtime_error("inconsistent result");
        checksum=value;
        if (data.data()!=output.data()) std::ranges::copy(data,output.begin());
        delivered.push_back(nanos(elapsed));
        decisions.push_back(nanos(elapsed));
        if (elapsed>=deadline) ++misses;
    }
};

void exercise(const Config& c, Engine& engine, DeadlineService* service, const Buffer& x, Buffer& y,
              Stats& stats, bool shared) {
    unsigned offered=0;
    while (offered<stats.pending.size() || stats.submitted>stats.taken) {
        if (offered<stats.pending.size() && stats.submitted-stats.taken<unsigned(c.slots)) {
            ++offered;
            auto start=Clock::now();
            if (!service) {
                ++stats.submitted;
                engine.run(x,y);
                stats.consume(y,y,start,c.deadline);
                ++stats.taken;
                continue;
            }
            auto ticket=service->try_submit({start+c.deadline},x);
            if (ticket) {
                stats.pending[stats.submitted++]={*ticket,start};
                continue;
            }
            stats.reject(ticket.error().reason,start);
            if (stats.submitted==stats.taken) continue;
        }
        const auto& p=stats.pending[stats.taken];
        auto done=service->try_take();
        if (!done) {
            if (done.error()!=axon::status::busy || Clock::now()>p.start+std::chrono::seconds(30))
                throw std::runtime_error("missing service completion");
            if (shared) std::this_thread::sleep_for(std::chrono::microseconds(1));
            else std::this_thread::yield();
            continue;
        }
        if (done->ticket!=p.ticket) throw std::runtime_error("unexpected completion ticket");
        ++stats.taken;
        stats.queue.push_back(done->queue_ns);
        stats.execution.push_back(done->service_ns);
        stats.late+=done->late;
        stats.uncertain+=done->uncertain;
        if (done->outcome) stats.consume(done->outcome->values(),y,p.start,c.deadline);
        else stats.reject(done->outcome.error().reason,p.start);
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (cli::help(argc,argv)) {
        std::cout << usage;
        return 0;
    }
    const auto c=parse(argc,argv);
    const auto cpus=axon::task::allowed_cpus();
    const int producer=cpus.at(0), worker=cpus.size()>1 ? cpus[1] : producer;
    const int bulk=cpus.size()>2 ? cpus[2] : worker;
    const bool shared=producer==worker;
    const auto setup=Clock::now();
    auto engine=Engine::load(argv[1],c.engine);
    const auto input=engine.input().size(), output=engine.output().size();
    std::optional<DeadlineService> service;
    if (c.service) {
        DeadlineOptions options;
        options.slots.slots=c.slots;
        options.slots.worker_cpu=worker;
        options.admission_ns=c.admission;
        service.emplace(std::move(engine),options);
    }
    const auto prepare=nanos(Clock::now()-setup);
    auto x=load(argv[2],input);
    Buffer y(output), bx, by;
    Stats warm(c.warmup), measured(c.samples);
    std::atomic<U64> completed{};
    std::exception_ptr error;
    double bulk_sum{};
    std::promise<void> ready;
    std::jthread background;
    if (c.engine.background) {
        bx=load(c.bg_input,input);
        by.resize(output);
        auto started=ready.get_future();
        background=std::jthread([&](std::stop_token stop) {
            try {
                axon::task::pin_current_thread(bulk);
                while (!stop.stop_requested()) {
                    const auto start=Clock::now();
                    if (service) service->background(bx,by);
                    else engine.background(bx,by);
                    const auto sum=std::accumulate(by.begin(),by.end(),0.);
                    if (!std::isfinite(sum) || (completed.load() && sum!=bulk_sum))
                        throw std::runtime_error("inconsistent background result");
                    bulk_sum=sum;
                    if (!completed.fetch_add(1)) ready.set_value();
                    if (c.period.count()) std::this_thread::sleep_until(start+c.period);
                }
            } catch (...) {
                error=std::current_exception();
                if (!completed.load()) ready.set_exception(error);
            }
        });
        started.get();
    }
    axon::task::pin_current_thread(producer);
    auto* rt=service ? &*service : nullptr;
    exercise(c,engine,rt,x,y,warm,shared);
    if (warm.failed || warm.uncertain) throw std::runtime_error("warmup execution error");
    auto& s=measured;
    const auto before=completed.load();
    const auto start=Clock::now();
    exercise(c,engine,rt,x,y,s,shared);
    const auto elapsed=nanos(Clock::now()-start);
    const auto count=completed.load()-before;
    if (background.joinable()) {
        background.request_stop();
        background.join();
        if (error) std::rethrow_exception(error);
        save(c.bg_output,by);
    }
    if (!s.delivered.empty()) save(argv[3],y);
    const double seconds=double(elapsed)*1e-9;
    std::cout << std::setprecision(17)
        << R"({"deadline_guarantee":false,"prepare_ns":)" << prepare
        << R"(,"service":)" << std::boolalpha << c.service << R"(,"mixed":)" << c.engine.background
        << R"(,"allowed_cpus":)" << cpus.size() << R"(,"shared_producer_worker":)" << (c.service && shared)
        << R"(,"queue_depth":)" << c.slots << R"(,"reserved_bytes":)" << (service ? service->reserved_bytes() : 0)
        << R"(,"deadline_ns":)" << c.deadline.count() << R"(,"admission_ns":)" << c.admission
        << R"(,"background_period_ns":)" << c.period.count() << R"(,"background_completed":)" << count
        << R"(,"elapsed_ns":)" << elapsed << R"(,"offered":)" << c.samples << R"(,"submitted":)" << s.submitted
        << R"(,"completed":)" << s.delivered.size() << R"(,"deadline_misses":)" << s.misses
        << R"(,"miss_rate":)" << double(s.misses)/c.samples << R"(,"worker_late":)" << s.late
        << R"(,"uncertain":)" << s.uncertain << R"(,"expired":)" << s.expired << R"(,"busy":)" << s.busy
        << R"(,"denied":)" << s.denied << R"(,"failed":)" << s.failed
        << R"(,"offered_per_s":)" << c.samples/seconds << R"(,"completed_per_s":)" << s.delivered.size()/seconds
        << R"(,"on_time_per_s":)" << (c.samples-s.misses)/seconds << R"(,"background_per_s":)" << count/seconds
        << R"(,"rss_kib":)" << peak_rss() << R"(,"checksum":)" << s.checksum
        << R"(,"background_checksum":)" << bulk_sum << R"(,"delivered_ns":)";
    distribution(s.delivered);
    std::cout << R"(,"decision_ns":)"; distribution(s.decisions);
    std::cout << R"(,"queue_ns":)"; distribution(s.queue);
    std::cout << R"(,"service_ns":)"; distribution(s.execution);
    std::cout << R"(,"diagnostics":)" << (service ? service->diagnostics() : engine.diagnostics()) << "}\n";
    return s.failed || s.uncertain ? 1 : 0;
} catch (const std::exception& error) {
    std::cerr << "axon_infer_latency: " << error.what() << '\n';
    return 1;
}
