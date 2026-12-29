#include "inference_session_detail.hpp"
#include <axon/math.h>
#include <axon/adaptive_select.hpp>
#include <openssl/sha.h>
#include <sys/resource.h>
#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <sstream>

namespace axon::inference::detail {
namespace {
using Size=std::uint64_t;
using Input=std::span<const float>;
using Pair=std::array<Window,2>;
struct Trial {
    Candidate route;
    Pair rounds{};
    std::string rejection;
};

std::string hash(std::string_view text) {
    unsigned char bytes[SHA256_DIGEST_LENGTH];
    if (!SHA256(reinterpret_cast<const unsigned char*>(text.data()),text.size(),bytes))
        throw std::runtime_error("session hash failed");
    constexpr char digits[]="0123456789abcdef";
    std::string result;
    for (auto v:bytes) { result+=digits[v>>4]; result+=digits[v&15]; }
    return result;
}
std::string quote(std::string_view text) {
    std::string result="\"";
    for (unsigned char c:text) {
        if (c=='"' || c=='\\') result+='\\';
        result+=c<32 || c>=127 ? '?' : c;
    }
    return result+'"';
}

void validate(const Goal& g) {
    if (g.mode<Mode::throughput || g.mode>Mode::strict || !g.concurrency || g.concurrency>256 ||
        !g.warmup || g.warmup>4096 || g.samples<2 || g.samples>4096 ||
        !g.ttl_seconds || g.ttl_seconds>604800 || g.contention.empty() || g.contention.size()>512)
        throw std::invalid_argument("invalid mode, concurrency, sample counts, TTL or load label");
    if (g.require_key.empty()!=g.require_route.empty() ||
        (!g.require_key.empty() && (g.require_key.size()!=64 || g.require_route.size()>60 ||
          g.require_key.find_first_not_of("0123456789abcdef")!=std::string::npos)))
        throw std::invalid_argument("expected a full key and a route name");
    if (g.mode==Mode::strict && !g.deadline_ns)
        throw std::invalid_argument("strict admission needs a positive deadline");
    if (std::max({g.period_ns,g.latency_ns,g.deadline_ns})>Size(INT64_MAX)/8192)
        throw std::invalid_argument("session interval out of range");
    if (g.require_split && !g.cuda_idle)
        throw std::invalid_argument("SM isolation requires explicit idle CUDA authorization");
}

// Exact dense product counts and scalar extents are work limits, not a
// conversion to time. Check before even running the CPU reference.
Size work(const Model& m) {
    Size high{};
    for (std::size_t i=0;i<m.nodes.size();++i) {
        const auto& node=m.nodes[i];
        const auto a=m.shapes[node.a], y=m.shapes[1+m.weights.size()+i];
        Size size=std::max(a.size(),y.size());
        if (node.op==AXON_OP_BATCH_MATMUL || node.op==AXON_OP_BATCH_MATMUL_T)
            size=Size(y.size())*a.cols;
        else if (node.op==attention) size=Size(2)*a.size()*m.shapes[node.b].rows;
        high=std::max(high,size);
    }
    return high;
}

std::string identity(const Machine& h) {
    // Include the executable and the dynamically linked math implementation.
    // Use incremental digests, so large host applications do not need copying.
    auto image=[](const char* path) {
        std::ifstream file(path,std::ios::binary);
        if (!file) throw std::runtime_error("cannot bind running binary");
        std::array<char,65536> bytes;
        std::string chain;
        while (file.read(bytes.data(),bytes.size()) || file.gcount()) {
            chain.append(bytes.data(),file.gcount());
            chain=hash(chain);
        }
        if (!file.eof() || chain.empty()) throw std::runtime_error("incomplete running binary identity");
        return chain;
    };
    Dl_info info{};
    if (!dladdr(reinterpret_cast<const void*>(&axon_math_build_id),&info) || !info.dli_fname)
        throw std::runtime_error("cannot locate AXON math image");
    std::string boot;
    std::ifstream("/proc/sys/kernel/random/boot_id") >> boot;
    return hash(boot+"|"+h.runtime_build+"|"+h.math_build+"|"+image("/proc/self/exe")+"|"+image(info.dli_fname));
}

Binding bind_model(const Model& m,const Goal& g,const Machine& h,const Menu& menu,Input x) {
    std::ostringstream cfg;
    cfg.imbue(std::locale::classic());
    cfg << h.recommendation << ' ' << h.recommended_depth << ' ' << bool(g.cpu_pool) << bool(g.cuda_pool)
        << ' ' << m.weights.size() << ' ' << m.nodes.size() << ' ' << int(g.mode) << ' ' << g.latency_ns << ' ' << g.deadline_ns << ' ' << g.period_ns << ' '
        << g.concurrency << ' ' << g.warmup << ' ' << g.samples << ' ' << g.async << g.affinity
        << g.cuda_idle << g.require_split << g.require_rt_kernel << g.background << ' '
        << g.max_work << ' ' << g.max_dma_bytes << ' ' << g.device_bytes << ' ' << g.pinned_bytes
        << ' ' << g.arena_bytes << ' ' << g.slot_bytes << ' ' << hash(g.contention) << ' '
        << hash({reinterpret_cast<const char*>(x.data()),x.size_bytes()}) << ' '
        << getpriority(PRIO_PROCESS,0) << ' ' << sched_getscheduler(0);
    for (const auto* name:{"CUDA_DEVICE_MAX_CONNECTIONS","CUDA_VISIBLE_DEVICES","NVIDIA_TF32_OVERRIDE",
                           "CUBLAS_WORKSPACE_CONFIG","OMP_NUM_THREADS","LD_PRELOAD"}) {
        const auto* value=std::getenv(name);
        cfg << ' ' << (value ? hash(value) : "-");
    }
    for (const auto& c:menu.candidates) {
        const auto& o=c.options;
        cfg << ' ' << c.name << ' ' << c.worker_cpu.value_or(-1) << ' ' << c.slots << ' ' << o.device
            << ' ' << o.replay << o.require_linear_bias << o.fuse_cpu << o.lanes << o.background << ' ' << o.flags
            << ' ' << o.latency_sms << ' ' << o.chunk_bytes << ' ' << o.chunks_per_wait
            << ' ' << o.latency_polls << ' ' << o.bulk_polls << ' ' << o.lt_slot << ' ' << o.lt_workspace_mib
            << ' ' << o.host_tokens << ' ' << o.device_bytes << ' ' << o.pinned_bytes << ' ' << o.arena_limit;
    }
    return {m.digest,m.shapes.front(),g.samples,hash(cfg.view()),hash(h.device+"|"+h.hardware_key),
            hash(h.driver),identity(h),hash(h.topology)};
}

void describe(std::ostream& s,const Window& w) {
    s << R"({"n":)" << w.seen << R"(,"setup_ns":)" << w.setup << R"(,"elapsed_ns":)" << w.elapsed
      << R"(,"p50_ns":)" << w.p50 << R"(,"p95_ns":)" << w.p95 << R"(,"p99_ns":)" << w.p99
      << R"(,"p999_ns":)" << w.p999 << R"(,"max_ns":)" << w.maximum
      << R"(,"misses":)" << w.misses << R"(,"background_completed":)" << w.bulk << "}";
}
bool meets(const Goal& g,const Window& w) {
    return (!g.latency_ns || w.p99<=g.latency_ns) && !w.misses &&
           (g.mode!=Mode::strict || !g.period_ns || w.maximum<=g.period_ns);
}
bool meets(const Goal& g,const Pair& p) { return meets(g,p[0]) && meets(g,p[1]); }

// Baseline remains in place on inconclusive measurements. Queue, graph
// and kernel variants have different bindings, not different matrix shapes.
bool prefer(const Goal& g,const Pair& p,const Pair& base) {
    if (meets(g,p)!=meets(g,base)) return meets(g,p);
    for (unsigned i=0;i<2;++i) {
        const auto& a=p[i]; const auto& b=base[i];
        if (a.misses>b.misses) return false;
        if (g.mode==Mode::throughput) {
            if (a.elapsed>=b.elapsed) return false;
        } else {
            using hetero::ranking::cost;
            if (a.p50>b.p50 || a.p99>b.p99 ||
                cost(b.p50,b.setup,g.samples)<cost(a.p50,a.setup,g.samples) ||
                !(cost(a.p99,a.setup,g.samples)<cost(b.p99,b.setup,g.samples))) return false;
        }
    }
    return true;
}

std::string reason(const Menu& menu,const std::vector<Trial>& trials) {
    std::string result="no eligible inference route";
    for (const auto& s:menu.rejected) result+=" | "+s;
    for (const auto& t:trials) if (!t.rejection.empty()) result+=" | "+t.route.name+" "+t.rejection;
    return result;
}
} // namespace

Decision plan(const std::filesystem::path& path,std::optional<Input> supplied,const Goal& g) {
    validate(g);
    const auto bytes=read_file(path);
    auto model=parse(bytes);
    const auto input=model.shapes.front(), output=model.shapes.back();
    if ((g.input!=Shape{} && g.input!=input) || (supplied && supplied->size()!=input.size()))
        throw std::invalid_argument("session input does not match AXIR shape");
    if (supplied) {
        const auto address=reinterpret_cast<std::uintptr_t>(supplied->data());
        if (!address || address%alignof(float) || address>UINTPTR_MAX-supplied->size_bytes())
            throw std::invalid_argument("invalid session example buffer");
    }
    const auto largest=work(model);
    if (g.max_work && largest>g.max_work)
        throw std::invalid_argument("AXIR operation exceeds max_work ("+std::to_string(largest)+")");
    const auto machine=detect_machine(model,g);
    auto menu=enumerate(model,g,machine);
    if (menu.candidates.empty()) throw std::runtime_error(reason(menu,{}));

    std::array<std::vector<float>,2> inputs, expected;
    for (auto& x:inputs) x.resize(input.size());
    for (std::size_t i=0;i<input.size();++i) {
        inputs[0][i]=supplied ? (*supplied)[i] : float(int(i%31)-15)/16.f;
        if (!std::isfinite(inputs[0][i])) throw std::invalid_argument("nonfinite session example");
        inputs[1][i]=float(int((i*37+11)%101)-50)/64.f;
    }
    if (inputs[0]==inputs[1]) inputs[1].front()+=.25f;
    const auto binding=bind_model(model,g,machine,menu,inputs[0]);
    const auto key=workload_key(binding);
    if (!g.require_key.empty() && g.require_key!=key)
        throw std::invalid_argument("required session key mismatch");
    std::string cache="disabled";
    std::optional<Saved> saved;
    if (!g.profiles.empty()) {
        saved=read_profile(g.profiles,key,g.ttl_seconds,cache);
        if (cache=="untrusted") throw std::runtime_error("private profile directory or file required");
    }
    model.weights.clear();
    {
        auto cpu=Engine::from_bytes(bytes,{.arena_limit=g.arena_bytes});
        for (unsigned r=0;r<2;++r) {
            expected[r].resize(output.size());
            cpu.run(inputs[r],expected[r]);
        }
    }
    std::vector<Trial> trials;
    for (auto& route:menu.candidates) {
        route.options.expected_payload_sha256=model.digest;
        route.options.pool=route.options.device<0 ? g.cpu_pool : g.cuda_pool;
        trials.push_back({std::move(route),{},{}});
    }
    auto cached=trials.end();
    if (saved) {
        cached=std::ranges::find_if(trials,[&](const Trial& t){ return t.route.name==saved->name; });
        if (cached==trials.end() || saved->misses>g.samples) {
            saved.reset();
            cache="stale";
        }
    }
    // A hit shortlists the cached route and control. Run the control again,
    // and rediscover alternatives if the cached choice is no longer viable.
    auto sample=[&](Trial& t,unsigned r) {
        if (!t.rejection.empty() || t.rounds[r].seen) return;
        try {
            Prepared engine(bytes,t.route,g,0);
            t.rounds[r]=measure(engine,t.route,g,inputs[r],expected[r],false);
            if (g.mode==Mode::strict && !meets(g,t.rounds[r]))
                t.rejection="observed latency, period or deadline exceeded";
        } catch (const std::exception& e) { t.rejection=e.what(); }
    };
    auto survey=[&](bool shortlist) {
        for (unsigned r=0;r<2;++r)
            for (std::size_t i=0;i<trials.size();++i) {
                auto& t=trials[r ? trials.size()-1-i : i];
                if (!shortlist || &t==&trials.front() || &t==&*cached) sample(t,r);
            }
    };
    survey(bool(saved));
    if (saved && (!cached->rejection.empty() || !meets(g,cached->rounds))) {
        cache="stale";
        saved.reset();
        survey(false);
    }
    Trial* winner=nullptr;
    Decision d{};
    Window check{};
    for (;;) {
        winner=nullptr;
        for (auto& t:trials) {
            if (!t.rejection.empty() || !t.rounds[1].seen) continue;
            if (!winner || prefer(g,t.rounds,winner->rounds)) winner=&t;
        }
        if (!winner) {
            if (!saved) throw std::runtime_error(reason(menu,trials));
            saved.reset();
            cache="stale";
            survey(false);
            continue;
        }
        d.admission=g.mode==Mode::strict ?
            std::max(winner->rounds[0].maximum,winner->rounds[1].maximum) : 0;
        try {
            d.prepared=std::make_unique<Prepared>(bytes,winner->route,g,d.admission);
            check=measure(*d.prepared,winner->route,g,inputs[0],expected[0],true);
            if (g.mode==Mode::strict && !meets(g,check))
                throw std::runtime_error("final admission validation missed its target");
            break;
        } catch (const std::exception& e) {
            winner->rejection=e.what();
            d.prepared.reset();
        }
    }
    if (!g.require_route.empty() && (g.require_route!=winner->route.name || !meets(g,check) ||
                                    !meets(g,winner->rounds)))
        throw std::runtime_error("required session route mismatch");
    if (g.mode==Mode::strict) d.admission=std::max(d.admission,check.maximum);
    if (saved && saved->name!=winner->route.name) cache="reselected";
    if (!g.profiles.empty() && cache!="hit")
        save_profile(g.profiles,key,g.ttl_seconds,{winner->route.name,check.p50,check.p99,
                                                  check.maximum,check.misses,d.admission});
    d.input=input; d.output=output;
    d.device=winner->route.options.device;
    d.slots=winner->route.slots;
    std::ostringstream s;
    s.imbue(std::locale::classic());
    s << std::boolalpha << R"({"schema":"axon.inference.session.v1","hard_rt":false,"wcet_proven":false)"
      << R"(,"key":)" << quote(key) << R"(,"cache":)" << quote(cache)
      << R"(,"binding":{"app":"inference.session","dtype":"f32","version":1,"graph":)" << quote(binding.graph)
      << R"(,"shape":[)" << input.rows << ',' << input.cols << R"(],"calls":)" << binding.calls
      << R"(,"workload":)" << quote(binding.workload) << R"(,"device":)" << quote(binding.device)
      << R"(,"driver":)" << quote(binding.driver) << R"(,"abi":)" << quote(binding.abi)
      << R"(,"topology":)" << quote(binding.topology) << "}"
      << R"(,"machine":{"allowed_cpus":)" << machine.host.cpus.size()
      << R"(,"preempt_rt":)" << machine.preempt_rt << R"(,"cap_sys_nice":)" << machine.sys_nice
      << R"(,"sched_deadline_reported":)" << machine.sched_deadline << R"(,"scheduler_changed":false)"
      << R"(,"recommended_depth":)" << machine.recommended_depth
      << R"(,"recommendation":)" << quote(machine.recommendation)
      << R"(,"cuda":)" << machine.cuda << R"(,"sms":)" << machine.sms
      << R"(,"cuda_reason":)" << quote(machine.cuda_reason) << "}"
      << R"(,"mode":)" << quote(g.mode==Mode::strict ? "strict" : g.mode==Mode::latency ? "latency" : "throughput")
      << R"(,"latency_ns":)" << g.latency_ns << R"(,"deadline_ns":)" << g.deadline_ns
      << R"(,"period_ns":)" << g.period_ns << R"(,"concurrency":)" << g.concurrency
      << R"(,"largest_op_work":)" << largest << R"(,"work_limit":)" << g.max_work
      << R"(,"dma_limit":)" << g.max_dma_bytes << R"(,"selected":)" << quote(winner->route.name)
      << R"(,"queued":)" << bool(d.slots) << R"(,"slots":)" << d.slots
      << R"(,"slot_bytes":)" << d.prepared->storage << R"(,"arena_bytes":)" << d.prepared->arena
      << R"(,"admission_ns":)" << d.admission << R"(,"observed_max_ns":)" << check.maximum
      << R"(,"target_met":)" << (meets(g,check) && meets(g,winner->rounds))
      << R"(,"criterion":)" << quote(g.mode==Mode::throughput ?
          "lower elapsed time in both rounds after target checks" :
          "two rounds with no median or p99 regression and lower amortized p99")
      << R"(,"validation":)";
    describe(s,check);
    s << R"(,"excluded":[)";
    bool first=true;
    for (const auto& why:menu.rejected) { if (!first) s<<','; first=false; s << quote(why); }
    s << R"(],"candidates":[)";
    first=true;
    for (const auto& t:trials) {
        if (!first) s<<',';
        first=false;
        s << R"({"name":)" << quote(t.route.name) << R"(,"slots":)" << t.route.slots
          << R"(,"worker_cpu":)" << t.route.worker_cpu.value_or(-1)
          << R"(,"requested_sms":)" << t.route.options.latency_sms
          << R"(,"chunk_bytes":)" << t.route.options.chunk_bytes
          << R"(,"chunks_per_wait":)" << t.route.options.chunks_per_wait
          << R"(,"lt_workspace_mib":)" << t.route.options.lt_workspace_mib
          << R"(,"replay":)" << t.route.options.replay
          << R"(,"flags":)" << t.route.options.flags
          << R"(,"device":)" << t.route.options.device << R"(,"fused":)" << t.route.options.fuse_cpu
          << R"(,"reason":)" << quote(&t==winner ? "selected" : !t.rejection.empty() ? t.rejection :
              !t.rounds[1].seen ? "outside cached shortlist" : !meets(g,t.rounds) ?
              "target missed" : "no consistent advantage over selected route")
          << R"(,"rounds":[)";
        describe(s,t.rounds[0]); s<<','; describe(s,t.rounds[1]); s<<"]}";
    }
    s << ']';
    d.json=s.str();
    return d;
}
} // namespace axon::inference::detail
