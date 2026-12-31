#include "inference_session_detail.hpp"
#include <axon/math.h>
#include <axon/profile_directory.hpp>
#include <axon/adaptive_select.hpp>
#include <openssl/sha.h>
#include <sys/resource.h>
#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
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
    Size reservation{};
    std::vector<Window> checks{};
    std::optional<Window> confirmation{};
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
std::string timeline_hash(const std::vector<Size>& offsets) {
    std::string data;
    for (Size offset:offsets) data+=std::to_string(offset)+'\n';
    return hash(data);
}
std::string quote(std::string_view text) {
    std::string result="\"";
    for (unsigned char c:text) {
        if (c=='"' || c=='\\') result+='\\';
        result+=c<32 || c>=127 ? '?' : c;
    }
    return result+'"';
}

void check_range(std::string_view name, Size value, Size low, Size high) {
    if (value<low || value>high)
        throw std::invalid_argument(std::string(name)+" must be "+std::to_string(low)+".."+
                                    std::to_string(high)+" (got "+std::to_string(value)+")");
}

void validate(const Goal& g) {
    if (g.profiling<Profiling::standard || g.profiling>Profiling::qualify)
        throw std::invalid_argument("invalid profiling mode");
    if (g.profiling!=Profiling::standard && (g.mode==Mode::strict || g.period_ns) && !g.fixed_arrivals())
        throw std::invalid_argument("automatic periodic or strict admission requires period and deadline");
    if (g.profiling==Profiling::automatic &&
        (g.prepare_budget.count()<=0 || g.prepare_budget>std::chrono::hours(1)))
        throw std::invalid_argument("automatic preparation budget must be positive and at most one hour");
    if (g.specialized_rows && (!g.cuda_idle || !g.fixed_arrivals() || g.background ||
                               g.require_split || g.profiling==Profiling::standard))
        throw std::invalid_argument("specialized rows require idle CUDA, fixed arrivals, qualify or auto, "
                                    "and no background or SM partition");
    (void)PerformanceGuard(g.guard);
    check_range("cpu_threads",g.cpu_threads,1,16);
    if (g.cpu_threads>1 && !g.cpu_tiles)
        throw std::invalid_argument("cpu_threads > 1 requires cpu_tiles");
    if (g.mode<Mode::throughput || g.mode>Mode::strict)
        throw std::invalid_argument("mode must be throughput, latency or strict");
    check_range("concurrency",g.concurrency,1,256);
    check_range("warmup",g.warmup,1,4096);
    check_range("samples",g.samples,2,4096);
    check_range("expected_calls",g.expected_calls,1,INT64_MAX);
    check_range("ttl_seconds",g.ttl_seconds,1,604800);
    check_range("contention length in bytes",g.contention.size(),1,512);
    if (g.require_key.empty()!=g.require_route.empty() ||
        (!g.require_key.empty() && (g.require_key.size()!=64 || g.require_route.size()>60 ||
          g.require_key.find_first_not_of("0123456789abcdef")!=std::string::npos)))
        throw std::invalid_argument("expected a full key and a route name");
    if (g.mode==Mode::strict && !g.deadline_ns)
        throw std::invalid_argument("strict admission needs a positive deadline");
    if (std::max({g.period_ns,g.latency_ns,g.deadline_ns,g.background_period_ns})>Size(INT64_MAX)/8192)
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
    // An embedded Session may live in a Python extension or another DSO.
    // The process executable alone does not identify the optimized kernels.
    Dl_info sdk{};
    if (!dladdr(reinterpret_cast<const void*>(&identity),&sdk) || !sdk.dli_fname)
        throw std::runtime_error("cannot locate inference image");
    std::error_code error;
    const auto module=std::filesystem::equivalent(sdk.dli_fname,"/proc/self/exe",error) ?
                      std::string{} : image(sdk.dli_fname);
    std::string boot;
    std::ifstream("/proc/sys/kernel/random/boot_id") >> boot;
    return hash(boot+"|"+h.runtime_build+"|"+h.math_build+"|"+image("/proc/self/exe")+"|"+image(info.dli_fname)+"|"+module);
}

Binding bind_model(const Model& m,const Goal& g,const Machine& h,const Menu& menu,Input x,
                   std::string_view reference_sha256, bool family) {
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
    cfg << " horizon-v1 " << g.prepare_arena_bytes << ' ' << family;
    const auto& guard=g.guard;
    cfg << " guard-v1 " << guard.target_ns << ' ' << guard.window << ' ' << guard.cooldown_windows
        << ' ' << guard.background_credits << ' ' << guard.min_background_credits;
    if (g.optimize) cfg << " host-fp32-panels-v1 dense-attention-v1 chain-io-v1";
    if (g.specialized_rows) cfg << " specialized-rows-v1";
    if (g.auto_device || !g.cpu_tiles || g.cpu_threads!=1)
        cfg << " cpu-v1 " << g.auto_device << g.cpu_tiles << ' ' << g.cpu_threads;
    if (!reference_sha256.empty()) cfg << " cuda-probes-v1 " << reference_sha256;
    if (g.fixed_arrivals())
        cfg << " fixed-v1 " << g.burst << ' ' << g.repeats << ' ' << g.background_period_ns
            << ' ' << g.min_background_per_second << " stage-reservation-v1 alternating-canaries-v1";
    for (const auto* name:{"CUDA_DEVICE_MAX_CONNECTIONS","CUDA_VISIBLE_DEVICES","NVIDIA_TF32_OVERRIDE",
                           "CUBLAS_WORKSPACE_CONFIG","OMP_NUM_THREADS","MKL_NUM_THREADS",
                           "OPENBLAS_NUM_THREADS","LD_PRELOAD"}) {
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
        if (g.optimize) cfg << ' ' << o.cpu_panel << ' ' << o.single_wait << ' ' << int(o.attention_algorithm);
        if (o.cpu_tile_rows) cfg << ' ' << o.cpu_tile_rows << ' ' << o.cpu_threads;
    }
    return {m.digest,m.shapes.front(),g.expected_calls,hash(cfg.view()),hash(h.device+"|"+h.hardware_key),
            hash(h.driver),identity(h),hash(h.topology)};
}

void describe(std::ostream& s,const ArrivalStats& a,Size horizon) {
    auto rate=[&](Size n) { return n*1e9/double(horizon); };
    s << R"({"offered":)" << a.offered << R"(,"submitted":)" << a.submitted
      << R"(,"delivered":)" << a.delivered << R"(,"on_time":)" << a.on_time
      << R"(,"busy":)" << a.busy << R"(,"denied":)" << a.denied
      << R"(,"skipped":)" << a.skipped << R"(,"expired":)" << a.expired
      << R"(,"late":)" << a.late << R"(,"uncertain":)" << a.uncertain
      << R"(,"errors":)" << a.errors << R"(,"worker_late":)" << a.worker_late
      << R"(,"producer_late":)" << a.producer_late << R"(,"max_producer_lag_ns":)" << a.max_producer_lag_ns
      << R"(,"within_window":)" << a.within_window << std::setprecision(17)
      << R"(,"offered_per_second":)" << rate(a.offered)
      << R"(,"delivered_per_second":)" << rate(a.within_window) << '}';
}
void describe(std::ostream& s,const Window& w) {
    s << R"({"n":)" << w.seen << R"(,"setup_ns":)" << w.setup << R"(,"elapsed_ns":)" << w.elapsed
      << R"(,"p50_ns":)" << w.p50 << R"(,"p95_ns":)" << w.p95 << R"(,"p99_ns":)" << w.p99
      << R"(,"p999_ns":)" << w.p999 << R"(,"max_ns":)" << w.maximum
      << R"(,"misses":)" << w.misses << R"(,"background_completed":)" << w.bulk;
    if (w.horizon) {
        s << R"(,"max_submit_ns":)" << w.max_submit_ns << R"(,"max_queue_ns":)" << w.max_queue_ns
          << R"(,"max_service_ns":)" << w.max_service_ns << R"(,"max_collect_ns":)" << w.max_collect_ns
          << R"(,"max_consume_ns":)" << w.max_consume_ns << R"(,"max_dispatch_ns":)" << w.max_dispatch_ns
          << R"(,"max_unshared_collect_ns":)" << w.max_unshared_collect_ns
          << R"(,"reservation_ns":)" << w.reservation_ns;
        s << R"(,"horizon_ns":)" << w.horizon << R"(,"passed":)" << w.passed << R"(,"foreground":)";
        describe(s,w.foreground,w.horizon);
        if (w.canary_submitted)
            s << R"(,"canary_submitted":[)" << (*w.canary_submitted)[0] << ',' << (*w.canary_submitted)[1] << ']';
        s << R"(,"background":)";
        describe(s,w.background,w.horizon);
    }
    s << '}';

}
bool meets(const Goal& g,const Window& w) {
    if (g.fixed_arrivals()) return w.horizon && w.passed;
    return (!g.latency_ns || w.p99<=g.latency_ns) && !w.misses &&
           (g.mode!=Mode::strict || !g.period_ns || w.maximum<=g.period_ns);
}
bool meets(const Goal& g,const Pair& p) { return meets(g,p[0]) && meets(g,p[1]); }
} // namespace

std::string host_identity(const Model& model) {
    const auto h=detect_machine(model,Goal{});
    return hash(h.hardware_key+"|"+h.topology+"|"+identity(h)+"|"+
                std::to_string(getpriority(PRIO_PROCESS,0))+"|"+std::to_string(sched_getscheduler(0)));
}

// A saved profile is only a shortlist. Require a sustained regression
// across both probes to reopen the search, even without a latency target.
bool drifted(const Saved& saved,const Pair& p) noexcept {
    return std::ranges::all_of(p,[&](const Window& w) {
        return w.p50>saved.p50_ns+saved.p50_ns/4 || w.p99>saved.p99_ns+saved.p99_ns/4;
    });
}

// Baseline remains in place on inconclusive measurements. Queue, graph
// and kernel variants have different bindings, not different matrix shapes.
bool prefer(const Goal& g,const Pair& p,const Pair& base) {
    if (meets(g,p)!=meets(g,base)) return meets(g,p);
    for (unsigned i=0;i<2;++i) {
        const auto& a=p[i]; const auto& b=base[i];
        if (a.misses>b.misses) return false;
        if (g.mode==Mode::throughput) {
            // Scheduled windows have the same offered rates and horizon.
            // Prefer measured useful work, never infer a win from faster drops.
            if (g.fixed_arrivals()) {
                if (a.foreground.on_time<b.foreground.on_time || a.bulk<b.bulk ||
                    (a.foreground.on_time==b.foreground.on_time && a.bulk==b.bulk && a.p99>=b.p99))
                    return false;
            } else if (a.elapsed>=b.elapsed) return false;
        } else {
            using hetero::ranking::cost;
            if (a.p50>b.p50 || a.p99>b.p99 ||
                cost(b.p50,b.setup,g.expected_calls)<cost(a.p50,a.setup,g.expected_calls) ||
                !(cost(a.p99,a.setup,g.expected_calls)<cost(b.p99,b.setup,g.expected_calls))) return false;
        }
    }
    return true;
}

namespace {
std::string reason(const Menu& menu,const std::vector<Trial>& trials) {
    std::string result="no eligible inference route";
    for (const auto& s:menu.rejected) result+=" | "+s;
    for (const auto& t:trials) if (!t.rejection.empty()) result+=" | "+t.route.name+" "+t.rejection;
    return result;
}
} // namespace

Decision plan(const std::filesystem::path& path,std::optional<Input> supplied,const Goal& requested,
              std::optional<CudaReferences> external,std::optional<Input> canaries,
              std::string_view refresh_key) {
    Goal g=requested;
    if (g.background_period_ns || g.min_background_per_second) g.background=true;
    if (g.fixed_arrivals() && g.background && !g.background_period_ns) g.background_period_ns=g.period_ns;
    validate(g);
    if (external && (!g.cuda_idle || g.auto_device || g.background || supplied))
        throw std::invalid_argument("external probes require explicit idle CUDA, no auto, background or example");
    if (canaries && (external || supplied))
        throw std::invalid_argument("use a canary pair without external probes or a calibration example");
    const bool automatic=g.profiling==Profiling::automatic;
    const auto limit=automatic ? clock::now()+g.prepare_budget : clock::time_point::max();
    const bool resume=automatic && g.fixed_arrivals();
    const bool qualify=g.profiling==Profiling::qualify;
    const Arrivals arrivals(g);
    if (g.profiling!=Profiling::standard && g.profiles.empty()) g.profiles=profile_directory();
    check_budget(limit);
    const bool fixed=g.fixed_arrivals();
    const auto bytes=read_file(path);
    auto model=parse(bytes);
    const auto input=model.shapes.front(), output=model.shapes.back();
    std::optional<Input> references;
    std::string reference_sha256;
    if (external) {
        validate_cuda_reference(model,external->payload,external->values);
        references=external->values;
        reference_sha256=hash({reinterpret_cast<const char*>(references->data()),references->size_bytes()});
    }
    if ((g.input!=Shape{} && g.input!=input) || (supplied && supplied->size()!=input.size()))
        throw std::invalid_argument("session input does not match AXIR shape "+
                                    std::to_string(input.rows)+"x"+std::to_string(input.cols)+
                                    " ("+std::to_string(input.size())+" FP32 values)");
    if (supplied || canaries) {
        const auto values=canaries ? *canaries : *supplied;
        if (canaries && values.size()!=2*input.size())
            throw std::invalid_argument("expected two packed canary inputs");
        const auto address=reinterpret_cast<std::uintptr_t>(values.data());
        if (!address || address%alignof(float) || address>UINTPTR_MAX-values.size_bytes())
            throw std::invalid_argument("invalid session example buffer");
        if (!std::ranges::all_of(values,[](float v){ return std::isfinite(v); }))
            throw std::invalid_argument("nonfinite session example");
    }
    const auto largest=work(model);
    if (g.max_work && largest>g.max_work)
        throw std::invalid_argument("AXIR operation exceeds max_work ("+std::to_string(largest)+")");
    const auto machine=detect_machine(model,g,external.has_value());
    auto menu=enumerate(model,g,machine,external.has_value());
    if (menu.candidates.empty() && !fixed) throw std::runtime_error(reason(menu,{}));

    std::array<std::vector<float>,2> inputs, generated;
    std::array<Input,2> expected;
    for (auto& x:inputs) x.resize(input.size());
    if (references) {
        for (unsigned r=0;r<2;++r) {
            fill_probe(inputs[r],r);
            expected[r]=references->subspan(r*output.size(),output.size());
        }
    } else if (canaries) {
        for (unsigned r=0;r<2;++r)
            std::ranges::copy(canaries->subspan(r*input.size(),input.size()),inputs[r].begin());
        if (inputs[0]==inputs[1]) throw std::invalid_argument("expected distinct canary inputs");
    } else {
        for (std::size_t i=0;i<input.size();++i) {
            inputs[0][i]=supplied ? (*supplied)[i] : float(int(i%31)-15)/16.f;
            inputs[1][i]=float(int((i*37+11)%101)-50)/64.f;
        }
        if (inputs[0]==inputs[1]) inputs[1].front()+=.25f;
    }
    const auto binding=bind_model(model,g,machine,menu,canaries.value_or(inputs[0]),reference_sha256,
                                  canaries.has_value());
    const auto key=workload_key(binding);
    if (!refresh_key.empty() && key!=refresh_key)
        throw std::invalid_argument("refresh must preserve model, device, example and workload");
    if (!g.require_key.empty() && g.require_key!=key)
        throw std::invalid_argument("required session key mismatch");
    std::string cache="disabled";
    check_budget(limit);
    std::optional<Saved> saved;
    std::optional<Qualification> prior;
    std::optional<QualificationWriter> writer;
    auto refuse=[&](const std::string& why) -> void {
        throw NotQualified(why,R"({"schema":"axon.inference.session.v1","hard_rt":false,"wcet_proven":false,)"
            R"("qualified":false,"selected":null,"key":)"+quote(key)+R"(,"cache":)"+quote(cache)+
            R"(,"reason":)"+quote(why)+"}");
    };
    if (resume) {
        prior=read_qualification(g,key,cache,limit);
        if (!prior) refuse("no valid scheduled evidence ("+cache+"), run --profiling qualify offline");
    } else if (qualify || !refresh_key.empty()) {
        // Do not let an unsuccessful requalification leave its predecessor eligible.
        if (fixed) writer.emplace(g,key);
        cache="refresh";
    } else if (!g.profiles.empty()) {
        saved=read_profile(g.profiles,key,g.ttl_seconds,cache,limit);
        if (cache=="untrusted") throw std::runtime_error("private profile directory or file required");
    }
    model.weights.clear();
    std::size_t reference_arena{}, peak_arena{};
    if (!references && !menu.candidates.empty()) {
        try {
            auto cpu=Engine::from_bytes(bytes,{.arena_limit=g.prepare_arena_bytes ?
                                                            g.prepare_arena_bytes : g.arena_bytes});
            reference_arena=peak_arena=cpu.arena_bytes();
            for (unsigned r=0;r<2;++r) {
                generated[r].resize(output.size());
                check_budget(limit);
                cpu.run(inputs[r],generated[r]);
                expected[r]=generated[r];
            }
        } catch (const std::exception& e) {
            check_budget(limit);
            if (!fixed) throw;
            menu.rejected.emplace_back(std::string("reference unavailable - ")+e.what());
            menu.candidates.clear();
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
    // Alternate explicit probes within each round and reverse their phase
    // for the next round. A single supplied example keeps a fixed workload.
    auto replay=[&](Prepared& engine,const Candidate& route,unsigned round) {
        return replay_arrivals(engine,route,g,arrivals,{inputs[0],inputs[1]},expected,
                               references.has_value() || canaries.has_value(),round);
    };
    // Without a fixed trace, a hit shortlists the cached route and control.
    // A scheduled run always tests all candidates, even on a cache hit.
    auto sample=[&](Trial& t,unsigned r) {
        if (!t.rejection.empty() || t.rounds[r].seen) return;
        try {
            check_budget(limit);
            Prepared engine(bytes,t.route,g,0,references);
            peak_arena=std::max(peak_arena,engine.prepare_arena);
            t.rounds[r]=fixed ? replay(engine,t.route,r) :
                                measure(engine,t.route,g,inputs[r],expected[r],false,limit);
            if (!fixed && g.mode==Mode::strict && !meets(g,t.rounds[r]))
                t.rejection="observed latency, period or deadline exceeded";
        } catch (const std::exception& e) { t.rejection=e.what(); }
    };
    auto survey=[&](bool shortlist) {
        for (unsigned r=0;r<2;++r)
            for (std::size_t i=0;i<trials.size();++i) {
                auto& t=trials[r ? trials.size()-1-i : i];
                if (!shortlist || &t==&trials.front() || (cached!=trials.end() && &t==&*cached)) sample(t,r);
            }
    };
    if (!resume) survey(!fixed && bool(saved));
    check_budget(limit);
    const bool drift=!fixed && saved && cached->rejection.empty() && drifted(*saved,cached->rounds);
    if (!fixed && saved && (drift || !cached->rejection.empty() || !meets(g,cached->rounds))) {
        cache="stale";
        saved.reset();
        survey(false);
    }
    Trial* winner=nullptr;
    Decision d{};
    Window check{};
    if (resume) {
        // The published route passed the independent schedule. Probe both
        // inputs on the real prepared engine without replaying the timeline.
        // The short probes never create, extend or replace a qualification.
        const auto& admitted=prior->route;
        for (auto& t:trials) {
            if (t.route.name!=admitted.name) {
                t.rejection="outside qualified route";
                continue;
            }
            winner=&t;
            t.reservation=d.admission=admitted.admission_ns;
            try {
                d.prepared=std::make_unique<Prepared>(bytes,t.route,g,d.admission,references);
                peak_arena=std::max(peak_arena,d.prepared->prepare_arena);
                Goal probe=g;
                probe.period_ns=0;
                probe.background=false;
                probe.samples=std::min(8u,g.samples);
                probe.warmup=std::min(2u,g.warmup);
                auto single=t.route;
                single.slots=1; // no burst of extra work on an idle-start check
                for (unsigned r=0;r<2;++r) {
                    check=measure(*d.prepared,single,probe,inputs[r],expected[r],true,limit);
                    t.rounds[r]=check;
                    if (!meets(probe,check)) refuse("startup probe exceeded previously qualified target");
                }
            } catch (const PreparationTimeout&) { throw; }
              catch (const NotQualified&) { throw; }
              catch (const std::exception& error) {
                refuse(std::string("qualified startup probe failed - ")+error.what());
            }
        }
        if (!winner) refuse("qualified route is unavailable");
        auto latest=read_qualification(g,key,cache,limit);
        if (!latest || *latest!=*prior) refuse("qualification expired or changed during preparation");
    } else if (fixed) {
        // Freeze admission before holdout. Never learn from a validation miss,
        // retry a failed window, or reuse a validation latency as a tuning score.
        for (auto& t:trials) {
            if (!t.rejection.empty()) continue;
            if (g.mode==Mode::strict) {
                const auto observed=std::max(t.rounds[0].reservation_ns,t.rounds[1].reservation_ns);
                t.reservation=observed ? observed : g.deadline_ns;
            }
            t.checks.reserve(g.repeats);
        }
        for (unsigned r=0;r<g.repeats;++r) {
            for (std::size_t i=0;i<trials.size();++i) {
                auto& t=trials[r%2 ? trials.size()-1-i : i];
                if (!t.rejection.empty()) continue;
                try {
                    Prepared engine(bytes,t.route,g,t.reservation,references);
                    peak_arena=std::max(peak_arena,engine.prepare_arena);
                    t.checks.push_back(replay(engine,t.route,r));
                } catch (const std::exception& e) { t.rejection=e.what(); }
            }
        }
        for (auto& t:trials) {
            if (!t.rejection.empty()) continue;
            if (t.checks.size()!=g.repeats || !std::ranges::all_of(t.checks,&Window::passed))
                t.rejection="independent arrival checks failed";
            else if (!meets(g,t.rounds)) t.rejection="arrival tuning window missed its target";
        }
    }
    while (!resume) {
        check_budget(limit);
        winner=nullptr;
        for (auto& t:trials) {
            if (!t.rejection.empty() || !t.rounds[1].seen) continue;
            if (!winner || prefer(g,t.rounds,winner->rounds)) winner=&t;
        }
        if (!winner) {
            if (fixed) break;
            if (!saved) throw std::runtime_error(reason(menu,trials));
            saved.reset();
            cache="stale";
            survey(false);
            check_budget(limit);
            continue;
        }
        d.admission=fixed ? winner->reservation : g.mode==Mode::strict ?
            std::max(winner->rounds[0].maximum,winner->rounds[1].maximum) : 0;
        try {
            d.prepared=std::make_unique<Prepared>(bytes,winner->route,g,d.admission,references);
            peak_arena=std::max(peak_arena,d.prepared->prepare_arena);
            if (fixed) {
                check=replay(*d.prepared,winner->route,0);
                winner->confirmation=check;
            } else check=measure(*d.prepared,winner->route,g,inputs[0],expected[0],true,limit);
            if ((fixed || g.mode==Mode::strict) && !meets(g,check))
                throw std::runtime_error("final admission validation missed its target");
            break;
        } catch (const std::exception& e) {
            winner->rejection=e.what();
            d.prepared.reset();
        }
    }
    if (winner && !g.require_route.empty() && (g.require_route!=winner->route.name || (!resume && (!meets(g,check) ||
                                    !meets(g,winner->rounds)))))
        throw std::runtime_error("required session route mismatch");
    if (!fixed && g.mode==Mode::strict) d.admission=std::max(d.admission,check.maximum);
    if (!refresh_key.empty() && (!winner || !meets(g,check) || !meets(g,winner->rounds)))
        throw std::runtime_error("refresh did not meet target, original session retained");
    if (saved) {
        if (!winner) cache="stale";
        else if (saved->name!=winner->route.name) cache="reselected";
    }
    check_budget(limit);
    if (winner && fixed && qualify) {
        Qualification q{{winner->route.name,check.p50,check.p99,check.maximum,0,d.admission},
                        0,0,arrivals.horizon,check.background.within_window};
        auto count=[&](const Window& w) {
            if (!w.passed || w.horizon!=q.horizon_ns || w.seen!=g.samples || w.misses)
                throw std::runtime_error("incomplete independent validation");
            ++q.windows;
            q.arrivals+=w.seen;
            q.background_min=std::min(q.background_min,w.background.within_window);
            q.route.p50_ns=std::max(q.route.p50_ns,w.p50);
            q.route.p99_ns=std::max(q.route.p99_ns,w.p99);
            q.route.max_ns=std::max(q.route.max_ns,w.maximum);
        };
        for (auto& w:winner->checks) count(w);
        count(check);
        d.expires=publish_qualification(g,key,q);
    } else if (winner && !resume && !g.profiles.empty() && (fixed || cache!="hit")) {
        save_profile(g.profiles,key,g.ttl_seconds,{winner->route.name,check.p50,check.p99,
                                                  check.maximum,check.misses,d.admission},limit);
    }
    if (prior) d.expires=prior->expires;
    if (d.expires) {
        const auto anchor=clock::now();
        const auto left=std::chrono::seconds(d.expires)-std::chrono::system_clock::now().time_since_epoch();
        if (left<=left.zero()) refuse("qualification expired before activation");
        d.valid_until=anchor+std::min(std::chrono::duration_cast<clock::duration>(left),
            std::chrono::duration_cast<clock::duration>(std::chrono::seconds(g.ttl_seconds)));
    }
    d.input=input; d.output=output;
    if (winner) {
        d.key=key;
        d.selected=winner->route.name;
        d.device=winner->route.options.device;
        d.slots=winner->route.slots;
    }
    std::ostringstream s;
    s.imbue(std::locale::classic());
    s << std::boolalpha << R"({"schema":"axon.inference.session.v1","hard_rt":false,"wcet_proven":false)";
    if (references)
        s << R"(,"external_cuda_probes":true,"reference_sha256":)" << quote(reference_sha256);
    s << R"(,"qualified":)" << (fixed ? (winner ? "true" : "false") : "null")
      << R"(,"schedule":)" << quote(fixed ? "fixed-v1" : "calibration")
      << R"(,"foreground_offsets_sha256":)" << (fixed ? quote(timeline_hash(arrivals.foreground)) : "null")
      << R"(,"background_offsets_sha256":)" << (fixed ? quote(timeline_hash(arrivals.background)) : "null")
      << R"(,"burst":)" << g.burst << R"(,"repeats":)" << (fixed ? g.repeats : 0)
      << R"(,"background_period_ns":)" << g.background_period_ns
      << R"(,"min_background_per_second":)" << g.min_background_per_second
      << R"(,"key":)" << quote(key) << R"(,"cache":)" << quote(cache)
      << R"(,"cache_drift":)" << drift
      << R"(,"profiling":)" << quote(automatic ? "auto" : qualify ? "qualify" : "standard")
      << R"(,"prepare_budget_ns":)" << (automatic ? g.prepare_budget.count() : 0)
      << R"(,"qualification_windows":)" << (prior ? prior->windows : fixed && qualify && winner ? g.repeats+1 : 0)
      << R"(,"qualification_arrivals":)" << (prior ? prior->arrivals : fixed && qualify && winner ? g.samples*(g.repeats+1) : 0)
      << R"(,"qualification_expires":)" << d.expires
      << R"(,"evidence":)" << quote(resume ? "cached_qualification" : fixed ? "fixed_arrivals" : saved ? "remeasured_shortlist" : "measured_survey")
      << R"(,"input_binding":)" << quote(canaries ? "canary_pair" : references ? "cuda_probes" : "example")
      << R"(,"samples":)" << g.samples << R"(,"expected_calls":)" << g.expected_calls
      << R"(,"consumer":"host_fp64_sum","total_measured":false)"
      << R"(,"binding":{"app":"inference.session","dtype":"f32","version":1,"graph":)" << quote(binding.graph)
      << R"(,"shape":[)" << input.rows << ',' << input.cols << R"(],"calls":)" << binding.calls
      << R"(,"workload":)" << quote(binding.workload) << R"(,"device":)" << quote(binding.device)
      << R"(,"driver":)" << quote(binding.driver) << R"(,"abi":)" << quote(binding.abi)
      << R"(,"topology":)" << quote(binding.topology) << "}"
      << R"(,"optimize":)" << g.optimize
      << R"(,"auto_device":)" << g.auto_device << R"(,"cpu_thread_cap":)" << g.cpu_threads
      << R"(,"machine":{"allowed_cpus":)" << machine.host.cpus.size()
      << R"(,"worker_limit":)" << machine.host.worker_limit()
      << R"(,"numa_nodes":)" << machine.host.numa_nodes.size()
      << R"(,"l2_bytes":)" << machine.host.l2_bytes
      << R"(,"cpu_quota":)" << (machine.host.cpu_quota ? std::to_string(*machine.host.cpu_quota) : "null")
      << R"(,"memory_limit":)" << (machine.host.memory_limit ? std::to_string(*machine.host.memory_limit) : "null")
      << R"(,"preempt_rt":)" << machine.preempt_rt << R"(,"cap_sys_nice":)" << machine.sys_nice
      << R"(,"sched_deadline_reported":)" << machine.sched_deadline << R"(,"scheduler_changed":false)"
      << R"(,"recommended_depth":)" << machine.recommended_depth
      << R"(,"recommendation":)" << quote(machine.recommendation)
      << R"(,"cuda":)" << machine.cuda << R"(,"sms":)" << machine.sms
      << R"(,"cuda_free_bytes":)" << (machine.cuda ? std::to_string(machine.free_bytes) : "null")
      << R"(,"cuda_reason":)" << quote(machine.cuda_reason) << "}"
      << R"(,"mode":)" << quote(g.mode==Mode::strict ? "strict" : g.mode==Mode::latency ? "latency" : "throughput")
      << R"(,"latency_ns":)" << g.latency_ns << R"(,"deadline_ns":)" << g.deadline_ns
      << R"(,"period_ns":)" << g.period_ns << R"(,"concurrency":)" << g.concurrency
      << R"(,"largest_op_work":)" << largest << R"(,"work_limit":)" << g.max_work
      << R"(,"dma_limit":)" << g.max_dma_bytes << R"(,"selected":)" << (winner ? quote(winner->route.name) : "null")
      << R"(,"queued":)" << bool(d.slots) << R"(,"slots":)" << d.slots
      << R"(,"slot_bytes":)" << (winner ? d.prepared->storage : 0) << R"(,"arena_bytes":)" << (winner ? d.prepared->arena : 0)
      << R"(,"reference_arena_bytes":)" << reference_arena
      << R"(,"prepare_arena_bytes":)" << peak_arena << R"(,"prepare_arena_limit":)" << g.prepare_arena_bytes
      << R"(,"admission_ns":)" << (winner ? d.admission : 0) << R"(,"observed_max_ns":)" << (winner ? check.maximum : 0)
      << R"(,"target_met":)" << (winner && (resume || (meets(g,check) && meets(g,winner->rounds))))
      << R"(,"criterion":)" << quote(resume ? "qualified route, startup correctness and latency probes only" : fixed && g.mode==Mode::throughput ?
          "consistent on-time foreground and in-window bulk delivery, then p99" : g.mode==Mode::throughput ?
          "lower elapsed time in both rounds after target checks" :
          "two rounds with no median or p99 regression and lower amortized p99")
      << R"(,"validation":)";
    if (winner) describe(s,check); else s<<"null";
    s << R"(,"excluded":[)";
    bool first=true;
    for (const auto& why:menu.rejected) { if (!first) s<<','; first=false; s << quote(why); }
    s << R"(],"candidates":[)";
    first=true;
    for (const auto& t:trials) {
        if (!first) s<<',';
        first=false;
        s << R"({"name":)" << quote(t.route.name) << R"(,"slots":)" << t.route.slots
          << R"(,"cpu_panel":)" << t.route.options.cpu_panel
          << R"(,"single_wait":)" << t.route.options.single_wait
          << R"(,"cpu_tile_rows":)" << t.route.options.cpu_tile_rows
          << R"(,"cpu_threads":)" << (t.route.options.device<0 ? t.route.options.cpu_threads : 0)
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
        describe(s,t.rounds[0]); s<<','; describe(s,t.rounds[1]);
        s << R"(],"admission_ns":)" << t.reservation << R"(,"checks":[)";
        for (std::size_t i=0;i<t.checks.size();++i) {
            if (i) s<<',';
            describe(s,t.checks[i]);
        }
        s << R"(],"confirmation":)";
        if (t.confirmation) describe(s,*t.confirmation); else s<<"null";
        s << '}';
    }
    s << ']';
    if (!winner) throw NotQualified("not qualified - "+reason(menu,trials),s.str()+"}");
    d.json=s.str();
    check_budget(limit);
    return d;
}
} // namespace axon::inference::detail
