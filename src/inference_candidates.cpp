#include "inference_session_detail.hpp"
#include "inference_linear.hpp"
#include "cuda_engine.hpp"
#include "cuda_row_layout.hpp"
#include <axon/device.hpp>
#include <axon/math.h>
#include <axon/split_attention.hpp>
#include <axon/task/isolation.hpp>
#include <openssl/sha.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <locale>
#include <sched.h>
#include <sstream>
#include <unistd.h>
#ifdef AXON_HAS_CUDA_OPS
#include <cuda.h>
#include <dlfcn.h>
#endif

namespace axon::inference::detail {
namespace {
using std::to_string;
constexpr std::size_t reserve_bytes=256u<<20;
constexpr auto mm=AXON_OP_BATCH_MATMUL, linear=AXON_OP_BATCH_MATMUL_T;

std::string fingerprint(std::string_view value) {
    std::array<unsigned char,SHA256_DIGEST_LENGTH> bytes;
    if (!SHA256(reinterpret_cast<const unsigned char*>(value.data()),value.size(),bytes.data()))
        throw std::runtime_error("SHA256 unavailable");
    std::string result;
    for (auto b:bytes) {
        constexpr char hex[]="0123456789abcdef";
        result+=hex[b>>4];
        result+=hex[b&15];
    }
    return result;
}

bool product(const Model& m) {
    const auto& n=m.nodes.front();
    return m.nodes.size()==1 && m.weights.size()==1 && n.op==mm && n.batches==1 && n.a==0 && n.b==1;
}
bool queued(const Goal& g) {
    return g.fixed_arrivals() || g.async || g.concurrency>1 || g.mode==Mode::strict || g.affinity;
}
Profile profile(const Goal& g) {
    return g.mode==Mode::throughput ? Profile::throughput : Profile::latency;
}

// The local numeric catalogue covers individual products only. Its hint
// never grants extra outstanding slots or authorizes an accelerated path.
std::string recommend(const Model& m, const Goal& g, Machine& machine) {
    if (!product(m) || m.shapes.back().size()>65536/sizeof(float)) return "not_applicable";
    device::Request request;
    auto& op=request.operation;
    op=numeric_options(AXON_NUMERIC_MATMUL,32,m.shapes.back().cols);
    op.m=m.shapes.front().rows;
    op.k=m.shapes.front().cols;
    op.lda=op.k;
    op.ldb=op.n;
    op.slots=1;
    op.provider=AXON_NUMERIC_AXON;
    request.profile=profile(g);
    request.pool_policy=PoolPolicy::required;
    request.workload=queued(g) ? Workload::thread : Workload::frames;
    try {
        const auto hint=device::recommend(machine.host,request);
        if (hint.reason=="reviewed") machine.recommended_depth=hint.max_in_flight;
        return hint.reason;
    }
    catch (const std::invalid_argument&) { return "unavailable"; }
}

bool headroom(const Goal& g, const Machine& h) {
    return g.device_bytes && g.pinned_bytes && h.free_bytes>=reserve_bytes &&
           g.device_bytes<=h.free_bytes-reserve_bytes;
}
bool supported(const Machine& h) {
#if defined(CUDA_VERSION) && CUDA_VERSION >= 13000
    if (h.major==7 && h.minor<5) return false;
#endif
    return h.major>=7 && h.minor>=0 && h.sms>0;
}

#ifdef AXON_HAS_CUDA_OPS
// NVML is optional. Resolve just the stable, versioned query interfaces.
// A null process buffer checks the count without reading any process IDs.
class Nvml {
    void* library=dlopen("libnvidia-ml.so.1",RTLD_NOW|RTLD_LOCAL);
    using Simple=int(*)();
    Simple shutdown{};
    struct Device;
    struct Process;
    struct Memory { unsigned long long total,free,used; };
    struct Rates { unsigned gpu,memory; };
    template<class F> F symbol(const char* name) {
        auto fn=reinterpret_cast<F>(dlsym(library,name));
        if (!fn) throw std::runtime_error("NVML query unavailable");
        return fn;
    }
public:
    Nvml()=default;
    Nvml(const Nvml&)=delete;
    ~Nvml() {
        if (shutdown) shutdown();
        if (library) dlclose(library);
    }
    std::string idle(const char* uuid, Machine& h) {
        if (!library) throw std::runtime_error("NVML unavailable");
        auto close=symbol<Simple>("nvmlShutdown");
        if (symbol<Simple>("nvmlInit_v2")()) throw std::runtime_error("NVML initialization failed");
        shutdown=close;
        Device* gpu{};
        if (symbol<int(*)(const char*,Device**)>("nvmlDeviceGetHandleByUUID")(uuid,&gpu) || !gpu)
            throw std::runtime_error("NVML device unavailable");
        unsigned display{};
        if (symbol<int(*)(Device*,unsigned*)>("nvmlDeviceGetDisplayActive")(gpu,&display) || display)
            throw std::runtime_error("GPU display active or display state unknown");
        for (auto name:{"nvmlDeviceGetComputeRunningProcesses_v3","nvmlDeviceGetGraphicsRunningProcesses_v3"}) {
            unsigned count{};
            auto query=symbol<int(*)(Device*,unsigned*,Process*)>(name);
            if (query(gpu,&count,nullptr) || count) throw std::runtime_error("GPU occupied or process state unknown");
        }
        Rates rates{};
        if (symbol<int(*)(Device*,Rates*)>("nvmlDeviceGetUtilizationRates")(gpu,&rates) || rates.gpu || rates.memory)
            throw std::runtime_error("GPU active or utilization unknown");
        Memory memory{};
        if (symbol<int(*)(Device*,Memory*)>("nvmlDeviceGetMemoryInfo")(gpu,&memory) ||
            memory.free>memory.total || memory.free>SIZE_MAX)
            throw std::runtime_error("GPU memory unknown");
        h.free_bytes=memory.free;
        char version[96]{};
        if (symbol<int(*)(char*,unsigned)>("nvmlSystemGetDriverVersion")(version,sizeof version) ||
            !version[0] || version[sizeof(version)-1]) throw std::runtime_error("GPU driver unknown");
        return fingerprint(version);
    }
};

// Require the full physical GPU identifier. A selector, ordinal, shortened
// prefix or MIG handle is never enough to qualify a device for this probe.
std::string parse_uuid(std::string_view id) {
    constexpr auto error="expected a single full GPU UUID in CUDA_VISIBLE_DEVICES";
    if (id.size()!=40 || !id.starts_with("GPU-")) throw std::runtime_error(error);
    std::string bytes;
    unsigned byte{},digits{};
    for (std::size_t i=4;i<id.size();++i) {
        if (i==12 || i==17 || i==22 || i==27) {
            if (id[i]!='-') throw std::runtime_error(error);
            continue;
        }
        const auto c=id[i];
        unsigned d;
        if (c>='0' && c<='9') d=c-'0';
        else if (c>='a' && c<='f') d=c-'a'+10;
        else if (c>='A' && c<='F') d=c-'A'+10;
        else throw std::runtime_error(error);
        byte=16*byte+d;
        if (++digits%2==0) { bytes+=char(byte); byte=0; }
    }
    return bytes;
}

void probe(const Goal& g, Machine& h) {
    const char* visible=std::getenv("CUDA_VISIBLE_DEVICES");
    const auto expected=parse_uuid(visible ? visible : "");
    Nvml nvml;
    const auto release=nvml.idle(visible,h);
    if (!headroom(g,h)) throw std::runtime_error("insufficient GPU memory headroom or zero budget");
    // No primary context is retained. The idle snapshot is not a reservation.
    CUdevice device{};
    CUuuid id{};
    int api{},count{};
    if (cuInit(0)!=CUDA_SUCCESS || cuDriverGetVersion(&api)!=CUDA_SUCCESS || api<CUDA_VERSION)
        throw std::runtime_error("CUDA driver unavailable or older than build");
    if (cuDeviceGetCount(&count)!=CUDA_SUCCESS || count!=1 || cuDeviceGet(&device,0)!=CUDA_SUCCESS ||
        cuDeviceGetUuid_v2(&id,device)!=CUDA_SUCCESS || std::string_view(id.bytes,sizeof id.bytes)!=expected)
        throw std::runtime_error("CUDA ordinal zero does not uniquely match the authorized device");
    auto attr=[&](CUdevice_attribute a) {
        int value{};
        if (cuDeviceGetAttribute(&value,a,device)!=CUDA_SUCCESS || value<0)
            throw std::runtime_error("CUDA device attribute unavailable");
        return value;
    };
    h.major=attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
    h.minor=attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
    h.sms=attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
    if (!supported(h)) throw std::runtime_error("unsupported CUDA compute capability");
    std::string topology=h.topology+"-"+to_string(h.sms);
    for (auto a:{CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT,CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID,
                 CU_DEVICE_ATTRIBUTE_PCI_BUS_ID,CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID}) topology+="-"+to_string(attr(a));
    h.topology=fingerprint(topology);
    h.device="cuda-sm"+to_string(h.major)+to_string(h.minor)+"-"+fingerprint(expected);
    h.driver="cuda"+to_string(CUDA_VERSION)+"-api"+to_string(api)+"-"+release;
    h.cuda=true;
}
#endif

} // namespace

Machine detect_machine(const Model& model, const Goal& goal,bool cuda_only) {
    Machine h;
    auto status=task::inspect_isolation(); // includes hardware::detect(), affinity and effective capabilities
    h.host=std::move(status.hardware);
    h.preempt_rt=h.host.realtime_kernel.value_or(false);
    h.sys_nice=status.cap_sys_nice.value_or(false);
#ifdef SCHED_DEADLINE
    // API availability and CAP_SYS_NICE are separate from successful admission.
    h.sched_deadline=sched_get_priority_min(SCHED_DEADLINE)==0 && sched_get_priority_max(SCHED_DEADLINE)==0;
#endif
    h.runtime_build=device::runtime_build_id();
    h.math_build=axon_math_build_id();
    h.hardware_key=device::hardware_key(h.host);
    std::ostringstream topology;
    topology.imbue(std::locale::classic());
    topology<<h.host.arch<<'/'<<h.host.machine<<'/'<<h.host.abi<<'/'<<h.host.model<<'/'
            <<h.preempt_rt<<h.sys_nice<<h.sched_deadline;
    for (int cpu:h.host.cpus) topology<<' '<<cpu;
    for (const auto& node:h.host.numa_nodes) {
        topology<<'N'<<node.id;
        for (auto cpu:node.cpus) topology<<' '<<cpu;
    }
    for (const auto& group:hardware::core_groups(h.host)) {
        topology<<'C'<<group.package_id<<'/'<<group.die_id<<'/'<<group.core_id;
        for (auto cpu:group.cpus) topology<<' '<<cpu;
    }
    h.topology=fingerprint(topology.view());
    if (h.hardware_key.empty()) h.hardware_key="generic-"+h.topology;
    h.recommendation=cuda_only ? "cuda_only" : recommend(model,goal,h);
    // Compare a different physical core when permitted by the caller's mask.
    if (goal.affinity && !h.host.cpus.empty()) {
        const int last=h.host.cpus.back();
        for (const auto& group:hardware::core_groups(h.host)) {
            if (std::ranges::find(group.cpus,last)!=group.cpus.end()) continue;
            for (int cpu:group.cpus)
                if (std::ranges::find(h.host.cpus,cpu)!=h.host.cpus.end()) {
                    h.helper_cpu=cpu;
                    break;
                }
            if (h.helper_cpu) break;
        }
    }
    h.device=h.driver="cpu";
    if (!goal.cuda_idle) h.cuda_reason="CUDA idle-device permission absent";
    else {
#ifdef AXON_HAS_CUDA_OPS
        try { probe(goal,h); }
        catch (const std::runtime_error& e) { h.cuda_reason=e.what(); }
#else
        h.cuda_reason="CUDA operators not built";
#endif
    }
    return h;
}

namespace {
struct Patterns {
    bool cpu{}, add_norm{}, matrix{}, linear_bias{}, specialized{};
    bool mlp{}, affine64{}, panel16{}, panel32{}, panel64{};
    unsigned packed_flags{};
    explicit Patterns(const Model& m,const Machine& h) {
        std::vector<unsigned> uses(m.shapes.size());
        for (const auto& n:m.nodes)
            for (auto id:{n.a,n.b,n.c}) if (id!=UINT64_MAX) ++uses[id];
        for (std::size_t i=0;i<m.nodes.size();++i) {
            const auto id=m.weights.size()+1+i;
            const auto op=m.nodes[i].op;
            matrix|=op==mm || op==linear;
            const auto& node=m.nodes[i];
            if ((op==mm || op==linear) && node.batches==1 && node.b && node.b<=m.weights.size() &&
                m.shapes[id].rows>=2 && h.host.avx2 && h.host.fma) {
                panel16|=m.shapes[id].cols%16==0 && cpu_panel_available(16);
                panel32|=m.shapes[id].cols%32==0 && h.host.avx512f && cpu_panel_available(32);
                panel64|=m.shapes[id].cols%64==0 && h.host.avx512f && cpu_panel_available(64);
            }
            if (op==linear && node.batches>1 && (!node.b || node.b>m.weights.size()) &&
                h.host.avx2 && h.host.fma && direct_grouped_supported(node.batches,
                    m.shapes[node.a].rows/node.batches,m.shapes[node.a].cols,m.shapes[id].cols))
                cpu=true;
            if (op==AXON_OP_RESHAPE && i+1<m.nodes.size()) {
                packed_flags|=cuda_options::packed_views;
                cpu=true;
            }
            if (axon::detail::compact_kernel(cuda_options::compact_pointwise,32,op))
                packed_flags|=cuda_options::compact_pointwise;
            if (axon::detail::warp_kernel(cuda_options::warp_rows,32,op,m.shapes[m.nodes[i].a].cols))
                packed_flags|=cuda_options::warp_rows;
            const auto shape=m.shapes[node.a];
            specialized |= axon::detail::subwarp(cuda_options::specialized_rows,32,op,shape.cols) ||
                axon::detail::packed_kernel(cuda_options::specialized_rows,32,op,shape.rows,
                                            shape.cols,m.shapes[id].rows)!=nullptr;
            if (uses[id]!=1 || i+1==m.nodes.size()) continue;
            const auto& next=m.nodes[i+1];
            if (next.a!=id) continue;
            if (op==AXON_OP_ADD_BIAS && next.op==AXON_OP_RELU) mlp=true;
            if (op==AXON_OP_ADD && next.op==AXON_OP_LAYER_NORM && shape.cols==64) affine64=true;
            if (op==AXON_OP_ADD_BIAS && next.op==AXON_OP_SILU) specialized=true;
            if (op==linear && m.nodes[i].batches==1 && next.op==AXON_OP_ADD_BIAS && next.b && next.b<=m.weights.size())
                linear_bias=true;
            if (op==AXON_OP_ADD && next.op==AXON_OP_LAYER_NORM) {
                cpu=true;
                add_norm|=next.b==UINT64_MAX && next.c==UINT64_MAX;
            }
            if (op==AXON_OP_ADD_BIAS && (next.op==AXON_OP_RELU || next.op==AXON_OP_GELU ||
                                         next.op==AXON_OP_SILU)) cpu=true;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if ((op==mm || op==linear) && m.nodes[i].batches==1 && next.op==AXON_OP_ADD_BIAS && h.host.avx2 && h.host.fma &&
                (m.shapes[id].cols%8==0 || (op==linear && m.shapes[id].rows==1 &&
                                            m.shapes[m.nodes[i].a].cols%8==0))) cpu=true;
#else
            (void)h;
#endif
        }
    }
};

// Static lower bounds prune impossible plans. The actual preparations still
// charge intermediate storage, queue metadata and the selected Lt workspace.
void check_storage(const Model& m,const Goal& g,const Options& o,bool matrix) {
    const auto x=m.shapes.front(),y=m.shapes.back();
    auto dma=[&](std::uint64_t bytes) {
        if (g.max_dma_bytes && bytes>g.max_dma_bytes) throw std::length_error("DMA limit exceeded");
    };
    const auto& first=m.nodes.front();
    if (first.op==attention) {
        using namespace experimental;
        const auto tokens=m.shapes[first.b].rows;
        const auto storage=SplitAttention::storage({.queries=x.rows,.tokens=tokens,.width=x.cols},
            {.host_tokens=o.host_tokens,
             .tail=o.device<0 ? AttentionPlacement::Tail::cpu : AttentionPlacement::Tail::resident,
             .budget_bytes=SIZE_MAX,.algorithm=o.attention_algorithm,.replay=o.replay});
        if (storage.host_bytes>o.arena_limit || storage.device_bytes>o.device_bytes ||
            storage.peak_pinned_bytes>o.pinned_bytes) throw std::length_error("attention memory budget exceeded");
        if (o.device>=0) {
            const auto tail=tokens-o.host_tokens;
            dma(2ULL*tail*x.cols*sizeof(float)); // K and V are uploaded together
            if (o.attention_algorithm==AttentionAlgorithm::standard)
                dma(std::uint64_t(x.rows)*tail*sizeof(float)); // visibility mask
            dma(storage.h2d_bytes);
            dma(storage.d2h_bytes);
        }
        return;
    }
    if (o.device<0) return;
    const auto page=std::uint64_t(std::max(4096L,sysconf(_SC_PAGESIZE)));
    auto rounded=[&](std::uint64_t bytes) { return ((bytes+page-1)/page)*page; };
    auto bytes=[](Shape s) { return std::uint64_t(s.size())*sizeof(float); };
    dma(bytes(x));
    dma(bytes(y));
    const unsigned lanes=o.background ? 2 : 1;
    std::uint64_t pinned=lanes*(rounded(bytes(x))+rounded(bytes(y)));
    std::uint64_t vram=lanes*(bytes(x)+bytes(y));
    for (std::size_t i=1;i<=m.weights.size();++i) {
        auto weight=bytes(m.shapes[i]);
        dma(weight);
        pinned=std::max(pinned,rounded(weight));
        vram+=weight;
    }
    // Lt may require zero workspace. Mixed chains still charge actual
    // scratch and intermediate allocations against the context budget.
    if (matrix && o.flags!=cuda_options::blas_lt && !o.require_linear_bias)
        vram+=lanes*axon::detail::operator_workspace_bytes;
    if (pinned>o.pinned_bytes) throw std::length_error("pinned memory budget exceeded");
    if (vram>o.device_bytes) throw std::length_error("device memory budget exceeded");
}
} // namespace

Menu enumerate(const Model& m,const Goal& g,const Machine& h,bool cuda_only) {
    Menu menu;
    auto reject=[&](std::string reason) {
        menu.rejected.push_back(std::move(reason));
        return std::move(menu);
    };
    if (g.require_rt_kernel && !h.preempt_rt) return reject("PREEMPT_RT kernel required");
    if (!g.concurrency) return reject("positive concurrency required");
    if (g.affinity && h.host.cpus.empty()) return reject("no allowed worker CPU");
    if ((g.background || g.require_split) && !product(m))
        return reject("background or Green Context requires standalone X @ W");
    if (g.require_split && !g.cuda_idle) return reject("Green Context requires CUDA permission");
    if (g.cuda_idle && !h.cuda) {
        const auto why=h.cuda_reason.empty() ? "CUDA unavailable" : h.cuda_reason;
        if (!g.auto_device || g.require_split || g.specialized_rows || cuda_only) return reject(why);
        menu.rejected.push_back(why+" (auto: qualifying CPU only)");
    }
    const bool gpu=g.cuda_idle && h.cuda;
    if (gpu && !supported(h)) return reject("unsupported CUDA compute capability");
    if (gpu && !headroom(g,h)) return reject("insufficient GPU memory headroom or zero budget");

    const Patterns pattern(m,h);
    const bool queue=queued(g);
    const bool survey_panels=g.optimize && pattern.panel16 && g.cpu_threads>1;
    unsigned candidate_counts[2]{};
    const auto io=(std::uint64_t(m.shapes.front().size())+m.shapes.back().size())*sizeof(float);
    auto offer=[&](std::string name,const Options& o) {
        validate_options(m,o);
        try { check_storage(m,g,o,pattern.matrix); }
        catch (const std::logic_error& e) { menu.rejected.push_back(name+" "+e.what()); return; }
        auto push=[&](unsigned slots,std::optional<int> alternative={}) {
            Candidate c{name,o,slots,{}};
            if (slots) {
                c.name+="-q"+to_string(slots);
                if (io>g.slot_bytes/slots) {
                    menu.rejected.push_back(c.name+" slot budget exceeded");
                    return;
                }
                if (g.affinity) {
                    c.worker_cpu=alternative.value_or(h.host.cpus.back());
                    c.name+="-cpu"+to_string(*c.worker_cpu);
                }
            }
            auto& count=candidate_counts[o.device>=0];
            if (count==16) {
                menu.rejected.push_back(c.name+" per-device survey limit");
                return;
            }
            ++count;
            menu.candidates.push_back(std::move(c));
        };
        push(queue ? g.concurrency : 0);
        // The queue-depth control is already represented for the base
        // implementations. Do not multiply every new kernel by every depth.
        if (g.concurrency>1 && !o.cpu_panel && !o.single_wait &&
            !(survey_panels && o.cpu_tile_rows) &&
            o.attention_algorithm==AttentionAlgorithm::standard) push(1);
        if (name=="cpu" && queue) {
            if (h.recommended_depth>1 && h.recommended_depth<g.concurrency) push(h.recommended_depth);
            if (g.affinity && h.helper_cpu) push(g.concurrency,h.helper_cpu);
        }
    };

    Options base;
    base.profile=profile(g);
    base.arena_limit=g.arena_bytes;
    base.prepare_arena_limit=g.prepare_arena_bytes;
    base.pinned_bytes=g.pinned_bytes;
    base.device_bytes=g.device_bytes;
    base.expected_payload_sha256=m.digest;
    base.background=g.background;
    if (!g.require_split && !cuda_only) {
        offer("cpu",base);
        if (pattern.cpu) {
            auto fused=base;
            fused.fuse_cpu=true;
            offer("cpu-fused",fused);
        }
    }
    const auto rows=m.shapes.front().rows;
    const bool optimize=g.optimize && !g.background && !g.require_split;
    const bool attention_model=m.nodes.front().op==attention;
    const bool short_attention=attention_model && m.shapes.front().cols==64 &&
                               m.shapes[m.nodes.front().b].rows<=128;
    if (optimize && !cuda_only && rows>=4 && short_attention && h.host.avx2) {
        auto o=base;
        o.attention_algorithm=AttentionAlgorithm::blocked;
        offer("cpu-attention-blocked",o);
        if (h.host.avx512f && h.host.fma && experimental::SplitAttention::vectorized_available()) {
            o.attention_algorithm=AttentionAlgorithm::vectorized;
            offer("cpu-attention-vectorized",o);
        }
    }
    auto panels=[&](Options o) {
        if (!optimize || cuda_only || rows<32) return;
        for (auto width:{16u,32u,64u}) {
            if ((width==16 && !pattern.panel16) || (width==32 && !pattern.panel32) ||
                (width==64 && !pattern.panel64)) continue;
            o.fuse_cpu=true;
            o.cpu_panel=width;
            auto name="cpu-panel"+to_string(width);
            if (o.cpu_tile_rows) name+="-tile"+to_string(o.cpu_tile_rows)+"-t"+to_string(o.cpu_threads);
            offer(name,o);
        }
    };
    panels(base);
    const bool medium=optimize && rows>=32 && pattern.panel16 && g.cpu_threads>1;
    if (!cuda_only && !g.require_split && g.cpu_tiles && !g.background &&
        (rows>=128 || medium) && cpu_rows_supported(m)) {
        // Size three live panels against half the detected L2. This is a
        // search hint only. Warm measurements still decide every promotion.
        auto width=m.shapes.front().cols;
        for (std::size_t i=m.weights.size()+1;i<m.shapes.size();++i)
            width=std::max(width,m.shapes[i].cols);
        const auto cache=std::clamp<std::size_t>(h.host.l2_bytes ? h.host.l2_bytes/2 : 128u<<10,32u<<10,512u<<10);
        const auto cap=g.affinity ? 1u : unsigned(std::min<std::size_t>({g.cpu_threads,h.host.worker_limit(),rows/(medium ? 8u : 16u),16}));
        auto tile=std::clamp<std::size_t>(cache/sizeof(float)/width/3,16,512);
        tile=std::min(tile,rows/std::max(2u,cap))/8*8;
        auto o=base;
        for (unsigned threads=1;threads<=cap;threads*=2) {
            o.fuse_cpu=pattern.cpu;
            o.cpu_tile_rows=tile;
            o.cpu_threads=threads;
            offer("cpu-tile"+to_string(tile)+"-t"+to_string(threads),o);
        }
        // Keep all tile controls and give the largest supported worker
        // count first choice of the remaining per-device survey budget.
        if (o.cpu_threads>1) panels(o);
        if (o.cpu_threads>2) {
            o.cpu_threads=2;
            panels(o);
        }
    }
    if (!gpu) return menu;
    const auto host_candidates=menu.candidates.size();
    base.device=0; // the sole verified visible ordinal
    if (m.nodes.front().op==attention) {
        offer("cuda-attention",base);
        if (optimize) {
            auto add=[&](std::string name,AttentionAlgorithm algo) {
                auto o=base;
                o.attention_algorithm=algo;
                offer(name,o);
                if (!queue) {
                    o.replay=true;
                    offer(name+"-replay",o);
                }
            };
            add("cuda-attention-batched",AttentionAlgorithm::batched);
            if (short_attention) {
                add("cuda-attention-fused",AttentionAlgorithm::fused);
                add("cuda-attention-warp",AttentionAlgorithm::warp);
            }
            if (queue) menu.rejected.emplace_back("attention replay incompatible with queue worker");
        }
        base.host_tokens=m.shapes[m.nodes.front().b].rows/2;
        if (base.host_tokens) offer("cuda-attention-split",base);
        return menu;
    }
    if (!g.background && !g.require_split) {
        offer("cuda-chain",base);
        if (!queue) {
            auto replay=base;
            replay.replay=true;
            offer("cuda-replay",replay);
        } else menu.rejected.emplace_back("CUDA Graph replay incompatible with normal queue worker");
        if (optimize) {
            auto together=[&](std::string name, unsigned flags) {
                auto o=base;
                o.single_wait=true;
                o.flags=flags;
                o.require_linear_bias=flags & cuda_options::fuse_linear_bias;
                offer(name,o);
                if (!queue) {
                    o.replay=true;
                    offer(name+"-replay",o);
                }
            };
            together("cuda-single",0);
            if (pattern.mlp || pattern.affine64) together("cuda-mlp",cuda_options::fuse_mlp);
            if (pattern.linear_bias)
                together("cuda-linear-single",cuda_options::fuse_linear_bias |
                         ((pattern.mlp || pattern.affine64) ? cuda_options::fuse_mlp : 0u));
        }
        if (pattern.linear_bias) {
            auto fused=base;
            fused.flags=cuda_options::fuse_linear_bias;
            fused.require_linear_bias=true;
            offer("cuda-linear-bias",fused);
            if (!queue) {
                fused.replay=true;
                offer("cuda-linear-replay",fused);
                if (g.mode!=Mode::throughput) {
                    fused.latency_polls=64;
                    offer("cuda-linear-replay-poll",fused);
                }
            }
        }
        if (pattern.packed_flags) {
            auto packed=base;
            packed.flags=pattern.packed_flags;
            // The same Lt epilogue can win on one device and regress on
            // another. Always let a plain packed chain compete independently.
            auto compare=[&](std::string name, Options choice) {
                offer(name,choice);
                if (!queue) {
                    choice.replay=true;
                    offer(name+"-replay",choice);
                }
            };
            compare("cuda-packed",packed);
            if (pattern.linear_bias) {
                packed.flags|=cuda_options::fuse_linear_bias;
                packed.require_linear_bias=true;
                compare("cuda-packed-linear",packed);
            }
        }
        if (g.specialized_rows) {
            if (pattern.specialized) {
                auto specialized=base;
                specialized.flags=pattern.packed_flags | cuda_options::specialized_rows;
                offer("cuda-specialized",specialized);
            } else menu.rejected.emplace_back("no matching specialized row operation");
        }
        if (pattern.add_norm) {
            auto fused=base;
            fused.flags=cuda_options::fuse_add_norm;
            offer("cuda-add-norm",fused);
        }
        if (product(m) && m.shapes.back().cols>1) {
            auto lt=base;
            lt.flags=cuda_options::blas_lt;
            for (int mib:{0,4}) {
                lt.lt_workspace_mib=mib;
                offer("cuda-lt-"+to_string(mib),lt);
            }
        }
    }
    if (!product(m)) return menu;
    auto lanes=[&](std::string name,unsigned sms) {
        auto o=base;
        o.lanes=true;
        o.latency_sms=sms;
        offer(name,o);
        if (!g.background) return;
        // Keep enough chunks in one bulk transfer for the credit limit
        // to take effect. The foreground copy must fit without chunking.
        const auto elements=std::max(m.shapes.front().size(),m.shapes.back().size());
        for (unsigned credit:{1,4}) {
            if (elements<=credit) continue;
            const auto tile=std::max<std::size_t>(1,elements/8)*sizeof(float);
            o.chunk_bytes=std::min<std::size_t>(credit*(64u<<10),tile);
            if (g.max_dma_bytes) o.chunk_bytes=std::min<std::uint64_t>(o.chunk_bytes,g.max_dma_bytes);
            o.chunks_per_wait=credit;
            o.latency_polls=g.mode==Mode::throughput ? 0 : 16;
            o.bulk_polls=0;
            offer(name+"-credit"+to_string(credit),o);
        }
    };
    if (!g.require_split) lanes("cuda-lanes",0);
    // The driver can round the requested minimum. The backend verifies
    // actual SM counts and stream attachment before accepting either lane.
    const unsigned granularity=h.major>=9 ? 8 : h.major==8 ? 4 : 2;
    const unsigned half=h.sms/2/granularity*granularity;
    if (half) lanes("cuda-green-"+to_string(half),half);
    else menu.rejected.emplace_back("insufficient SMs for two Green Context lanes");
    const unsigned quarter=h.sms/4/granularity*granularity;
    if (quarter && quarter!=half && menu.candidates.size()-host_candidates+(g.concurrency>1 ? 2 : 1)<=16) {
        auto o=base;
        o.lanes=true;
        o.latency_sms=quarter;
        offer("cuda-green-"+to_string(quarter),o);
    }
    return menu;
}
} // namespace axon::inference::detail
