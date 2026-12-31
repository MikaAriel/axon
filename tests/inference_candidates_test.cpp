// Menu construction uses synthetic GPU capabilities only. The real machine
// snapshot below never opts into NVML, a driver probe or CUDA execution.
#include "inference_session_detail.hpp"
#include <algorithm>
#include <set>
#include <source_location>

namespace {
using namespace axon::inference;
using namespace axon::inference::detail;
constexpr auto none=UINT64_MAX;

void check(bool ok,std::source_location where=std::source_location::current()) {
    if (!ok) throw std::logic_error("unexpected inference menu at line "+std::to_string(where.line()));
}
Model gemm() {
    Model m;
    m.shapes={{4,8},{8,16},{4,16}};
    m.weights.resize(1);
    m.nodes={{AXON_OP_BATCH_MATMUL,1,0,1,none,1e-5,1}};
    m.digest=std::string(64,'d');
    return m;
}
Machine gpu() {
    Machine h;
    h.host.cpus={2,7};
    h.cuda=true;
    h.major=7;
    h.minor=5;
    h.sms=68;
    h.free_bytes=2u<<30;
    return h;
}
Menu menu(const Model& m,const Goal& g,const Machine& h) {
    auto result=enumerate(m,g,h);
    const auto cpu=std::ranges::count_if(result.candidates,[](auto& c){ return c.options.device<0; });
    check(cpu<=16 && result.candidates.size()-cpu<=16);
    std::set<std::string> names;
    for (auto& c:result.candidates) {
        check(c.options.expected_payload_sha256==m.digest);
        check(c.name.size()<=60 && !c.name.empty() && names.insert(c.name).second);
        check(c.name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")==c.name.npos);
        check(c.slots<=g.concurrency && (!c.slots || !c.options.replay));
        check(!c.worker_cpu || (c.slots && g.affinity && std::ranges::find(h.host.cpus,*c.worker_cpu)!=h.host.cpus.end()));
        check(!c.options.duplex && c.options.background==g.background);
        check(c.options.device<0 || (g.cuda_idle && h.cuda && c.options.device==0));
        if (g.require_split) check(c.options.latency_sms && c.options.device==0);
        validate_options(m,c.options);
    }
    if (result.candidates.empty()) check(!result.rejected.empty());
    return result;
}
bool any(const Menu& menu,auto fn) { return std::ranges::any_of(menu.candidates,fn); }
bool cpu_only(const Menu& menu) {
    return !menu.candidates.empty() && !any(menu,[](auto& c){return c.options.device>=0;});
}
} // namespace

int main() {
    const auto m=gemm();
    const auto local=detect_machine(m,{});
    check(!local.cuda && !local.cuda_reason.empty() && !local.host.cpus.empty());
    for (auto label:{local.device,local.driver,local.topology,local.hardware_key,local.runtime_build,
                     local.math_build,local.recommendation})
        check(!label.empty() && label.size()<=512 && std::ranges::all_of(label,[](char c){return c>=32 && c<=126;}));
    auto h=gpu();
    Goal g;
    {
        auto host=h;
        host.cuda=false;
        host.cuda_reason="mock unavailable";
        auto tall=m;
        tall.shapes.front().rows=tall.shapes.back().rows=515;
        host.host.l2_bytes=65536;
        Goal cpu;
        cpu.cuda_idle=true;
        check(menu(tall,cpu,host).candidates.empty());
        cpu.auto_device=true;
        cpu.cpu_threads=4;
        const auto fallback=menu(tall,cpu,host);
        check(cpu_only(fallback) && !fallback.rejected.empty());
        check(any(fallback,[](auto& c){ return c.options.cpu_threads==2 && c.options.cpu_tile_rows==168; }));
        check(!any(fallback,[](auto& c){ return c.options.cpu_threads>2; }));
        host.cuda=true;
        const auto together=menu(tall,cpu,host);
        check(any(together,[](auto& c){return c.options.device==0;}));
        for (const auto& c:fallback.candidates)
            check(any(together,[&](auto& v){ return c.name==v.name; }));
        check(!any(enumerate(tall,cpu,host,true),[](auto& c){ return c.options.device<0; }));
        cpu.require_split=true;
        check(!any(menu(tall,cpu,host),[](auto& c){return c.options.device<0;}));
        host.cuda=false;
        check(menu(tall,cpu,host).candidates.empty());
        cpu.require_split=false;
        cpu.affinity=true;
        check(!any(menu(tall,cpu,host),[](auto& c){return c.options.cpu_threads>1;}));
        cpu.affinity=false;
        cpu.concurrency=4;
        host.host.cpus.resize(16);
        cpu.cpu_threads=16;
        check(any(menu(tall,cpu,host),[](auto& c){return c.options.cpu_threads==16 && c.slots==1;}));
        host.cuda=true;
        const auto many=menu(tall,cpu,host);
        check(many.candidates.size()>16 && any(many,[](auto& c){ return c.options.cpu_threads==16; }));
        check(any(many,[](auto& c){ return c.options.latency_sms==16; }));
        cpu.background=true;
        check(!any(menu(tall,cpu,host),[](auto& c){return c.options.cpu_tile_rows;}));
    }
    auto initial=menu(m,g,h);
    check(cpu_only(initial) && initial.candidates.size()==1 && !initial.candidates.front().slots);
    g.require_split=true;
    check(menu(m,g,h).candidates.empty());
    g.require_split=false;
    g.require_rt_kernel=true;
    check(menu(m,g,h).candidates.empty());
    h.preempt_rt=true;
    g.mode=Mode::strict;
    g.deadline_ns=1000000;
    g.concurrency=256;
    auto strict=menu(m,g,h);
    check(cpu_only(strict) && strict.candidates.size()==2);
    check(strict.candidates.front().slots==256 && strict.candidates.back().slots==1);
    g.slot_bytes=1;
    check(menu(m,g,h).candidates.empty());
    g=Goal{};
    g.affinity=true;
    auto pinned=menu(m,g,h);
    check(pinned.candidates.size()==1 && pinned.candidates.front().worker_cpu==7);
    h.recommended_depth=3;
    h.helper_cpu=2;
    g.concurrency=4;
    const auto advised=menu(m,g,h);
    check(any(advised,[](auto& c){return c.slots==3 && c.worker_cpu==7;}));
    check(any(advised,[](auto& c){return c.slots==4 && c.worker_cpu==2;}));
    h.host.cpus.clear();
    check(menu(m,g,h).candidates.empty());

    h=gpu();
    g=Goal{};
    g.mode=Mode::throughput;
    g.cuda_idle=true;
    const auto direct=menu(m,g,h);
    check(any(direct,[](auto& c){return c.options.replay;}));
    check(any(direct,[](auto& c){return c.options.flags==axon::cuda_options::blas_lt && c.options.lt_workspace_mib==0;}));
    check(any(direct,[](auto& c){return c.options.lanes && !c.options.latency_sms;}));
    check(any(direct,[](auto& c){return c.options.latency_sms==34;}));
    for (auto& c:direct.candidates) check(!c.slots && c.options.profile==axon::Profile::throughput);
    check(any(direct,[](auto& c){return c.options.latency_sms==16;}));
    Model linear;
    linear.shapes={{4,8},{16,8},{1,16},{4,16},{4,16}};
    linear.weights.resize(2);
    linear.nodes={{AXON_OP_BATCH_MATMUL_T,1,0,1,none,1e-5,1},{AXON_OP_ADD_BIAS,1,3,2,none,1e-5,1}};
    check(any(menu(linear,g,h),[](auto& c){return c.options.require_linear_bias;}));
    check(any(menu(linear,g,h),[](auto& c){return c.options.require_linear_bias && c.options.replay;}));
    check(any(menu(linear,g,h),[](auto& c){return c.options.flags==axon::cuda_options::compact_pointwise;}));
    check(any(menu(linear,g,h),[](auto& c){
        return (c.options.flags & axon::cuda_options::compact_pointwise) && c.options.require_linear_bias;
    }));
    {
        auto scheduled=g;
        scheduled.profiling=Profiling::qualify;
        scheduled.period_ns=1000000;
        scheduled.deadline_ns=800000;
        scheduled.concurrency=2;
        Model narrow;
        narrow.shapes={{257,6},{257,6}};
        narrow.nodes={{AXON_OP_SOFTMAX,1,0,none,none,1e-5,1}};
        auto special=[](auto& c){return c.options.flags & axon::cuda_options::specialized_rows;};
        check(!any(menu(narrow,scheduled,h),special));
        scheduled.specialized_rows=true;
        check(any(menu(narrow,scheduled,h),special));
        scheduled.profiling=Profiling::automatic;
        check(any(menu(narrow,scheduled,h),special));
        narrow.shapes={{257,9},{257,9}};
        check(!any(menu(narrow,scheduled,h),special));
        check(!any(menu(linear,scheduled,h),special));
        auto silu=linear;
        silu.shapes.push_back({4,16});
        silu.nodes.push_back({AXON_OP_SILU,1,4,none,none,1e-5,1});
        check(any(menu(silu,scheduled,h),special));
        auto unavailable=h;
        unavailable.cuda=false;
        scheduled.auto_device=true;
        check(menu(silu,scheduled,unavailable).candidates.empty());
    }
    auto batched=m;
    batched.nodes[0].batches=2;
    batched.shapes[1].rows*=2;
    check(!any(menu(batched,g,h),[](auto& c){
        return c.options.lanes || c.options.latency_sms || c.options.flags==axon::cuda_options::blas_lt;
    }));
    auto vector=m;
    vector.shapes[1].cols=vector.shapes[2].cols=1;
    check(!any(menu(vector,g,h),[](auto& c){return c.options.flags==axon::cuda_options::blas_lt;}));
    h.cuda=false;
    check(menu(m,g,h).candidates.empty());
    h=gpu();
    h.major=6;
    check(menu(m,g,h).candidates.empty());
    h=gpu();
    h.free_bytes=g.device_bytes+(256u<<20)-1;
    check(menu(m,g,h).candidates.empty());
    h=gpu();
    g.max_dma_bytes=511; // W alone is 512 bytes
    check(cpu_only(menu(m,g,h)));
    g.require_split=true;
    check(menu(m,g,h).candidates.empty());
    g.max_dma_bytes=512;
    g.background=true;
    g.concurrency=3;
    g.async=true;
    auto mixed=menu(m,g,h);
    check(!mixed.candidates.empty() && any(mixed,[](auto& c){return c.options.chunks_per_wait==4;}));
    for (auto& c:mixed.candidates) {
        const auto& o=c.options;
        check(c.slots && o.lanes && !o.flags && !o.replay && o.chunk_bytes<=g.max_dma_bytes);
        check(o.chunk_bytes*o.chunks_per_wait<m.shapes.back().size()*sizeof(float));
    }
    h.sms=2;
    check(menu(m,g,h).candidates.empty());
    h=gpu();
    g.require_split=false;
    check(any(menu(m,g,h),[](auto& c){return c.options.device<0;}));
    g.device_bytes=5u<<20; // two GEMM lanes require two workspaces
    check(cpu_only(menu(m,g,h)));
    g.device_bytes=1u<<30;
    g.pinned_bytes=4096;
    check(cpu_only(menu(m,g,h)));

    Model residual;
    residual.shapes={{4,8},{4,8},{4,8}};
    residual.nodes={{AXON_OP_ADD,1,0,0,none,1e-5,1},{AXON_OP_LAYER_NORM,1,1,none,none,1e-5,1}};
    check(menu(residual,g,h).candidates.empty()); // no background route
    g=Goal{};
    g.cuda_idle=true;
    g.async=true;
    const auto fused=menu(residual,g,h);
    check(any(fused,[](auto& c){return c.options.fuse_cpu;}));
    check(any(fused,[](auto& c){return c.options.flags==axon::cuda_options::fuse_add_norm;}));
    check(!any(fused,[](auto& c){return !c.slots || c.options.replay || c.options.lanes;}));
    residual.shapes.push_back({4,8});
    residual.nodes.push_back({AXON_OP_ADD,1,1,2,none,1e-5,1});
    check(!any(menu(residual,g,h),[](auto& c){return c.options.fuse_cpu || (c.options.flags & axon::cuda_options::fuse_add_norm);}));

    using namespace axon::cuda_options;
    check(any(menu(residual,g,h),[](auto& c){return c.options.flags==(compact_pointwise|warp_rows);}));
    Model view;
    view.shapes={{4,8},{8,4},{8,4}};
    view.nodes={{AXON_OP_RESHAPE,4,0,none,none,1e-5,1},{AXON_OP_RELU,1,1,none,none,1e-5,1}};
    check(any(menu(view,g,h),[](auto& c){return c.options.flags==(packed_views|compact_pointwise) && !c.options.replay;}));

    Model att;
    att.shapes={{4,8},{8,8},{8,8},{4,8}};
    att.weights.resize(2);
    att.nodes={{attention,1,0,1,2,1e-5,1}};
    g.async=false;
    g.max_dma_bytes=256; // combined K,V fit only after a CPU prefix
    const auto split=menu(att,g,h);
    check(any(split,[](auto& c){return c.options.device==0 && c.options.host_tokens==4;}));
    check(!any(split,[](auto& c){return c.options.device==0 && !c.options.host_tokens;}));
    g.max_dma_bytes=0;
    att.shapes={{32,64},{64,64},{64,64},{32,64}};
    auto expanded=menu(att,g,h);
    check(any(expanded,[](auto& c){return c.options.attention_algorithm==AttentionAlgorithm::fused && c.options.replay;}));
    check(any(expanded,[](auto& c){return c.options.attention_algorithm==AttentionAlgorithm::warp && c.options.replay;}));
    auto wider=att;
    wider.shapes[1].rows=wider.shapes[2].rows=129;
    check(!any(menu(wider,g,h),[](auto& c){return c.options.attention_algorithm==AttentionAlgorithm::warp ||
        c.options.attention_algorithm==AttentionAlgorithm::vectorized;}));
    check(any(expanded,[](auto& c){return c.options.attention_algorithm==AttentionAlgorithm::batched && !c.options.replay;}));
    check(any(menu(m,g,h),[](auto& c){return c.options.single_wait && c.options.replay;}));
    g.concurrency=2;
    check(!any(menu(att,g,h),[](auto& c){return c.options.replay;}));
    check(any(menu(m,g,h),[](auto& c){return c.options.single_wait && !c.options.replay;}));
    g.optimize=false;
    check(!any(menu(m,g,h),[](auto& c){return c.options.single_wait;}));
    check(!any(menu(att,g,h),[](auto& c){return c.options.attention_algorithm!=AttentionAlgorithm::standard;}));
    g.require_split=true; // a CPU KV prefix cannot satisfy an SM split
    check(menu(att,g,h).candidates.empty());
}
