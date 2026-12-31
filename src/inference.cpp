#include "inference_detail.hpp"
#include "paired.hpp"
#include <axon/split_attention.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <optional>
#include <sstream>

namespace axon::inference {
namespace {
using namespace experimental;
using Input = std::span<const float>;
using Output = std::span<float>;

class Attention final : public detail::Backend {
    AttentionStorage storage;
    std::unique_ptr<SplitAttention> plan;
    AttentionTiming last{};
public:
    Attention(AttentionShape shape, Input keys, Input values, const Options& o) {
        AttentionPlacement placement{.host_tokens=o.host_tokens,
            .tail=o.device<0 ? AttentionPlacement::Tail::cpu : AttentionPlacement::Tail::resident,
            .device=std::max(0,o.device), .budget_bytes=SIZE_MAX,
            .algorithm=o.attention_algorithm, .replay=o.replay};
        storage=SplitAttention::storage(shape,placement);
        if (storage.host_bytes>o.arena_limit || storage.device_bytes>o.device_bytes ||
            storage.peak_pinned_bytes>o.pinned_bytes) throw std::length_error("attention budget exceeded");
        plan=std::make_unique<SplitAttention>(shape,placement,keys,values);
    }
    void run(Input x, Output y) override { last=plan->run(x,y,SplitAttention::Schedule::concurrent); }
    std::size_t arena_bytes() const override { return storage.host_bytes; }
    std::string diagnostics() const override {
        std::ostringstream out;
        out << R"({"kind":"split_attention","device_bytes":)" << storage.device_bytes
            << R"(,"peak_pinned_bytes":)" << storage.peak_pinned_bytes
            << R"(,"prepare_h2d_bytes":)" << storage.prepare_h2d_bytes
            << R"(,"h2d_bytes":)" << storage.h2d_bytes << R"(,"d2h_bytes":)" << storage.d2h_bytes
            << R"(,"last_submit_ns":)" << last.submit_ns << R"(,"last_wait_ns":)" << last.wait_ns
            << R"(,"last_merge_ns":)" << last.merge_ns << R"(,"last_cpu_ns":)" << last.cpu_ns
            << R"(,"last_gpu_ns":)" << last.gpu_ns << "}";
        return out.str();
    }
};

void compare(Input result, auto const& expected) {
    for (std::size_t i=0; i<result.size(); ++i) {
        const double ref=expected[i];
        if (!std::isfinite(result[i]) || !std::isfinite(ref) ||
            std::abs(result[i]-ref)>1e-5+1e-4*std::abs(ref))
            throw std::runtime_error("inference preparation parity check failed");
    }
}

} // namespace

void detail::fill_probe(Output input, unsigned sample) {
    for (std::size_t i=0; i<input.size(); ++i)
        input[i]=float(int((i*37+sample*13)%101)-50)*.015625f;
}

void detail::validate_cuda_reference(const Model& model,std::string_view digest,Input reference) {
    const auto address=reinterpret_cast<std::uintptr_t>(reference.data());
    if (digest.empty() || digest!=model.digest || model.nodes.front().op==attention ||
        reference.size()!=2*model.shapes.back().size() || !address ||
        address%alignof(float) || address>UINTPTR_MAX-reference.size_bytes() ||
        !std::ranges::all_of(reference,[](float x){return std::isfinite(x);}))
        throw std::invalid_argument("expected two finite CUDA reference outputs bound to the model digest");
}

ResourcePool::ResourcePool(int device, std::size_t instances, std::size_t device_bytes, std::size_t pinned_bytes)
    : device_(device), instances_(instances), device_budget_(device_bytes), pinned_budget_(pinned_bytes) {
    if (device < -1 || !instances || (device<0 && (device_bytes || pinned_bytes)))
        throw std::invalid_argument("invalid inference pool");
}

ResourcePool::Usage ResourcePool::usage() const {
    return {instances_.stats().reserved_bytes,device_budget_.stats().reserved_bytes,
            pinned_budget_.stats().reserved_bytes};
}

struct Engine::State {
    // Destructed after both backends and their model storage, including on exceptions.
    memory::Reservation instances, device, pinned;
    detail::Model model;
    Options options;
    std::unique_ptr<detail::Backend> backend, cpu_bulk;
    mutable std::mutex slot, bulk_slot;
    std::atomic_bool failed{};
    bool selected{}, external_cuda_probes{};
    unsigned probes{};
    std::size_t reference_arena{}, peak_arena{};
    benchmark::Samples times{};

    State(detail::Model m, Options o, std::optional<Input> reference=std::nullopt)
        : model(std::move(m)), options(o), external_cuda_probes(reference.has_value()) {
        detail::validate_options(model,o);
        if (reference) {
            if (o.device<0 || o.tune || o.background)
                throw std::invalid_argument("external references require a foreground CUDA engine");
            detail::validate_cuda_reference(model,o.expected_payload_sha256,*reference);
        }
        if (const auto& pool=o.pool) {
            if (pool->device_!=o.device) throw std::invalid_argument("inference pool device mismatch");
            instances=pool->instances_.reserve(o.latency_sms ? pool->instances_.stats().limit_bytes : 1);
            if (o.device>=0) {
                device=pool->device_budget_.reserve(o.device_bytes);
                pinned=pool->pinned_budget_.reserve(o.pinned_bytes);
            }
        }
#ifndef AXON_HAS_CUDA_OPS
        if (o.device>=0) throw std::invalid_argument("CUDA inference requires AXON_WITH_CUDA_OPS");
#endif
        const auto& n=model.nodes.front();
        const auto input=model.shapes.front(), output=model.shapes.back();
        // Limit backend workspace, not weights, probe I/O or process RSS.
        // The reference is live while comparing both plans. Never let the
        // larger verification allowance become a serving allowance.
        const auto cap=o.prepare_arena_limit ? o.prepare_arena_limit : SIZE_MAX;
        o.arena_limit=std::min(o.arena_limit,cap);
        auto charge=[&](const detail::Backend& plan) {
            if (plan.arena_bytes()>cap-peak_arena)
                throw std::length_error("combined preparation arena exceeded");
            peak_arena+=plan.arena_bytes();
            o.arena_limit=std::min(o.arena_limit,cap-peak_arena);
        };
        if (n.op==detail::attention) {
            const auto& keys=model.weights[n.b-1];
            const auto& values=model.weights[n.c-1];
            AttentionShape shape{.queries=input.rows,.tokens=model.shapes[n.b].rows,.width=input.cols};
            backend=std::make_unique<Attention>(shape,keys,values,o);
            charge(*backend);
            std::vector<float> x(input.size()), y(output.size());
            for (; probes<2; ++probes) {
                detail::fill_probe(x,probes);
                backend->run(x,y);
                compare(y,attention_reference(shape,x,keys,values));
            }
            selected=o.attention_algorithm!=AttentionAlgorithm::standard;
            model.weights.clear(); // SplitAttention owns the snapshot.
            return;
        }
        if (o.device<0 && !o.fuse_cpu && !o.cpu_tile_rows) {
            backend=detail::make_cpu(model,o);
            charge(*backend);
            if (o.background) {
                cpu_bulk=detail::make_cpu(model,o);
                charge(*cpu_bulk);
            }
            return;
        }

        // External references are explicit and payload-bound. Otherwise
        // compare against the independent unfused CPU implementation.
        std::unique_ptr<detail::Backend> base;
        if (!reference) {
            // With tuning the control can become the serving plan.
            auto limit=o.prepare_arena_limit && !o.tune ? cap : o.arena_limit;
            base=detail::make_cpu(model,Options{.arena_limit=limit});
            charge(*base);
            reference_arena=base->arena_bytes();
        }
        if (o.device<0) backend=detail::make_cpu(model,o);
#ifdef AXON_HAS_CUDA_OPS
        else backend=detail::make_cuda(model,o);
#endif
        charge(*backend);
        std::vector<float> x(input.size()), ref(output.size()), y(output.size());
        for (; probes<2; ++probes) {
            detail::fill_probe(x,probes);
            if (reference)
                std::ranges::copy(reference->subspan(probes*ref.size(),ref.size()),ref.begin());
            else base->run(x,ref);
            backend->run(x,y);
            compare(y,ref);
            if (o.background) {
                std::ranges::fill(y,std::numeric_limits<float>::quiet_NaN());
                backend->background(x,y);
                compare(y,ref);
            }
        }
        selected=true;
        if (o.tune) {
            times=benchmark::detail::compare(1,[&](bool candidate,unsigned) {
                const auto start=clock::now();
                (candidate ? backend : base)->run(x,y);
                const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now()-start).count();
                compare(y,ref);
                return ns;
            });
            selected=tuner::faster(times,o.profile);
            if (!selected) backend=std::move(base);
        }
        if (o.device>=0) model.weights.clear(); // GPU plans own every binding.
    }
};

Engine::Engine(std::unique_ptr<State> state) : state_(std::move(state)) {}
Engine::~Engine()=default;
Engine::Engine(Engine&&) noexcept=default;
Engine& Engine::operator=(Engine&&) noexcept=default;

Engine Engine::load(const std::filesystem::path& path, Options o) {
    auto model=detail::parse(detail::read_file(path));
    return Engine(std::make_unique<State>(std::move(model),o));
}
Engine Engine::load_cuda_checked(const std::filesystem::path& path, Options o, Input reference) {
    auto model=detail::parse(detail::read_file(path));
    return Engine(std::make_unique<State>(std::move(model),std::move(o),reference));
}
Engine Engine::from_bytes_cuda_checked(std::span<const std::byte> bytes, Options o, Input reference) {
    return Engine(std::make_unique<State>(detail::parse(bytes),std::move(o),reference));
}
Engine Engine::from_bytes(std::span<const std::byte> bytes, Options o) {
    return Engine(std::make_unique<State>(detail::parse(bytes),o));
}
Shape Engine::input() const { return state_->model.shapes.front(); }
Shape Engine::output() const { return state_->model.shapes.back(); }
std::size_t Engine::arena_bytes() const { return state_->backend->arena_bytes(); }
std::size_t Engine::prepare_arena_bytes() const { return state_->peak_arena; }

bool Engine::replay_requested() const noexcept { return state_->options.replay; }

void Engine::run(Input x, Output y) { execute(x,y,false); }
void Engine::background(Input x, Output y) { execute(x,y,true); }

void Engine::execute(Input x, Output y, bool bulk) {
    if (bulk && !state_->options.background)
        throw std::invalid_argument("background lane not reserved");
    if (x.size()!=input().size() || y.size()!=output().size() || !x.data() || !y.data())
        throw std::invalid_argument("inference input/output extent");
    auto a=reinterpret_cast<std::uintptr_t>(x.data()), b=reinterpret_cast<std::uintptr_t>(y.data());
    if (a%alignof(float) || b%alignof(float) || a>UINTPTR_MAX-x.size_bytes() || b>UINTPTR_MAX-y.size_bytes() ||
        (a<b+y.size_bytes() && b<a+x.size_bytes()))
        throw std::invalid_argument("invalid or overlapping inference buffers");
    std::unique_lock lock(bulk ? state_->bulk_slot : state_->slot,std::try_to_lock);
    if (!lock) throw std::logic_error("inference engine busy");
    if (state_->failed) throw std::logic_error("replace failed inference engine");
    try {
        if (!bulk) state_->backend->run(x,y);
        else if (state_->cpu_bulk) state_->cpu_bulk->run(x,y);
        else state_->backend->background(x,y);
        if (state_->failed) throw std::runtime_error("concurrent CUDA lane failed");
    } catch (...) {
        if (state_->options.device>=0) state_->failed=true;
        throw;
    }
}

std::string Engine::diagnostics() const {
    std::scoped_lock lock(state_->slot,state_->bulk_slot);
    const auto& s=*state_;
    const auto& o=s.options;
    std::ostringstream out;
    out << R"({"payload_sha256":")" << s.model.digest << R"(","device":)" << s.options.device
        << R"(,"cpu_panel":)" << (s.selected ? o.cpu_panel : 0)
        << R"(,"cpu_tile_rows":)" << (s.selected ? o.cpu_tile_rows : 0)
        << R"(,"cpu_threads":)" << (o.device>=0 ? 0 : s.selected ? o.cpu_threads : 1)
        << R"(,"arena_bytes":)" << arena_bytes()
        << R"(,"reference_arena_bytes":)" << s.reference_arena
        << R"(,"prepare_arena_bytes":)" << prepare_arena_bytes()
        << R"(,"prepare_arena_limit":)" << o.prepare_arena_limit
        << R"(,"parity_probes":)" << s.probes
        << R"(,"external_cuda_probes":)" << std::boolalpha << s.external_cuda_probes
        << R"(,"candidate_selected":)" << s.selected
        << R"(,"pairs":)" << s.times.pairs << R"(,"wins":)" << s.times.wins
        << R"(,"base_median_ns":)" << s.times.base_median_ns
        << R"(,"base_p95_ns":)" << s.times.base_p95_ns
        << R"(,"candidate_median_ns":)" << s.times.candidate_median_ns
        << R"(,"candidate_p95_ns":)" << s.times.candidate_p95_ns
        << R"(,"contract":{"background":)" << o.background << R"(,"replay":)" << o.replay
        << R"(,"single_wait":)" << o.single_wait
        << R"(,"attention_algorithm":")" << (o.attention_algorithm==AttentionAlgorithm::blocked ? "blocked" :
              o.attention_algorithm==AttentionAlgorithm::vectorized ? "vectorized" :
              o.attention_algorithm==AttentionAlgorithm::warp ? "warp" :
              o.attention_algorithm==AttentionAlgorithm::batched ? "batched" :
              o.attention_algorithm==AttentionAlgorithm::fused ? "fused" : "standard") << '"'
        << R"(,"lanes":)" << (o.device>=0 && (o.lanes || o.latency_sms || o.background))
        << R"(,"requested_latency_sms":)" << o.latency_sms << R"(,"chunk_bytes":)" << o.chunk_bytes
        << R"(,"chunks_per_wait":)" << o.chunks_per_wait << R"(,"latency_polls":)" << o.latency_polls
        << R"(,"bulk_polls":)" << o.bulk_polls << R"(,"flags":)" << o.flags
        << R"(,"lt_slot":)" << o.lt_slot << R"(,"lt_workspace_mib":)" << o.lt_workspace_mib
        << R"(,"device_limit":)" << (o.device>=0 ? o.device_bytes : 0)
        << R"(,"pinned_limit":)" << (o.device>=0 ? o.pinned_bytes : 0)
        << R"(,"pool_instance_credits":)" << s.instances.bytes()
        << R"(,"pool_device_bytes":)" << s.device.bytes() << R"(,"pool_pinned_bytes":)" << s.pinned.bytes()
        << R"(,"failed":)" << s.failed.load() << R"(,"hard_rt":false})"
        << R"(,"backend":)" << s.backend->diagnostics() << "}";
    return out.str();
}
} // namespace axon::inference
