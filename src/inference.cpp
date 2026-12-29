#include "inference_detail.hpp"
#include "paired.hpp"
#include <axon/split_attention.hpp>

#include <algorithm>
#include <cmath>
#include <mutex>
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
        if (o.flags || o.duplex || o.replay || o.fuse_cpu || o.tune ||
            (o.device>=0 && o.host_tokens>=shape.tokens))
            throw std::invalid_argument("unsupported attention options");
        AttentionPlacement placement{.host_tokens=o.host_tokens,
            .tail=o.device<0 ? AttentionPlacement::Tail::cpu : AttentionPlacement::Tail::resident,
            .device=std::max(0,o.device), .budget_bytes=SIZE_MAX};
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

void probe(Output input, unsigned sample) {
    for (std::size_t i=0; i<input.size(); ++i)
        input[i]=float(int((i*37+sample*13)%101)-50)*.015625f;
}
} // namespace

struct Engine::State {
    detail::Model model;
    Options options;
    std::unique_ptr<detail::Backend> backend;
    mutable std::mutex slot;
    bool failed{}, selected{};
    unsigned probes{};
    benchmark::Samples times{};

    State(detail::Model m, Options o) : model(std::move(m)), options(o) {
        if (o.device < -1 || (o.device<0 && (o.flags || o.replay || o.duplex || o.profile_cuda || o.host_tokens)) ||
            (o.tune && (!o.fuse_cpu || o.device>=0)) || o.profile<Profile::balanced || o.profile>Profile::throughput)
            throw std::invalid_argument("invalid inference options");
#ifndef AXON_HAS_CUDA_OPS
        if (o.device>=0) throw std::invalid_argument("CUDA inference requires AXON_WITH_CUDA_OPS");
#endif
        const auto& n=model.nodes.front();
        const auto input=model.shapes.front(), output=model.shapes.back();
        if (n.op==detail::attention) {
            const auto& keys=model.weights[n.b-1];
            const auto& values=model.weights[n.c-1];
            AttentionShape shape{.queries=input.rows,.tokens=model.shapes[n.b].rows,.width=input.cols};
            backend=std::make_unique<Attention>(shape,keys,values,o);
            std::vector<float> x(input.size()), y(output.size());
            for (; probes<2; ++probes) {
                probe(x,probes);
                backend->run(x,y);
                compare(y,attention_reference(shape,x,keys,values));
            }
            model.weights.clear(); // SplitAttention owns the snapshot.
            return;
        }
        if (o.host_tokens) throw std::invalid_argument("host_tokens requires attention");
        if (o.device<0 && !o.fuse_cpu) {
            backend=detail::make_cpu(model,o);
            return;
        }

        // Explicit candidates are checked against an independent unfused
        // execution before the caller can use them. No cross-model decisions.
        auto base=detail::make_cpu(model,Options{.arena_limit=o.arena_limit});
        if (o.device<0) backend=detail::make_cpu(model,o);
#ifdef AXON_HAS_CUDA_OPS
        else backend=detail::make_cuda(model,o);
#endif
        std::vector<float> x(input.size()), ref(output.size()), y(output.size());
        for (; probes<2; ++probes) {
            probe(x,probes);
            base->run(x,ref);
            backend->run(x,y);
            compare(y,ref);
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
Engine Engine::from_bytes(std::span<const std::byte> bytes, Options o) {
    return Engine(std::make_unique<State>(detail::parse(bytes),o));
}
Shape Engine::input() const { return state_->model.shapes.front(); }
Shape Engine::output() const { return state_->model.shapes.back(); }
std::size_t Engine::arena_bytes() const { return state_->backend->arena_bytes(); }

void Engine::run(Input x, Output y) {
    if (x.size()!=input().size() || y.size()!=output().size() || !x.data() || !y.data())
        throw std::invalid_argument("inference input/output extent");
    auto a=reinterpret_cast<std::uintptr_t>(x.data()), b=reinterpret_cast<std::uintptr_t>(y.data());
    if (a%alignof(float) || b%alignof(float) || a>UINTPTR_MAX-x.size_bytes() || b>UINTPTR_MAX-y.size_bytes() ||
        (a<b+y.size_bytes() && b<a+x.size_bytes()))
        throw std::invalid_argument("invalid or overlapping inference buffers");
    std::unique_lock lock(state_->slot,std::try_to_lock);
    if (!lock) throw std::logic_error("inference engine busy");
    if (state_->failed) throw std::logic_error("replace failed inference engine");
    try {
        state_->backend->run(x,y);
    } catch (...) {
        if (state_->options.device>=0) state_->failed=true;
        throw;
    }
}

std::string Engine::diagnostics() const {
    std::lock_guard lock(state_->slot);
    const auto& s=*state_;
    std::ostringstream out;
    out << R"({"payload_sha256":")" << s.model.digest << R"(","device":)" << s.options.device
        << R"(,"arena_bytes":)" << arena_bytes() << R"(,"parity_probes":)" << s.probes
        << R"(,"candidate_selected":)" << std::boolalpha << s.selected
        << R"(,"pairs":)" << s.times.pairs << R"(,"wins":)" << s.times.wins
        << R"(,"base_median_ns":)" << s.times.base_median_ns
        << R"(,"base_p95_ns":)" << s.times.base_p95_ns
        << R"(,"candidate_median_ns":)" << s.times.candidate_median_ns
        << R"(,"candidate_p95_ns":)" << s.times.candidate_p95_ns
        << R"(,"backend":)" << s.backend->diagnostics() << "}";
    return out.str();
}
} // namespace axon::inference
