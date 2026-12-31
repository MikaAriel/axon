#include "inference_detail.hpp"
#include <axon/hardware.hpp>
#include <exception>
#include <semaphore>
#include <sstream>
#include <thread>
#include <utility>

namespace axon::inference::detail {

// Slice only the input and activations. Constants are never sliced. Every
// accepted operator commutes with that slice, including at a short last tile.
bool cpu_rows_supported(const Model& m) noexcept {
    auto constant=[&](std::uint64_t id) { return id>0 && id<=m.weights.size(); };
    for (std::size_t i=0;i<m.nodes.size();++i) {
        const auto& n=m.nodes[i];
        if (constant(n.a) || m.shapes[m.weights.size()+1+i].rows!=m.shapes[0].rows) return false;
        switch (n.op) {
        case AXON_OP_BATCH_MATMUL: case AXON_OP_BATCH_MATMUL_T:
            if (n.batches!=1 || !constant(n.b)) return false;
            break;
        case AXON_OP_ADD_BIAS:
            if (!constant(n.b)) return false;
            break;
        case AXON_OP_LAYER_NORM:
            if ((n.b!=UINT64_MAX && !constant(n.b)) || (n.c!=UINT64_MAX && !constant(n.c))) return false;
            break;
        case AXON_OP_ADD: case AXON_OP_MUL:
            if (constant(n.b)) return false;
            break;
        case AXON_OP_RELU: case AXON_OP_GELU: case AXON_OP_SILU: case AXON_OP_SIGMOID:
        case AXON_OP_TANH: case AXON_OP_SOFTPLUS: case AXON_OP_SLICE_COLS:
        case AXON_OP_SUM: case AXON_OP_MIN: case AXON_OP_MAX: case AXON_OP_MEAN: case AXON_OP_SOFTMAX:
            break;
        default: return false;
        }
    }
    return true;
}

namespace {
using Input=std::span<const float>;
using Output=std::span<float>;
using Index=std::size_t;

class Tiled final : public Backend {
    // The engine serializes run(). Each worker has one outstanding command at
    // most. The two semaphore handoffs publish the spans and then the results.
    struct Worker {
        std::binary_semaphore start{0}, done{0};
        bool stop{};
        std::exception_ptr error;
        std::thread thread;
        Worker(Tiled& owner, Index id) : thread([this,&owner,id] {
            for (;;) {
                start.acquire();
                if (stop) return;
                try { owner.execute(id); }
                catch (...) { error=std::current_exception(); }
                done.release();
            }
        }) {}
        ~Worker() {
            stop=true;
            start.release();
            thread.join();
        }
    };

    const Shape input, output;
    const Index rows;
    Index bytes{};
    Input x;
    Output y;
    std::vector<std::unique_ptr<Backend>> lanes;
    std::unique_ptr<Backend> tail;
    std::vector<std::unique_ptr<Worker>> workers;

    void execute(Index id) {
        const Index count=input.rows/rows;
        auto run_block=[&](Backend& plan,Index offset,Index size) {
            plan.run(x.subspan(offset*input.cols,size*input.cols),
                     y.subspan(offset*output.cols,size*output.cols));
        };
        for (Index tile=id;tile<count;tile+=lanes.size())
            run_block(*lanes[id],tile*rows,rows);
        if (tail && id==count%lanes.size()) run_block(*tail,count*rows,input.rows%rows);
    }

public:
    Tiled(const Model& m, Options o, const std::shared_ptr<CpuPacked>& cache)
        : input(m.shapes.front()), output(m.shapes.back()), rows(o.cpu_tile_rows) {
        if (o.cpu_threads>1 && o.cpu_threads>hardware::detect().worker_limit())
            throw std::invalid_argument("CPU thread count exceeds allowed workers");
        auto prepare=[&](Index block) {
            auto plan=make_cpu_block(m,o,block,cache);
            const auto charge=plan->arena_bytes();
            if (charge>o.arena_limit) throw std::length_error("aggregate CPU arena limit");
            o.arena_limit-=charge;
            bytes+=charge;
            return plan;
        };
        // Prepare serially. The first plan packs each constant RHS, then
        // every other plan binds the same read-only data for its lifetime.
        for (unsigned i=0;i<o.cpu_threads;++i) lanes.push_back(prepare(rows));
        if (input.rows%rows) tail=prepare(input.rows%rows);
        for (Index i=1;i<lanes.size();++i) workers.push_back(std::make_unique<Worker>(*this,i));
    }

    void run(Input a, Output b) override {
        x=a;
        y=b;
        for (auto& w:workers) w->start.release();
        std::exception_ptr failure;
        try { execute(0); }
        catch (...) { failure=std::current_exception(); }
        // Even after an error, never return borrowed buffers to the caller
        // until every lane has stopped accessing them.
        for (auto& w:workers) {
            w->done.acquire();
            auto error=std::exchange(w->error,nullptr);
            if (!failure) failure=error;
        }
        x={};
        y={};
        if (failure) std::rethrow_exception(failure);
    }

    Index arena_bytes() const override { return bytes; }
    std::string diagnostics() const override {
        std::ostringstream out;
        out << R"({"kind":"cpu_tiles","tile_rows":)" << rows << R"(,"threads":)" << lanes.size()
            << R"(,"tail_rows":)" << input.rows%rows
            << R"(,"plan":)" << lanes.front()->diagnostics() << '}';
        return out.str();
    }
};
} // namespace

std::unique_ptr<Backend> make_cpu(const Model& m,const Options& o) {
    // Ordinary transposes and the two panel orientations have independent
    // entries. Only the first lane allocating a panel spends arena bytes.
    auto cache=std::make_shared<CpuPacked>((m.weights.size()+1)*(o.cpu_panel ? 3 : 1));
    if (o.cpu_tile_rows) return std::make_unique<Tiled>(m,o,cache);
    return make_cpu_block(m,o,0,std::move(cache));
}
} // namespace axon::inference::detail
