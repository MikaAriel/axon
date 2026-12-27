#include "c_alias.hpp"
#include "runtime_handle.hpp"
#include <axon/array.hpp>
#include <axon/abi/operators.h>
#include <axon/task/graph.hpp>
#include <atomic>
#include <cstdio>
#include <vector>

struct axon_arrays_v1 { axon::ArrayContext value; };
struct axon_array_v1 { axon::Array value; };
struct axon_array_operators_v1 { axon::OperatorChain value; };
struct axon_array_plan_v1 { axon::ArrayPlan value; };
struct axon_array_graph_v1 {
    using Inputs = std::vector<axon::Array, axon::memory::BudgetAllocator<axon::Array>>;
    axon::task::ArrayGraphPlan value;
    Inputs inputs;
    const std::size_t input_count;
    std::atomic_flag active{};
    axon_array_graph_v1(const axon::ArrayContext& context, std::span<const axon::task::ArrayNode> nodes,
                        Inputs examples, const axon::Array& output, bool bulk)
        : value(context, nodes, examples, output, 1, bulk), inputs(std::move(examples)),
          input_count(inputs.size()) {
        inputs.clear(); // Keep capacity only, never hold borrowed arrays between calls.
    }
};

namespace {
thread_local int code;
thread_local char message[512];
thread_local std::string report;
void failed(int status, const char* what) noexcept {
    code=status;
    std::snprintf(message,sizeof(message),"%s",what);
}
void check(bool valid) {
    if (!valid) throw axon::NumericError(AXON_BAD_ABI,"invalid array ABI argument");
}
axon::ArrayOptions array_options(const axon_array_config& c) {
    check(c.struct_size==sizeof(c) && c.abi_version==1 && c.copy_never<=1 &&
          c.chunk_bytes<=SIZE_MAX && (c.device_bytes==UINT64_MAX || c.device_bytes<=SIZE_MAX) &&
          (c.pinned_bytes==UINT64_MAX || c.pinned_bytes<=SIZE_MAX));
    return {c.device,bool(c.copy_never),c.latency_sms,std::size_t(c.pinned_bytes),
            std::size_t(c.device_bytes),std::size_t(c.chunk_bytes)};
}
void append_inputs(axon_array_graph::Inputs& values, const axon_array* const* inputs, std::size_t n) {
    for (std::size_t i=0;i<n;++i) {
        check(inputs[i]);
        values.push_back(inputs[i]->value);
    }
}
template<class F> auto call(F f) noexcept -> decltype(f()) {
    code=0;
    message[0]=0;
    try { return f(); }
    catch (const axon::NumericError& e) { failed(e.status,e.what()); }
    catch (const std::bad_alloc&) { failed(9,"array memory budget or allocation exhausted"); }
    catch (const std::invalid_argument& e) { failed(AXON_BAD_LAYOUT,e.what()); }
    catch (const std::exception& e) { failed(AXON_INTERNAL,e.what()); }
    catch (...) { failed(AXON_INTERNAL,"array operation failed"); }
    return {};
}
}
extern "C" {
const char* axon_array_error() { return message; }
int32_t axon_array_status() { return code; }
axon_arrays* axon_arrays_create(const axon_runtime* rt, const axon_array_config* c) {
    return call([&] {
        check(rt && c);
        return new axon_arrays{rt->runtime.arrays(array_options(*c))};
    });
}
axon_arrays* axon_arrays_create_ex(const axon_runtime* rt, const axon_array_config_ex* c) {
    return call([&] {
        check(rt && c && c->struct_size==sizeof(*c) && c->abi_version==1 &&
              c->mapped_io<=1 && c->graph_mode<=AXON_ARRAY_GRAPH_REPLAY);
        auto o = array_options(c->base);
        o.latency_polls = c->latency_polls;
        o.bulk_polls = c->bulk_polls;
        o.chunks_per_wait = c->chunks_per_wait;
        o.mapped_io = bool(c->mapped_io);
        o.graph_mode = static_cast<axon::ArrayGraphMode>(c->graph_mode);
        return new axon_arrays{rt->runtime.arrays(o)};
    });
}
void axon_arrays_destroy(axon_arrays* p) { delete p; }
uintptr_t axon_array_stream(axon_arrays* p,int32_t device,uint32_t bulk) {
    return call([&] { check(p && bulk<=1); return p->value.stream(device,bulk); });
}
const char* axon_arrays_diagnostics(const axon_arrays* p) {
    return call([&] { check(p); report=p->value.diagnostics(); return report.c_str(); });
}
axon_array* axon_array_borrow(axon_arrays* p,const axon_array_desc* d) {
    return call([&] { check(p && d); return new axon_array{p->value.borrow(*d)}; });
}
axon_array* axon_array_empty(axon_arrays* p,const axon_array_desc* d,uint32_t pin) {
    return call([&] { check(p && d && pin<=1); return new axon_array{p->value.empty(*d,pin)}; });
}
axon_array* axon_array_constant(axon_arrays* p,const axon_array* a) {
    return call([&] { check(p && a); return new axon_array{p->value.constant(a->value)}; });
}
int32_t axon_array_describe(const axon_array* a,axon_array_desc* d) {
    call([&] { check(a && d); *d=a->value.descriptor(); return true; });
    return code;
}
uint32_t axon_array_host_ready(const axon_array* p) {
    return p && !p->value.try_host_view().empty();
}
uint64_t axon_array_generation(const axon_array* p) {
    return p ? p->value.generation() : 0;
}
axon_array* axon_array_rows(const axon_array* p,uint64_t first,uint64_t n) {
    return call([&] {
        check(p && first<=SIZE_MAX && n<=SIZE_MAX);
        return new axon_array{p->value.rows(first,n)};
    });
}
int32_t axon_array_copy(axon_arrays* p,const axon_array* a,axon_array* b) {
    call([&] { check(p && a && b); p->value.copy(a->value,b->value); return true; });
    return code;
}
int32_t axon_array_operator(axon_arrays* p, uint32_t op, const axon_array* a,
                               const axon_array* b, const axon_array* c, axon_array* out,
                               uint32_t batches, double eps, double scale) {
    call([&] {
        check(p && a && out);
        const axon::Array empty;
        p->value.cuda_operator(op,a->value,b ? b->value : empty,c ? c->value : empty,
                               out->value,batches,eps,scale);
        return true;
    });
    return code;
}
axon_array_operators* axon_array_operators_prepare(axon_arrays* p,
        const axon_operator_node* nodes, uint64_t count, const axon_array* const* inputs,
        uint64_t n, axon_array* out, uint32_t replay) {
    return call([&] {
        check(p && nodes && count && inputs && n && out && replay<=1 &&
              count<=PTRDIFF_MAX/sizeof(*nodes) && n<=PTRDIFF_MAX/sizeof(axon::Array));
        axon_array_graph::Inputs arrays{axon::memory::BudgetAllocator<axon::Array>{p->value.managed_budget()}};
        arrays.reserve(n);
        append_inputs(arrays,inputs,n);
        return new axon_array_operators{
            p->value.prepare_operators({nodes,std::size_t(count)},arrays,out->value,replay!=0)};
    });
}
int32_t axon_array_operators_execute(axon_array_operators* p) {
    call([&] { check(p); p->value.execute(); return true; });
    return code;
}
const char* axon_array_operators_diagnostics(const axon_array_operators* p) {
    return call([&] { check(p); report=p->value.diagnostics(); return report.c_str(); });
}
void axon_array_operators_destroy(axon_array_operators* p) { delete p; }
void axon_array_destroy(axon_array* p) { delete p; }
axon_array_plan* axon_array_prepare(axon_arrays* p,const axon_numeric_options* options,
        const axon_array* a,const axon_array* b,const axon_array* y,uint32_t bulk) {
    return call([&] {
        check(p && options && options->struct_size==sizeof(*options) && options->abi_version==1 &&
              a && y && bulk<=1);
        return new axon_array_plan{p->value.prepare(*options,a->value,b ? b->value : axon::Array{},y->value,bulk)};
    });
}
axon_array_plan* axon_array_prepare_tuned(axon_arrays* p,const axon_numeric_options* o,
        const axon_array* a,const axon_array* b,const axon_array* y,
        uint32_t bulk,int32_t ordinal,uint32_t rounds,uint32_t force) {
    return call([&] {
        check(p && o && o->struct_size==sizeof(*o) && o->abi_version==1 && a && y && bulk<=1 && force<=1);
        return new axon_array_plan{p->value.prepare_tuned(*o,a->value,b ? b->value : axon::Array{},
                                                           y->value,bulk,ordinal,rounds,force)};
    });
}
int32_t axon_array_execute(axon_array_plan* p,const axon_array* a,
                               const axon_array* b,axon_array* y) {
    call([&] {
        check(p && a && y);
        p->value.execute(a->value,b ? b->value : axon::Array{},y->value);
        return true;
    });
    return code;
}
const char* axon_array_diagnostics(const axon_array_plan* p) {
    return call([&] { check(p); report=p->value.diagnostics(); return report.c_str(); });
}
void axon_array_plan_destroy(axon_array_plan* p) { delete p; }
axon_array_graph* axon_array_graph_prepare(axon_arrays* p,
        const axon_array_graph_node* nodes, uint64_t count, const axon_array* const* inputs,
        uint64_t n, const axon_array* out, uint32_t bulk) {
    return call([&] {
        check(p && nodes && count && inputs && n && out && bulk<=1 &&
              count<=PTRDIFF_MAX/sizeof(*nodes) && n<=PTRDIFF_MAX/sizeof(axon::Array));
        using namespace axon::task;
        auto budget = p->value.managed_budget();
        std::vector<ArrayNode,axon::memory::BudgetAllocator<ArrayNode>> steps{
            axon::memory::BudgetAllocator<ArrayNode>{budget}};
        steps.reserve(count);
        for (std::size_t i=0;i<count;++i) {
            const auto& node = nodes[i];
            const auto& o = node.options;
            check(o.struct_size==sizeof(o) && o.abi_version==1 && o.slots<=1);
            auto ref = [&](uint64_t index) {
                if (index<n) return GraphValue::input(index);
                if (index-n>=i) throw std::invalid_argument("invalid array graph operand");
                return GraphValue::node(index-n);
            };
            steps.push_back({o, ref(node.a), node.b==UINT64_MAX ? GraphValue{} : ref(node.b)});
        }
        axon_array_graph::Inputs examples{axon::memory::BudgetAllocator<axon::Array>{budget}};
        examples.reserve(n);
        append_inputs(examples,inputs,n);
        return new axon_array_graph(p->value,steps,std::move(examples),out->value,bulk);
    });
}
int32_t axon_array_graph_execute(axon_array_graph* p, const axon_array* const* inputs,
                                uint64_t n, axon_array* out) {
    call([&] {
        check(p && inputs && out);
        if (p->active.test_and_set(std::memory_order_acquire))
            throw axon::NumericError(AXON_NUMERIC_BUSY,"array graph busy");
        struct Release {
            axon_array_graph* graph;
            ~Release() {
                graph->inputs.clear();
                graph->active.clear(std::memory_order_release);
            }
        } release{p};
        check(n==p->input_count);
        append_inputs(p->inputs,inputs,n);
        if (const int status=p->value.try_execute(p->inputs,out->value))
            throw axon::NumericError(status,"array graph execution failed");
        return true;
    });
    return code;
}
const char* axon_array_graph_diagnostics(const axon_array_graph* p) {
    return call([&] { check(p); report=p->value.diagnostics(); return report.c_str(); });
}
void axon_array_graph_destroy(axon_array_graph* p) { delete p; }
int32_t axon_array_tune(axon_arrays* p,const axon_numeric_options* o,
        const axon_array* a,const axon_array* b,const axon_array* y,
        uint32_t bulk,int32_t ordinal,uint32_t rounds) {
    call([&] {
        check(p && o && o->struct_size==sizeof(*o) && o->abi_version==1 && a && y && bulk<=1);
        p->value.tune(*o,a->value,b ? b->value : axon::Array{},y->value,bulk,ordinal,rounds);
        return true;
    });
    return code;
}
}

AXON_C_ALIAS(axon_array_status_v1, axon_array_status);
AXON_C_ALIAS(axon_array_host_ready_v1, axon_array_host_ready);
AXON_C_ALIAS(axon_array_generation_v1, axon_array_generation);
AXON_C_ALIAS(axon_array_rows_v1, axon_array_rows);
AXON_C_ALIAS(axon_arrays_create_v1, axon_arrays_create);
AXON_C_ALIAS(axon_arrays_create_ex_v1, axon_arrays_create_ex);
AXON_C_ALIAS(axon_array_graph_prepare_v1, axon_array_graph_prepare);
AXON_C_ALIAS(axon_array_graph_execute_v1, axon_array_graph_execute);
AXON_C_ALIAS(axon_array_graph_diagnostics_v1, axon_array_graph_diagnostics);
AXON_C_ALIAS(axon_array_graph_destroy_v1, axon_array_graph_destroy);
AXON_C_ALIAS(axon_arrays_destroy_v1, axon_arrays_destroy);
AXON_C_ALIAS(axon_array_stream_v1, axon_array_stream);
AXON_C_ALIAS(axon_array_borrow_v1, axon_array_borrow);
AXON_C_ALIAS(axon_array_empty_v1, axon_array_empty);
AXON_C_ALIAS(axon_array_constant_v1, axon_array_constant);
AXON_C_ALIAS(axon_array_describe_v1, axon_array_describe);
AXON_C_ALIAS(axon_array_copy_v1, axon_array_copy);
AXON_C_ALIAS(axon_array_destroy_v1, axon_array_destroy);
AXON_C_ALIAS(axon_array_prepare_v1, axon_array_prepare);
AXON_C_ALIAS(axon_array_prepare_tuned_v1, axon_array_prepare_tuned);
AXON_C_ALIAS(axon_array_execute_v1, axon_array_execute);
AXON_C_ALIAS(axon_array_tune_v1, axon_array_tune);
AXON_C_ALIAS(axon_array_plan_destroy_v1, axon_array_plan_destroy);
AXON_C_ALIAS(axon_array_error_v1, axon_array_error);
AXON_C_ALIAS(axon_arrays_diagnostics_v1, axon_arrays_diagnostics);
AXON_C_ALIAS(axon_array_diagnostics_v1, axon_array_diagnostics);

AXON_C_ALIAS(axon_array_operator_v1, axon_array_operator);
AXON_C_ALIAS(axon_array_operators_prepare_v1, axon_array_operators_prepare);
AXON_C_ALIAS(axon_array_operators_execute_v1, axon_array_operators_execute);
AXON_C_ALIAS(axon_array_operators_diagnostics_v1, axon_array_operators_diagnostics);
AXON_C_ALIAS(axon_array_operators_destroy_v1, axon_array_operators_destroy);
