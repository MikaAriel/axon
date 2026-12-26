#include "runtime_handle.hpp"
#include <axon/array.hpp>
#include <cstdio>

struct axon_arrays_v1 { axon::ArrayContext value; };
struct axon_array_v1 { axon::Array value; };
struct axon_array_plan_v1 { axon::ArrayPlan value; };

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
const char* axon_array_error_v1() { return message; }
int32_t axon_array_status_v1() { return code; }
axon_arrays_v1* axon_arrays_create_v1(const axon_runtime_v1* rt, const axon_array_config_v1* c) {
    return call([&] {
        check(rt && c && c->struct_size==sizeof(*c) && c->abi_version==1 &&
              c->copy_never<=1 && c->chunk_bytes<=SIZE_MAX &&
              (c->device_bytes==UINT64_MAX || c->device_bytes<=SIZE_MAX) &&
              (c->pinned_bytes==UINT64_MAX || c->pinned_bytes<=SIZE_MAX));
        return new axon_arrays_v1{rt->runtime.arrays({c->device,bool(c->copy_never),c->latency_sms,
                std::size_t(c->pinned_bytes),std::size_t(c->device_bytes),std::size_t(c->chunk_bytes)})};
    });
}
void axon_arrays_destroy_v1(axon_arrays_v1* p) { delete p; }
uintptr_t axon_array_stream_v1(axon_arrays_v1* p,int32_t device,uint32_t bulk) {
    return call([&] { check(p && bulk<=1); return p->value.stream(device,bulk); });
}
const char* axon_arrays_diagnostics_v1(const axon_arrays_v1* p) {
    return call([&] { check(p); report=p->value.diagnostics(); return report.c_str(); });
}
axon_array_v1* axon_array_borrow_v1(axon_arrays_v1* p,const axon_array_desc_v1* d) {
    return call([&] { check(p && d); return new axon_array_v1{p->value.borrow(*d)}; });
}
axon_array_v1* axon_array_empty_v1(axon_arrays_v1* p,const axon_array_desc_v1* d,uint32_t pin) {
    return call([&] { check(p && d && pin<=1); return new axon_array_v1{p->value.empty(*d,pin)}; });
}
axon_array_v1* axon_array_constant_v1(axon_arrays_v1* p,const axon_array_v1* a) {
    return call([&] { check(p && a); return new axon_array_v1{p->value.constant(a->value)}; });
}
int32_t axon_array_describe_v1(const axon_array_v1* a,axon_array_desc_v1* d) {
    call([&] { check(a && d); *d=a->value.descriptor(); return true; });
    return code;
}
uint32_t axon_array_host_ready_v1(const axon_array_v1* p) {
    return p && !p->value.try_host_view().empty();
}
uint64_t axon_array_generation_v1(const axon_array_v1* p) {
    return p ? p->value.generation() : 0;
}
axon_array_v1* axon_array_rows_v1(const axon_array_v1* p,uint64_t first,uint64_t n) {
    return call([&] {
        check(p && first<=SIZE_MAX && n<=SIZE_MAX);
        return new axon_array_v1{p->value.rows(first,n)};
    });
}
int32_t axon_array_copy_v1(axon_arrays_v1* p,const axon_array_v1* a,axon_array_v1* b) {
    call([&] { check(p && a && b); p->value.copy(a->value,b->value); return true; });
    return code;
}
void axon_array_destroy_v1(axon_array_v1* p) { delete p; }
axon_array_plan_v1* axon_array_prepare_v1(axon_arrays_v1* p,const axon_numeric_options_v1* options,
        const axon_array_v1* a,const axon_array_v1* b,const axon_array_v1* y,uint32_t bulk) {
    return call([&] {
        check(p && options && options->struct_size==sizeof(*options) && options->abi_version==1 &&
              a && y && bulk<=1);
        return new axon_array_plan_v1{p->value.prepare(*options,a->value,b ? b->value : axon::Array{},y->value,bulk)};
    });
}
int32_t axon_array_execute_v1(axon_array_plan_v1* p,const axon_array_v1* a,
                               const axon_array_v1* b,axon_array_v1* y) {
    call([&] {
        check(p && a && y);
        p->value.execute(a->value,b ? b->value : axon::Array{},y->value);
        return true;
    });
    return code;
}
const char* axon_array_diagnostics_v1(const axon_array_plan_v1* p) {
    return call([&] { check(p); report=p->value.diagnostics(); return report.c_str(); });
}
void axon_array_plan_destroy_v1(axon_array_plan_v1* p) { delete p; }
int32_t axon_array_tune_v1(axon_arrays_v1* p,const axon_numeric_options_v1* o,
        const axon_array_v1* a,const axon_array_v1* b,const axon_array_v1* y,
        uint32_t bulk,int32_t ordinal,uint32_t rounds) {
    call([&] {
        check(p && o && o->struct_size==sizeof(*o) && o->abi_version==1 && a && y && bulk<=1);
        p->value.tune(*o,a->value,b ? b->value : axon::Array{},y->value,bulk,ordinal,rounds);
        return true;
    });
    return code;
}
}
