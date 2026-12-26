#include <axon/numeric.h>
#include <array>
#include <cstring>
#include <stdexcept>

static void check(bool ok) {
    if (!ok) throw std::runtime_error("C runtime check failed");
}
int main() {
    check(!std::strcmp(axon_math_build_id_v1(), axon_runtime_math_build_id_v1()));
    axon_runtime_options_v1 o{};
    axon_runtime_v1* rt = nullptr;
    check(axon_runtime_create_v1(&o, &rt) == AXON_BAD_ABI && !rt);
    o.struct_size = sizeof(o);
    o.abi_version = 1;
    o.backend = 1;
    o.shape_count = 1;
    check(axon_runtime_create_v1(&o, &rt) == AXON_BAD_LAYOUT && !rt);
    axon_shape_v1 s{2, 2, 80, 40, 1, 2};
    o.shapes = &s;
    o.calibration_budget_bytes = 4096;
    check(axon_runtime_create_v1(&o, &rt) == AXON_OK && rt);
    uint32_t threads{};
    const auto* path = axon_runtime_path_v1(rt, &s, &threads);
    check(path && (!std::strcmp(path, "strided") || !std::strcmp(path, "mask")) && threads == 1);
    s.rows = 0;
    check(!axon_runtime_path_v1(rt, &s, &threads));
    std::array<int64_t, 16> data{};
    data[5] = 7;
    data[10] = 3;
    int64_t seed[]{4, -1};
    std::array<int64_t, 4> a{}, b{}, expected{4, 7, 3, 7};
    axon_i64_view_v1 view{sizeof(view), 1, data.data(), sizeof(data), 2, 2, 80, 40};
    check(axon_runtime_fill_v1(rt, &view, seed, 2, a.data(), 4) == AXON_OK && a == expected);
    a.fill(-1);
    axon_math_job_v1 jobs[]{{view, seed, 2, a.data(), 4}, {view, seed, 2, b.data(), 4}};
    check(axon_runtime_fill_batch_v1(rt, jobs, UINT64_MAX) == AXON_OVERFLOW);
    check(axon_runtime_fill_batch_v1(rt, jobs, 2) == AXON_OK && a == expected && b == expected);
    check(axon_runtime_fill_batch_v1(nullptr, jobs, 2) == AXON_BAD_ABI);
    check(axon_runtime_fill_v1(rt, nullptr, nullptr, 0, nullptr, 0) == AXON_BAD_ABI);
    axon_numeric_plan_v1* plan = nullptr;
    axon_numeric_options_v1 shape{};
    check(axon_numeric_create_v1(rt, &shape, &plan) == AXON_BAD_ABI && !plan);
    shape.struct_size = sizeof(shape);
    shape.abi_version = shape.vendor_threads = 1;
    shape.op = AXON_NUMERIC_MATMUL;
    shape.precision = 32;
    shape.provider = AXON_NUMERIC_AXON;
    shape.m = shape.n = shape.k = 2;
    check(axon_numeric_create_v1(rt, &shape, &plan) == AXON_OK && plan);
    axon_runtime_destroy_v1(rt);
    std::array<float,4> x{1,2,3,4}, y{}, product{7,10,15,22};
    check(axon_numeric_execute_v1(plan,x.data(),4,x.data(),4,y.data(),4) == AXON_OK && y == product);
    check(std::strstr(axon_numeric_diagnostics_v1(plan), "explicit"));
    axon_numeric_destroy_v1(plan);
    axon_numeric_destroy_v1(nullptr);
    check(!axon_numeric_diagnostics_v1(nullptr));
    axon_runtime_destroy_v1(nullptr);

    axon_runtime_options_v2 ext{};
    check(axon_runtime_create_v2(&ext, &rt) == AXON_BAD_ABI && !rt);
    ext.struct_size = sizeof(ext);
    ext.abi_version = 2;
    ext.base = o;
    ext.base.shape_count = 0;
    ext.managed = 1;
    ext.managed_budget_bytes = 65536;
    ext.cache_only = 1;
    ext.tune_kernels = 2;
    check(axon_runtime_create_v2(&ext, &rt) == AXON_BAD_LAYOUT && !rt);
    ext.tune_kernels = 1;
    ext.base.shape_count = 1;
    check(axon_runtime_create_numeric_v2(&ext, &rt) == AXON_BAD_LAYOUT && !rt);
    ext.base.shape_count = 0;
    check(axon_runtime_create_numeric_v2(&ext, &rt) == AXON_OK && rt);
    check(axon_runtime_fill_v1(rt, &view, seed, 2, a.data(), 4) == AXON_OK && a == expected);
    axon_numeric_layout_v2 layout{sizeof(layout), 1, 0, 64, 4};
    check(axon_numeric_create_v2(rt, &shape, &layout, &plan) == AXON_BAD_ABI && !plan);
    layout.abi_version = 2;
    layout.out_mod64 = 3;
    check(axon_numeric_create_v2(rt, &shape, &layout, &plan) == AXON_BAD_LAYOUT && !plan);
    layout.out_mod64 = 4;
    check(axon_numeric_create_v2(rt, &shape, &layout, &plan) == AXON_OK && plan);
    axon_runtime_destroy_v1(rt);
    y.fill(0);
    check(axon_numeric_execute_v1(plan,x.data(),4,x.data(),4,y.data(),4) == AXON_OK && y == product);
    axon_numeric_destroy_v1(plan);
    check(axon_runtime_create_v2(&ext, &rt) == AXON_OK);
    axon_budget_stats_v2 stats{};
    check(axon_runtime_budget_v2(rt, &stats) == AXON_BAD_ABI);
    stats.struct_size = sizeof(stats);
    stats.abi_version = 2;
    axon_buffer_pool_v2* pool{};
    check(axon_buffer_pool_create_v2(rt, UINT64_MAX, 2, &pool) == AXON_OVERFLOW && !pool);
    check(axon_buffer_pool_create_v2(rt, 65, 1, &pool) == AXON_OK);
    check(axon_runtime_budget_v2(rt, &stats) == AXON_OK && stats.reserved_bytes >= 128);
    void *ptr{}, *second{};
    axon_buffer_lease_v2 *lease{}, *other{};
    check(axon_buffer_acquire_v2(pool, 66, &lease, &ptr) == AXON_BAD_LAYOUT);
    check(axon_buffer_acquire_v2(pool, 65, &lease, &ptr) == AXON_OK);
    check(axon_buffer_acquire_v2(pool, 1, &other, &second) == AXON_POOL_EXHAUSTED && !other && !second);
    auto* bytes = static_cast<unsigned char*>(ptr);
    check(bytes[0] == 0 && bytes[64] == 0);
    bytes[64] = 17;
    axon_runtime_destroy_v1(rt);
    axon_buffer_pool_destroy_v2(pool);
    check(bytes[64] == 17);
    axon_buffer_release_v2(lease);
}
