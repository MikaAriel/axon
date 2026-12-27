/* Compile as C11 or C++23. Keep these consumers on the installed public
 * headers, so both new and previously compiled applications can link. */
#include <axon/array.h>
#include <axon/memory.h>
#include <dlfcn.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; \
} } while (0)

int main(void) {
    /* Verify that foreign-function interfaces can resolve both spellings. */
    const char *const symbols[] = {
        "axon_runtime_create", "axon_runtime_create_v1", "axon_runtime_create_v2",
        "axon_runtime_destroy", "axon_runtime_destroy_v1", "axon_buffer_pool_create",
        "axon_numeric_create", "axon_numeric_create_with_layout", "axon_numeric_create_v2",
        "axon_math_matmul_path_f32", "axon_math_matmul_path_f32_v2",
        "axon_memory_seal", "axon_memory_seal_v1", "axon_arrays_create", "axon_arrays_create_v1"
    };
    for (size_t i = 0; i < sizeof(symbols) / sizeof(*symbols); ++i)
        CHECK(dlsym(RTLD_DEFAULT, symbols[i]) != NULL);
    CHECK(axon_memory_seal(NULL, 0, NULL, 0) == -EINVAL);
    CHECK(strcmp(axon_runtime_math_build_id(), axon_math_build_id_v1()) == 0);

    axon_runtime *rt = NULL;
    axon_runtime_options opts = AXON_RUNTIME_OPTIONS_INIT;
    opts.base.backend = 1;
    opts.base.calibration_budget_bytes = 0;
    opts.managed = 1;
    opts.managed_budget_bytes = 1u << 20;
    axon_runtime_options bad = opts;
    bad.base.struct_size = 0;
    CHECK(axon_runtime_create(&bad, &rt) == AXON_BAD_ABI && !rt);
    bad = opts;
    bad.abi_version = 0;
    CHECK(axon_runtime_create_numeric(&bad, &rt) == AXON_BAD_ABI && !rt);
    CHECK(axon_runtime_create(&opts, &rt) == AXON_OK && rt);
    axon_i64_view view = AXON_I64_VIEW_INIT;
    const int64_t data[] = { 7, -1 };
    int64_t out[2] = { 0, 0 };
    view.data = data;
    view.extent_bytes = sizeof(data);
    view.rows = 2;
    view.cols = 1;
    view.row_stride_bytes = view.col_stride_bytes = sizeof(int64_t);
    CHECK(axon_runtime_fill(rt, &view, NULL, 0, out, 2) == AXON_OK);
    CHECK(out[0] == 7 && out[1] == 7);

    axon_budget_stats stats = AXON_BUDGET_STATS_INIT;
    axon_buffer_pool *pool = NULL;
    axon_buffer_lease *lease = NULL;
    void *bytes = NULL;
    CHECK(axon_buffer_pool_create(rt, 128, 1, &pool) == AXON_OK);
    CHECK(axon_buffer_acquire(pool, 100, &lease, &bytes) == AXON_OK && bytes);
    CHECK(axon_runtime_budget(rt, &stats) == AXON_OK && stats.reserved_bytes >= 128);
    axon_runtime_destroy_v1(rt);
    axon_buffer_pool_destroy_v2(pool);
    CHECK(((unsigned char*)bytes)[99] == 0);
    axon_buffer_release(lease);

    /* The legacy entry point still enforces its old non-null contract. */
    CHECK(axon_runtime_create_v2(NULL, &rt) == AXON_BAD_ABI && !rt);
    CHECK(axon_runtime_create_numeric(NULL, &rt) == AXON_OK && rt);
    axon_numeric_options op = AXON_NUMERIC_OPTIONS_INIT;
    axon_numeric_layout layout = AXON_NUMERIC_LAYOUT_INIT;
    axon_numeric_plan *plan = NULL;
    op.op = AXON_NUMERIC_MATMUL;
    op.precision = 32;
    op.m = op.n = op.k = 2;
    op.provider = AXON_NUMERIC_AXON;
    float x[] = { 1, 2, 3, 4 }, y[4] = {0};
    const float expected[] = { 7, 10, 15, 22 };
    CHECK(axon_numeric_create_with_layout(rt, &op, &layout, &plan) == AXON_OK);
    CHECK(axon_numeric_execute(plan, x, 4, x, 4, y, 4) == AXON_OK);
    CHECK(memcmp(y, expected, sizeof(y)) == 0);
    axon_numeric_destroy_v1(plan);
    CHECK(axon_numeric_create(rt, &op, &plan) == AXON_OK);
    axon_numeric_destroy(plan);
    CHECK(strcmp(axon_math_matmul_path_f32(2, 2, 2, 2, 2, 0),
                 axon_math_matmul_packed_path_f32(2, 2, 2, 0)) == 0);

    axon_array_config config = AXON_ARRAY_CONFIG_INIT;
    config.device = -1;
    axon_arrays *arrays = axon_arrays_create(rt, &config);
    CHECK(arrays);
    axon_array_desc desc = { x, sizeof(x), 2, 2, 2, 32, 0, -1, 0 };
    axon_array *a = axon_array_borrow(arrays, &desc);
    CHECK(a && axon_array_host_ready(a));
    axon_array_destroy_v1(a);
    axon_arrays_destroy(arrays);
    axon_runtime_destroy(rt);

    /* An old client can hand its live handle to the current C API. */
    CHECK(axon_runtime_create_v1(&opts.base, &rt) == AXON_OK && rt);
    axon_runtime_destroy(rt);
    return 0;
}
