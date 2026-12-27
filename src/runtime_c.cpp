#include "c_alias.hpp"
#include <axon/runtime.hpp>

#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "runtime_handle.hpp"

extern "C" const char* axon_runtime_math_build_id() noexcept {
    return AXON_MATH_BUILD_ID;
}

static int32_t create(const axon_runtime_base_options* o, const axon_runtime_options* ext,
                      axon_runtime** out, bool numeric_only = false) noexcept try {
    if (!out) return AXON_BAD_ABI;
    *out = nullptr;
    if (std::string_view(axon_math_build_id()) != AXON_MATH_BUILD_ID) return AXON_BAD_ABI;
    axon::RuntimeOptions options;
    options.numeric_only = numeric_only;
    if (o) {
        if (reinterpret_cast<uintptr_t>(o) % alignof(axon_runtime_base_options) ||
            o->struct_size != sizeof(*o) || o->abi_version != 1) return AXON_BAD_ABI;
        if (o->backend > 2 || o->profile > 3 || o->shape_count > axon::max_shapes ||
            (o->shape_count && !o->shapes)) return AXON_BAD_LAYOUT;
        if (o->calibration_budget_bytes > SIZE_MAX) return AXON_OVERFLOW;
        options.profile = static_cast<axon::Profile>(o->profile);
        options.backend = static_cast<axon::Parallel>(o->backend);
        options.max_threads = o->max_threads;
        options.calibration_budget_bytes = o->calibration_budget_bytes;
        if (o->shape_count) options.shapes.assign(o->shapes, o->shapes + o->shape_count);
        if (o->cache_directory) options.cache_directory = o->cache_directory;
    }
    if (ext) {
        if (ext->managed > 1 || ext->cache_only > 1 || ext->tune_kernels > 1 ||
            (!ext->managed && ext->managed_budget_bytes)) return AXON_BAD_LAYOUT;
        if (ext->managed_budget_bytes > SIZE_MAX) return AXON_OVERFLOW;
        if (ext->managed)
            options.managed_budget = std::make_shared<axon::memory::MemoryBudget>(ext->managed_budget_bytes);
        options.expected_calls = ext->expected_calls;
        options.prepare_budget_us = ext->prepare_budget_us;
        options.cache_only = ext->cache_only;
        options.tune_kernels = ext->tune_kernels;
    }
    *out = new axon_runtime(std::move(options));
    return AXON_OK;
} catch (const std::invalid_argument&) { return AXON_BAD_LAYOUT; }
  catch (...) { return AXON_INTERNAL; }

extern "C" {
int32_t axon_runtime_create_v1(const axon_runtime_base_options* o, axon_runtime** out) noexcept {
    return create(o, nullptr, out);
}

static int32_t create_extended(const axon_runtime_options* o, axon_runtime** out,
                         bool numeric_only) noexcept {
    if (!out) return AXON_BAD_ABI;
    *out = nullptr;
    if (!o || reinterpret_cast<uintptr_t>(o) % alignof(axon_runtime_options) ||
        o->struct_size != sizeof(*o) || o->abi_version != 2) return AXON_BAD_ABI;
    return create(&o->base, o, out, numeric_only);
}

int32_t axon_runtime_create_v2(const axon_runtime_options* o, axon_runtime** out) noexcept {
    return create_extended(o, out, false);
}

int32_t axon_runtime_create_numeric_v2(const axon_runtime_options* o, axon_runtime** out) noexcept {
    return create_extended(o, out, true);
}

// NULL selects the runtime defaults, retaining the original extended
// entry points' strict requirement for an explicit options structure.
int32_t axon_runtime_create(const axon_runtime_options* o, axon_runtime** out) noexcept {
    return o ? create_extended(o, out, false) : create(nullptr, nullptr, out);
}

int32_t axon_runtime_create_numeric(const axon_runtime_options* o, axon_runtime** out) noexcept {
    return o ? create_extended(o, out, true) : create(nullptr, nullptr, out, true);
}

int32_t axon_runtime_budget(const axon_runtime* rt, axon_budget_stats* out) noexcept try {
    if (!rt || !out || reinterpret_cast<uintptr_t>(out) % alignof(axon_budget_stats) ||
        out->struct_size != sizeof(*out) || out->abi_version != 2) return AXON_BAD_ABI;
    const auto s = rt->runtime.budget_stats();
    if (!s) return AXON_BAD_LAYOUT;
    *out = {sizeof(*out), 2, s->limit_bytes, s->reserved_bytes, s->peak_bytes,
            s->failures, s->last_shortfall_bytes};
    return AXON_OK;
} catch (...) { return AXON_INTERNAL; }

void axon_runtime_destroy(axon_runtime* rt) noexcept { delete rt; }

const char* axon_runtime_path(const axon_runtime* rt, const axon_shape* shape,
                                 uint32_t* threads) noexcept try {
    if (!rt || !shape || !threads) return nullptr;
    const auto entry = rt->runtime.selection(*shape);
    *threads = entry.threads;
    return axon::math::path(entry.kernel, shape->col_stride_bytes);
} catch (...) { return nullptr; }

int32_t axon_runtime_fill(const axon_runtime* rt, const axon_i64_view* input,
    const int64_t* seed, uint64_t seed_count, int64_t* output, uint64_t output_count) noexcept try {
    if (!rt) return AXON_BAD_ABI;
    return rt->runtime.fill_forward(input, seed, seed_count, output, output_count);
} catch (...) { return AXON_INTERNAL; }

int32_t axon_runtime_fill_batch(const axon_runtime* rt, const axon_math_job* jobs,
                                    uint64_t count) noexcept try {
    if (!rt || !jobs || reinterpret_cast<uintptr_t>(jobs) % alignof(axon_math_job))
        return AXON_BAD_ABI;
    if (count > PTRDIFF_MAX / sizeof(*jobs) ||
        count * sizeof(*jobs) > UINTPTR_MAX - reinterpret_cast<uintptr_t>(jobs)) return AXON_OVERFLOW;
    return rt->runtime.fill_forward_batch({jobs, static_cast<std::size_t>(count)});
} catch (...) { return AXON_INTERNAL; }
} // extern "C"

struct axon_numeric_plan_v1 {
    axon::NumericPlan plan;
};

static int32_t create_numeric(const axon_runtime* runtime, const axon_numeric_options* o,
    axon::NumericAlignment alignment, axon_numeric_plan** out) noexcept try {
    if (!out) return AXON_BAD_ABI;
    *out = nullptr;
    if (!runtime || !o || reinterpret_cast<uintptr_t>(o) % alignof(axon_numeric_options) ||
        o->struct_size != sizeof(*o) || o->abi_version != 1) return AXON_BAD_ABI;
    *out = new axon_numeric_plan{runtime->runtime.prepare_numeric(*o, alignment)};
    return AXON_OK;
} catch (const axon::NumericError& error) { return error.status; }
  catch (const std::invalid_argument&) { return AXON_BAD_LAYOUT; }
  catch (const std::bad_alloc&) { return AXON_POOL_EXHAUSTED; }
  catch (...) { return AXON_INTERNAL; }

extern "C" int32_t axon_numeric_create(const axon_runtime* runtime,
    const axon_numeric_options* o, axon_numeric_plan** out) noexcept {
    return create_numeric(runtime, o, {}, out);
}

extern "C" int32_t axon_numeric_create_with_layout(const axon_runtime* runtime,
    const axon_numeric_options* o, const axon_numeric_layout* layout,
    axon_numeric_plan** out) noexcept {
    if (!out) return AXON_BAD_ABI;
    *out = nullptr;
    if (!layout || reinterpret_cast<uintptr_t>(layout) % alignof(axon_numeric_layout) ||
        layout->struct_size != sizeof(*layout) || layout->abi_version != 2) return AXON_BAD_ABI;
    return create_numeric(runtime, o, {layout->a_mod64, layout->b_mod64, layout->out_mod64}, out);
}

extern "C" void axon_numeric_destroy(axon_numeric_plan* plan) noexcept { delete plan; }

extern "C" int32_t axon_numeric_execute(const axon_numeric_plan* plan,
    const void* a, uint64_t ac, const void* b, uint64_t bc, void* out, uint64_t oc) noexcept {
    return plan ? plan->plan.execute(a, ac, b, bc, out, oc) : AXON_BAD_ABI;
}

extern "C" const char* axon_numeric_diagnostics(const axon_numeric_plan* plan) noexcept {
    return plan ? plan->plan.diagnostics().c_str() : nullptr;
}

// Lease records are allocated once with the pool. A live record owns a
// reference to its storage, so releasing the last external handle is safe.
struct BufferState;
struct axon_buffer_lease_v2 {
    std::shared_ptr<BufferState> owner;
    std::optional<axon::memory::Buffer> buffer;
    axon_buffer_lease* next{};
};
struct BufferState {
    using Lease = axon_buffer_lease;
    std::mutex mutex;
    axon::memory::Pool pool;
    std::vector<Lease, axon::memory::BudgetAllocator<Lease>> leases;
    Lease* free{};
    std::size_t requested;
    BufferState(std::size_t bytes, std::size_t slots, const std::shared_ptr<axon::memory::MemoryBudget>& budget)
        : pool({{(bytes + 63) / 64 * 64, slots, slots}}, budget),
          leases(slots, axon::memory::BudgetAllocator<Lease>{budget}), requested(bytes) {
        for (auto& lease : leases) {
            lease.next = free;
            free = &lease;
        }
    }
};
struct axon_buffer_pool_v2 { std::shared_ptr<BufferState> state; };

extern "C" int32_t axon_buffer_pool_create(const axon_runtime* rt, uint64_t bytes,
    uint64_t slots, axon_buffer_pool** out) noexcept try {
    if (!out) return AXON_BAD_ABI;
    *out = nullptr;
    if (!rt) return AXON_BAD_ABI;
    if (!bytes || !slots) return AXON_BAD_LAYOUT;
    if (bytes > PTRDIFF_MAX - 63 || slots > PTRDIFF_MAX / sizeof(axon_buffer_lease) ||
        slots > PTRDIFF_MAX / ((bytes + 63) / 64 * 64)) return AXON_OVERFLOW;
    auto budget = rt->runtime.managed_budget();
    *out = new axon_buffer_pool{std::allocate_shared<BufferState>(
        axon::memory::BudgetAllocator<BufferState>{budget}, bytes, slots, budget)};
    return AXON_OK;
} catch (const std::bad_alloc&) { return AXON_POOL_EXHAUSTED; }
  catch (...) { return AXON_INTERNAL; }

extern "C" void axon_buffer_pool_destroy(axon_buffer_pool* pool) noexcept { delete pool; }

extern "C" int32_t axon_buffer_acquire(axon_buffer_pool* pool, uint64_t bytes,
    axon_buffer_lease** out, void** data) noexcept try {
    if (!out || !data) return AXON_BAD_ABI;
    *out = nullptr;
    *data = nullptr;
    if (!pool) return AXON_BAD_ABI;
    auto& state = *pool->state;
    if (!bytes || bytes > state.requested) return AXON_BAD_LAYOUT;
    std::lock_guard lock(state.mutex);
    auto* record = state.free;
    if (!record) return AXON_POOL_EXHAUSTED;
    auto buffer = state.pool.try_acquire(bytes);
    if (!buffer) return AXON_INTERNAL;
    record->buffer.emplace(std::move(*buffer));
    record->owner = pool->state;
    state.free = record->next;
    *data = record->buffer->bytes().data();
    *out = record;
    return AXON_OK;
} catch (...) { return AXON_INTERNAL; }

extern "C" void axon_buffer_release(axon_buffer_lease* record) noexcept {
    if (!record) return;
    auto state = std::move(record->owner);
    std::lock_guard lock(state->mutex);
    record->buffer.reset();
    record->next = state->free;
    state->free = record;
}

AXON_C_ALIAS(axon_numeric_create_v2, axon_numeric_create_with_layout);
AXON_C_ALIAS(axon_numeric_create_v1, axon_numeric_create);
AXON_C_ALIAS(axon_numeric_destroy_v1, axon_numeric_destroy);
AXON_C_ALIAS(axon_numeric_execute_v1, axon_numeric_execute);
AXON_C_ALIAS(axon_runtime_budget_v2, axon_runtime_budget);
AXON_C_ALIAS(axon_buffer_pool_create_v2, axon_buffer_pool_create);
AXON_C_ALIAS(axon_buffer_pool_destroy_v2, axon_buffer_pool_destroy);
AXON_C_ALIAS(axon_buffer_acquire_v2, axon_buffer_acquire);
AXON_C_ALIAS(axon_buffer_release_v2, axon_buffer_release);
AXON_C_ALIAS(axon_runtime_destroy_v1, axon_runtime_destroy);
AXON_C_ALIAS(axon_runtime_fill_v1, axon_runtime_fill);
AXON_C_ALIAS(axon_runtime_fill_batch_v1, axon_runtime_fill_batch);
AXON_C_ALIAS(axon_runtime_math_build_id_v1, axon_runtime_math_build_id);
AXON_C_ALIAS(axon_runtime_path_v1, axon_runtime_path);
AXON_C_ALIAS(axon_numeric_diagnostics_v1, axon_numeric_diagnostics);
