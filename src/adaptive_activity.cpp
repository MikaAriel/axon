#include <axon/adaptive_activity.hpp>

#ifdef AXON_HAS_CUPTI_ACTIVITY
#include <cupti_activity.h>
#include <cupti_version.h>
#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <thread>
#endif

namespace axon::adaptive::activity {
#ifdef AXON_HAS_CUPTI_ACTIVITY
namespace {
// Resolve the official SDK only in the explicitly approved process. Keep
// callbacks, storage and DSO alive until process exit. Never call cuptiFinalize
// or detach/reconfigure an external profiler on the user's behalf.
struct Api {
    decltype(&cuptiGetVersion) version{};
    decltype(&cuptiActivityEnable) enable{};
    decltype(&cuptiActivityDisable) disable{};
    decltype(&cuptiActivityRegisterCallbacks) callbacks{};
    decltype(&cuptiActivityGetNextRecord) next{};
    decltype(&cuptiActivityGetNumDroppedRecords) dropped{};
    decltype(&cuptiActivityFlushAll) flush{};
    decltype(&cuptiActivityPushExternalCorrelationId) push{};
    decltype(&cuptiActivityPopExternalCorrelationId) pop{};

    bool load() noexcept {
        constexpr auto soname = CUDA_VERSION >= 13000 ? "libcupti.so.13" : "libcupti.so.12";
        void* lib = dlopen(soname, RTLD_NOW | RTLD_LOCAL);
        if (!lib) return false;
        auto find = [lib]<class F>(F& fn, const char* name) {
            fn = reinterpret_cast<F>(dlsym(lib, name));
            return fn != nullptr;
        };
        return find(version,"cuptiGetVersion") && find(enable,"cuptiActivityEnable") &&
               find(disable,"cuptiActivityDisable") && find(callbacks,"cuptiActivityRegisterCallbacks") &&
               find(next,"cuptiActivityGetNextRecord") && find(dropped,"cuptiActivityGetNumDroppedRecords") &&
               find(flush,"cuptiActivityFlushAll") && find(push,"cuptiActivityPushExternalCorrelationId") &&
               find(pop,"cuptiActivityPopExternalCorrelationId");
    }
};

constexpr std::array kinds{CUPTI_ACTIVITY_KIND_RUNTIME, CUPTI_ACTIVITY_KIND_DRIVER,
                           CUPTI_ACTIVITY_KIND_MEMCPY, CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
                           CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION};
struct Block {
    alignas(64) std::uint8_t bytes[128 * 1024];
    std::atomic_flag used{};
};
struct Storage {
    Api api;
    std::array<Block, 4> pool{};
    std::array<Record, capacity> items{};
    std::atomic<std::size_t> written{}, vendor_dropped{}, refused{}, invalid{}, errors{}, writers{};
    std::atomic<bool> accepting{};
    std::atomic<Status> state{Status::inactive};
    std::uint32_t version{};
    std::size_t enabled{};
};
constinit Storage capture;

void CUPTIAPI request(std::uint8_t** ptr, std::size_t* bytes, std::size_t* limit) noexcept {
    *ptr = nullptr;
    *bytes = *limit = 0;
    if (!capture.accepting.load()) return;
    for (auto& b : capture.pool) {
        if (b.used.test_and_set()) continue;
        *ptr = b.bytes;
        *bytes = sizeof(b.bytes);
        return;
    }
    ++capture.refused;
}

void append(const CUpti_Activity* raw) noexcept {
    Record r{};
    switch (raw->kind) {
        case CUPTI_ACTIVITY_KIND_RUNTIME:
        case CUPTI_ACTIVITY_KIND_DRIVER: {
            const auto& a = *reinterpret_cast<const CUpti_ActivityAPI*>(raw);
            r.kind = raw->kind == CUPTI_ACTIVITY_KIND_DRIVER ? Kind::driver : Kind::runtime;
            r.correlation = a.correlationId;
            r.callback = a.cbid;
            r.begin_ns = a.start;
            r.end_ns = a.end;
            break;
        }
        case CUPTI_ACTIVITY_KIND_MEMCPY: {
            const auto& a = *reinterpret_cast<const AXON_ACTIVITY_COPY*>(raw);
            r.kind = Kind::copy;
            r.correlation = a.correlationId;
            r.runtime_correlation = a.runtimeCorrelationId;
            r.begin_ns = a.start;
            r.end_ns = a.end;
            r.device = a.deviceId;
            r.stream = a.streamId;
            r.direction = a.copyKind;
            r.bytes = a.bytes;
            break;
        }
        case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: {
            const auto& a = *reinterpret_cast<const AXON_ACTIVITY_KERNEL*>(raw);
            r.kind = Kind::kernel;
            r.correlation = a.correlationId;
            r.begin_ns = a.start;
            r.end_ns = a.end;
            r.device = a.deviceId;
            r.stream = a.streamId;
            break;
        }
        case CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION: {
            const auto& a = *reinterpret_cast<const CUpti_ActivityExternalCorrelation*>(raw);
            if (a.externalKind != CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0) return;
            r.kind = Kind::external;
            r.operation = a.externalId;
            r.correlation = a.correlationId;
            break;
        }
        default: return;
    }
    if (r.kind != Kind::external && (!r.begin_ns || r.end_ns < r.begin_ns)) {
        ++capture.invalid;
        return;
    }
    const auto index = capture.written.fetch_add(1);
    if (index < capacity) capture.items[index] = r;
}

void count_drops(CUcontext context, std::uint32_t stream) noexcept {
    std::size_t n{};
    if (capture.api.dropped(context, stream, &n) == CUPTI_SUCCESS) capture.vendor_dropped += n;
    else ++capture.errors;
}

void CUPTIAPI complete(CUcontext context, std::uint32_t stream, std::uint8_t* buffer,
                       std::size_t size, std::size_t valid) noexcept {
    ++capture.writers;
    if (capture.accepting.load()) {
        if (valid > size) ++capture.errors;
        else if (valid) {
            CUpti_Activity* raw = nullptr;
            for (;;) {
                const auto rc = capture.api.next(buffer, valid, &raw);
                if (rc == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
                if (rc != CUPTI_SUCCESS || !raw) { ++capture.errors; break; }
                append(raw);
            }
        }
        count_drops(context, stream);
    }
    for (auto& b : capture.pool)
        if (b.bytes == buffer) b.used.clear();
    --capture.writers;
}

void drain() noexcept {
    while (capture.enabled)
        if (capture.api.disable(kinds[--capture.enabled]) != CUPTI_SUCCESS) ++capture.errors;
    if (capture.api.flush(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED) != CUPTI_SUCCESS) ++capture.errors;
    capture.accepting.store(false);
    while (capture.writers.load()) std::this_thread::yield();
    count_drops(nullptr, 0);
}

Report snapshot(Status state) noexcept {
    const auto n = capture.written.load();
    return {state, CUPTI_API_VERSION, capture.version, std::min(n,capacity),
            n > capacity ? n-capacity : 0, capture.vendor_dropped.load(),
            capture.refused.load(), capture.invalid.load(), capture.errors.load()};
}
} // namespace

bool compiled() noexcept { return true; }

Status start(bool exclusive) noexcept {
    if (!exclusive) return Status::denied;
    Status expected = Status::inactive;
    if (!capture.state.compare_exchange_strong(expected,Status::busy)) return Status::busy;
    auto set = [](Status s) { capture.state.store(s); return s; };
    if (!capture.api.load() || capture.api.version(&capture.version) != CUPTI_SUCCESS)
        return set(Status::unavailable);
    if (capture.version != CUPTI_API_VERSION) return set(Status::mismatch);
    capture.accepting.store(true);
    if (capture.api.callbacks(request,complete) != CUPTI_SUCCESS) {
        capture.accepting.store(false);
        return set(Status::error);
    }
    for (auto k : kinds) {
        if (capture.api.enable(k) != CUPTI_SUCCESS) {
            ++capture.errors;
            drain();
            return set(Status::error);
        }
        ++capture.enabled;
    }
    return set(Status::active);
}

bool push(std::uint64_t operation) noexcept {
    if (!operation || capture.state.load() != Status::active) return false;
    if (capture.api.push(CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0,operation)==CUPTI_SUCCESS) return true;
    ++capture.errors;
    return false;
}

bool pop(std::uint64_t expected) noexcept {
    if (!expected || capture.state.load() != Status::active) return false;
    std::uint64_t actual{};
    if (capture.api.pop(CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0,&actual)==CUPTI_SUCCESS &&
        expected==actual) return true;
    ++capture.errors;
    return false;
}

Report stop() noexcept {
    Status s = Status::active;
    if (!capture.state.compare_exchange_strong(s,Status::busy)) {
        if (s==Status::busy || s==Status::inactive) return {.status=s,.sdk_version=CUPTI_API_VERSION};
        return snapshot(s);
    }
    drain();
    capture.state.store(Status::finished);
    return snapshot(Status::finished);
}

std::span<const Record> records() noexcept {
    if (capture.state.load()!=Status::finished) return {};
    return {capture.items.data(),std::min(capacity,capture.written.load())};
}
#else
bool compiled() noexcept { return false; }
Status start(bool exclusive) noexcept { return exclusive ? Status::unavailable : Status::denied; }
bool push(std::uint64_t) noexcept { return false; }
bool pop(std::uint64_t) noexcept { return false; }
Report stop() noexcept { return {}; }
std::span<const Record> records() noexcept { return {}; }
#endif
} // namespace axon::adaptive::activity
