#pragma once

#include "thread.hpp"
#include "../core.hpp"
#include "../memory/budget.hpp"

#include <semaphore.h>

#include <atomic>
#include <climits>
#include <cstdint>
#include <limits>

namespace axon::task {

struct SlotOptions {
    std::size_t slots = 2;
    std::optional<int> worker_cpu{};
    RealtimeOptions realtime{.spsc = true};
    std::shared_ptr<memory::MemoryBudget> budget{};
};

struct SlotTicket {
    std::uint64_t owner, generation;
    std::uint32_t index;
    bool operator==(const SlotTicket&) const = default;
};

template<class T>
struct SlotCompletion {
    SlotTicket ticket;
    result<T> outcome;
    std::uint64_t queue_ns, service_ns;
    bool late;
};

namespace detail {
// Distinguish worker instances and producer threads even after address or
// pthread ID reuse. IDs are created during construction, never on submission.
inline thread_local std::uint64_t slot_producer{};
inline std::uint64_t next_slot_id() {
    static std::atomic<std::uint64_t> next{};
    auto id = next.load(std::memory_order_relaxed);
    do {
        if (id == UINT64_MAX) throw std::overflow_error("slot worker IDs exhausted");
    } while (!next.compare_exchange_weak(id, id + 1, std::memory_order_relaxed));
    return id + 1;
}

template<class T>
class SlotPages {
    memory::Reservation charge_;
    std::size_t count_, bytes_;
    T* data_;

public:
    SlotPages(std::size_t count, const std::shared_ptr<memory::MemoryBudget>& budget, bool lock)
        : count_(count) {
        const auto size = ::sysconf(_SC_PAGESIZE);
        if (size <= 0) throw std::runtime_error("unknown page size");
        const auto page = static_cast<std::size_t>(size);
        if (page % alignof(T) || !count || count >= SEM_VALUE_MAX ||
            count > (PTRDIFF_MAX - page + 1) / sizeof(T))
            throw std::invalid_argument("invalid slot storage size or alignment");
        bytes_ = ((count * sizeof(T) + page - 1) / page) * page;
        if (budget) charge_ = budget->reserve(bytes_);
        void* p = ::mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc{};
        if (lock && ::mlock(p, bytes_)) {
            const int error = errno;
            ::munmap(p, bytes_);
            throw std::system_error(error, std::generic_category(), "slot worker mlock");
        }
        // Include padding pages even when a descriptor has a sparse initializer.
        for (std::size_t i = 0; i < bytes_; i += page) static_cast<volatile char*>(p)[i] = 0;
        data_ = static_cast<T*>(p);
        try { std::uninitialized_value_construct_n(data_, count); }
        catch (...) {
            ::munmap(data_, bytes_);
            throw;
        }
    }
    SlotPages(const SlotPages&) = delete;
    SlotPages& operator=(const SlotPages&) = delete;
    ~SlotPages() {
        std::destroy_n(data_, count_);
        ::munmap(data_, bytes_);
    }
    T& operator[](std::uint32_t index) noexcept { return data_[index]; }
    std::size_t bytes() const noexcept { return bytes_; }
};
} // namespace detail

// Single producer, single worker. A bidirectional SPSC ring shares the same
// indices in both directions. No second index buffer is needed because the
// worker returns completions in order. Full slots remain owned until try_take.
// Pass a small value or an index into preallocated, externally owned buffers.
// The callback must finish ALL uses (including device accesses) before return.
template<class Input, class Output>
class SlotWorker {
    static_assert(std::is_trivially_copyable_v<Input> && std::is_trivially_copyable_v<Output>);
    static_assert(std::is_nothrow_copy_assignable_v<Input> &&
                  std::is_nothrow_copy_constructible_v<Output> &&
                  std::is_nothrow_copy_assignable_v<Output>);
    enum class Phase : unsigned { free, queued, cancelled, running, complete };
    static_assert(std::atomic<Phase>::is_always_lock_free);
    struct alignas(64) Control {
        std::atomic<Phase> phase{Phase::free};
        std::uint64_t generation{};
        context ctx{};
        clock::time_point submitted{};
        std::uint64_t queue_ns{}, service_ns{};
        bool late{};
    };
    struct Payload {
        Input input{};
        result<Output> outcome{};
    };
    const std::uint64_t id_ = detail::next_slot_id();
    const std::uint64_t producer_ = detail::slot_producer ? detail::slot_producer
                                                         : (detail::slot_producer = id_);
    const std::size_t count_;
    detail::SlotPages<Control> controls_;
    detail::SlotPages<Payload> payloads_;
    std::uint32_t write_{}, read_{};
    std::atomic<bool> closed_{};
    sem_t jobs_{};
    std::jthread thread_;

    std::uint32_t advance(std::uint32_t i) const noexcept { return i + 1 == count_ ? 0 : i + 1; }
    bool producer() const noexcept { return producer_ == detail::slot_producer; }
    static auto reject(status s) noexcept { return std::unexpected(failure{s, delivery::not_sent}); }
    void shutdown() noexcept {
        if (!closed_.exchange(true, std::memory_order_release)) ::sem_post(&jobs_);
    }
    template<class F>
    void run(F& callback) noexcept {
        std::uint32_t pos = 0;
        for (;;) {
            while (::sem_wait(&jobs_) != 0) {
                if (errno != EINTR) std::terminate();
            }
            auto& c = controls_[pos];
            auto& p = payloads_[pos];
            auto expected = Phase::queued;
            const bool started = c.phase.compare_exchange_strong(expected, Phase::running,
                                                                std::memory_order_acquire);
            // The extra shutdown token follows all accepted work.
            if (!started && expected != Phase::cancelled) return;
            const auto start = clock::now();
            if (!started || c.ctx.stop.stop_requested()) p.outcome = reject(status::cancelled);
            else if (start >= c.ctx.deadline) p.outcome = reject(status::expired);
            else {
                try {
                    p.outcome = std::invoke(callback, std::as_const(c.ctx), std::as_const(p.input),
                                            SlotTicket{id_, c.generation, pos});
                } catch (...) {
                    p.outcome = std::unexpected(failure{status::internal, delivery::uncertain});
                }
            }
            const auto end = clock::now();
            using namespace std::chrono;
            c.queue_ns = duration_cast<nanoseconds>(start - c.submitted).count();
            c.service_ns = duration_cast<nanoseconds>(end - start).count();
            c.late = started && start < c.ctx.deadline && end >= c.ctx.deadline;
            c.ctx = {}; // Release any stop state on the service thread.
            c.phase.store(Phase::complete, std::memory_order_release);
            pos = advance(pos);
        }
    }

public:
    template<class F>
    SlotWorker(SlotOptions options, F&& callback)
        : count_(options.slots),
          controls_(count_, options.budget, options.realtime.lock_queue),
          payloads_(count_, options.budget, options.realtime.lock_pools) {
        options.realtime.spsc = true;
        if (::sem_init(&jobs_, 0, 0))
            throw std::system_error(errno, std::generic_category(), "slot worker semaphore");
        try {
            thread_ = start_thread([this, call = std::forward<F>(callback)]() mutable {
                run(call);
            }, options.worker_cpu, options.realtime);
        } catch (...) {
            ::sem_destroy(&jobs_);
            throw;
        }
    }
    SlotWorker(const SlotWorker&) = delete;
    SlotWorker& operator=(const SlotWorker&) = delete;
    // Stop and drain outside a deadline. Destruction must not race a producer
    // operation or be initiated by the callback.
    ~SlotWorker() {
        shutdown();
        thread_.join();
        ::sem_destroy(&jobs_);
    }
    [[nodiscard]] std::size_t reserved_bytes() const noexcept {
        return controls_.bytes() + payloads_.bytes();
    }
    [[nodiscard]] result<SlotTicket> try_submit(const context& ctx, const Input& input) noexcept {
        if (!producer()) return reject(status::invalid);
        if (closed_.load(std::memory_order_acquire)) return reject(status::closed);
        if (ctx.stop.stop_requested()) return reject(status::cancelled);
        const auto now = clock::now();
        if (now >= ctx.deadline) return reject(status::expired);
        auto& c = controls_[write_];
        if (c.phase.load(std::memory_order_acquire) != Phase::free) return reject(status::busy);
        if (c.generation == UINT64_MAX) return reject(status::unavailable);
        const SlotTicket ticket{id_, ++c.generation, write_};
        c.ctx = ctx;
        c.submitted = now;
        payloads_[write_].input = input;
        c.phase.store(Phase::queued, std::memory_order_release);
        write_ = advance(write_);
        // At most count_ pending jobs plus one close token, below SEM_VALUE_MAX.
        ::sem_post(&jobs_);
        return ticket;
    }
    // Cancellation only wins before dispatch. In either case the caller
    // must consume the completion before reusing associated storage.
    [[nodiscard]] result<void> cancel(SlotTicket ticket) noexcept {
        if (!producer() || ticket.owner != id_ || ticket.index >= count_) return reject(status::invalid);
        auto& c = controls_[ticket.index];
        if (c.generation != ticket.generation) return reject(status::invalid);
        auto expected = Phase::queued;
        if (c.phase.compare_exchange_strong(expected, Phase::cancelled, std::memory_order_acq_rel)
            || expected == Phase::cancelled) return {};
        if (expected == Phase::free) return reject(status::invalid);
        return std::unexpected(failure{status::busy, delivery::uncertain});
    }
    [[nodiscard]] std::expected<SlotCompletion<Output>, status> try_take() noexcept {
        if (!producer()) return std::unexpected(status::invalid);
        auto& c = controls_[read_];
        const auto state = c.phase.load(std::memory_order_acquire);
        if (state != Phase::complete) {
            if (state == Phase::free && closed_.load(std::memory_order_acquire))
                return std::unexpected(status::closed);
            return std::unexpected(status::busy);
        }
        SlotCompletion<Output> value{{id_, c.generation, read_}, payloads_[read_].outcome,
                                      c.queue_ns, c.service_ns, c.late};
        c.phase.store(Phase::free, std::memory_order_release);
        read_ = advance(read_);
        return value;
    }
    [[nodiscard]] std::expected<void, status> close() noexcept {
        if (!producer()) return std::unexpected(status::invalid);
        shutdown();
        return {};
    }
};

} // namespace axon::task
