#include <axon/memory/pool.hpp>
#include "reservation.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <cerrno>
#include <system_error>
#include <sys/mman.h>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <vector>

namespace axon::memory {
namespace detail {
struct Bin;

// A worker can exit while other threads retain a copy of its local pool.
// pthread IDs and TLS addresses may be reused, so assign a token just once
// per creating thread. Remote release never allocates or requests a token.
thread_local std::uint64_t thread_token = 0;
std::uint64_t local_token() {
    if (!thread_token) {
        static std::mutex lock;
        static std::uint64_t next = 0;
        std::lock_guard guard(lock);
        if (next == UINT64_MAX) throw std::overflow_error("pool owner token exhausted");
        thread_token = ++next;
    }
    return thread_token;
}

// Local slots retain a pin per lease because remote releases bypass the
// owner lock. Shared slots use one pin for the entire nonempty interval.
struct Block {
    std::shared_ptr<PoolState> owner;
    // A mutable lease already owns the single reference that freeze adopts.
    std::atomic<std::size_t> references{1};
    Bin* bin;
    Block* next;
    std::byte* data;
    std::size_t size;
};

struct FreeAligned {
    std::size_t mapped_bytes{};
    void operator()(std::byte* p) const noexcept {
        if (mapped_bytes) {
            ::munmap(p, mapped_bytes); // Also releases the mapping's lock.
            return;
        }
        ::operator delete(p, std::align_val_t{block_alignment});
    }
};

// Keep metadata separate from the aligned, contiguous payload. Relocating
// the vector of slabs does not move any live bytes or reference counters.
struct Slab {
    Reservation reservation;
    // Fixed from construction. The allocator request is exactly the charged
    // count times sizeof(Block), with no destructor cookie from new Block[].
    std::vector<Block> blocks;
    std::unique_ptr<std::byte, FreeAligned> data;
    Slab(std::size_t count, std::size_t bytes, const std::shared_ptr<MemoryBudget>& budget)
        : reservation(budget ? budget->reserve(bytes + count * sizeof(Block)) : Reservation{}),
          blocks(count),
          data(static_cast<std::byte*>(::operator new(bytes, std::align_val_t{block_alignment}))) {}
};

struct Bin {
    PoolState* pool;
    SizeClass spec;
    std::size_t allocated = 0;
    Block* head = nullptr;
    std::size_t available = 0; // Includes reclaimable free blocks in worker caches.
    std::vector<Slab, BudgetAllocator<Slab>> slabs;
    WorkerCache* caches{};

    Bin(PoolState* state, SizeClass s, const std::shared_ptr<MemoryBudget>& budget)
        : pool(state), spec(s), slabs(BudgetAllocator<Slab>{budget}) {
        if (s.initial) {
            add(s.initial, budget);
            // Touch the startup reservation here. Lazy growth is first
            // touched by try_acquire, outside the lock, like any reused slot.
            std::memset(slabs.front().data.get(), 0, s.initial * s.bytes);
        }
    }

    void add(std::size_t count, const std::shared_ptr<MemoryBudget>& budget) {
        // Both products are bounded by PTRDIFF_MAX in validate_pool.
        auto& slab = slabs.emplace_back(count, count * spec.bytes, budget);
        for (std::size_t i = 0; i < count; ++i) {
            auto& slot = slab.blocks[i];
            slot.data = slab.data.get() + i * spec.bytes;
            slot.bin = this;
            slot.next = head;
            head = &slot;
        }
        allocated += count;
        available += count;
    }
};

struct PoolState {
    std::mutex mutex;
    // Held exactly while a shared pool has outstanding blocks. Both
    // transitions occur under mutex, including all batch operations.
    std::shared_ptr<PoolState> pin;
    std::shared_ptr<MemoryBudget> budget;
    std::vector<Bin, BudgetAllocator<Bin>> bins;
    PoolStats stats;
    std::uint64_t creator = 0;  // zero means a shared pool
    Block* observed = nullptr;  // already accounted by a remote stats() call
    alignas(block_alignment) std::atomic<Block*> pending{nullptr};

    PoolState(std::span<const SizeClass> classes, const std::shared_ptr<MemoryBudget>& managed)
        : budget(managed), bins(BudgetAllocator<Bin>{managed}) {
        // No subsequent insertions. Block::bin addresses must remain stable.
        bins.reserve(classes.size());
        for (auto spec : classes) {
            bins.emplace_back(this, spec, budget);
            stats.limit_bytes += spec.bytes * spec.limit;
            stats.reserved_bytes += spec.bytes * spec.initial;
        }
    }

    Bin* find(std::size_t size) noexcept {
        if (!size) return nullptr;
        if (bins.size() == 1) return size <= bins.front().spec.bytes ? bins.data() : nullptr;
        auto bin = std::lower_bound(bins.begin(), bins.end(), size,
            [](const Bin& b, std::size_t n) { return b.spec.bytes < n; });
        return bin == bins.end() ? nullptr : &*bin;
    }

    // Worker caches index existing free blocks. All list mutations, including
    // reclaiming idle blocks from another worker, use the shared pool lock.
    static WorkerCache* current_cache(const Bin& bin) noexcept {
        for (auto* c = bin.caches; c; c = c->next_)
            if (c->creator_ == thread_token) return c;
        return nullptr;
    }
    void flush(WorkerCache& cache) noexcept {
        auto& bin = *cache.bin_;
        stats.cached_blocks -= cache.count_;
        cache.count_ = 0;
        while (cache.head_) {
            auto* p = cache.head_;
            cache.head_ = p->next;
            p->next = bin.head;
            bin.head = p;
        }
    }
    Block* take(Bin& bin, WorkerCache* cache) noexcept {
        --bin.available;
        if (cache && cache->head_) {
            ++stats.cache_hits;
            --stats.cached_blocks;
            --cache->count_;
            auto* p = cache->head_;
            cache->head_ = p->next;
            return p;
        }
        if (!bin.head) {
            // Capacity is shared. A parked worker must never force growth
            // or busy while a suitable free block exists in its cache.
            auto* c = bin.caches;
            while (!c->head_) c = c->next_;
            stats.cache_reclaims += c->count_;
            flush(*c);
        }
        auto* p = bin.head;
        bin.head = p->next;
        if (cache) {
            Block** tail = &cache->head_;
            while (bin.head && cache->count_ < cache->limit_) {
                *tail = bin.head;
                tail = &bin.head->next;
                bin.head = *tail;
                ++cache->count_;
                ++stats.cached_blocks;
            }
            *tail = nullptr;
        }
        return p;
    }

    // No slot is consumed until any necessary growth succeeds in one slab.
    std::expected<void, status> claim(Bin& bin, std::size_t count) noexcept {
        const auto grow = count > bin.available ? count - bin.available : 0;
        if (grow) {
            if (grow > bin.spec.limit - bin.allocated) {
                ++stats.misses;
                return std::unexpected(status::busy);
            }
            try {
                bin.add(grow, budget);
            } catch (const std::bad_alloc&) {
                ++stats.misses;
                return std::unexpected(status::internal);
            }
            stats.growths += grow;
            stats.reserved_bytes += grow * bin.spec.bytes;
        }
        stats.hits += count - grow;
        stats.in_use_bytes += count * bin.spec.bytes;
        stats.peak_bytes = std::max(stats.peak_bytes, stats.in_use_bytes);
        stats.in_use_blocks += count;
        return {};
    }

    void retire(const Block* slot) noexcept {
        stats.in_use_bytes -= slot->bin->spec.bytes;
        --stats.in_use_blocks;
    }
    static void push(Bin& bin, Block* slot) noexcept {
        ++bin.available;
        slot->next = bin.head;
        bin.head = slot;
    }
    void recycle(Block* slot) noexcept {
        retire(slot);
        auto& bin = *slot->bin;
        if (bin.caches) {
            if (auto* c = current_cache(bin)) {
                if (c->count_ == c->limit_) flush(*c);
                ++c->count_;
                ++stats.cached_blocks;
                ++bin.available;
                slot->next = c->head_;
                c->head_ = slot;
                return;
            }
        }
        push(bin, slot);
    }

    // Always publish immediately, even when returning a single slot. An
    // explicit batch is chained by its caller and only needs one atomic push.
    std::size_t publish(Block* first, Block* last) noexcept {
        auto* top = pending.load(std::memory_order_relaxed);
        for (std::size_t retries = 0;; ++retries) {
            last->next = top;
            if (pending.compare_exchange_weak(top, first, std::memory_order_release,
                                              std::memory_order_relaxed))
                return retries;
        }
    }

    // Under mutex. Off-thread stats readers can drain the atomic list, but
    // only the owner thread links the resulting blocks into a local bin.
    void collect() noexcept {
        if (pending.load(std::memory_order_acquire)) {
            auto* first = pending.exchange(nullptr, std::memory_order_acquire);
            auto* last = first;
            const auto before = stats.remote_returns;
            for (auto* p = first; p; p = p->next) {
                retire(p);
                if (p->size) ++stats.remote_returns;
                last = p;
            }
            if (stats.remote_returns != before) ++stats.return_batches;
            last->next = observed;
            observed = first;
        }
        if (!observed || creator != thread_token) return;
        // Reverse once so the latest release in each bin remains on top.
        Block* oldest = nullptr;
        while (observed) {
            auto* next = observed->next;
            observed->next = oldest;
            oldest = observed;
            observed = next;
        }
        while (oldest) {
            auto* next = oldest->next;
            push(*oldest->bin, oldest);
            oldest = next;
        }
    }
};

static void release_one(Block* slot) noexcept {
    auto* owner = slot->bin->pool;
    std::shared_ptr<PoolState> keep_alive;
    if (owner->creator) {
        keep_alive = std::move(slot->owner);
        if (owner->creator != thread_token) {
            owner->publish(slot, slot);
            return;
        }
        // Preserve LIFO order when a remote release is already pending.
        // A zero length is the local tag until the next explicit collection.
        if (owner->pending.load(std::memory_order_acquire)) {
            slot->size = 0;
            owner->publish(slot, slot);
            return;
        }
    }
    std::lock_guard guard(owner->mutex);
    if (owner->creator && owner->observed) owner->collect();
    owner->recycle(slot);
    // Drop the final pin only after unlocking, even if every Pool handle
    // has already been destroyed and this release destroys the mutex.
    if (!owner->creator && !owner->stats.in_use_blocks) keep_alive = std::move(owner->pin);
}

void BlockRef::retain() noexcept {
    block_->references.fetch_add(1, std::memory_order_relaxed);
}

Block* BlockRef::detach_last() noexcept {
    auto* block = std::exchange(block_, nullptr);
    if (block->references.fetch_sub(1, std::memory_order_acq_rel) != 1) return nullptr;
    // No observable owner remains. Reset before posting to any free list.
    block->references.store(1, std::memory_order_relaxed);
    return block;
}

void BlockRef::release() noexcept {
    if (auto* last = detach_last()) release_one(last);
}

std::span<std::byte> BlockRef::bytes() const noexcept {
    if (!block_) return {};
    return {block_->data, block_->size};
}

std::size_t BlockRef::capacity() const noexcept {
    return block_ ? block_->bin->spec.bytes : 0;
}
}  // namespace detail

void validate_pool(std::span<const SizeClass> classes) {
    if (classes.empty()) throw std::invalid_argument("empty frame pool");
    constexpr std::size_t max_size = std::numeric_limits<std::ptrdiff_t>::max();
    std::size_t previous = 0, budget = 0;
    for (auto spec : classes) {
        if (spec.bytes <= previous || spec.bytes % block_alignment ||
            !spec.limit || spec.initial > spec.limit)
            throw std::invalid_argument("invalid frame pool size class");
        if (spec.limit > (max_size - budget) / spec.bytes ||
            spec.limit > max_size / sizeof(detail::Block))
            throw std::invalid_argument("frame pool size overflow");
        previous = spec.bytes;
        budget += spec.bytes * spec.limit;
    }
}

// A mutable buffer cannot be copied. Only a published Frame needs the
// shared reference-count decrement, including when its final copy moves.
Buffer::~Buffer() { if (block_) detail::release_one(block_); }

Buffer& Buffer::operator=(Buffer&& other) noexcept {
    if (this != &other) {
        if (block_) detail::release_one(block_);
        block_ = std::exchange(other.block_, nullptr);
    }
    return *this;
}

std::span<std::byte> Buffer::bytes() & noexcept {
    if (!block_) return {};
    return {block_->data, block_->size};
}
std::size_t Buffer::capacity() const noexcept { return block_ ? block_->bin->spec.bytes : 0; }

void Pool::lock_pages() {
    std::lock_guard guard(state_->mutex);
    // Lock dedicated mappings only: munlock of a shared malloc page can
    // silently remove another owner's lock. Never relocate a live lease.
    if (state_->stats.in_use_blocks)
        throw std::logic_error("cannot lock a pool with live leases");
    for (const auto& bin : state_->bins)
        if (bin.spec.initial != bin.spec.limit)
            throw std::invalid_argument("locking requires a fixed pool");
    if (state_->bins.front().slabs.front().data.get_deleter().mapped_bytes) return;

    using Mapping = std::unique_ptr<std::byte, detail::FreeAligned>;
    // Charge both payloads until the original storage has been freed.
    auto temporary = state_->budget ? state_->budget->reserve(state_->stats.reserved_bytes)
                                    : Reservation{};
    std::vector<Mapping, BudgetAllocator<Mapping>> next{BudgetAllocator<Mapping>{state_->budget}};
    next.reserve(state_->bins.size());
    for (const auto& bin : state_->bins) {
        const auto bytes = bin.spec.bytes * bin.spec.initial;
        auto* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "pool mmap");
        next.emplace_back(static_cast<std::byte*>(p), detail::FreeAligned{bytes});
        std::memset(p, 0, bytes);
        if (::mlock(p, bytes)) throw std::system_error(errno, std::generic_category(), "pool mlock");
    }
    auto it = next.begin();
    for (auto& bin : state_->bins) {
        auto& slab = bin.slabs.front();
        slab.data = std::move(*it++);
        auto* p = slab.data.get();
        for (auto& block : slab.blocks) {
            block.data = p;
            p += bin.spec.bytes;
        }
    }
}

Pool::Pool(std::span<const SizeClass> classes, std::shared_ptr<MemoryBudget> budget) {
    validate_pool(classes);
    try {
        state_ = std::allocate_shared<detail::PoolState>(BudgetAllocator<detail::PoolState>{budget},
                                                         classes, budget);
    } catch (const std::bad_alloc&) {
        std::size_t bytes = 0;
        for (const auto& spec : classes) bytes += spec.initial * spec.bytes;
        throw detail::ReservationFailure("pool", bytes);
    }
}

Pool Pool::local(std::span<const SizeClass> classes, std::shared_ptr<MemoryBudget> budget) {
    Pool pool(classes, std::move(budget));
    pool.state_->creator = detail::local_token();
    return pool;
}

static void attach(detail::Block* block, const std::shared_ptr<detail::PoolState>& pool,
                   std::size_t size) noexcept {
    if (pool->creator) block->owner = pool;
    block->size = size;
}

// A caller must overwrite all size bytes before exposing the block to any user.
static std::expected<detail::Block*, status> claim_block(
    const std::shared_ptr<detail::PoolState>& pool, std::size_t size) {
    if (!pool || (pool->creator && pool->creator != detail::thread_token))
        return std::unexpected(status::invalid);
    auto* bin = pool->find(size);
    if (!bin) return std::unexpected(status::invalid);
    detail::Block* block;
    {
        std::lock_guard guard(pool->mutex);
        // A shared free-list hit needs no growth or cache reclamation.
        if (!pool->creator && !bin->caches && bin->head) {
            block = bin->head;
            bin->head = block->next;
            --bin->available;
            auto& stats = pool->stats;
            if (!stats.in_use_blocks++) pool->pin = pool;
            ++stats.hits;
            stats.in_use_bytes += bin->spec.bytes;
            stats.peak_bytes = std::max(stats.peak_bytes, stats.in_use_bytes);
        } else {
            if (pool->creator) pool->collect();
            if (auto r = pool->claim(*bin, 1); !r) return std::unexpected(r.error());
            if (!pool->creator && !pool->pin) pool->pin = pool;
            block = pool->take(*bin, bin->caches ? pool->current_cache(*bin) : nullptr);
        }
    }
    attach(block, pool, size);
    return block;
}

std::expected<Buffer, status> Pool::try_acquire(std::size_t size) const {
    auto block = claim_block(state_, size);
    if (!block) return std::unexpected(block.error());
    std::memset((*block)->data, 0, size);
    return Buffer(*block);
}

std::expected<bulk::Frame, status> Pool::copy_body(bulk::Bytes prefix, bulk::Bytes body) const {
    if (prefix.size() > SIZE_MAX - body.size()) return std::unexpected(status::invalid);
    auto block = claim_block(state_, prefix.size() + body.size());
    if (!block) return std::unexpected(block.error());
    Buffer buffer(*block);
    const auto out = buffer.bytes();
    // Live leases cannot overlap a free block. Reject a stale input view into
    // the same block before writing either range, even for a partial overlap.
    const auto overlaps = [&](bulk::Bytes src) {
        const auto dst = reinterpret_cast<std::uintptr_t>(out.data());
        const auto addr = reinterpret_cast<std::uintptr_t>(src.data());
        return !src.empty() && (addr >= dst ? addr - dst < buffer.capacity() : dst - addr < src.size());
    };
    if (overlaps(prefix) || overlaps(body)) return std::unexpected(status::invalid);
    if (!prefix.empty()) std::memcpy(out.data(), prefix.data(), prefix.size());
    if (!body.empty()) std::memcpy(out.data() + prefix.size(), body.data(), body.size());
    return std::move(buffer).freeze();
}

std::expected<void, status> Pool::try_acquire_batch(
    std::size_t size, std::span<std::optional<Buffer>> slots) const {
    if (!state_ || slots.empty() || (state_->creator && state_->creator != detail::thread_token))
        return std::unexpected(status::invalid);
    auto* bin = state_->find(size);
    if (!bin || std::ranges::any_of(slots, [](const auto& b) { return b.has_value(); }))
        return std::unexpected(status::invalid);
    {
        std::lock_guard guard(state_->mutex);
        if (state_->creator) state_->collect();
        if (auto r = state_->claim(*bin, slots.size()); !r) return r;
        if (!state_->creator && !state_->pin) state_->pin = state_;
        auto* cache = state_->current_cache(*bin);
        for (auto& slot : slots) slot.emplace(Buffer(state_->take(*bin, cache)));
    }
    for (auto& slot : slots) {
        attach(slot->block_, state_, size);
        std::memset(slot->block_->data, 0, size);
    }
    return {};
}

std::expected<void, status> Pool::release_batch(std::span<std::optional<Buffer>> slots) const {
    if (!state_ || slots.empty()) return std::unexpected(status::invalid);
    for (auto& slot : slots)
        if (!slot || !slot->block_ || slot->block_->bin->pool != state_.get())
            return std::unexpected(status::invalid);
    auto detach = [](std::optional<Buffer>& slot) {
        auto* p = std::exchange(slot->block_, nullptr);
        slot.reset();
        p->owner.reset(); // This Pool handle keeps every block alive.
        return p;
    };
    if (state_->creator && state_->creator != detail::thread_token) {
        auto* last = detach(slots.front());
        auto* first = last;
        for (auto& slot : slots.subspan(1)) {
            auto* p = detach(slot);
            p->next = first;
            first = p;
        }
        state_->publish(first, last);
    } else {
        std::lock_guard guard(state_->mutex);
        if (state_->creator) state_->collect();
        for (auto& slot : slots) state_->recycle(detach(slot));
        if (!state_->stats.in_use_blocks) state_->pin.reset();
    }
    return {};
}

std::expected<FrameReturnStats, status> Pool::release_frames(
    std::span<bulk::Frame> frames, std::size_t batch_size) const {
    if (!state_ || frames.empty() || !batch_size || batch_size > max_frame_batch)
        return std::unexpected(status::invalid);
    for (const auto& frame : frames) {
        const auto* block = frame.pooled_.block_;
        if (!block || block->bin->pool != state_.get()) return std::unexpected(status::invalid);
    }
    FrameReturnStats stats;
    const bool remote = state_->creator && state_->creator != detail::thread_token;
    while (!frames.empty()) {
        const auto group = frames.first(std::min(frames.size(), batch_size));
        frames = frames.subspan(group.size());
        if (!remote) {
            std::lock_guard guard(state_->mutex);
            if (state_->creator) state_->collect();
            for (auto& frame : group) {
                if (auto* block = frame.pooled_.detach_last()) {
                    ++stats.final_releases;
                    block->owner.reset();
                    state_->recycle(block);
                }
            }
            if (!state_->stats.in_use_blocks) state_->pin.reset();
            continue;
        }
        detail::Block *first = nullptr, *last = nullptr;
        std::size_t bytes = 0;
        for (auto& frame : group) {
            auto* block = frame.pooled_.detach_last();
            if (!block) continue;
            ++stats.final_releases;
            bytes += block->bin->spec.bytes;
            block->owner.reset();  // This Pool handle pins every detached block.
            if (!last) last = block;
            block->next = first;
            first = block;
        }
        if (first) {
            stats.peak_batch_bytes = std::max(stats.peak_batch_bytes, bytes);
            ++stats.publishes;
            stats.cas_retries += state_->publish(first, last);
            // The owner can reissue all published blocks immediately.
        }
    }
    return stats;
}

WorkerCache::WorkerCache(const Pool& pool, std::size_t size, std::size_t capacity)
    : state_(pool.state_), bin_(state_ ? state_->find(size) : nullptr), limit_(capacity),
      creator_(detail::local_token()) {
    if (!bin_ || state_->creator || limit_ > bin_->spec.limit)
        throw std::invalid_argument("worker cache requires a shared pool class and bounded capacity");
    if (!limit_) return;
    std::lock_guard guard(state_->mutex);
    if (state_->current_cache(*bin_))
        throw std::invalid_argument("worker already has a cache for this class");
    next_ = bin_->caches;
    bin_->caches = this;
}
void WorkerCache::flush() {
    std::lock_guard guard(state_->mutex);
    state_->flush(*this);
}
WorkerCache::~WorkerCache() {
    if (!limit_) return;
    std::lock_guard guard(state_->mutex);
    state_->flush(*this);
    auto** link = &bin_->caches;
    while (*link != this) link = &(*link)->next_;
    *link = next_;
}

std::expected<bulk::Frame, status> Pool::try_frame(
    std::size_t size, const bulk::Producer& fill) const {
    if (!fill) return std::unexpected(status::invalid);
    auto buffer = try_acquire(size);
    if (!buffer) return std::unexpected(buffer.error());
    fill(buffer->bytes());
    return std::move(*buffer).freeze();
}

PoolStats Pool::stats() const {
    if (!state_) return {};
    std::lock_guard guard(state_->mutex);
    if (state_->creator) state_->collect();
    return state_->stats;
}
}  // namespace axon::memory
