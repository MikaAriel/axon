#include "numeric_calibration.hpp"
#include "numeric_workspace.hpp"

#if defined(__FAST_MATH__) || __FINITE_MATH_ONLY__ > 0
#error "Numeric calibration requires finite and nonfinite output checks"
#endif
#include "paired.hpp"
#include "runtime_detail.hpp"

#include <algorithm>
#include <bit>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <locale>
#include <numbers>
#include <ranges>
#include <sstream>
#include <tuple>
#include <span>

namespace axon::detail {
namespace {
using Shape = axon_numeric_options;
using Candidates = NumericCandidates;
using Clock = std::chrono::steady_clock;
constexpr unsigned base = AXON_NUMERIC_AXON;
constexpr auto challengers = std::views::iota(2u, numeric_slots);

bool faster(const benchmark::Samples& s, Profile profile) {
    return tuner::accept_parallel(s, profile);
}

void select(NumericCalibration& result, const Candidates& candidates, const RuntimeOptions& o) {
    const auto profile = o.profile;
    auto total = [&](unsigned i, std::uint64_t ns) {
        return o.expected_calls ? static_cast<long double>(ns) * o.expected_calls + candidates[i].prepare_ns :
                                  static_cast<long double>(ns);
    };
    auto rank = [&](unsigned i) {
        const auto& s = result.dispatch[i];
        return std::tuple{total(i, s.candidate_median_ns), s.candidate_p95_ns, candidates[i].extra_bytes};
    };
    for (unsigned i : challengers) {
        if (!candidates[i].run || !result.reasons[i].empty()) continue;
        if (!faster(result.compute[i], profile)) result.reasons[i] = "compute_threshold";
        else if (!faster(result.dispatch[i], profile)) result.reasons[i] = "dispatch_threshold";
        else if (o.expected_calls && total(i, result.dispatch[i].candidate_median_ns) >=
                 total(base, result.dispatch[i].base_median_ns)) result.reasons[i] = "preparation_cost";
        else {
            result.reasons[i] = "slower";
            if (result.selected == base || rank(i) < rank(result.selected)) result.selected = i;
        }
    }
    result.reasons[base] = "reference";
    result.reasons[result.selected] = "selected";
}

std::string cache_key(const RuntimeOptions& o, const RuntimePlan& p, const Shape& s,
                      const Candidates& candidates, NumericAlignment alignment) {
    if (o.cache_directory.empty()) return {};
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "AXON-numeric/4 " << cache::identity(o, p, true)
        << s.op << ' ' << s.precision << ' ' << s.kernel << ' ' << s.inplace << ' '
        << s.m << ' ' << s.n << ' ' << s.k << ' ' << s.lda << ' ' << s.ldb << ' '
        << s.vendor_threads << ' ' << s.slots << ' ' << bool(s.twiddles) << ' ' << std::fegetround()
        << ' ' << alignment.a << ' ' << alignment.b << ' ' << alignment.out;
    for (unsigned i = 0; i < candidates.size(); ++i) {
        const auto& c = candidates[i];
        if (!c.run) continue;
        if (i != base && c.fingerprint.empty()) return {};
        out << ' ' << i << '=' << cache::checksum(c.fingerprint) << ' ' << c.extra_bytes;
    }
    for (auto name : {"MKL_CBWR", "MKL_ENABLE_INSTRUCTIONS", "MKL_DYNAMIC", "OMP_DYNAMIC",
                      "OMP_THREAD_LIMIT", "OMP_PROC_BIND", "OMP_PLACES", "OMP_WAIT_POLICY",
                      "GOMP_SPINCOUNT"}) {
        if (const auto* value = std::getenv(name)) out << ' ' << name << '=' << cache::checksum(value);
    }
    out << '\n';
    return out.str();
}

std::string encode(const std::string& key, const NumericCalibration& result, const Candidates& candidates) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << key;
    for (unsigned i : challengers) {
        if (!candidates[i].run) continue;
        cache::write_sample(out, result.compute[i]);
        cache::write_sample(out, result.dispatch[i]);
    }
    const auto digest = cache::checksum(out.view());
    out << digest << '\n';
    return out.str();
}

// A smaller synthetic calibration budget can remove a live-packed
// challenger without changing the remaining kernels or their measurements.
// Save their already-verified comparisons under the exact reduced key while
// training, so a later cache-only preparation can replay without packing or
// new trials. Keep the full record for preparations that can afford packing.
void remember_scratch_free_kernels(const RuntimeOptions& o, const RuntimePlan& p, const Shape& s,
                                   const Candidates& candidates, const NumericCalibration& result,
                                   NumericAlignment alignment) {
    bool remove = false, retain = false;
    for (unsigned i = internal_kernel; i < candidates.size(); ++i) {
        if (!candidates[i].run) continue;
        if (candidates[i].extra_bytes) remove = true;
        else retain = true;
    }
    if (!remove || !retain) return;
    try {
        auto reduced = candidates;
        for (unsigned i = internal_kernel; i < reduced.size(); ++i)
            if (reduced[i].extra_bytes) reduced[i] = {};
        const auto key = cache_key(o, p, s, reduced, alignment);
        if (!key.empty()) cache::save(o, key, encode(key, result, reduced));
    } catch (const std::bad_alloc&) {
        // The optional index must not discard the successful full comparison.
    }
}

bool restore(const std::string& key, const RuntimeOptions& o, const Candidates& candidates,
             NumericCalibration& result) {
    const auto text = cache::load(o, key, 256 * numeric_slots);
    if (text.empty()) return false;
    NumericCalibration trial;
    std::istringstream in(text.substr(key.size()));
    in.imbue(std::locale::classic());
    for (unsigned i : challengers) {
        if (!candidates[i].run) continue;
        if (!cache::parse(in, trial.compute[i], true) ||
            !cache::parse(in, trial.dispatch[i], faster(trial.compute[i], o.profile))) return false;
    }
    if (encode(key, trial, candidates) != text) return false;
    result = std::move(trial);
    result.cache = CacheStatus::hit;
    return true;
}

// Small signed dyadic values make the products and sums exact through
// 2^18 terms even in float. A and B use different sequences and all row
// padding is populated to catch accidental packed addressing.
template<class T>
long double matrix_reference(const Shape& s, std::span<T> a, std::span<T> b,
                             std::span<T> expected) {
    std::uint32_t state = 17;
    auto next = [&] {
        state = 1664525u * state + 1013904223u;
        return (static_cast<int>(state >> 28) - 8) / T{8};
    };
    std::ranges::generate(a, next);
    std::ranges::generate(b, next);
    // These dyadic inputs have exact products and sums through 2^18 terms
    // in FP32. Accumulate contiguous B rows into the independent reference
    // without an additional transpose, packing buffer or vendor call.
    if (s.k <= (1ULL << (std::numeric_limits<T>::digits - 6))) {
        std::ranges::fill(expected, T{});
        for (std::size_t i = 0; i < s.m; ++i) {
            benchmark::detail::TrialWindow::check();
            auto* row = expected.data() + i * s.n;
            for (std::size_t k = 0; k < s.k; ++k) {
                const T left = a[i * s.lda + k];
                const auto* right = b.data() + k * s.ldb;
                for (std::size_t j = 0; j < s.n; ++j) row[j] += left * right[j];
            }
        }
        return 0;
    }
    for (std::size_t i = 0; i < s.m; ++i) {
        benchmark::detail::TrialWindow::check();
        for (std::size_t j = 0; j < s.n; ++j) {
            long double sum = 0;
            for (std::size_t k = 0; k < s.k; ++k)
                sum += static_cast<long double>(a[i * s.lda + k]) * b[k * s.ldb + j];
            expected[i * s.n + j] = static_cast<T>(sum);
        }
    }
    return std::numeric_limits<T>::epsilon() * s.k * std::bit_width(s.k);
}

// A few nonzero samples give an independent O(n) direct DFT for every
// output, including arbitrary complex frequencies in the half spectrum.
template<class T>
long double fft_reference(const Shape& s, std::span<T> a, std::span<T> expected) {
    const bool real_input = s.op == AXON_NUMERIC_RFFT;
    const bool real_output = s.op == AXON_NUMERIC_IRFFT;
    const bool inverse = real_output || s.op == AXON_NUMERIC_IFFT;
    const auto n = static_cast<std::size_t>(s.n);
    const auto inputs = real_output ? n / 2 + 1 : n;
    const auto outputs = real_input ? n / 2 + 1 : n;
    const auto scale = inverse ? 1.0L / n : 1.0L;
    std::ranges::fill(a, T{});
    // Distinct for all lengths, including n == 1 and n == 2.
    const std::size_t taps = std::min<std::size_t>(4, inputs);
    auto index = [=](std::size_t t) { return t * (inputs - 1) / std::max<std::size_t>(1, taps - 1); };
    for (std::size_t t = 0; t < taps; ++t) {
        const auto q = index(t);
        a[real_input ? q : 2 * q] = t % 2 ? T{-0.75} : T{0.5};
        if (!real_input && !(real_output && (q == 0 || q == n / 2)))
            a[2 * q + 1] = (t + 1) / T{8};
    }
    if (expected.empty()) return 0; // regenerate sparse input outside the timer
    for (std::size_t j = 0; j < outputs; ++j) {
        if (!(j % 256)) benchmark::detail::TrialWindow::check();
        long double re = 0, im = 0;
        for (std::size_t t = 0; t < taps; ++t) {
            const auto q = index(t);
            const auto angle = (inverse ? 2 : -2) * std::numbers::pi_v<long double> * ((j * q) % n) / n;
            const auto c = std::cos(angle), sn = std::sin(angle);
            const auto x = a[real_input ? q : 2 * q], y = real_input ? T{} : a[2 * q + 1];
            const auto mult = real_output && q && q != n / 2 ? 2 : 1;
            re += mult * (x * c - y * sn);
            im += x * sn + y * c;
        }
        expected[real_output ? j : 2 * j] = static_cast<T>(re * scale);
        if (!real_output) expected[2 * j + 1] = static_cast<T>(im * scale);
    }
    return std::numeric_limits<T>::epsilon() * 32 * std::bit_width(n) * scale;
}

template<class T>
std::uint64_t digest(std::span<T> values) {
    if (values.empty()) return 0;
    return cache::checksum({reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T)});
}

enum class Failure { incorrect, execution, input_changed };

template<class T>
bool measure(const Shape& s, const RuntimeOptions& options, const Candidates& candidates, NumericCalibration& result,
             NumericAlignment alignment) {
    const WorkspaceLayout layout(s, alignment);
    NumericStorage scratch(layout.scratch_bytes, options.managed_budget);
    auto* data = static_cast<T*>(scratch.data());
    std::span<T> a(data + layout.a_offset, layout.a), b(data + layout.b_offset, layout.b);
    std::span<T> out(data + layout.out_offset, layout.out), expected(out.data() + layout.out, layout.out);
    const auto profile = options.profile;
    result.peak_bytes = layout.bytes;
    const bool matrix = s.op == AXON_NUMERIC_MATMUL;
    auto initialize = [&] {
        return matrix ? matrix_reference(s, a, b, expected) : fft_reference(s, s.inplace ? out : a, expected);
    };
    const auto tolerance = initialize();
    const auto a_hash = digest(a), b_hash = digest(b);
    const auto batch = s.inplace ? 1 : std::clamp<std::size_t>(
        32768 / s.n / (matrix ? s.m : 1) / (matrix ? s.k : std::bit_width(s.n)), 1, 256);
    auto sample = [&](const NumericCandidate& candidate, bool validate, std::size_t count) {
        // A single large GEMM can already consume the remaining budget.
        // Check before starting the next sample, outside the timed region.
        benchmark::detail::TrialWindow::check();
        if (s.inplace) fft_reference(s, out, std::span<T>{});
        else std::ranges::fill(out, std::numeric_limits<T>::quiet_NaN());
        const T* input = s.inplace ? out.data() : a.data();
        const T* rhs = matrix ? b.data() : nullptr;
        const auto start = Clock::now();
        for (std::size_t i = 0; i < count; ++i)
            if (candidate.run(candidate.context, validate, input, rhs, out.data()) != AXON_OK)
                throw Failure::execution;
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
        for (std::size_t i = 0; i < out.size(); ++i)
            if (!std::isfinite(out[i]) || std::abs(expected[i] - out[i]) > tolerance)
                throw Failure::incorrect;
        return ns.count();
    };
    auto check_input = [&] {
        if (a_hash != digest(a) || b_hash != digest(b)) throw Failure::input_changed;
    };
    // Do not fall back to an AXON implementation that failed the independent check.
    auto reference = [&](bool validate, std::size_t count, bool initial = false) {
        try {
            const auto ns = sample(candidates[base], validate, count);
            if (initial) check_input();
            return ns;
        } catch (Failure) {
            throw NumericError(AXON_INTERNAL, "AXON numeric reference check failed");
        }
    };
    reference(true, 1, true);
    bool complete = true;
    for (unsigned i : challengers) {
        if (!candidates[i].run) continue;
        auto compare = [&](bool validate) {
            auto measured = benchmark::detail::compare(batch, [&](bool tuned, unsigned) {
                return tuned ? sample(candidates[i], validate, batch) : reference(validate, batch);
            });
            check_input();
            return measured;
        };
        try {
            sample(candidates[i], true, 1);
            check_input();
            result.compute[i] = compare(false);
            if (faster(result.compute[i], profile)) result.dispatch[i] = compare(true);
        } catch (Failure failure) {
            complete = false;
            result.reasons[i] = failure == Failure::incorrect ? "incorrect_result" :
                failure == Failure::input_changed ? "input_changed" : "execution_failed";
            // Isolate the next candidate from a misbehaving library.
            if (a_hash != digest(a) || b_hash != digest(b)) initialize();
        }
    }
    return complete;
}
}  // namespace

bool same_numeric_hardware(const hardware::Profile& a, const hardware::Profile& b) noexcept {
    return a.cpus == b.cpus && a.cpu_quota == b.cpu_quota && a.memory_limit == b.memory_limit &&
           a.arch == b.arch && a.machine == b.machine && a.abi == b.abi && a.vfp == b.vfp &&
           a.atomic64_lock_free == b.atomic64_lock_free && a.compatible == b.compatible &&
           a.realtime_kernel == b.realtime_kernel &&
           a.model == b.model && a.physical_memory == b.physical_memory &&
           a.line_bytes == b.line_bytes && a.l1d_bytes == b.l1d_bytes && a.l2_bytes == b.l2_bytes &&
           a.l3_bytes == b.l3_bytes && a.avx2 == b.avx2 && a.fma == b.fma && a.bmi1 == b.bmi1 &&
           a.bmi2 == b.bmi2 && a.avx512f == b.avx512f && a.neon == b.neon && a.sve == b.sve &&
           a.sve2 == b.sve2;
}

std::size_t numeric_calibration_bytes(const Shape& s, NumericAlignment alignment) noexcept {
    return WorkspaceLayout(s, alignment).bytes;
}

bool fits_numeric_budget(const RuntimeOptions& o, const RuntimePlan& p, const Shape& s, NumericAlignment alignment) noexcept {
    const auto bytes = numeric_calibration_bytes(s, alignment);
    const auto& h = p.hardware;
    return bytes != SIZE_MAX && bytes <= o.calibration_budget_bytes &&
        (!h.physical_memory || bytes <= h.physical_memory) &&
        (!h.memory_limit || bytes <= *h.memory_limit);
}

namespace {
std::string hint_key(const RuntimeOptions& o, const RuntimePlan& p, const Shape& s,
                     const NumericCandidate& own, NumericAlignment alignment) {
    Candidates candidates{};
    candidates[base] = own;
    return "AXON-provider-index/4 " + cache_key(o, p, s, candidates, alignment);
}

using Verification = std::array<std::uint64_t, 2>;
std::string encode_hint(const std::string& key, unsigned mask, Verification costs, const std::string& full) {
    const auto body = key + std::to_string(mask) + " " + std::to_string(costs[0]) + " " +
                      std::to_string(costs[1]) + "\n" + full;
    return body + std::to_string(cache::checksum(body)) + "\n";
}
}

ProviderHint cached_providers(const RuntimeOptions& o, const RuntimePlan& p, const Shape& s,
                              const NumericCandidate& own, NumericAlignment alignment, bool cold) {
    if (o.cache_directory.empty() || o.retune) return {};
    const auto key = hint_key(o, p, s, own, alignment);
    const auto record = cache::load(o, key, key.size() + 320);
    const auto header = record.find('\n', key.size());
    if (header == std::string::npos || record.back() != '\n') return {};
    const auto end = record.rfind('\n', record.size() - 2);
    if (end == std::string::npos || end <= header) return {};
    const auto full = record.substr(header + 1, end - header);
    std::istringstream in(record.substr(key.size(), header - key.size()));
    in.imbue(std::locale::classic());
    Verification costs{};
    unsigned mask{};
    if (!(in >> mask >> costs[0] >> costs[1]) || !mask || mask > 3 ||
        record != encode_hint(key, mask, costs, full)) return {};
    Candidates candidates{};
    candidates[base] = own;
    for (unsigned i : {2u, 3u}) {
        if (!(mask & (1u << (i - 2)))) continue;
        candidates[i] = own;
        // A fresh Runtime will need to verify every dependency. Allow a
        // twofold change in hashing speed and ignore all other startup costs.
        candidates[i].prepare_ns = cold ? costs[i - 2] / 2 : 0;
    }
    NumericCalibration trial;
    if (!restore(full, o, candidates, trial)) return {};
    select(trial, candidates, o);
    ProviderHint result;
    for (unsigned i : {2u, 3u}) {
        const auto bit = 1u << (i - 2);
        if (trial.reasons[i] == "preparation_cost") result.cost_mask |= bit;
        if (trial.reasons[i] == "selected" || trial.reasons[i] == "slower") result.mask |= bit;
    }
    result.retain_axon = !result.mask;
    return result;
}

void remember_providers(const RuntimeOptions& o, const RuntimePlan& p, const Shape& s,
                        const Candidates& candidates, const NumericCalibration& result,
                        NumericAlignment alignment) {
    const auto key = hint_key(o, p, s, candidates[base], alignment);
    const unsigned mask = (candidates[2].run ? 1u : 0u) | (candidates[3].run ? 2u : 0u);
    if (mask == 3) {
        // Each pair was measured against AXON independently. Bind these
        // records to the actual provider digest, so replay never needs to
        // trust an index or open a discarded provider to verify the other.
        for (unsigned i : {2u, 3u}) {
            Candidates pair{};
            pair[base] = candidates[base];
            pair[i] = candidates[i];
            const auto id = cache_key(o, p, s, pair, alignment);
            if (id.empty() || !cache::save(o, id, encode(id, result, pair))) return;
        }
    }
    const Verification costs{candidates[2].fingerprint_ns, candidates[3].fingerprint_ns};
    cache::save(o, key, encode_hint(key, mask, costs, cache_key(o, p, s, candidates, alignment)));
}

void rerank_cached_numeric(NumericCalibration& result, const Candidates& candidates,
                           const RuntimeOptions& o) {
    if (result.cache != CacheStatus::hit) return;
    // A complete restored record contains only validated measurements. The
    // prior reasons were ranking outcomes, not measurement failures.
    result.selected = base;
    result.reasons = {};
    select(result, candidates, o);
}

NumericCalibration calibrate_numeric(const RuntimeOptions& o, const RuntimePlan& p, const Shape& s,
                                     const Candidates& candidates, NumericAlignment alignment) {
    NumericCalibration result;
    if (!candidates[base].run) return result;
    const auto key = cache_key(o, p, s, candidates, alignment);
    if (key.empty() || o.retune || !restore(key, o, candidates, result)) {
        // A cache hit above does not reserve the synthetic calibration
        // workspace. Never run a trial when its current cap is too small.
        if (!fits_numeric_budget(o, p, s, alignment)) {
            result.skipped = "calibration_budget";
            for (unsigned i : challengers)
                if (candidates[i].run) result.reasons[i] = result.skipped;
            return result;
        }
        if (o.cache_only || (o.expected_calls && o.expected_calls < 20)) {
            result.skipped = o.cache_only ? "cache_miss" : "short_lifetime";
            return result;
        }
        benchmark::detail::TrialWindow window(o.prepare_budget_us);
        bool complete;
        try {
            window.check();
            complete = s.precision == 32 ? measure<float>(s, o, candidates, result, alignment) :
                                           measure<double>(s, o, candidates, result, alignment);
            window.check();
        } catch (benchmark::detail::Timeout) {
            result = {};
            result.skipped = "time_budget";
            return result;
        }
        if (!key.empty() && complete) {
            if (!p.hardware.cpus.empty() && !same_numeric_hardware(p.hardware, hardware::detect())) {
                result.skipped = "hardware_changed";
                result.cache = CacheStatus::unavailable;
                return result;
            }
            result.cache = cache::save(o, key, encode(key, result, candidates)) ?
                           CacheStatus::written : CacheStatus::unavailable;
            if (result.cache == CacheStatus::written)
                remember_scratch_free_kernels(o, p, s, candidates, result, alignment);
        }
    }
    select(result, candidates, o);
    return result;
}
}  // namespace axon::detail
