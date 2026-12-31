#include <axon/split_attention.hpp>
#include "cuda_engine.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <climits>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace axon::experimental {
namespace {
using std::size_t;
using Clock = std::chrono::steady_clock;
using Tail = AttentionPlacement::Tail;
using Algorithm = AttentionPlacement::Algorithm;
using Input = std::span<const float>;
using Mask = std::span<const std::uint8_t>;
constexpr auto negative_infinity = -std::numeric_limits<float>::infinity();

std::uint64_t elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

size_t product(std::initializer_list<size_t> factors) {
    size_t result = 1;
    for (auto n : factors) {
        if (n && result > PTRDIFF_MAX / n) throw std::length_error("attention size overflow");
        result *= n;
    }
    return result;
}

size_t sum(std::initializer_list<size_t> terms) {
    size_t result = 0;
    for (auto n : terms) {
        if (n > PTRDIFF_MAX - result) throw std::length_error("attention size overflow");
        result += n;
    }
    return result;
}

// One right subtree per live level. Reuse across all rows and both CPU
// shards. No scratch is needed for a leaf or an empty partition.
constexpr size_t leaf=128;
size_t reduction_space(size_t n, size_t d) {
    return n ? product({static_cast<size_t>(std::bit_width((n - 1) / leaf)), d + 1}) : 0;
}

size_t rows(AttentionShape s) {
    // Same domain for all backends, including CUDA's int tile arithmetic.
    if (!s.batches || !s.query_heads || !s.kv_heads || s.query_heads % s.kv_heads ||
        !s.queries || !s.width || s.width > 32 * 65535 || s.tokens > INT_MAX - 256 ||
        (s.causal_start && *s.causal_start > SIZE_MAX - (s.queries - 1)))
        throw std::invalid_argument("invalid attention dimensions");
    const auto count = product({s.batches, s.query_heads, s.queries});
    product({count, s.width + 2, sizeof(float)});
    product({count, s.tokens});
    product({s.batches, s.kv_heads, s.tokens, s.width, sizeof(float)});
    return count;
}

bool blocked_available() noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

bool visible(AttentionShape s, Mask mask, size_t row, size_t token) {
    return (!s.causal_start || token <= *s.causal_start + row % s.queries) &&
           (mask.empty() || mask[row * s.tokens + token]);
}

void check_kv(AttentionShape s, size_t count, Input keys, Input values, Mask mask) {
    if (keys.size() != s.batches * s.kv_heads * s.tokens * s.width ||
        values.size() != keys.size() || (!mask.empty() && mask.size() != count * s.tokens) ||
        std::ranges::any_of(mask, [](auto x) { return x > 1; }))
        throw std::invalid_argument("invalid attention K, V or binary mask");
}

void check_finite(Input data) {
    for (float x : data)
        if (!std::isfinite(x)) throw std::invalid_argument("non-finite visible attention input");
}

// Independent FP32 lanes keep short, fixed-width dot products vectorizable
// without fast-math (which would invalidate the non-finite checks).
float dot(const float* a, const float* b, size_t width) noexcept {
    std::array<float, 8> lanes{};
    size_t i = 0;
    for (; i + lanes.size() <= width; i += lanes.size())
        for (size_t j = 0; j < lanes.size(); ++j)
            lanes[j] += a[i + j] * b[i + j];
    float result{};
    for (float lane : lanes) result += lane;
    for (; i < width; ++i) result += a[i] * b[i];
    return result;
}

// A negative overflow would silently turn into zero through exp(). Carry
// the failure into the denominator so merge reports it after any concurrent
// GPU work is drained. Inactive mask entries never reach this function.
float attention_weight(float score, float high) noexcept {
    const float shifted=score-high;
    return std::isfinite(shifted) ? std::exp(shifted) : std::numeric_limits<float>::quiet_NaN();
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
// Work on four queries sharing K/V. Preserve dot()'s eight independent
// partials and their left-to-right sum, and reduce()'s token order. The last
// short block repeats its final query in registers without crossing a head.
[[gnu::target("avx2")]]
void dense_block(const float* q, const float* k, const float* v, float* weights,
                 float* summary, size_t queries, size_t tokens) noexcept {
    const float* query[4];
    for (size_t r=0; r<4; ++r) query[r]=q+64*std::min(r,queries-1);
    __m128 maximum=_mm_set1_ps(negative_infinity);
    for (size_t t=0; t<tokens; ++t) {
        __m256 acc[4]{};
        for (size_t d=0; d<64; d+=8) {
            const auto key=_mm256_loadu_ps(k+64*t+d);
            for (size_t r=0; r<4; ++r)
                acc[r]=_mm256_add_ps(acc[r],_mm256_mul_ps(key,_mm256_loadu_ps(query[r]+d)));
        }
        // Transpose each half so each lane represents a different query.
        const auto a=_mm256_unpacklo_ps(acc[0],acc[1]), b=_mm256_unpackhi_ps(acc[0],acc[1]);
        const auto c=_mm256_unpacklo_ps(acc[2],acc[3]), e=_mm256_unpackhi_ps(acc[2],acc[3]);
        const __m256 partials[]{_mm256_shuffle_ps(a,c,0x44),_mm256_shuffle_ps(a,c,0xee),
                                _mm256_shuffle_ps(b,e,0x44),_mm256_shuffle_ps(b,e,0xee)};
        auto total=_mm_setzero_ps();
        for (auto part:partials) total=_mm_add_ps(total,_mm256_castps256_ps128(part));
        for (auto part:partials) total=_mm_add_ps(total,_mm256_extractf128_ps(part,1));
        const auto score=_mm_mul_ps(total,_mm_set1_ps(.125f));
        maximum=_mm_max_ps(maximum,score);
        _mm_storeu_ps(weights+4*t,score);
    }
    float high[4], denominator[4]{};
    _mm_storeu_ps(high,maximum);
    for (size_t t=0; t<tokens; ++t) {
        for (size_t r=0; r<4; ++r) {
            float& weight=weights[t*4+r];
            weight=attention_weight(weight,high[r]);
            denominator[r]+=weight;
        }
    }
    for (size_t r=0; r<queries; ++r) {
        summary[66*r]=high[r];
        summary[66*r+1]=denominator[r];
    }
    for (size_t d=0; d<64; d+=16) {
        __m256 lo[4]{}, hi[4]{};
        for (size_t t=0; t<tokens; ++t) {
            const auto a=_mm256_loadu_ps(v+64*t+d), b=_mm256_loadu_ps(v+64*t+d+8);
            for (size_t r=0; r<4; ++r) {
                const auto w=_mm256_broadcast_ss(weights+4*t+r);
                lo[r]=_mm256_add_ps(lo[r],_mm256_mul_ps(w,a));
                hi[r]=_mm256_add_ps(hi[r],_mm256_mul_ps(w,b));
            }
        }
        for (size_t r=0; r<queries; ++r) {
            _mm256_storeu_ps(summary+66*r+2+d,lo[r]);
            _mm256_storeu_ps(summary+66*r+2+d+8,hi[r]);
        }
    }
}
#if defined(AXON_WITH_AVX512)
// Range reduction is restricted to finite, non-positive score differences.
// Round to the nearest power of two and evaluate exp on [-ln(2)/2,ln(2)/2].
// Degree 7 Taylor remainder < 7.4e-9 before FP32 rounding. Preserve gradual
// underflow with scalef. Any input below -105 rounds to zero in FP32.
[[gnu::target("avx512f,fma"), gnu::always_inline]]
inline __m512 exp_weights(__m512 x) noexcept {
    x=_mm512_maskz_max_ps(0xffff,x,_mm512_set1_ps(-105.f));
    const auto n=_mm512_maskz_roundscale_ps(0xffff,_mm512_mul_ps(x,_mm512_set1_ps(1.44269504089f)),
                                             _MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    auto r=_mm512_fnmadd_ps(n,_mm512_set1_ps(.693145751953125f),x);
    r=_mm512_fnmadd_ps(n,_mm512_set1_ps(1.42860682031e-6f),r);
    auto p=_mm512_set1_ps(1.f/5040);
    p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f/720));
    p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f/120));
    p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f/24));
    p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f/6));
    p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(.5f));
    p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f));
    p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f));
    return _mm512_maskz_scalef_ps(0xffff,p,n);
}

[[gnu::target("avx512f,fma"), gnu::always_inline]]
inline bool finite16(__m512 x) noexcept {
    const auto exp=_mm512_set1_epi32(0x7f800000);
    return !_mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(x),exp),exp);
}

// Shape validation guarantees whole 64-column rows.
[[gnu::target("avx512f,fma")]]
void check_vector_queries(Input q) {
    for (size_t i=0;i<q.size();i+=16)
        if (!finite16(_mm512_loadu_ps(q.data()+i)))
            throw std::invalid_argument("non-finite visible attention input");
}

// Each lane sees one key. Reuse K and V across four queries and keep the
// score panel in caller-owned scratch. Invalid padding lanes are masked
// both before reducing the maximum and after exponentiation.
[[gnu::target("avx512f,fma")]]
void vector_block(const float* q, const float* k, const float* v, float* scores,
                  float* output, size_t valid, size_t tokens, size_t stride) {
    const float* query[4];
    __m512 maxima[4];
    for (size_t r=0;r<4;++r) {
        query[r]=q+64*std::min(r,valid-1);
        maxima[r]=_mm512_set1_ps(negative_infinity);
    }
    for (size_t t=0;t<stride;t+=16) {
        const auto keep=__mmask16(0xffffu >> (t+16>tokens ? t+16-tokens : 0));
        // Match dot() even for cancelling logits. Two queries at a time
        // leave enough registers for all eight independent sums per row.
        for (size_t base=0;base<4;base+=2) {
            __m512 acc[2][8]{};
            for (size_t d=0;d<64;d+=8) {
                for (size_t j=0;j<8;++j) {
                    const auto key=_mm512_loadu_ps(k+t*64+(d+j)*16);
                    for (size_t i=0;i<2;++i) {
                        const auto x=_mm512_set1_ps(query[base+i][d+j]);
                        acc[i][j]=_mm512_add_ps(acc[i][j],_mm512_mul_ps(key,x));
                    }
                }
            }
            for (size_t i=0;i<2;++i) {
                const auto r=base+i;
                auto total=_mm512_setzero_ps();
                for (auto lane:acc[i]) total=_mm512_add_ps(total,lane);
                if (!finite16(total)) throw std::overflow_error("attention score overflow");
                const auto score=_mm512_mul_ps(total,_mm512_set1_ps(.125f));
                maxima[r]=_mm512_mask_max_ps(maxima[r],keep,maxima[r],score);
                _mm512_storeu_ps(scores+r*stride+t,score);
            }
        }
    }
    float denominator[4];
    for (size_t r=0;r<4;++r) {
        const auto high=_mm512_set1_ps(_mm512_reduce_max_ps(maxima[r]));
        auto sum=_mm512_setzero_ps();
        for (size_t t=0;t<stride;t+=16) {
            const auto keep=__mmask16(0xffffu >> (t+16>tokens ? t+16-tokens : 0));
            float* ptr=scores+r*stride+t;
            const auto delta=_mm512_maskz_sub_ps(keep,_mm512_loadu_ps(ptr),high);
            if (!finite16(delta)) throw std::overflow_error("attention score overflow");
            const auto w=_mm512_maskz_mov_ps(keep,exp_weights(delta));
            sum=_mm512_add_ps(sum,w);
            _mm512_storeu_ps(ptr,w);
        }
        denominator[r]=_mm512_reduce_add_ps(sum);
    }
    __m512 accum[4][4]{};
    for (size_t t=0;t<tokens;++t) {
        __m512 value[4];
        for (size_t d=0;d<4;++d) value[d]=_mm512_loadu_ps(v+t*64+d*16);
        for (size_t r=0;r<4;++r) {
            const auto weight=_mm512_set1_ps(scores[r*stride+t]);
            for (size_t d=0;d<4;++d)
                accum[r][d]=_mm512_fmadd_ps(weight,value[d],accum[r][d]);
        }
    }
    for (size_t r=0;r<valid;++r) {
        if (!(denominator[r]>0.f) || !std::isfinite(denominator[r]))
            throw std::overflow_error("attention denominator overflow");
        const auto inv=_mm512_set1_ps(1.f/denominator[r]);
        for (size_t d=0;d<4;++d) {
            const auto result=_mm512_mul_ps(accum[r][d],inv);
            if (!finite16(result)) throw std::overflow_error("attention numerator overflow");
            _mm512_storeu_ps(output+r*64+d*16,result);
        }
    }
}
#endif
#endif

// A missing partition has no summary storage. A present but masked row
// has the neutral summary (-infinity, 0, 0). Never subtract infinities.
void merge(Input left, Input right, std::span<float> out) {
    const auto width = out.size();
    if ((!left.empty() && left[1] == 0) || left.empty()) std::swap(left, right);
    if (left.empty() || left[1] == 0) {
        std::ranges::fill(out, 0.f);
        return;
    }
    const bool both = !right.empty() && right[1] != 0;
    const float high = both ? std::max(left[0], right[0]) : left[0];
    const float a = both ? attention_weight(left[0],high) : 1.f;
    const float b = both ? attention_weight(right[0],high) : 0.f;
    const float denom = a * left[1] + (both ? b * right[1] : 0.f);
    if (!std::isfinite(high) || !std::isfinite(denom) || !(denom > 0))
        throw std::overflow_error("attention score overflow");
    for (size_t i = 0; i < width; ++i) {
        out[i] = (a * left[i + 2] + (both ? b * right[i + 2] : 0.f)) / denom;
        if (!std::isfinite(out[i])) throw std::overflow_error("attention numerator overflow");
    }
}
} // namespace

bool SplitAttention::vectorized_available() noexcept {
#if defined(AXON_WITH_AVX512) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

AttentionStorage SplitAttention::storage(AttentionShape s, AttentionPlacement p) {
    const size_t count = rows(s);
    if (p.host_tokens > s.tokens || p.device < 0 ||
        (p.tail != Tail::cpu && p.tail != Tail::resident && p.tail != Tail::streaming) ||
        (p.tail == Tail::streaming && p.host_tokens))
        throw std::invalid_argument("invalid attention placement");
    const bool dense = p.algorithm != Algorithm::standard;
    const bool blocked = p.algorithm == Algorithm::blocked;
    const bool vectorized = p.algorithm == Algorithm::vectorized;
    const bool batched = p.algorithm == Algorithm::batched;
    const bool fused = p.algorithm == Algorithm::fused || p.algorithm == Algorithm::warp;
    if (p.replay && !batched && !fused)
        throw std::invalid_argument("attention replay requires resident batched, fused or warp attention");
    if (dense && ((!blocked && !vectorized && !batched && !fused) || p.host_tokens || !s.tokens || s.causal_start ||
                  ((blocked || vectorized || fused) && (s.width != 64 || s.tokens > leaf)) ||
                  (batched && s.batches * s.kv_heads > INT_MAX / s.tokens) ||
                  (blocked && (p.tail != Tail::cpu || !blocked_available())) ||
                  (vectorized && (p.tail != Tail::cpu || !vectorized_available())) ||
                  (!blocked && !vectorized && (p.tail != Tail::resident || count > INT_MAX))))
        throw std::invalid_argument("unsupported dense attention algorithm, shape, device or placement");
    const size_t tail = s.tokens - p.host_tokens;
    const size_t cpu_tail = p.tail == Tail::cpu ? tail : 0;
    const size_t groups = s.batches * s.kv_heads;
    const size_t summary = count * (s.width + 2) * sizeof(float);
    const size_t query = count * s.width * sizeof(float);
    const size_t host_kv = product({2, groups, p.host_tokens + cpu_tail, s.width, sizeof(float)});
    AttentionStorage r;
    if (blocked) {
        r.host_bytes = sum({host_kv, summary, product({4, s.tokens, sizeof(float)})});
    } else if (vectorized) {
        const auto stride=(s.tokens+15)/16*16;
        r.host_bytes=sum({product({groups,stride+s.tokens,s.width,sizeof(float)}),
                          query,product({4,stride,sizeof(float)})});
    } else if (batched || fused) {
        const auto kv = product({2, groups, tail, s.width, sizeof(float)});
        r.pinned_bytes = sum({query,query});
        r.peak_pinned_bytes = sum({r.pinned_bytes,kv});
        r.device_bytes = sum({r.peak_pinned_bytes, batched ? detail::operator_workspace_bytes : 0,
                              batched ? product({count,tail,sizeof(float)}) : 0});
        r.prepare_h2d_bytes = kv;
        r.h2d_bytes = r.d2h_bytes = query;
    } else {
        r.host_bytes = sum({host_kv, count * s.tokens, count, p.host_tokens ? summary : 0,
                            cpu_tail ? summary : 0, product({std::max(p.host_tokens, cpu_tail), sizeof(float)}),
                            product({reduction_space(std::max(p.host_tokens,cpu_tail),s.width), sizeof(float)})});
    }
    if (!dense && tail && p.tail != Tail::cpu) {
        constexpr size_t tile = detail::pool_tile_tokens(32u);
        const size_t kv = product({2, groups, tail, s.width, sizeof(float)});
        const size_t mask = product({count, tail, sizeof(float)});
        const bool stream = p.tail == Tail::streaming;
        r.pinned_bytes = sum({query, summary, stream ? kv : 0});
        r.peak_pinned_bytes = sum({query, summary, kv, mask});
        r.device_bytes = sum({r.peak_pinned_bytes, detail::operator_workspace_bytes,
                              product({tail + 2, sizeof(float)}),
                              product({(tail - 1) / tile + 1, s.width, sizeof(float)})});
        r.prepare_h2d_bytes = sum({mask, stream ? 0 : kv});
        r.h2d_bytes = sum({query, stream ? kv : 0});
        r.d2h_bytes = summary;
    }
    if (sum({r.host_bytes, r.peak_pinned_bytes, r.device_bytes}) > p.budget_bytes)
        throw std::length_error("attention memory budget exceeded");
    return r;
}

struct SplitAttention::State {
    AttentionShape shape;
    AttentionPlacement placement;
    size_t count, cpu_tokens;
    std::vector<std::uint8_t> mask, active;
    std::vector<float> keys, values, scores, prefix, suffix, scratch;
    std::mutex owner;
#ifdef AXON_HAS_CUDA_OPS
    std::unique_ptr<Device> gpu;
#endif

    State(AttentionShape s, AttentionPlacement p, Input k, Input v, Mask m)
        : shape(s), placement(p), count(rows(s)), cpu_tokens(p.tail == Tail::cpu ? s.tokens : p.host_tokens) {
        check_kv(s, count, k, v, m);
        if (p.algorithm != Algorithm::standard) {
            if (!m.empty()) throw std::invalid_argument("dense attention does not support a visibility mask");
            check_finite(k);
            check_finite(v);
            if (p.algorithm == Algorithm::blocked) {
                keys.assign(k.begin(),k.end());
                values.assign(v.begin(),v.end());
                scores.resize(4 * s.tokens);
                suffix.resize(count * (s.width + 2));
            } else if (p.algorithm==Algorithm::vectorized) {
                const auto stride=(s.tokens+15)/16*16;
                const auto heads=s.batches*s.kv_heads;
                keys.resize(heads*stride*64);
                values.assign(v.begin(),v.end());
                scores.resize(4*stride);
                suffix.resize(count*64);
                // K is transposed once in panels of 16 tokens. Its final panel
                // has zero padding; V remains dense in the original order.
                for (size_t h=0;h<heads;++h)
                    for (size_t t=0;t<s.tokens;++t)
                        for (size_t d=0;d<64;++d)
                            keys[h*stride*64+(t/16*64+d)*16+t%16]=k[(h*s.tokens+t)*64+d];
            }
#ifdef AXON_HAS_CUDA_OPS
            else gpu = std::make_unique<Device>(s,p,k,v,m);
#endif
            return;
        }
        mask.resize(count * s.tokens);
        active.resize(count);
        const auto group_rows = s.queries * (s.query_heads / s.kv_heads);
        for (size_t r = 0; r < count; ++r) {
            for (size_t t = 0; t < s.tokens; ++t) {
                if (!visible(s, m, r, t)) continue;
                mask[r * s.tokens + t] = active[r] = 1;
                const auto offset = (r / group_rows * s.tokens + t) * s.width;
                check_finite(k.subspan(offset, s.width));
                check_finite(v.subspan(offset, s.width));
            }
        }
        if (cpu_tokens) {
            const auto stride = cpu_tokens * s.width;
            keys.resize(s.batches * s.kv_heads * stride);
            values.resize(keys.size());
            for (size_t h = 0; h < s.batches * s.kv_heads; ++h) {
                const auto offset = h * s.tokens * s.width;
                std::copy_n(k.data() + offset, stride, keys.data() + h * stride);
                std::copy_n(v.data() + offset, stride, values.data() + h * stride);
            }
        }
        scores.resize(std::max(p.host_tokens, cpu_tokens - p.host_tokens));
        scratch.resize(reduction_space(scores.size(),s.width));
        if (p.host_tokens) prefix.resize(count * (s.width + 2));
        if (cpu_tokens > p.host_tokens) suffix.resize(count * (s.width + 2));
#ifdef AXON_HAS_CUDA_OPS
        if (s.tokens > cpu_tokens) gpu = std::make_unique<Device>(s, p, k, v, mask);
#endif
    }

    // Reduce (l,z) together. Adding exp(-17) directly to one loses every
    // term in a long tail. A tree bounds the number of such additions.
    void reduce(float* out, float* work, const std::uint8_t* keep, const float* v,
                float high, size_t begin, size_t end) noexcept {
        const auto d=shape.width;
        if (end-begin>leaf) {
            const auto mid=begin+(end-begin)/2;
            reduce(out,work,keep,v,high,begin,mid);
            reduce(work,work+d+1,keep,v,high,mid,end);
            for (size_t j=0;j<=d;++j) out[j]+=work[j];
            return;
        }
        std::fill_n(out,d+1,0.f);
        for (size_t t=begin;t<end;++t) {
            if (!keep[t]) continue;
            const float weight=attention_weight(scores[t],high);
            out[0]+=weight;
            for (size_t j=0;j<d;++j) out[1+j]+=weight*v[t*d+j];
        }
    }

    void partial(Input q, size_t first, size_t n, std::span<float> summaries) noexcept {
        const auto d = shape.width;
        const auto group_rows = shape.queries * (shape.query_heads / shape.kv_heads);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (placement.algorithm == Algorithm::blocked) {
            for (size_t head=0; head<count; head+=group_rows) {
                const auto offset=head/group_rows*n*d;
                for (size_t j=0; j<group_rows; j+=4) {
                    const auto r=head+j;
                    dense_block(q.data()+r*d, keys.data()+offset, values.data()+offset, scores.data(),
                                summaries.data()+r*(d+2), std::min<size_t>(4,group_rows-j), n);
                }
            }
            return;
        }
#endif
        const float scale = 1.f / std::sqrt(float(d));
        for (size_t r = 0; r < count; ++r) {
            float* row = summaries.data() + r * (d + 2);
            float& high = row[0];
            high = negative_infinity;
            const auto offset = (r / group_rows * cpu_tokens + first) * d;
            const auto* keep = mask.data() + r * shape.tokens + first;
            for (size_t t = 0; t < n; ++t) {
                if (!keep[t]) continue;
                scores[t] = dot(q.data() + r * d, keys.data() + offset + t * d, d) * scale;
                high = std::max(high, scores[t]);
            }
            reduce(row+1,scratch.data(),keep,values.data()+offset,high,0,n);
        }
    }
};

SplitAttention::SplitAttention(AttentionShape s, AttentionPlacement p, Input k, Input v, Mask mask) {
    (void)storage(s, p);
#ifndef AXON_HAS_CUDA_OPS
    if (p.tail != Tail::cpu && p.host_tokens < s.tokens)
        throw std::runtime_error("GPU attention requires AXON_WITH_CUDA_OPS");
#endif
    state_ = std::make_unique<State>(s, p, k, v, mask);
}
SplitAttention::~SplitAttention() = default;

AttentionTiming SplitAttention::run(Input q, std::span<float> out, Schedule schedule) {
    auto& state = *state_;
    std::unique_lock lock(state.owner, std::try_to_lock);
    if (!lock) throw std::logic_error("attention plan busy");
    const size_t d = state.shape.width;
    if (q.size() != state.count * d || out.size() != q.size() ||
        (schedule != Schedule::concurrent && schedule != Schedule::sequential))
        throw std::invalid_argument("invalid attention Q, output or schedule");
    AttentionTiming timing;
#if defined(AXON_WITH_AVX512) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (state.placement.algorithm==Algorithm::vectorized) {
        check_vector_queries(q);
        const auto start=Clock::now();
        const auto group_rows=state.shape.queries*(state.shape.query_heads/state.shape.kv_heads);
        const auto tokens=state.shape.tokens, stride=(tokens+15)/16*16;
        for (size_t head=0;head<state.count;head+=group_rows) {
            const auto h=head/group_rows;
            for (size_t j=0;j<group_rows;j+=4) {
                const auto offset=(head+j)*64;
                vector_block(q.data()+offset,state.keys.data()+h*stride*64,state.values.data()+h*tokens*64,
                             state.scores.data(),state.suffix.data()+offset,std::min<size_t>(4,group_rows-j),
                             tokens,stride);
            }
        }
        timing.cpu_ns=elapsed(start);
        const auto copy=Clock::now();
        std::ranges::copy(state.suffix,out.begin());
        timing.merge_ns=elapsed(copy);
        return timing;
    }
#endif
    if (state.active.empty()) check_finite(q);
    else for (size_t r = 0; r < state.count; ++r)
        if (state.active[r]) check_finite(q.subspan(r * d, d));

    Input right = state.suffix;
#ifdef AXON_HAS_CUDA_OPS
    auto wait = [&] {
        const auto start = Clock::now();
        right = state.gpu->wait(timing.gpu_ns);
        timing.wait_ns = elapsed(start);
    };
    if (state.gpu) {
        const auto start = Clock::now();
        state.gpu->submit(q);
        timing.submit_ns = elapsed(start);
        if (schedule == Schedule::sequential) wait();
    }
#endif
    if (state.cpu_tokens) {
        const auto start = Clock::now();
        const auto cut = state.placement.host_tokens;
        if (cut) state.partial(q, 0, cut, state.prefix);
        if (state.cpu_tokens > cut) state.partial(q, cut, state.cpu_tokens - cut, state.suffix);
        timing.cpu_ns = elapsed(start);
    }
#ifdef AXON_HAS_CUDA_OPS
    if (state.gpu && schedule == Schedule::concurrent) wait();
#endif
    const auto start = Clock::now();
    if (state.placement.algorithm == Algorithm::batched || state.placement.algorithm == Algorithm::fused ||
        state.placement.algorithm == Algorithm::warp) {
        // The resident path returns normalized outputs, not partition summaries.
        for (float value:right)
            if (!std::isfinite(value)) throw std::overflow_error("resident attention output overflow");
        std::ranges::copy(right,out.begin());
        timing.merge_ns = elapsed(start);
        return timing;
    }
    auto summary = [d](Input x, size_t row) {
        return x.empty() ? Input{} : x.subspan(row * (d + 2), d + 2);
    };
    for (size_t r = 0; r < state.count; ++r)
        merge(summary(state.prefix, r), summary(right, r), out.subspan(r * d, d));
    timing.merge_ns = elapsed(start);
    return timing;
}

std::vector<double> attention_reference(AttentionShape s, Input q, Input k, Input v, Mask mask) {
    const auto count = rows(s);
    product({count, s.width, sizeof(double)});
    check_kv(s, count, k, v, mask);
    if (q.size() != count * s.width) throw std::invalid_argument("invalid attention reference Q");
    std::vector<double> output(q.size()), logits(s.tokens);
    for (size_t r = 0; r < count; ++r) {
        const size_t h = (r / s.queries) / (s.query_heads / s.kv_heads);
        double maximum = -std::numeric_limits<double>::infinity();
        for (size_t t = 0; t < s.tokens; ++t) {
            if (!visible(s, mask, r, t)) continue;
            double score = 0;
            for (size_t j = 0; j < s.width; ++j)
                score += double(q[r * s.width + j]) * k[(h * s.tokens + t) * s.width + j];
            if (!std::isfinite(score)) throw std::invalid_argument("non-finite visible reference score");
            logits[t] = score / std::sqrt(double(s.width));
            maximum = std::max(maximum, logits[t]);
        }
        double total = 0;
        for (size_t t = 0; t < s.tokens; ++t)
            if (visible(s, mask, r, t)) total += std::exp(logits[t] - maximum);
        for (size_t t = 0; t < s.tokens; ++t) {
            if (!visible(s, mask, r, t)) continue;
            const auto weight = std::exp(logits[t] - maximum) / total;
            for (size_t j = 0; j < s.width; ++j) {
                const auto value = v[(h * s.tokens + t) * s.width + j];
                if (!std::isfinite(value)) throw std::invalid_argument("non-finite visible reference value");
                output[r * s.width + j] += weight * value;
            }
        }
    }
    return output;
}

} // namespace axon::experimental
