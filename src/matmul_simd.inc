// Included under each ISA namespace in matmul.cpp. Every helper in the
// call chain must have the same target for always_inline intrinsics.
// A tile contains up to eight output rows, each one or two packets wide.
// Use individual vector loads and named accumulators. Copying arrays of
// packets via memcpy made GCC write the entire tile to the stack at every K.
template<class T, size_t packets>
struct Row {
    using Vec [[gnu::vector_size(packet_bytes)]] = T;
    static constexpr size_t lanes = packet_bytes / sizeof(T);
    Vec lo{}, hi{};

    AXON_MM_TARGET [[gnu::always_inline]] static inline Vec read(const T* p) noexcept {
#ifdef AXON_MM_ZMM
        if constexpr (std::is_same_v<T, float>) return _mm512_loadu_ps(p);
        else return _mm512_loadu_pd(p);
#elif defined(AXON_MM_AVX2)
        if constexpr (std::is_same_v<T, float>) return _mm256_loadu_ps(p);
        else return _mm256_loadu_pd(p);
#elif defined(__aarch64__)
        if constexpr (std::is_same_v<T, double>) return vld1q_f64(p);
        else return vld1q_f32(p);
#else
        return vld1q_f32(p);
#endif
    }
    AXON_MM_TARGET [[gnu::always_inline]] static inline void write(T* p, Vec v) noexcept {
#ifdef AXON_MM_ZMM
        if constexpr (std::is_same_v<T, float>) _mm512_storeu_ps(p, v);
        else _mm512_storeu_pd(p, v);
#elif defined(AXON_MM_AVX2)
        if constexpr (std::is_same_v<T, float>) _mm256_storeu_ps(p, v);
        else _mm256_storeu_pd(p, v);
#elif defined(__aarch64__)
        if constexpr (std::is_same_v<T, double>) vst1q_f64(p, v);
        else vst1q_f32(p, v);
#else
        vst1q_f32(p, v);
#endif
    }
    AXON_MM_TARGET [[gnu::always_inline]] static inline Vec madd(Vec sum, T a, Vec b) noexcept {
#ifdef AXON_MM_ZMM
        if constexpr (std::is_same_v<T, float>) return _mm512_fmadd_ps(_mm512_set1_ps(a), b, sum);
        else return _mm512_fmadd_pd(_mm512_set1_pd(a), b, sum);
#elif defined(AXON_MM_AVX2)
        if constexpr (!fused) return sum + a * b;
        else if constexpr (std::is_same_v<T, float>) return _mm256_fmadd_ps(_mm256_set1_ps(a), b, sum);
        else return _mm256_fmadd_pd(_mm256_set1_pd(a), b, sum);
#elif defined(__aarch64__)
        if constexpr (std::is_same_v<T, float>) return vfmaq_n_f32(sum, b, a);
        else return vfmaq_n_f64(sum, b, a);
#else
        return vmlaq_n_f32(sum, b, a);
#endif
    }
    AXON_MM_TARGET [[gnu::always_inline]] inline void load(const T* p) noexcept {
        lo = read(p);
        if constexpr (packets == 2) hi = read(p + lanes);
    }
    AXON_MM_TARGET [[gnu::always_inline]] inline void store(T* p) const noexcept {
        write(p, lo);
        if constexpr (packets == 2) write(p + lanes, hi);
    }
    AXON_MM_TARGET [[gnu::always_inline]] inline void update(T a, const Row& b) noexcept {
        lo = madd(lo, a, b.lo);
        if constexpr (packets == 2) hi = madd(hi, a, b.hi);
    }
};

template<size_t rows, size_t packets, bool prefetched = false, class T>
AXON_MM_TARGET [[gnu::always_inline]] inline void tile(const Product<T>& x, size_t i, size_t j,
                                        size_t first, size_t last, size_t distance = 0) noexcept {
    static_assert(rows == 1 || rows == 4 || rows == 6 || rows == 8);
    Row<T, packets> c0, c1, c2, c3, c4, c5, c6, c7;
    T* dest = x.c + i * x.n + j;
    if (first) {
        c0.load(dest);
        if constexpr (rows >= 4) {
            c1.load(dest + x.n);
            c2.load(dest + 2 * x.n);
            c3.load(dest + 3 * x.n);
        }
        if constexpr (rows >= 6) {
            c4.load(dest + 4 * x.n);
            c5.load(dest + 5 * x.n);
        }
        if constexpr (rows == 8) {
            c6.load(dest + 6 * x.n);
            c7.load(dest + 7 * x.n);
        }
    }
    const T* a = x.a + i * x.as;
    for (size_t p = first; p < last; ++p) {
        Row<T, packets> b;
        if constexpr (prefetched) {
            // Form an address only inside this K block, including the final stripe.
            if (distance < last - p)
                __builtin_prefetch(x.b + (p + distance) * x.bs + j, 0, 3);
        }
        b.load(x.b + p * x.bs + j);
        c0.update(a[p], b);
        if constexpr (rows >= 4) {
            c1.update(a[x.as + p], b);
            c2.update(a[2 * x.as + p], b);
            c3.update(a[3 * x.as + p], b);
        }
        if constexpr (rows >= 6) {
            c4.update(a[4 * x.as + p], b);
            c5.update(a[5 * x.as + p], b);
        }
        if constexpr (rows == 8) {
            c6.update(a[6 * x.as + p], b);
            c7.update(a[7 * x.as + p], b);
        }
    }
    c0.store(dest);
    if constexpr (rows >= 4) {
        c1.store(dest + x.n);
        c2.store(dest + 2 * x.n);
        c3.store(dest + 3 * x.n);
    }
    if constexpr (rows >= 6) {
        c4.store(dest + 4 * x.n);
        c5.store(dest + 5 * x.n);
    }
    if constexpr (rows == 8) {
        c6.store(dest + 6 * x.n);
        c7.store(dest + 7 * x.n);
    }
}

#ifdef AXON_MM_AVX2
template<size_t rows, class T>
AXON_MM_TARGET [[gnu::always_inline]] inline void masked_tail(const Product<T>& x, size_t i,
                                      size_t j, size_t end, size_t first, size_t last) noexcept {
    // End the packet at the final valid column, even on emulators that
    // read the whole packet before masking. Only the high lanes are live.
    constexpr size_t lanes = packet_bytes / sizeof(T);
    const size_t start = end - lanes;
    // Preserve the original scalar tail's separate multiply and add.
    // Mask A as well: multiplying infinity by a masked-off B zero would
    // otherwise raise FE_INVALID even for entirely valid products.
    using Vec = typename Row<T, 1>::Vec;
    constexpr bool single = std::is_same_v<T, float>;
    const auto left = static_cast<int>(end - j);
#ifdef AXON_MM_ZMM
    // Mask the FMA as well as the load and store: an inactive zero times
    // infinity must not raise FE_INVALID. All active lanes use fused math.
    const auto mask = static_cast<std::conditional_t<single, __mmask16, __mmask8>>(
        ((1u << left) - 1) << (lanes - left));
    auto* dest = x.c + i * x.n + start;
    Vec sum[rows]{};
    if (first) {
        for (size_t r = 0; r < rows; ++r) {
            if constexpr (single) sum[r] = _mm512_maskz_loadu_ps(mask, dest + r * x.n);
            else sum[r] = _mm512_maskz_loadu_pd(mask, dest + r * x.n);
        }
    }
    for (size_t p = first; p < last; ++p) {
        const T* b = x.b + p * x.bs + start;
        Vec right;
        if constexpr (single) right = _mm512_maskz_loadu_ps(mask, b);
        else right = _mm512_maskz_loadu_pd(mask, b);
        for (size_t r = 0; r < rows; ++r) {
            const T a = x.a[(i + r) * x.as + p];
            if constexpr (single) sum[r] = _mm512_mask3_fmadd_ps(_mm512_set1_ps(a), right, sum[r], mask);
            else sum[r] = _mm512_mask3_fmadd_pd(_mm512_set1_pd(a), right, sum[r], mask);
        }
    }
    for (size_t r = 0; r < rows; ++r) {
        if constexpr (single) _mm512_mask_storeu_ps(dest + r * x.n, mask, sum[r]);
        else _mm512_mask_storeu_pd(dest + r * x.n, mask, sum[r]);
    }
#else
    const auto mask = single ?
        _mm256_cmpgt_epi32(_mm256_set1_epi32(left), _mm256_set_epi32(0,1,2,3,4,5,6,7)) :
        _mm256_cmpgt_epi64(_mm256_set1_epi64x(left), _mm256_set_epi64x(0,1,2,3));
    auto* dest = x.c + i * x.n + start;
    Vec sum[rows]{};
    if (first) {
        for (size_t r = 0; r < rows; ++r) {
            if constexpr (single) sum[r] = _mm256_maskload_ps(dest + r * x.n, mask);
            else sum[r] = _mm256_maskload_pd(dest + r * x.n, mask);
        }
    }
    for (size_t p = first; p < last; ++p) {
        const T* b = x.b + p * x.bs + start;
        Vec right;
        if constexpr (single) right = _mm256_maskload_ps(b, mask);
        else right = _mm256_maskload_pd(b, mask);
        for (size_t r = 0; r < rows; ++r) {
            const T a = x.a[(i + r) * x.as + p];
            Vec active;
            if constexpr (single)
                active = _mm256_and_ps(_mm256_set1_ps(a), _mm256_castsi256_ps(mask));
            else
                active = _mm256_and_pd(_mm256_set1_pd(a), _mm256_castsi256_pd(mask));
            sum[r] += active * right;
        }
    }
    for (size_t r = 0; r < rows; ++r) {
        if constexpr (single) _mm256_maskstore_ps(dest + r * x.n, mask, sum[r]);
        else _mm256_maskstore_pd(dest + r * x.n, mask, sum[r]);
    }
#endif
}
#endif

template<size_t rows, bool prefetched = false, class T>
AXON_MM_TARGET [[gnu::always_inline]] inline void row_tiles(const Product<T>& x, size_t i,
                                             size_t j, size_t end, size_t first, size_t last,
                                             size_t distance = 0) noexcept {
    constexpr size_t lanes = packet_bytes / sizeof(T);
    for (; j + 2 * lanes <= end; j += 2 * lanes)
        tile<rows, 2, prefetched>(x, i, j, first, last, distance);
    if (j + lanes <= end) {
        tile<rows, 1, prefetched>(x, i, j, first, last, distance);
        j += lanes;
    }
#ifdef AXON_MM_AVX2
    if (j == end) return;
    if (end >= lanes) return masked_tail<rows>(x, i, j, end, first, last);
#endif
    // Never overread a short final row, even if earlier rows have padding.
    for (; j < end; ++j) {
        for (size_t r = 0; r < rows; ++r) {
            auto& c = x.c[(i + r) * x.n + j];
            T sum = first ? c : T{};
            for (size_t p = first; p < last; ++p)
                sum += x.a[(i + r) * x.as + p] * x.b[p * x.bs + j];
            c = sum;
        }
    }
}

#if defined(AXON_MM_AVX2) && !defined(AXON_MM_ZMM)
// Build two adjacent K-by-cache-line stripes of B at a time. C is dense,
// validated and disjoint from both inputs. Its last few rows are available
// until we compute them, so packing needs no allocation or per-thread state.
// Return the first row left for the regular kernel to overwrite in full.
template<class T>
AXON_MM_TARGET [[gnu::noinline]] size_t packed_prefix(const Product<T>& x) noexcept {
    constexpr size_t width = 64 / sizeof(T), depth = 256, stripes = 2, rows = 6;
    auto* scratch = x.c + x.m * x.n - width * depth * stripes;
    scratch -= (reinterpret_cast<std::uintptr_t>(scratch) % 64) / sizeof(T);
    const size_t head = size_t(scratch - x.c) / x.n / rows * rows;
    const size_t full = x.n / width * width;
    for (size_t first = 0; first < x.k; first += depth) {
        const auto length = std::min(depth, x.k - first);
        for (size_t j = 0; j < full; j += width * stripes) {
            const auto count = std::min(stripes, (full - j) / width);
            for (size_t s = 0; s < count; ++s) {
                auto* packed = scratch + s * length * width;
                for (size_t k = 0; k < length; ++k)
                    std::memcpy(packed + k * width, x.b + (first + k) * x.bs + j + s * width, 64);
            }
            for (size_t i = 0; i < head; i += rows) {
                for (size_t s = 0; s < count; ++s) {
                    const auto* a = x.a + i * x.as + first;
                    const auto* b = scratch + s * length * width;
                    auto* c = x.c + i * x.n + j + s * width;
                    // Twelve independent FMA chains. Preserve K order and
                    // reload partial sums only at a depth boundary.
                    Row<T, 2> sums[rows];
                    if (first) {
                        #pragma GCC unroll 6
                        for (size_t r = 0; r < rows; ++r) sums[r].load(c + r * x.n);
                    }
                    #pragma GCC unroll 2
                    for (size_t k = 0; k < length; ++k) {
                        Row<T, 2> right;
                        right.load(b + k * width);
                        #pragma GCC unroll 6
                        for (size_t r = 0; r < rows; ++r) sums[r].update(a[r * x.as + k], right);
                    }
                    #pragma GCC unroll 6
                    for (size_t r = 0; r < rows; ++r) sums[r].store(c + r * x.n);
                }
            }
        }
        if (full != x.n)
            for (size_t i = 0; i < head; i += rows)
                row_tiles<rows>(x, i, full, x.n, first, first + length);
    }
    return head;
}
#endif

template<class T, size_t rows = 4>
AXON_MM_TARGET [[gnu::noinline]] void blocked(const Product<T>& x) noexcept {
    size_t first_row = 0;
#if defined(AXON_MM_AVX2) && !defined(AXON_MM_ZMM)
    // The smallest eligible C is 256 KiB. Reserve 32 KiB plus alignment.
    if constexpr (fused)
        if (x.m >= 256 && x.n >= 256 && x.k >= 256)
            first_row = packed_prefix(x);
#endif
    // Reuse up to 16 KiB of B across rows, without packing. Reduce the
    // panel depth when successive rows are at least one 4 KiB page apart.
    const size_t depth = x.bs >= 4096 / sizeof(T) ? 32 : 64;
    constexpr size_t columns = 256 / sizeof(T);
    for (size_t j = 0; j < x.n; j += columns) {
        const size_t end = std::min(x.n, j + columns);
        for (size_t p = 0; p < x.k; p += depth) {
            const size_t last = std::min(x.k, p + depth);
            size_t i = first_row;
            for (; i + rows <= x.m; i += rows) row_tiles<rows>(x, i, j, end, p, last);
            if constexpr (rows > 4)
                if (i + 4 <= x.m) {
                    row_tiles<4>(x, i, j, end, p, last);
                    i += 4;
                }
            for (; i < x.m; ++i) row_tiles<1>(x, i, j, end, p, last);
        }
    }
}

#ifndef AXON_MM_ZMM
#include "matmul_panels.inc"

// Dot products vectorize along K. Two rows share the vector load and four
// independent chains per row let the CPU overlap multiply/add latencies.
template<size_t rows, size_t packets, class T>
AXON_MM_TARGET [[gnu::always_inline]] inline void dot(const Product<T>& x, size_t i, size_t head = 0) noexcept {
    using Vec [[gnu::vector_size(packet_bytes)]] = T;
    constexpr size_t lanes = packet_bytes / sizeof(T);
    Vec sums[rows][packets]{};
    size_t p = head;
    for (; p + packets * lanes <= x.k; p += packets * lanes) {
        for (size_t q = 0; q < packets; ++q) {
            Vec b;
            std::memcpy(&b, x.b + p + q * lanes, sizeof(b));
            for (size_t r = 0; r < rows; ++r) {
                Vec a;
                std::memcpy(&a, x.a + (i + r) * x.as + p + q * lanes, sizeof(a));
                auto& acc = sums[r][q];
#ifdef AXON_MM_AVX2
                if constexpr (!fused) acc += a * b;
                else if constexpr (std::is_same_v<T, float>) acc = _mm256_fmadd_ps(a, b, acc);
                else acc = _mm256_fmadd_pd(a, b, acc);
#elif defined(__aarch64__)
                if constexpr (std::is_same_v<T, float>) acc = vfmaq_f32(acc, a, b);
                else acc = vfmaq_f64(acc, a, b);
#else
                acc = vmlaq_f32(acc, a, b);
#endif
            }
        }
    }
    for (size_t r = 0; r < rows; ++r) {
        Vec v = sums[r][0] + sums[r][1];
        if constexpr (packets == 4) v += sums[r][2] + sums[r][3];
        T sum;
#ifdef AXON_MM_AVX2
        if constexpr (std::is_same_v<T, float>) {
            auto h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
            h = _mm_add_ps(h, _mm_movehl_ps(h, h));
            sum = _mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps(h, h, 1)));
        } else {
            auto h = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
            sum = _mm_cvtsd_f64(_mm_add_sd(h, _mm_unpackhi_pd(h, h)));
        }
#elif defined(__aarch64__)
        if constexpr (std::is_same_v<T, float>) sum = vaddvq_f32(v);
        else sum = vaddvq_f64(v);
#else
        auto h = vadd_f32(vget_low_f32(v), vget_high_f32(v));
        sum = vget_lane_f32(vpadd_f32(h, h), 0);
#endif
        for (size_t j = 0; j < head; ++j)
            sum += x.a[(i + r) * x.as + j] * x.b[j];
        for (size_t j = p; j < x.k; ++j)
            sum += x.a[(i + r) * x.as + j] * x.b[j];
        x.c[i + r] = sum;
    }
}

#ifdef AXON_MM_AVX2
// Fixed widths eliminate the scalar cleanup. Four rows reuse each vector
// load, with two independent accumulators per row. Keep other lengths on
// the generic path, including non-unit vector strides handled by GEMM.
template<size_t width>
AXON_MM_TARGET inline void fixed_gemv(Product<float> x) noexcept {
    static_assert(width % 16 == 0);
    // Keep K=32's original four-packet reduction tree.
    constexpr size_t packets = width == 32 ? 4 : 2;
    x.k = width;
    size_t i = 0;
    for (; i + 4 <= x.m; i += 4) dot<4, packets>(x, i);
    for (; i < x.m; ++i) dot<1, packets>(x, i);
}
#endif

template<class T>
AXON_MM_TARGET [[gnu::noinline]] void gemv(const Product<T>& x) noexcept {
#ifdef AXON_MM_AVX2
    if constexpr (fused && std::is_same_v<T, float>) {
        if (x.k == 32) return fixed_gemv<32>(x);
        if (x.k == 64) return fixed_gemv<64>(x);
        if (x.k == 256) return fixed_gemv<256>(x);
    }
#endif
    size_t i = 0;
    if (x.k < 4 * packet_bytes / sizeof(T)) {
        for (; i < x.m; ++i) dot<1, 2>(x, i);
    } else {
        size_t head = 0;
#ifdef AXON_MM_AVX2
        // When both operands split cache lines, align A's streamed rows.
        // A single aligned operand already avoids the worst load pressure.
        constexpr size_t lanes = packet_bytes / sizeof(T);
        if (x.k >= 512 && x.as % lanes == 0 && reinterpret_cast<std::uintptr_t>(x.b) % packet_bytes)
            head = (0 - reinterpret_cast<std::uintptr_t>(x.a) / sizeof(T)) % lanes;
#endif
        for (; i + 2 <= x.m; i += 2) dot<2, 4>(x, i, head);
        if (i < x.m) dot<1, 4>(x, i, head);
    }
}

#ifndef AXON_MM_AVX2
template<size_t width>
AXON_MM_TARGET [[gnu::always_inline]] inline auto deinterleave(const float* p) noexcept {
    static_assert(width >= 2 && width <= 4);
    if constexpr (width == 2) return vld2q_f32(p);
    else if constexpr (width == 3) return vld3q_f32(p);
    else return vld4q_f32(p);
}
#ifdef __aarch64__
template<size_t width>
AXON_MM_TARGET [[gnu::always_inline]] inline auto deinterleave(const double* p) noexcept {
    static_assert(width >= 2 && width <= 4);
    if constexpr (width == 2) return vld2q_f64(p);
    else if constexpr (width == 3) return vld3q_f64(p);
    else return vld4q_f64(p);
}
#endif
#endif

// Short packed FP32 products vectorize across rows. Load the vector once,
// deinterleave A in registers and store the results in their original order.
// All packet loads end within the current group of rows.
template<size_t width>
AXON_MM_TARGET [[gnu::noinline]] void short_gemv(const Product<float>& x) noexcept {
    size_t i = 0;
#ifdef AXON_MM_AVX2
    static_assert(width == 2 || width == 3 || width == 4 || width == 8);
    // For K=8, each 128-bit half computes four columns of the same four rows.
    constexpr size_t rows = width == 8 ? 4 : 8;
    constexpr size_t columns = width == 8 ? 4 : width;
    __m256 weights[columns];
    for (size_t j = 0; j < columns; ++j) {
        if constexpr (width == 8)
            weights[j] = _mm256_set_m128(_mm_set1_ps(x.b[j + 4]), _mm_set1_ps(x.b[j]));
        else weights[j] = _mm256_set1_ps(x.b[j]);
    }
    for (; i + rows <= x.m; i += rows) {
        const auto* a = x.a + i * width;
        const auto p = _mm256_loadu_ps(a);
        const auto q = _mm256_loadu_ps(a + 8);
        __m256 cols[columns];
        if constexpr (width == 2) {
            cols[0] = _mm256_shuffle_ps(p, q, _MM_SHUFFLE(2, 0, 2, 0));
            cols[1] = _mm256_shuffle_ps(p, q, _MM_SHUFFLE(3, 1, 3, 1));
        } else if constexpr (width == 3) {
            // Form two groups of four triples. Each lane of v0/v1/v2 holds
            // [a0 b0 c0 a1], [b1 c1 a2 b2], [c2 a3 b3 c3] respectively.
            const auto r = _mm256_loadu_ps(a + 16);
            const auto v0 = _mm256_permute2f128_ps(p, q, 0x30);
            const auto v1 = _mm256_permute2f128_ps(p, r, 0x21);
            const auto v2 = _mm256_permute2f128_ps(q, r, 0x30);
            const auto s = _mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(1, 0, 2, 1));
            const auto t = _mm256_shuffle_ps(v1, v2, _MM_SHUFFLE(2, 1, 3, 2));
            cols[0] = _mm256_shuffle_ps(v0, t, _MM_SHUFFLE(2, 0, 3, 0));
            cols[1] = _mm256_shuffle_ps(s, t, _MM_SHUFFLE(3, 1, 2, 0));
            cols[2] = _mm256_shuffle_ps(s, v2, _MM_SHUFFLE(3, 0, 3, 1));
        } else {
            // Two independent 4x4 transposes in the low and high halves.
            const auto r = _mm256_loadu_ps(a + 16);
            const auto s = _mm256_loadu_ps(a + 24);
            const auto l0 = _mm256_unpacklo_ps(p, q), l1 = _mm256_unpacklo_ps(r, s);
            const auto h0 = _mm256_unpackhi_ps(p, q), h1 = _mm256_unpackhi_ps(r, s);
            cols[0] = _mm256_shuffle_ps(l0, l1, _MM_SHUFFLE(1, 0, 1, 0));
            cols[1] = _mm256_shuffle_ps(l0, l1, _MM_SHUFFLE(3, 2, 3, 2));
            cols[2] = _mm256_shuffle_ps(h0, h1, _MM_SHUFFLE(1, 0, 1, 0));
            cols[3] = _mm256_shuffle_ps(h0, h1, _MM_SHUFFLE(3, 2, 3, 2));
        }
        __m256 sum = _mm256_mul_ps(cols[0], weights[0]);
        for (size_t j = 1; j < columns; ++j) {
            if constexpr (fused) sum = _mm256_fmadd_ps(cols[j], weights[j], sum);
            else sum = _mm256_add_ps(sum, _mm256_mul_ps(cols[j], weights[j]));
        }
        if constexpr (width == 8) {
            _mm_storeu_ps(x.c + i, _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1)));
        } else {
            if constexpr (width == 2)
                sum = _mm256_permutevar8x32_ps(sum, _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7));
            if constexpr (width == 4)
                sum = _mm256_permutevar8x32_ps(sum, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            _mm256_storeu_ps(x.c + i, sum);
        }
    }
#else
    float weights[width];
    std::memcpy(weights, x.b, sizeof(weights));
    for (; i + 4 <= x.m; i += 4) {
        const auto cols = deinterleave<width>(x.a + i * width);
        auto sum = vmulq_n_f32(cols.val[0], weights[0]);
        for (size_t j = 1; j < width; ++j) {
#ifdef __aarch64__
            sum = vfmaq_n_f32(sum, cols.val[j], weights[j]);
#else
            sum = vmlaq_n_f32(sum, cols.val[j], weights[j]);
#endif
        }
        vst1q_f32(x.c + i, sum);
    }
#endif
    for (; i < x.m; ++i) {
        const float* left = x.a + i * width;
        float sum{};
        for (size_t j = 0; j < width; ++j) sum += left[j] * x.b[j];
        x.c[i] = sum;
    }
}

#if defined(AXON_MM_AVX2) || defined(__aarch64__)
// Lay out each column of a small packed FP64 matrix tile in a register.
// This avoids a horizontal reduction (and a new load of B) for every row.
template<size_t width>
AXON_MM_TARGET [[gnu::noinline]] void short_gemv(const Product<double>& x) noexcept {
    static_assert(width >= 2 && width <= 4);
    constexpr size_t rows = packet_bytes / sizeof(double);
    using Packet = Row<double, 1>;
    size_t i = 0;
    for (; i + rows <= x.m; i += rows) {
        const auto* a = x.a + i * width;
#ifdef AXON_MM_AVX2
        __m256d cols[width];
        const auto p = _mm256_loadu_pd(a), q = _mm256_loadu_pd(a + 4);
        if constexpr (width == 2) {
            cols[0] = _mm256_unpacklo_pd(p, q);
            cols[1] = _mm256_unpackhi_pd(p, q);
        } else if constexpr (width == 3) {
            // Put [a0 b0 c0 a1 b1 c1] and [a2 b2 c2 a3 b3 c3] in
            // corresponding 128-bit halves, then shuffle within each half.
            const auto r = _mm256_loadu_pd(a + 8);
            const auto ab = _mm256_permute2f128_pd(p, q, 0x30);
            const auto ca = _mm256_permute2f128_pd(p, r, 0x21);
            const auto bc = _mm256_permute2f128_pd(q, r, 0x30);
            cols[0] = _mm256_shuffle_pd(ab, ca, 0xa);
            cols[1] = _mm256_shuffle_pd(ab, bc, 0x5);
            cols[2] = _mm256_shuffle_pd(ca, bc, 0xa);
        } else {
            const auto r = _mm256_loadu_pd(a + 8), s = _mm256_loadu_pd(a + 12);
            const auto lo0 = _mm256_unpacklo_pd(p, q), lo1 = _mm256_unpacklo_pd(r, s);
            const auto hi0 = _mm256_unpackhi_pd(p, q), hi1 = _mm256_unpackhi_pd(r, s);
            cols[0] = _mm256_permute2f128_pd(lo0, lo1, 0x20);
            cols[1] = _mm256_permute2f128_pd(hi0, hi1, 0x20);
            cols[2] = _mm256_permute2f128_pd(lo0, lo1, 0x31);
            cols[3] = _mm256_permute2f128_pd(hi0, hi1, 0x31);
        }
#else
        const auto columns = deinterleave<width>(a);
        const auto& cols = columns.val;
#endif
        Packet::Vec sum{};
        for (size_t j = 0; j < width; ++j) sum = Packet::madd(sum, x.b[j], cols[j]);
#ifdef AXON_MM_AVX2
        if constexpr (width == 2)
            sum = _mm256_permute4x64_pd(sum, _MM_SHUFFLE(3, 1, 2, 0));
#endif
        Packet::write(x.c + i, sum);
    }
    for (; i < x.m; ++i) {
        double sum{};
        for (size_t j = 0; j < width; ++j) sum += x.a[i * width + j] * x.b[j];
        x.c[i] = sum;
    }
}
#endif

#endif  // !AXON_MM_ZMM
