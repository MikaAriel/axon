// Included under each ISA namespace in matmul.cpp. Every helper in the
// call chain must have the same target for always_inline intrinsics.
// Hold up to eight independent accumulators while sharing B across four
// output rows and broadcasting each element of A across two packets. memcpy
// permits unaligned packet accesses without violating scalar type aliasing.
template<size_t rows, size_t packets, class T>
AXON_MM_TARGET [[gnu::always_inline]] inline void tile(const Product<T>& x, size_t i, size_t j,
                                        size_t first, size_t last) noexcept {
    using Vec [[gnu::vector_size(packet_bytes)]] = T;
    Vec sums[rows][packets]{};
    T* dest = x.c + i * x.n + j;
    if (first) {
        for (size_t r = 0; r < rows; ++r)
            std::memcpy(sums[r], dest + r * x.n, sizeof(sums[r]));
    }
    for (size_t p = first; p < last; ++p) {
        Vec right[packets];
        std::memcpy(right, x.b + p * x.bs + j, sizeof(right));
        for (size_t r = 0; r < rows; ++r) {
            const T left = x.a[(i + r) * x.as + p];
            for (size_t q = 0; q < packets; ++q) {
#ifdef AXON_MM_AVX2
                if constexpr (!fused) sums[r][q] += left * right[q];
                else if constexpr (std::is_same_v<T, float>)
                    sums[r][q] = _mm256_fmadd_ps(_mm256_set1_ps(left), right[q], sums[r][q]);
                else
                    sums[r][q] = _mm256_fmadd_pd(_mm256_set1_pd(left), right[q], sums[r][q]);
#elif defined(__aarch64__)
                if constexpr (std::is_same_v<T, float>)
                    sums[r][q] = vfmaq_n_f32(sums[r][q], right[q], left);
                else
                    sums[r][q] = vfmaq_n_f64(sums[r][q], right[q], left);
#else
                sums[r][q] = vmlaq_n_f32(sums[r][q], right[q], left);
#endif
            }
        }
    }
    for (size_t r = 0; r < rows; ++r)
        std::memcpy(dest + r * x.n, sums[r], sizeof(sums[r]));
}

template<size_t rows, class T>
AXON_MM_TARGET [[gnu::always_inline]] inline void row_tiles(const Product<T>& x, size_t i,
                                             size_t j, size_t end, size_t first, size_t last) noexcept {
    constexpr size_t lanes = packet_bytes / sizeof(T);
    for (; j + 2 * lanes <= end; j += 2 * lanes)
        tile<rows, 2>(x, i, j, first, last);
    if (j + lanes <= end) {
        tile<rows, 1>(x, i, j, first, last);
        j += lanes;
    }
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

template<class T>
AXON_MM_TARGET [[gnu::noinline]] void blocked(const Product<T>& x) noexcept {
    // Reuse up to 16 KiB of B across rows, without packing. Reduce the
    // panel depth when successive rows are at least one 4 KiB page apart.
    const size_t depth = x.bs >= 4096 / sizeof(T) ? 32 : 64;
    constexpr size_t columns = 256 / sizeof(T);
    for (size_t j = 0; j < x.n; j += columns) {
        const size_t end = std::min(x.n, j + columns);
        for (size_t p = 0; p < x.k; p += depth) {
            const size_t last = std::min(x.k, p + depth);
            size_t i = 0;
            for (; i + 4 <= x.m; i += 4) row_tiles<4>(x, i, j, end, p, last);
            for (; i < x.m; ++i) row_tiles<1>(x, i, j, end, p, last);
        }
    }
}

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
    x.k = width;
    size_t i = 0;
    for (; i + 4 <= x.m; i += 4) dot<4, 2>(x, i);
    for (; i < x.m; ++i) dot<1, 2>(x, i);
}
#endif

template<class T>
AXON_MM_TARGET [[gnu::noinline]] void gemv(const Product<T>& x) noexcept {
#ifdef AXON_MM_AVX2
    if constexpr (fused && std::is_same_v<T, float>) {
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
    for (; i + 4 <= x.m; i += 4) {
        const auto cols = deinterleave<width>(x.a + i * width);
        auto sum = vmulq_n_f32(cols.val[0], x.b[0]);
        for (size_t j = 1; j < width; ++j) {
#ifdef __aarch64__
            sum = vfmaq_n_f32(sum, cols.val[j], x.b[j]);
#else
            sum = vmlaq_n_f32(sum, cols.val[j], x.b[j]);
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
