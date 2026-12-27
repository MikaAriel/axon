// Included under two target attributes. Each packed complex product uses
// one explicit rounding policy, independent of the global contraction flag.
AXON_FFT_TARGET inline auto load(const float* p) noexcept { return _mm256_loadu_ps(p); }
AXON_FFT_TARGET inline auto load(const double* p) noexcept { return _mm256_loadu_pd(p); }
AXON_FFT_TARGET inline auto real(__m256 w) noexcept { return _mm256_moveldup_ps(w); }
AXON_FFT_TARGET inline auto real(__m256d w) noexcept { return _mm256_movedup_pd(w); }
AXON_FFT_TARGET inline auto imag(__m256 w) noexcept { return _mm256_movehdup_ps(w); }
AXON_FFT_TARGET inline auto imag(__m256d w) noexcept { return _mm256_permute_pd(w, 0xf); }
AXON_FFT_TARGET inline auto negate(__m256 v) noexcept { return _mm256_xor_ps(v, _mm256_set1_ps(-0.f)); }
AXON_FFT_TARGET inline auto negate(__m256d v) noexcept { return _mm256_xor_pd(v, _mm256_set1_pd(-0.)); }

AXON_FFT_TARGET inline auto product(__m256 v, __m256 wr, __m256 wi) noexcept {
    const auto cross = _mm256_mul_ps(_mm256_permute_ps(v, 0xb1), wi);
    if constexpr (fused) return _mm256_fmaddsub_ps(v, wr, cross);
    else return _mm256_addsub_ps(_mm256_mul_ps(v, wr), cross);
}
AXON_FFT_TARGET inline auto product(__m256d v, __m256d wr, __m256d wi) noexcept {
    const auto cross = _mm256_mul_pd(_mm256_permute_pd(v, 0x5), wi);
    if constexpr (fused) return _mm256_fmaddsub_pd(v, wr, cross);
    else return _mm256_addsub_pd(_mm256_mul_pd(v, wr), cross);
}

template<bool normalize>
AXON_FFT_TARGET inline void store(float* a, __m256 v, float scale) noexcept {
    if constexpr (normalize) v = _mm256_mul_ps(v, _mm256_set1_ps(scale));
    _mm256_storeu_ps(a, v);
}
template<bool normalize>
AXON_FFT_TARGET inline void store(double* a, __m256d v, double scale) noexcept {
    if constexpr (normalize) v = _mm256_mul_pd(v, _mm256_set1_pd(scale));
    _mm256_storeu_pd(a, v);
}

// A packet of two independent 2-point transforms, followed by the
// quarter turn of the last complex value and the 4-point combination.
template<bool inverse>
AXON_FFT_TARGET inline __m256 four(const float* x) noexcept {
    const auto v = load(x);
    const auto sw = _mm256_permute_ps(v, 0x4e);
    const auto p = _mm256_blend_ps(v + sw, sw - v, 0xcc);
    const auto lo = _mm256_permute2f128_ps(p, p, 0x00);
    const auto hi = _mm256_permute_ps(_mm256_permute2f128_ps(p, p, 0x11), 0xb4);
    const auto sign = inverse ? _mm256_setr_ps(0, 0, -0.f, 0, -0.f, -0.f, 0, -0.f)
                              : _mm256_setr_ps(0, 0, 0, -0.f, -0.f, -0.f, -0.f, 0);
    return lo + _mm256_xor_ps(hi, sign);
}

template<bool inverse>
AXON_FFT_TARGET inline void eight(float* x, const float* table, size_t n) noexcept {
    const float r = table[6];
    const auto wr = _mm256_setr_ps(1, 1, r, r, 0, 0, -r, -r);
    const auto wi = _mm256_setr_ps(0, 0, -r, -r, -1, -1, -r, -r);
    for (size_t i = 0; i < 2 * n; i += 16) {
        const auto a = four<inverse>(x + i);
        const auto b = product(four<inverse>(x + i + 8), wr, inverse ? negate(wi) : wi);
        _mm256_storeu_ps(x + i, a + b);
        _mm256_storeu_ps(x + i + 8, a - b);
    }
}

template<bool inverse>
AXON_FFT_TARGET inline void eight(double* x, const double* table, size_t n) noexcept {
    for (size_t i = 0; i < 2 * n; i += 8) {
        const auto a = load(x + i), b = load(x + i + 4);
        const auto u = _mm256_permute2f128_pd(a, b, 0x20);
        const auto v = _mm256_permute2f128_pd(a, b, 0x31);
        const auto lo = _mm256_permute2f128_pd(u + v, u - v, 0x20);
        const auto hi = _mm256_permute_pd(_mm256_permute2f128_pd(u + v, u - v, 0x31), 0x6);
        const auto sign = inverse ? _mm256_setr_pd(0, 0, -0., 0) : _mm256_setr_pd(0, 0, 0, -0.);
        const auto z = _mm256_xor_pd(hi, sign);
        _mm256_storeu_pd(x + i, lo + z);
        _mm256_storeu_pd(x + i + 4, lo - z);
    }
    const auto w = load(table + 4);
    const auto wr = real(w), wi = imag(w);
    for (size_t i = 0; i < 2 * n; i += 16) {
        const auto a = load(x + i);
        const auto b = product(load(x + i + 8), wr, inverse ? negate(wi) : wi);
        const auto c = load(x + i + 4);
        const auto d = product(load(x + i + 12), wi, inverse ? wr : negate(wr));
        _mm256_storeu_pd(x + i, a + b);
        _mm256_storeu_pd(x + i + 8, a - b);
        _mm256_storeu_pd(x + i + 4, c + d);
        _mm256_storeu_pd(x + i + 12, c - d);
    }
}

// Split the packed half-length complex FFT into real bins. One packet
// holds four FP32 pairs or two FP64 pairs. The opposite half is visited
// in reverse pair order, preserving the real and imaginary component order.
AXON_FFT_TARGET inline auto reverse_pairs(__m256 v) noexcept {
    return _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(v), 0x1b));
}
AXON_FFT_TARGET inline auto reverse_pairs(__m256d v) noexcept {
    return _mm256_permute2f128_pd(v, v, 0x01);
}
AXON_FFT_TARGET inline auto conjugate(__m256 v) noexcept {
    return _mm256_xor_ps(v, _mm256_setr_ps(0, -0.f, 0, -0.f, 0, -0.f, 0, -0.f));
}
AXON_FFT_TARGET inline auto conjugate(__m256d v) noexcept {
    return _mm256_xor_pd(v, _mm256_setr_pd(0, -0., 0, -0.));
}
// Subtract the imaginary components in their scalar order (im - ei).
// Conjugating the entire difference would negate a zero result as well.
AXON_FFT_TARGET inline auto mirror_bin(__m256 e, __m256 z) noexcept {
    return _mm256_blend_ps(e, z, 0xaa) - _mm256_blend_ps(z, e, 0xaa);
}
AXON_FFT_TARGET inline auto mirror_bin(__m256d e, __m256d z) noexcept {
    return _mm256_blend_pd(e, z, 0xa) - _mm256_blend_pd(z, e, 0xa);
}
template<bool inverse, class T>
AXON_FFT_TARGET void split_middle(const T* in, T* out, const T* table, size_t n) noexcept {
    constexpr size_t width = 32 / sizeof(T);
    const size_t h = n / 2;
    for (size_t j = width; j < h; j += width) {
        const size_t mirror = n - j - width + 2;
        const auto a = load(in + j);
        const auto b = conjugate(reverse_pairs(load(in + mirror)));
        const auto w = load(table + h + j);
        const auto e = (a + b) * T{0.5};
        const auto d = (a - b) * T{0.5};
        const auto z = product(d, imag(w), inverse ? real(w) : negate(real(w)));
        store<false>(out + j, e + z, T{});
        store<false>(out + mirror, reverse_pairs(mirror_bin(e, z)), T{});
    }
}
