// The same root supplies two butterflies. Multiplication by +/-i rotates
// the first quarter of the roots to obtain the second quarter.
template<bool inverse, bool normalize, class T>
AXON_FFT_TARGET inline void stage(T* __restrict__ x, const T* table, size_t n, size_t m) noexcept {
    const auto h = m / 2;
    const T scale = normalize ? T{1} / static_cast<T>(n) : T{1};
    for (size_t i = 0; i < 2 * n; i += 2 * m) {
        for (size_t j = 0; j < h; j += 32 / sizeof(T)) {
            auto* a = x + i + j;
            const auto w = load(table + h + j);
            const auto wr = real(w), wi = imag(w);
            const auto u = load(a), v = load(a + h);
            const auto b = product(load(a + m), wr, inverse ? negate(wi) : wi);
            const auto d = product(load(a + m + h), wi, inverse ? wr : negate(wr));
            store<normalize>(a, u + b, scale);
            store<normalize>(a + m, u - b, scale);
            store<normalize>(a + h, v + d, scale);
            store<normalize>(a + m + h, v - d, scale);
        }
    }
}

// Fuse stages m and 2m. A,B,C,D denote four packets spaced by m real
// scalars. Both first-stage butterflies use W_m. The second pair needs
// W_2m and its +/-i rotation, so no expanded twiddle table is needed.
template<bool inverse, bool normalize, class T, class V>
AXON_FFT_TARGET inline void radix4(T* a, size_t m, V wr, V wi, const T* root, T scale) noexcept {
    const auto u = load(a), v = load(a + 2 * m);
    const auto b = product(load(a + m), wr, wi);
    const auto d = product(load(a + 3 * m), wr, wi);
    const auto w = load(root);
    const auto r = real(w), i = imag(w);
    const auto z = product(v + d, r, inverse ? negate(i) : i);
    const auto t = product(v - d, i, inverse ? r : negate(r));
    store<normalize>(a, u + b + z, scale);
    store<normalize>(a + m, u - b + t, scale);
    store<normalize>(a + 2 * m, u + b - z, scale);
    store<normalize>(a + 3 * m, u - b - t, scale);
}

template<bool inverse, bool normalize, class T>
AXON_FFT_TARGET inline void pair_stages(T* __restrict__ x, const T* table, size_t n, size_t m) noexcept {
    const auto h = m / 2;
    const T scale = normalize ? T{1} / static_cast<T>(n) : T{1};
    for (size_t i = 0; i < 2 * n; i += 4 * m) {
        for (size_t j = 0; j < h; j += 32 / sizeof(T)) {
            const auto w = load(table + h + j);
            const auto wr = real(w), wi = imag(w);
            auto* a = x + i + j;
            const auto* root = table + m + j;
            radix4<inverse, normalize>(a, m, wr, inverse ? negate(wi) : wi, root, scale);
            radix4<inverse, normalize>(a + h, m, wi, inverse ? wr : negate(wr), root + h, scale);
        }
    }
}

// Run the inner stages in cache-sized tiles. The input has already
// been permuted, so all transforms within a tile are independent.
template<bool inverse, class T>
AXON_FFT_TARGET [[gnu::noinline]] void stages(T* __restrict__ x, const T* table, size_t n) noexcept {
    constexpr size_t tile = 512;
    const size_t points = std::min(n, tile);
    size_t m = 16;
    for (size_t i = 0; i < 2 * n; i += 2 * points) {
        auto* a = x + i;
        eight<inverse>(a, table, points);
        m = 16;
        for (; 2 * m <= points && 2 * m < n; m *= 4)
            pair_stages<inverse, false>(a, table, points, m);
    }
    for (; 2 * m < n; m *= 4)
        pair_stages<inverse, false>(x, table, n, m);
    if (m == n) stage<inverse, inverse>(x, table, n, m);
    else pair_stages<inverse, inverse>(x, table, n, m);
}
