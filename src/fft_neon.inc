// vld2q and vst2q convert interleaved complex scalars into two registers.
// This packet width matches one 32-byte AVX packet.
template<class V>
struct Packet {
    V re, im;
    Packet operator+(Packet rhs) const noexcept { return {re + rhs.re, im + rhs.im}; }
    Packet operator-(Packet rhs) const noexcept { return {re - rhs.re, im - rhs.im}; }
};
template<class V> inline V real(Packet<V> w) noexcept { return w.re; }
template<class V> inline V imag(Packet<V> w) noexcept { return w.im; }
template<class V> inline V negate(V v) noexcept { return -v; }

using Single = Packet<float32x4_t>;
inline Single load(const float* x) noexcept {
    const auto p = vld2q_f32(x);
    return {p.val[0], p.val[1]};
}
inline Single product(Single v, float32x4_t wr, float32x4_t wi) noexcept {
#if defined(__aarch64__)
    return {vfmsq_f32(vmulq_f32(v.re, wr), v.im, wi), vfmaq_f32(vmulq_f32(v.im, wr), v.re, wi)};
#else
    return {vmlsq_f32(vmulq_f32(v.re, wr), v.im, wi), vmlaq_f32(vmulq_f32(v.im, wr), v.re, wi)};
#endif
}
template<bool normalize>
inline void store(float* x, Single v, float scale) noexcept {
    if constexpr (normalize) v = {vmulq_n_f32(v.re, scale), vmulq_n_f32(v.im, scale)};
    const float32x4x2_t pair{{v.re, v.im}};
    vst2q_f32(x, pair);
}

#if defined(__aarch64__)
using Double = Packet<float64x2_t>;
inline Double load(const double* x) noexcept {
    const auto p = vld2q_f64(x);
    return {p.val[0], p.val[1]};
}
inline Double product(Double v, float64x2_t wr, float64x2_t wi) noexcept {
    return {vfmsq_f64(vmulq_f64(v.re, wr), v.im, wi), vfmaq_f64(vmulq_f64(v.im, wr), v.re, wi)};
}
template<bool normalize>
inline void store(double* x, Double v, double scale) noexcept {
    if constexpr (normalize) v = {vmulq_n_f64(v.re, scale), vmulq_n_f64(v.im, scale)};
    const float64x2x2_t pair{{v.re, v.im}};
    vst2q_f64(x, pair);
}
#endif

template<bool inverse, class T>
inline void eight(T* x, const T* table, size_t n) noexcept {
    prefix<inverse>(x, n);
    const T r = table[6];
    const T roots[8]{1, 0, r, -r, 0, -1, -r, -r};
    for (size_t i = 0; i < 2 * n; i += 16) {
        for (size_t j = 0; j < 8; j += 32 / sizeof(T)) {
            const auto w = load(roots + j);
            auto* a = x + i + j;
            const auto u = load(a);
            const auto v = product(load(a + 8), w.re, inverse ? negate(w.im) : w.im);
            store<false>(a, u + v, T{1});
            store<false>(a + 8, u - v, T{1});
        }
    }
}
