// x.n remains the stride of the full output. Only the B view and the
// origin of the result change between stripes.
template<class T, size_t rows>
AXON_MM_TARGET void panels(const axon_numeric_options& o, const void* table,
                           const void* a, const void* b, void* out) noexcept {
    const auto& layout = *static_cast<const axon::detail::PanelLayout*>(table);
    const auto* right = static_cast<const T*>(b);
    const size_t n = o.n, k = o.k;
    for (size_t j = 0; j < n; j += layout.width) {
        const auto width = std::min(layout.width, n - j);
        Product<T> x{size_t(o.m), n, k, size_t(o.lda), size_t(o.ldb),
                     static_cast<const T*>(a), right, static_cast<T*>(out) + j};
        if (layout.mode != axon::detail::PanelMode::snapshot) x.b += j;
        if (layout.mode == axon::detail::PanelMode::live) {
            auto* stripe = static_cast<T*>(layout.buffer);
            for (size_t p = 0; p < k; ++p)
                std::copy_n(x.b + p * x.bs, width, stripe + p * width);
            x.b = stripe;
            x.bs = width;
        } else if (layout.mode == axon::detail::PanelMode::snapshot) {
            x.b = static_cast<const T*>(layout.buffer) + (layout.pitch ? j : j * k);
            x.bs = layout.pitch ? layout.pitch : width;
        }
        for (size_t p = 0; p < k; p += layout.depth) {
            const auto last = std::min(k, p + layout.depth);
            size_t i = 0;
            if constexpr (rows == 4) {
                if (layout.prefetch) {
                    for (; i + rows <= x.m; i += rows)
                        row_tiles<rows, true>(x, i, 0, width, p, last, layout.prefetch);
                }
            }
            for (; i + rows <= x.m; i += rows) row_tiles<rows>(x, i, 0, width, p, last);
            for (; i < x.m; ++i) row_tiles<1>(x, i, 0, width, p, last);
        }
    }
}
