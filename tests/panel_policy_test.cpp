#include "../src/panel_policy.hpp"
#include <axon/math.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace axon::detail;
using axon::hardware::CacheGeometry;
using axon::hardware::Profile;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

axon_numeric_options product(unsigned precision = 64) {
    axon_numeric_options o = AXON_NUMERIC_OPTIONS_INIT;
    o.op = AXON_NUMERIC_MATMUL;
    o.m = o.k = o.n = o.lda = o.ldb = 128;
    o.precision = precision;
    return o;
}

template<class T>
void check_results(const Profile& hw, axon_numeric_options o, std::string_view variant) {
    const auto ref = select_panel(o, hw, PanelMode::snapshot, "default");
    auto selected = select_panel(o, hw, PanelMode::snapshot, variant);
    if (!ref.kernel.run) {
        check(!selected.kernel.run, "candidate bypassed ISA check");
        return;
    }
    if (variant == "tile3x16" && !(hw.avx2 && ref.kernel.fused)) {
        check(!selected.kernel.run, "fixed tile requires AVX2 and FMA");
        return;
    }
    check(selected.kernel.run && selected.variant == variant, "missing snapshot candidate");
    auto& layout = selected.layout;
    const auto bytes = layout.bytes(o);
    check(!select_panel(o, hw, PanelMode::snapshot, variant, bytes - 1).kernel.run,
          "over-budget candidate was accepted");
    check(select_panel(o, hw, PanelMode::snapshot, variant, bytes).kernel.run,
          "exact budget was rejected");
    if (variant == "tile3x16" || variant == "tile6") {
        check(layout.width == 16 && layout.depth == std::min<std::uint64_t>(128, o.k),
              "wrong K depth or stripe width");
        check(selected.rows == (variant == "tile3x16" ? 3u : 6u), "wrong register tile");
    }
    if (variant.starts_with("prefetch"))
        check(layout.prefetch == unsigned(variant.back() - '0'), "wrong prefetch distance");
    if (variant == "padded")
        check(layout.pitch > o.n && layout.pitch * sizeof(T) % 64 == 0 &&
              bytes == o.k * layout.pitch * sizeof(T), "padded snapshot extent");
    else check(bytes == o.k * o.n * sizeof(T), "compact snapshot extent");

    // Scalar-aligned but not packet-aligned. The original B can be overwritten
    // before any snapshot execution. No padding is required on its final row.
    constexpr T guard = -123456;
    std::vector<T> a((o.m - 1) * o.lda + o.k + 1);
    std::vector<T> b((o.k - 1) * o.ldb + o.n + 1);
    std::vector<T> c(o.m * o.n + 2, guard), ref_c(o.m * o.n);
    std::vector<T> reference_buffer(o.k * o.n), workspace(bytes / sizeof(T) + 2, guard);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = T(int(i % 31) - 15) / 9;
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = T(int(i % 39) - 19) / 11;
    auto reference = ref.layout;
    reference.buffer = reference_buffer.data();
    reference.snapshot(o, b.data() + 1);
    layout.buffer = workspace.data() + 1;
    layout.snapshot(o, b.data() + 1);
    std::fill(b.begin(), b.end(), std::numeric_limits<T>::quiet_NaN());
    for (int i = 0; i < 2; ++i) {
        a.back() += 1;
        ref.kernel.run(o, &reference, a.data() + 1, nullptr, ref_c.data());
        selected.kernel.run(o, &layout, a.data() + 1, nullptr, c.data() + 1);
        check(std::equal(ref_c.begin(), ref_c.end(), c.begin() + 1),
              "candidate changed results or reused old output");
        check(c.front() == guard && c.back() == guard &&
              workspace.front() == guard && workspace.back() == guard, "panel overrun");
    }
}
} // namespace

int main() {
    Profile hw;
    hw.avx2 = axon_math_kernels_v1(1) & AXON_MATH_KERNEL_AVX2;
    hw.neon = axon_math_kernels_v1(1) & AXON_MATH_KERNEL_NEON;
    hw.fma = true; // Even an overoptimistic profile must pass the math DSO's own ISA check.
    hw.line_bytes = 64;
    hw.l1d_bytes = 32768;
    hw.l2_bytes = 262144;
    CacheGeometry geometry{};
    geometry.l1d_line_bytes = 64;
    geometry.l1d_sets = 64;
    geometry.l1d_ways = 8;
    const auto o = product();
    const auto base = select_panel(o, hw, PanelMode::snapshot, "auto", SIZE_MAX, geometry);
    if (base.kernel.run) {
        check(std::string_view(base.variant) == "default" && base.rows == 4 &&
              base.layout.width == 32 && base.layout.depth == 64 &&
              !base.layout.prefetch && !base.layout.pitch, "unmeasured auto changed defaults");
        check(base.conflict && base.sets_used == 4 && base.lines_per_set == 16, "conflict model");
        auto strided = o;
        strided.ldb = 136;
        const auto alt = select_panel(strided, hw, PanelMode::snapshot, "auto", SIZE_MAX, geometry);
        check(!alt.conflict && alt.sets_used == 64 && alt.lines_per_set == 1, "spread model");
        strided.ldb = 129;
        check(!select_panel(strided, hw, PanelMode::snapshot, "auto", SIZE_MAX, geometry).sets_used,
              "sub-line stride predicted a whole-line index");
        strided.ldb = 512; // 4 KiB pitch uses a depth of 32 in the original blocked kernel.
        const auto page = select_panel(strided, hw, PanelMode::snapshot, "auto", SIZE_MAX, geometry);
        check(page.conflict && page.sets_used == 1 && page.lines_per_set == 32, "page stride");
        check(!select_panel(o, hw, PanelMode::snapshot, "auto").sets_used, "unknown geometry");
        auto no_line = hw;
        no_line.line_bytes = 0;
        check(!select_panel(o, no_line, PanelMode::snapshot, "padded").kernel.run,
              "padding requires known cache line size");
    }
    check(!select_panel(o, hw, PanelMode::snapshot, "unknown").kernel.run, "unknown variant");
    for (auto mode : {PanelMode::live, PanelMode::direct}) {
        for (auto v : {"tile3x16", "tile6", "padded"})
            check(!select_panel(o, hw, mode, v).kernel.run, "snapshot on a mutable operand");
    }
    auto no_fma = hw;
    no_fma.fma = false;
    check(!select_panel(o, no_fma, PanelMode::snapshot, "tile3x16").kernel.run, "ignored profile");
    for (auto field : {&axon_numeric_options::m, &axon_numeric_options::k,
                       &axon_numeric_options::n, &axon_numeric_options::lda, &axon_numeric_options::ldb}) {
        auto other = o;
        ++(other.*field);
        check(!select_panel(other, hw, PanelMode::snapshot, "tile3x16").kernel.run, "wrong shape");
    }
    check(!select_panel(product(32), hw, PanelMode::snapshot, "tile3x16").kernel.run,
          "fixed FP64 kernel accepted FP32");
    auto huge = o;
    huge.m = 4;
    huge.k = huge.lda = PTRDIFF_MAX / sizeof(double) / 128;
    check(!select_panel(huge, hw, PanelMode::snapshot, "padded").kernel.run, "padding overflow");
    huge.ldb = UINT64_MAX;
    check(!select_panel(huge, hw, PanelMode::snapshot, "default").kernel.run, "stride overflow");
    check_results<double>(hw, o, "tile3x16");
    for (auto variant : {"tile6", "padded", "prefetch2", "prefetch4", "prefetch8"}) {
        auto odd = o;
        odd.m = 17; odd.k = 131; odd.n = 133; odd.lda = 134; odd.ldb = 136;
        check_results<double>(hw, o, variant);
        check_results<double>(hw, odd, variant);
        odd.precision = 32;
        check_results<float>(hw, odd, variant);
    }
}
