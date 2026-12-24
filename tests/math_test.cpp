#include <axon/math.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <source_location>
#include <stdexcept>
#include <string>

namespace {
using View = axon_i64_view_v1;
using I64 = std::int64_t;
using U64 = std::uint64_t;
using Location = std::source_location;
constexpr auto fill = axon_math_fill_forward_positive_i64_v1;
constexpr U64 width = sizeof(I64);
constexpr I64 low = std::numeric_limits<I64>::min();
constexpr I64 high = std::numeric_limits<I64>::max();
static_assert(noexcept(fill(nullptr, nullptr, 0, nullptr, 0)));

void check(bool ok, const char* message, Location at = Location::current()) {
    if (!ok) throw std::runtime_error(std::string(message) + " at line " + std::to_string(at.line()));
}

void positive_carry() {
    constexpr std::array<I64, 9> input{0, low, 0, 101, 0, high, -1, 1, low};
    constexpr std::array<I64, 3> seed{100, -25, 300};
    constexpr std::array<I64, 9> seeded{100, 0, 300, 101, 0, high, 101, 1, high};
    constexpr std::array<I64, 9> unseeded{0, 0, 0, 101, 0, high, 101, 1, high};
    for (U64 step : {1U, 5U}) {
        // A contiguous matrix and one field of an interleaved five-field matrix.
        std::array<I64, 41> data;
        data.fill(777);
        for (std::size_t i = 0; i < input.size(); ++i) data[i * step] = input[i];
        auto original = data;
        View view{sizeof(View), 1, data.data(), (8 * step + 1) * width, 3, 3,
                  3 * step * width, step * width};
        for (bool use_seed : {false, true}) {
            std::array<I64, 11> output;
            output.fill(-42);
            const auto code = fill(&view, use_seed ? seed.data() : nullptr, use_seed ? 3 : 0,
                                   output.data() + 1, 9);
            check(code == AXON_OK, "valid view rejected");
            const auto& expected = use_seed ? seeded : unseeded;
            check(std::equal(expected.begin(), expected.end(), output.begin() + 1), "bad carry");
            check(output.front() == -42 && output.back() == -42, "output guard overwritten");
            check(data == original, "input changed");
        }
    }

    // Adjacent buffers are disjoint even if extent_bytes includes the output.
    std::array<I64, 3> adjacent{high, low, -1};
    View single{sizeof(View), 1, adjacent.data() + 1, 2 * width, 1, 1, width, width};
    check(fill(&single, adjacent.data(), 1, adjacent.data() + 2, 1) == AXON_OK,
          "disjoint adjacent buffers rejected");
    check(adjacent == std::array<I64, 3>{high, low, high}, "bad single-element fill");
}

void invalid_layouts() {
    std::array<I64, 64> arena;
    arena.fill(-42);
    auto* seed = arena.data() + 8;
    auto* input = arena.data() + 24;
    auto* output = arena.data() + 40;
    seed[0] = 90;
    input[5] = high;
    const View valid{sizeof(View), 1, input, 9 * width, 3, 3, 3 * width, width};
    auto reject = [&](const View* view, const I64* prior, U64 n, I64* out, U64 count,
                      Location at = Location::current()) {
        const auto before = arena;
        const auto rc = fill(view, prior, n, out, count);
        check(rc != AXON_OK, "invalid call succeeded", at);
        check(arena == before, "failed call modified storage", at);
    };
    auto bad_field = [&](auto member, auto value, Location at = Location::current()) {
        auto changed = valid;
        changed.*member = value;
        reject(&changed, seed, 3, output, 9, at);
    };

    reject(nullptr, seed, 3, output, 9);
    bad_field(&View::struct_size, sizeof(View) - 1);
    bad_field(&View::struct_size, sizeof(View) + 1);
    bad_field(&View::abi_version, 2);
    bad_field(&View::data, nullptr);
    bad_field(&View::rows, 0);
    bad_field(&View::cols, 0);
    bad_field(&View::row_stride_bytes, 0);
    bad_field(&View::col_stride_bytes, 0);
    View single{sizeof(View), 1, input, width, 1, 1, width, width};
    auto misaligned = single;
    misaligned.row_stride_bytes += 1;
    reject(&misaligned, nullptr, 0, output, 1);
    misaligned = single;
    misaligned.col_stride_bytes += 1;
    reject(&misaligned, nullptr, 0, output, 1);
    bad_field(&View::row_stride_bytes, 2 * width);
    bad_field(&View::extent_bytes, valid.extent_bytes - 1);
    reject(&valid, nullptr, 3, output, 9);
    reject(&valid, seed, 0, output, 9);
    reject(&valid, seed, 2, output, 9);
    reject(&valid, seed, 4, output, 9);
    reject(&valid, seed, 3, nullptr, 9);
    reject(&valid, seed, 3, output, 8);
    reject(&valid, seed, 3, output, 10);

    alignas(View) std::array<std::byte, sizeof(View) + 1> descriptor{};
    std::memcpy(descriptor.data() + 1, &valid, sizeof(valid));
    reject(reinterpret_cast<const View*>(descriptor.data() + 1), seed, 3, output, 9);
    auto unaligned = [](I64* p) { return reinterpret_cast<I64*>(reinterpret_cast<std::byte*>(p) + 1); };
    bad_field(&View::data, unaligned(input));
    reject(&valid, unaligned(seed), 3, output, 9);
    reject(&valid, seed, 3, unaligned(output), 9);

    // Exact alias and one-element overlap in both directions.
    for (auto* out : {input, input - 8, input + 8, seed, seed - 8, seed + 2})
        reject(&valid, seed, 3, out, 9);
    reject(&single, nullptr, 0, reinterpret_cast<I64*>(&single), 1);
    check(single.struct_size == sizeof(View) && single.abi_version == 1, "descriptor overwritten");

    constexpr U64 half = U64{1} << 63;
    bad_field(&View::row_stride_bytes, half);          // Row offset multiplication.
    bad_field(&View::col_stride_bytes, half);          // Column offset multiplication.
    bad_field(&View::row_stride_bytes, half - width);  // Sum of the offsets.
    View last{sizeof(View), 1, input, 9 * width, 3, 2, half - width, width};
    reject(&last, seed, 2, output, 6);                 // Last offset plus element width.
    View product{sizeof(View), 1, input, 9 * width, half + 1, 2, 2 * width, width};
    reject(&product, nullptr, 0, output, 2);           // rows * cols wraps to two.
    View bytes{sizeof(View), 1, input, 9 * width, (U64{1} << 61) + 1, 1, width, width};
    reject(&bytes, nullptr, 0, output, bytes.rows);    // Element count fits, byte count overflows.

    // Aligned addresses with a wrapping end. None may be dereferenced.
    auto* near_end = reinterpret_cast<I64*>(std::numeric_limits<std::uintptr_t>::max() - width + 1);
    reject(reinterpret_cast<const View*>(near_end), seed, 3, output, 9);
    bad_field(&View::extent_bytes, std::numeric_limits<U64>::max());
    bad_field(&View::data, near_end);
    reject(&valid, near_end, 3, output, 9);
    reject(&valid, seed, 3, near_end, 9);
}
}  // namespace

int main() try {
    positive_carry();
    invalid_layouts();
    std::cout << "PASS i64 ABI, positive carry, strides, bounds, overflow and alias rejection\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
