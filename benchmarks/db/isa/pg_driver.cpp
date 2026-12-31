// Compare the drivers in separate translation units. Their decoders remain
// private to the benchmark and no production API or ABI change is needed.
#ifdef AXON_BENCH_PREVIOUS
#define open_postgresql open_old
#define AXON_BENCH_DECODER decode_old
#include "pg-old.inc"
#else
#define open_postgresql open_new
#define AXON_BENCH_DECODER decode_new
#include <bit>
#if !defined(__cpp_lib_byteswap) || __cpp_lib_byteswap < 202110L
#error "The byteswap candidate requires std::byteswap"
#endif
static_assert(std::endian::native == std::endian::little, "Use a little-endian host for this comparison");
#include "pg-new.inc"
#endif
#undef open_postgresql

namespace axon::db {
void AXON_BENCH_DECODER(PGresult** results, const BatchView& output) {
    for (std::size_t i = 0; i < output.rows; ++i) decode_row(results[i], output, i);
}
} // namespace axon::db
