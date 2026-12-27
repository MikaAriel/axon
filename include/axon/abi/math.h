/* Synchronous AXON Math. All lengths are native-endian element counts
 * unless named *_bytes. Callers own all buffers and keep them live for
 * the entire call. No function retains pointers or allocates workspace. */
#ifndef AXON_ABI_MATH_H
#define AXON_ABI_MATH_H

#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#define AXON_NOEXCEPT noexcept
#else
#define AXON_NOEXCEPT
#endif

typedef struct axon_i64_view_v1 {
    uint32_t struct_size;
    uint32_t abi_version;
    const int64_t *data;
    uint64_t extent_bytes;
    uint64_t rows;
    uint64_t cols;
    uint64_t row_stride_bytes;
    uint64_t col_stride_bytes;
} axon_i64_view_v1;

enum {
    AXON_OK = 0, AXON_BAD_ABI = 1, AXON_BAD_LAYOUT = 2, AXON_OVERFLOW = 3,
    AXON_ALIAS = 4, AXON_INTERNAL = 5
};

enum {
    AXON_MATH_KERNEL_AUTO = 0,
    AXON_MATH_KERNEL_BASELINE = 1u << 0, AXON_MATH_KERNEL_AVX2 = 1u << 1,
    AXON_MATH_KERNEL_NEON = 1u << 2, AXON_MATH_KERNEL_MASK = 1u << 3
};

/* Diagnostics allocate nothing. Strings belong to the loaded library.
 * Build ID is "unknown" when the build system did not supply one.
 * available=0 lists compiled kernels, 1 lists executable kernels, else 0.
 * path reports the v1 dispatch choice for a valid view with this column
 * stride, or "invalid" for zero or non-integral element strides. */
const char *axon_math_build_id_v1(void) AXON_NOEXCEPT;
uint32_t axon_math_kernels_v1(uint32_t available) AXON_NOEXCEPT;
const char *axon_math_path_v1(uint64_t col_stride_bytes) AXON_NOEXCEPT;

/* Per column, each positive value replaces the last. Before the first, use
 * a positive seed or zero. The seed row is not part of the output.
 * No allocation or retained pointer. Optional seed is NULL with count zero
 * or a contiguous vector of cols entries. Output is a disjoint row-major
 * buffer with exactly rows * cols elements. On error discard the output. */
int32_t axon_math_fill_forward_positive_i64_v1(
    const axon_i64_view_v1 *input,
    const int64_t *seed, uint64_t seed_count,
    int64_t *output, uint64_t output_count) AXON_NOEXCEPT;

/* Numeric kernels accept AUTO, BASELINE, AVX2 or NEON individually. AUTO
 * dispatches on precision, size and CPU support. Unavailable or unknown
 * requests return AXON_INTERNAL. Path queries return static strings, or
 * "invalid" for unsupported shapes/kernels. Small shapes may use baseline.
 * Floating-point rounding can differ across implementations.
 *
 * Row-major out[m,n] = a[m,k] * b[k,n]. All dimensions are positive.
 * Strides count elements between successive rows, columns are contiguous.
 * Inputs may share storage. Their counts include any padding before the
 * last element. Output must be disjoint and exactly m*n packed elements. */
int32_t axon_math_matmul_f32_v1(
    uint64_t m, uint64_t n, uint64_t k, const float *a, uint64_t a_count, uint64_t a_stride,
    const float *b, uint64_t b_count, uint64_t b_stride, float *out, uint64_t out_count,
    uint32_t kernel) AXON_NOEXCEPT;
int32_t axon_math_matmul_f64_v1(
    uint64_t m, uint64_t n, uint64_t k, const double *a, uint64_t a_count, uint64_t a_stride,
    const double *b, uint64_t b_count, uint64_t b_stride, double *out, uint64_t out_count,
    uint32_t kernel) AXON_NOEXCEPT;
/* v1 queries assume packed inputs. v2 reflects the actual leading
 * dimensions, including the vector increment for an n=1 product. */
const char *axon_math_matmul_path_f32_v2(
    uint64_t m, uint64_t n, uint64_t k, uint64_t a_stride, uint64_t b_stride,
    uint32_t kernel) AXON_NOEXCEPT;
const char *axon_math_matmul_path_f64_v2(
    uint64_t m, uint64_t n, uint64_t k, uint64_t a_stride, uint64_t b_stride,
    uint32_t kernel) AXON_NOEXCEPT;
const char *axon_math_matmul_path_f32_v1(
    uint64_t m, uint64_t n, uint64_t k, uint32_t kernel) AXON_NOEXCEPT;
const char *axon_math_matmul_path_f64_v1(
    uint64_t m, uint64_t n, uint64_t k, uint32_t kernel) AXON_NOEXCEPT;

/* In-place complex FFT for n = 1, 2, 4, ... . Prepare a table of exactly n
 * real scalars once per length and precision. Reuse the unmodified table
 * across calls and threads. Data is exactly 2*n real scalars interleaved
 * [real0, imag0, real1, imag1, ...], disjoint from the table.
 * inverse=0 uses exp(-2*pi*i*j*k/n), inverse=1 uses the opposite sign
 * and scales by 1/n. No normalization on the forward transform. */
int32_t axon_math_fft_prepare_f32_v1(uint64_t n, float *twiddles, uint64_t twiddle_count) AXON_NOEXCEPT;
int32_t axon_math_fft_prepare_f64_v1(uint64_t n, double *twiddles, uint64_t twiddle_count) AXON_NOEXCEPT;
int32_t axon_math_fft_f32_v1(
    uint64_t n, const float *twiddles, uint64_t twiddle_count, float *data, uint64_t data_count,
    uint32_t inverse, uint32_t kernel) AXON_NOEXCEPT;
int32_t axon_math_fft_f64_v1(
    uint64_t n, const double *twiddles, uint64_t twiddle_count, double *data, uint64_t data_count,
    uint32_t inverse, uint32_t kernel) AXON_NOEXCEPT;
const char *axon_math_fft_path_f32_v1(uint64_t n, uint32_t kernel) AXON_NOEXCEPT;
const char *axon_math_fft_path_f64_v1(uint64_t n, uint32_t kernel) AXON_NOEXCEPT;

/* Real FFT reuses the same n-scalar table, with disjoint input and output.
 * Forward maps n real samples to n/2+1 complex bins. All counts below
 * refer to real scalars, including 2*(n/2+1) for the interleaved spectrum.
 * Inverse maps these bins to n real samples and ignores imaginary parts at
 * DC and Nyquist. Path queries identify the internal complex transform. */
int32_t axon_math_rfft_f32_v1(
    uint64_t n, const float *twiddles, uint64_t twiddle_count, const float *input,
    uint64_t input_count, float *output, uint64_t output_count,
    uint32_t inverse, uint32_t kernel) AXON_NOEXCEPT;
int32_t axon_math_rfft_f64_v1(
    uint64_t n, const double *twiddles, uint64_t twiddle_count, const double *input,
    uint64_t input_count, double *output, uint64_t output_count,
    uint32_t inverse, uint32_t kernel) AXON_NOEXCEPT;
const char *axon_math_rfft_path_f32_v1(uint64_t n, uint32_t kernel) AXON_NOEXCEPT;
const char *axon_math_rfft_path_f64_v1(uint64_t n, uint32_t kernel) AXON_NOEXCEPT;

/* The public names share the existing layout and C++ type identity. */
typedef axon_i64_view_v1 axon_i64_view;

#ifdef __cplusplus
}
#endif
#undef AXON_NOEXCEPT
#endif
