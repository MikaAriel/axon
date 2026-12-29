#ifndef AXON_ABI_OPERATORS_H
#define AXON_ABI_OPERATORS_H
#include "array.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Synchronous, dense real CUDA matrices. Reductions are by row.
 * Mask entries equal to zero exclude a position. An empty mask row gives
 * zeros. Batched matrices are packed vertically, with a common batch count.
 * The caller owns the independent output and keeps all operands alive. */
enum axon_cuda_op {
    AXON_OP_SUM = 1, AXON_OP_MEAN, AXON_OP_MAX, AXON_OP_MIN,
    AXON_OP_SOFTMAX, AXON_OP_MASKED_SOFTMAX, AXON_OP_MASKED_POOL,
    AXON_OP_LAYER_NORM, AXON_OP_RMS_NORM, AXON_OP_ADD_LAYER_NORM,
    AXON_OP_RELU, AXON_OP_GELU, AXON_OP_SILU, AXON_OP_ADD,
    AXON_OP_TRANSPOSE, AXON_OP_BATCH_MATMUL, AXON_OP_BATCH_MATMUL_T,
    AXON_OP_ADD_BIAS, /* [M,N] plus a [1,N] column bias, rounded in the input precision. */
    AXON_OP_TANH = 20, AXON_OP_SIGMOID, AXON_OP_MUL, /* elementwise, equal shapes */
    AXON_OP_SOFTPLUS, /* beta=1, threshold=20 */
    /* Packed real FP32 operations, at most 2^28 elements per matrix.
     * Unused batches, epsilon and scale must be 1, 1e-5 and 1 respectively.
     * Slices take a zero-based integer offset in scale and a count in batches. */
    AXON_OP_RESHAPE = 24, /* batches = new column count */
    AXON_OP_SLICE_COLS,
    AXON_OP_REPEAT_ROWS, /* stack batches copies of the whole matrix */
    AXON_OP_BATCH_TRANSPOSE, /* batches=A, [A*B,C] -> [A*C,B] */
    AXON_OP_SWAP_GROUPS, /* batches=A, [A*B,C] -> [B*A,C] */
    /* b[(i/batches) % b.rows, j % b.cols], b.cols is 1 or a.cols.
     * a.rows must contain an integral number of complete repetitions. */
    AXON_OP_BROADCAST_MUL, AXON_OP_BROADCAST_ADD,
    AXON_OP_WHERE_COLS, /* c[0,j]!=0 selects a[i,j], otherwise b[i,j] */
    AXON_OP_SLICE_ROWS,
    AXON_OP_GROUP_SUM /* sum each group of batches consecutive rows */
};
int32_t axon_array_operator_v1(axon_arrays_v1*, uint32_t op, const axon_array_v1 *a,
    const axon_array_v1 *b, const axon_array_v1 *c, axon_array_v1 *out,
    uint32_t batches, double epsilon, double scale);

/* Fixed bindings. Number all external inputs first, then node results in
 * declaration order. Use UINT64_MAX for absent b or c. The final node
 * writes out. An unused value or a forward reference is an error.
 * A plan retains array storage, but raw borrowed data must remain alive
 * at the same addresses until destruction. Join callers before destroying.
 * One slot per plan. A successful execute waits once and publishes once. */
typedef struct axon_operator_node_v1 {
    uint32_t op, batches;
    uint64_t a, b, c;
    double epsilon, scale;
} axon_operator_node_v1;
typedef struct axon_array_operators_v1 axon_array_operators_v1;
typedef axon_operator_node_v1 axon_operator_node;
typedef axon_array_operators_v1 axon_array_operators;
axon_array_operators_v1 *axon_array_operators_prepare_v1(axon_arrays_v1*,
    const axon_operator_node_v1*, uint64_t node_count, const axon_array_v1 *const *inputs,
    uint64_t input_count, axon_array_v1 *out, uint32_t replay);
int32_t axon_array_operators_execute_v1(axon_array_operators_v1*);
const char *axon_array_operators_diagnostics_v1(const axon_array_operators_v1*);
void axon_array_operators_destroy_v1(axon_array_operators_v1*);
#ifdef __cplusplus
}
#endif
#endif
