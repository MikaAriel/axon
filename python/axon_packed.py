"""Build static AXIR v1 programs without importing PyTorch.

Matrices are packed row-major FP32. Batches occupy consecutive groups of
rows. Each operation returns a graph-local Value with a two-dimensional shape.

    import numpy as np
    from axon_packed import Graph, Op

    g = Graph((6, 4))
    w = g.weight(np.ones((4, 3), dtype=np.float32))
    y = g.emit(Op.BATCH_MATMUL, g.input, w)
    g.save("example.axir", g.emit(Op.GROUP_SUM, y, batches=2))
"""
from dataclasses import dataclass
from enum import IntEnum
import hashlib
import os
from pathlib import Path
import struct
import tempfile


class Op(IntEnum):
    """AXIR opcode numbers shared with axon/abi/operators.h, plus attention."""
    SUM = 1
    MEAN = 2
    MAX = 3
    MIN = 4
    SOFTMAX = 5
    LAYER_NORM = 8
    RELU = 11
    GELU = 12
    SILU = 13
    ADD = 14
    TRANSPOSE = 15
    BATCH_MATMUL = 16
    BATCH_MATMUL_T = 17
    ADD_BIAS = 18
    ATTENTION = 19
    TANH = 20
    SIGMOID = 21
    MUL = 22
    SOFTPLUS = 23
    RESHAPE = 24
    SLICE_COLS = 25
    REPEAT_ROWS = 26
    BATCH_TRANSPOSE = 27
    SWAP_GROUPS = 28
    BROADCAST_MUL = 29
    BROADCAST_ADD = 30
    WHERE_COLS = 31
    SLICE_ROWS = 32
    GROUP_SUM = 33


_HEADER = struct.Struct("<8sIIIIQ32s")
_SHAPE = struct.Struct("<III")
_OP = struct.Struct("<IIQQQdd")
_NONE = 2**64 - 1
_LIMIT = 2**28
_MAX_COUNT = 4096
_SUPPORTED = frozenset(Op)
_BATCHED = {Op.BATCH_MATMUL, Op.BATCH_MATMUL_T, Op.RESHAPE, Op.SLICE_COLS,
            Op.REPEAT_ROWS, Op.BATCH_TRANSPOSE, Op.SWAP_GROUPS, Op.BROADCAST_MUL,
            Op.BROADCAST_ADD, Op.SLICE_ROWS, Op.GROUP_SUM}
_SLICES = {Op.SLICE_COLS, Op.SLICE_ROWS}


def _check(ok, reason):
    if not ok:
        raise ValueError(f"AXIR v1: {reason}")


def _matrix(shape):
    _check(isinstance(shape, (list, tuple)) and len(shape) == 2
           and all(type(d) is int and 0 < d <= _LIMIT for d in shape)
           and shape[0] * shape[1] <= _LIMIT, "expected a static matrix within shape limits")
    return tuple(shape)


def _write(path, shapes, ops, weights):
    """Serialize validated values, operators and FP32 byte strings atomically."""
    payload = [_SHAPE.pack(s[0] if len(s) == 2 else 1, s[-1], s[-1]) for s in shapes]
    payload.extend(_OP.pack(*op) for op in ops)
    payload.extend(weights)
    digest = hashlib.sha256()
    for section in payload:
        digest.update(section)
    header = _HEADER.pack(b"AXONIR1\0", 1, 32, len(weights), len(ops),
                          sum(map(len, weights)), digest.digest())
    path = Path(path)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(header)
            tmp.writelines(payload)
        os.replace(tmp.name, path)
    except BaseException:
        Path(tmp.name).unlink(missing_ok=True)
        raise


@dataclass(frozen=True, eq=False)
class Value:
    """Opaque operand. Two values of the same shape can be distinct."""
    shape: tuple


def _result(op, a, b, c, n, offset):
    rows, cols = a
    if op == Op.LAYER_NORM:
        _check(b in (None, (1, cols)) and c in (None, (1, cols)), "expected normalization vectors")
    elif op == Op.ATTENTION:
        _check(b is not None and b == c and b[1] == cols <= 32 * 65535,
               "expected matching fixed key and value shapes")
    elif op == Op.WHERE_COLS:
        _check(a == b and c == (1, cols), "expected matching matrices and a column mask")
    elif op in (Op.BATCH_MATMUL, Op.BATCH_MATMUL_T):
        _check(b is not None and c is None and rows % n == b[0] % n == 0,
               "invalid packed matrix batches")
        inner, width = b[0] // n, b[1]
        if op == Op.BATCH_MATMUL_T:
            inner, width = width, inner
        _check(cols == inner, "matrix product shape mismatch")
        return rows, width
    elif op in (Op.ADD, Op.MUL, Op.ADD_BIAS):
        _check(c is None and b == ((1, cols) if op == Op.ADD_BIAS else a),
               "invalid pointwise shape or bias")
    elif op in (Op.BROADCAST_MUL, Op.BROADCAST_ADD):
        _check(b is not None and c is None and b[1] in (1, cols) and rows % (b[0] * n) == 0,
               "invalid repeated row broadcast")
    else:
        _check(b is None and c is None, "unexpected operand for unary operation")
        if op in (Op.SUM, Op.MEAN, Op.MIN, Op.MAX):
            return rows, 1
        if op == Op.TRANSPOSE:
            return cols, rows
        if op == Op.RESHAPE:
            _check((rows * cols) % n == 0, "reshape changes the element count")
            return (rows * cols) // n, n
        if op in _SLICES:
            by_row = op == Op.SLICE_ROWS
            _check(offset + n <= (rows if by_row else cols), "slice out of bounds")
            return (n, cols) if by_row else (rows, n)
        if op == Op.REPEAT_ROWS:
            return rows * n, cols
        if op in (Op.BATCH_TRANSPOSE, Op.SWAP_GROUPS, Op.GROUP_SUM):
            _check(rows % n == 0, "incomplete row groups")
            if op == Op.BATCH_TRANSPOSE:
                return n * cols, rows // n
            if op == Op.GROUP_SUM:
                return rows // n, cols
    return a


class Graph:
    """One changing matrix, immutable weights and a single final output."""

    def __init__(self, shape):
        self._input = Value(_matrix(shape))
        self._values = {self._input}
        self._weights = {}
        self._size = 0
        self._ops = []

    @property
    def input(self):
        return self._input

    def weight(self, array):
        """Snapshot a packed NumPy FP32 matrix or vector. A vector becomes one row."""
        import numpy as np
        _check(type(array) is np.ndarray and array.dtype == np.dtype("<f4")
               and array.ndim in (1, 2), "expected an FP32 weight matrix or vector")
        shape = _matrix((1, array.size) if array.ndim == 1 else array.shape)
        _check(array.strides == ((4,) if array.ndim == 1 else (4 * shape[1], 4)),
               "expected packed weight strides")
        _check(len(self._weights) < _MAX_COUNT and self._size + array.nbytes <= 2**30,
               "weight budget exceeded")
        _check(np.isfinite(array).all(), "non-finite weight")
        value = Value(shape)
        self._weights[value] = array.tobytes()
        self._size += array.nbytes
        self._values.add(value)
        return value

    def emit(self, op, a, b=None, c=None, *, batches=1, epsilon=1e-5, scale=1.0):
        """Append an operator and infer its packed result shape.

        batches is the number of matrices for products and batch transpose,
        the outer group count for SWAP_GROUPS, the result width for RESHAPE,
        the copy count for REPEAT_ROWS, the row run length for broadcast and
        GROUP_SUM, or the slice length. Slices use scale as a zero-based offset.
        """
        _check(len(self._ops) < _MAX_COUNT, "too many operators")
        _check(type(op) in (int, Op) and op in _SUPPORTED, "unsupported operator")
        op = Op(op)
        operands = (a, b, c)
        _check(a is not None and all(v is None or (type(v) is Value and v in self._values)
                                     for v in operands), "invalid or foreign operand")
        _check(type(batches) is int and 0 < batches <= _LIMIT and (op in _BATCHED or batches == 1),
               "invalid batch or grouping count")
        _check(type(epsilon) in (int, float) and 2**-149 <= epsilon <= float.fromhex("0x1.fffffep+127")
               and (op == Op.LAYER_NORM or epsilon == 1e-5), "invalid epsilon")
        _check(type(scale) in (int, float) and
               (0 <= scale < _LIMIT and scale == int(scale) if op in _SLICES else scale == 1),
               "expected a nonnegative integer slice offset or unit scale")
        if op == Op.ATTENTION:
            _check(not self._ops and a is self._input and b in self._weights and c in self._weights,
                   "attention requires the input and fixed keys and values")
        else:
            _check(not self._ops or self._ops[0][1] != Op.ATTENTION, "attention must be standalone")
        shapes = [v.shape if v is not None else None for v in operands]
        value = Value(_matrix(_result(op, *shapes, batches, scale)))
        self._ops.append((value, op, batches, operands, epsilon, scale))
        self._values.add(value)
        return value

    def save(self, path, output=None):
        """Validate all uses and write the last operator's result as the graph output."""
        _check(self._ops and (output is None or output is self._ops[-1][0]),
               "expected the final operator result")
        # AXIR numbers all constants before all operators, even when the
        # caller introduced a weight after an intermediate value.
        ids = {self._input: 0}
        ids.update((weight, i) for i, weight in enumerate(self._weights, 1))
        used = set()
        ops = []
        for result, op, batches, operands, epsilon, scale in self._ops:
            used.update(v for v in operands if v is not None)
            ops.append((op, batches, *(ids.get(v, _NONE) for v in operands), epsilon, scale))
            ids[result] = len(ids)
        _check(len(used) == len(ids) - 1, "unused input, weight or node")
        _write(path, [v.shape for v in ids], ops, list(self._weights.values()))
