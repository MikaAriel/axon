"""Opt-in torch.export lowering for static tensor intermediates.

Keep the last dimension contiguous and flatten earlier axes, in order,
into rows. Materialize a permutation only when it changes value order.
No torch import is needed for an installed native SDK or Graph builder.
"""
import math
import operator
from dataclasses import dataclass

from axon_packed import Graph, Op, Value
from axon_export import _arguments, _check, _children


def _shape(x):
    import torch
    _check(isinstance(x, torch.Tensor) and x.layout == torch.strided
           and x.dtype in (torch.float32, torch.bool), "expected FP32 tensor or constant mask")
    d = tuple(x.shape)
    _check(0 < len(d) <= 4 and all(type(i) is int and i > 0 for i in d)
           and math.prod(d) <= 2**28, "expected static rank 1 to 4 within size limits")
    return d


def _packed(d):
    return math.prod(d[:-1]), d[-1]


def _axis(i, rank):
    _check(type(i) is int and -rank <= i < rank, "axis out of range")
    return i % rank


def _transpose_axes(node, rank):
    _, i, j = _arguments(node, "self dim0 dim1")
    return sorted((_axis(i, rank), _axis(j, rank)))


def _swap_last(d):
    return d[:-2] + (d[-1], d[-2])


@dataclass(frozen=True)
class _Tensor:
    value: Value
    dims: tuple
    mask: bool = False
    # Only the immediately following, sole transpose consumer may see this.
    pretransposed: bool = False


class _Lower:
    def __init__(self, program):
        import torch
        _check(isinstance(program, torch.export.ExportedProgram) and not program.range_constraints,
               "expected a static ExportedProgram")
        program.validate()
        sig = program.graph_signature
        args = [arg for group in _children(program.call_spec.in_spec) for arg in _children(group)]
        users = [i for i, s in enumerate(sig.input_specs) if s.kind.name == "USER_INPUT"]
        _check(len(users) == len(args) == 1 and args[0].is_leaf()
               and len(sig.output_specs) == 1 and program.call_spec.out_spec.is_leaf()
               and sig.output_specs[0].kind.name == "USER_OUTPUT", "expected one input and one output")
        nodes = list(program.graph.nodes)
        n = len(sig.input_specs)
        _check(n <= 4097 and len(nodes) > n, "invalid graph signature")
        self.env = {}
        for i in users + [i for i in range(n) if i != users[0]]:
            node, spec = nodes[i], sig.input_specs[i]
            _check(node.op == "placeholder" and node.name == spec.arg.name, "input binding")
            t = node.meta.get("val")
            d = _shape(t)
            strides = tuple(math.prod(d[j + 1:]) for j in range(len(d)))
            _check(t.stride() == strides, "packed input strides required")
            mask = t.dtype == torch.bool
            if i == users[0]:
                _check(len(d) == 2 and not mask, "expected a matrix input")
                self.g = Graph(d)
                v = self.g.input
            else:
                kind = spec.kind.name
                _check(kind in ("PARAMETER", "BUFFER", "CONSTANT_TENSOR"), "non-tensor input")
                src = program.constants if kind == "CONSTANT_TENSOR" or spec.persistent is False else program.state_dict
                x = src.get(spec.target)
                _check(_shape(x) == d and x.dtype == t.dtype and x.stride() == strides
                       and x.device.type == "cpu", "expected packed CPU weight matching the signature")
                _check(not mask or len(d) == 1, "only column masks are supported")
                v = self.g.weight(x.detach().float().reshape(_packed(d)).numpy())
            self.env[node] = _Tensor(v, d, mask)
        for node in nodes[n:-1]:
            _check(node.op == "call_function", "unsupported node kind")
            out = self.convert(node)
            if isinstance(out, _Tensor):
                t = node.meta.get("val")
                stored = _swap_last(out.dims) if out.pretransposed else out.dims
                _check(out.dims == _shape(t) and t.dtype == torch.float32
                       and out.value.shape == _packed(stored), "result shape or dtype mismatch")
            self.env[node] = out
        _check(nodes[-1].op == "output" and nodes[-2].name == sig.output_specs[0].arg.name,
               "output binding")
        self.result = self.tensor(nodes[-2])
        _check(len(self.result.dims) == 2, "expected a matrix output")

    def tensor(self, node, *, mask=False):
        v = self.env.get(node)
        _check(isinstance(v, _Tensor) and v.mask == mask, "operand kind mismatch")
        return v

    def wrap(self, v, d):
        _check(math.prod(d) == math.prod(v.shape), "reshape extent mismatch")
        if v.shape != _packed(d):
            v = self.g.emit(Op.RESHAPE, v, batches=d[-1])
        return _Tensor(v, d)

    def pointwise(self, node, x, y):
        import numpy as np
        from torch.ops import aten
        add = node.target == aten.add.Tensor
        lhs = self.tensor(x)
        if type(y) in (int, float):
            _check(math.isfinite(y) and abs(y) <= np.finfo(np.float32).max, "invalid scalar")
            rhs = _Tensor(self.g.weight(np.array([y], np.float32)), (1,))
        else:
            rhs = self.tensor(y)
        shape = _shape(node.meta.get("val"))
        if lhs.dims != shape:
            lhs, rhs = rhs, lhs
        _check(lhs.dims == shape and len(rhs.dims) <= len(shape), "unsupported two-sided broadcast")
        other = (1,) * (len(shape) - len(rhs.dims)) + rhs.dims
        _check(all(s == 1 or s == t for s, t in zip(other, shape)), "invalid broadcast")
        a, b = lhs.value, rhs.value
        if a.shape == b.shape:
            return _Tensor(self.g.emit(Op.ADD if add else Op.MUL, a, b), shape)
        if add and b.shape == (1, shape[-1]):
            return _Tensor(self.g.emit(Op.ADD_BIAS, a, b), shape)
        # A packed row pattern can repeat before and after its varying axes.
        axes = [i for i, s in enumerate(other[:-1]) if s != 1]
        repeat = 1
        if axes:
            lo, hi = axes[0], axes[-1] + 1
            _check(other[lo:hi] == shape[lo:hi], "noncontiguous broadcast axes")
            repeat = math.prod(shape[hi:-1])
        op = Op.BROADCAST_ADD if add else Op.BROADCAST_MUL
        return _Tensor(self.g.emit(op, a, b, batches=repeat), shape)

    def convert(self, node):
        import torch
        from torch.ops import aten
        target, emit = node.target, self.g.emit
        if target == operator.getitem:
            seq, idx = _arguments(node, "obj index")
            items = self.env.get(seq)
            _check(type(idx) is int and isinstance(items, tuple) and 0 <= idx < len(items),
                   "expected a static split index")
            x, offset, size = items[idx]
            return _Tensor(emit(Op.SLICE_COLS, x.value, batches=size, scale=offset),
                           x.dims[:-1] + (size,))
        _check(node.args, "expected positional tensor")
        if target == aten.where.self:
            cond, a, b = _arguments(node, "condition self other")
            c, lhs, rhs = self.tensor(cond, mask=True), self.tensor(a), self.tensor(b)
            _check(lhs.dims == rhs.dims and c.dims == (lhs.dims[-1],), "column mask shape")
            return _Tensor(emit(Op.WHERE_COLS, lhs.value, rhs.value, c.value), lhs.dims)
        x = self.tensor(node.args[0])
        a, d = x.value, x.dims
        rank = len(d)
        if target in (aten.unsqueeze.default, aten.reshape.default, aten.view.default):
            _arguments(node, "self dim" if target == aten.unsqueeze.default else "self shape")
            return self.wrap(a, _shape(node.meta.get("val")))
        if target == aten.contiguous.default:
            _, fmt = _arguments(node, "self memory_format", torch.contiguous_format)
            _check(fmt == torch.contiguous_format, "unsupported memory format")
            return x
        if target == aten.expand.default:
            _, _, implicit = _arguments(node, "self size implicit", False)
            out = _shape(node.meta.get("val"))
            _check(implicit is False and d[0] == 1 and len(d) > 1 and out[1:] == d[1:],
                   "expected leading singleton expansion")
            return _Tensor(emit(Op.REPEAT_ROWS, a, batches=out[0]), out)
        if target == aten.select.int:
            _, dim, index = _arguments(node, "self dim index")
            _check(rank >= 2 and _axis(dim, rank) == 0 and type(index) is int
                   and -d[0] <= index < d[0], "expected a leading axis index")
            rows = math.prod(d[1:-1])
            return self.wrap(emit(Op.SLICE_ROWS, a, batches=rows, scale=index % d[0] * rows), d[1:])
        if target == aten.slice.Tensor:
            _, dim, start, end, step = _arguments(node, "self dim start end step", 0, None, None, 1)
            axis = _axis(dim, rank)
            _check(step == 1 and all(v is None or type(v) is int for v in (start, end)),
                   "expected static unit-stride slice")
            lo, hi, _ = slice(start, end).indices(d[axis])
            if lo == 0 and hi == d[axis]:
                return x
            _check(axis == rank - 1 and hi > lo, "expected nonempty final-axis slice")
            return _Tensor(emit(Op.SLICE_COLS, a, batches=hi-lo, scale=lo), d[:-1] + (hi-lo,))
        if target == aten.split_with_sizes.default:
            _, sizes, dim = _arguments(node, "self split_sizes dim", 0)
            _check(_axis(dim, rank) == rank-1 and all(type(n) is int and n > 0 for n in sizes)
                   and sum(sizes) == d[-1], "invalid final-axis split")
            result, offset = [], 0
            for size in sizes:
                result.append((x, offset, size))
                offset += size
            return tuple(result)
        if target == aten.transpose.int:
            axes = _transpose_axes(node, rank)
            if axes[0] == axes[1]:
                return x
            if axes == [rank - 2, rank - 1]:
                value = a if x.pretransposed else emit(Op.BATCH_TRANSPOSE, a, batches=math.prod(d[:-2]))
                return _Tensor(value, _swap_last(d))
            _check(rank == 3 and axes == [0, 1], "unsupported transpose")
            return _Tensor(emit(Op.SWAP_GROUPS, a, batches=d[0]), (d[1], d[0], d[2]))
        if target in (aten.add.Tensor, aten.mul.Tensor):
            if target == aten.add.Tensor:
                lhs, rhs, alpha = _arguments(node, "self other alpha", 1)
                _check(alpha == 1, "scaled add")
            else:
                lhs, rhs = _arguments(node, "self other")
            return self.pointwise(node, lhs, rhs)
        if target == aten.sum.dim_IntList:
            _, dims, keep, dtype = _arguments(node, "self dim keepdim dtype", False, None)
            _check(dtype is None and len(dims) == 1, "expected single-axis sum")
            axis = _axis(dims[0], rank)
            _check(rank >= 2 and axis >= rank-2, "unsupported sum axis")
            v = emit(Op.SUM, a) if axis == rank-1 else emit(Op.GROUP_SUM, a, batches=d[-2])
            return self.wrap(v, d[:axis] + ((1,) if keep else ()) + d[axis+1:])
        if target == aten.softmax.int:
            _, dim, dtype = _arguments(node, "self dim dtype", None)
            axis = _axis(dim, rank)
            _check(dtype is None and axis >= rank-2, "unsupported softmax axis or dtype")
            if axis == rank-1:
                return _Tensor(emit(Op.SOFTMAX, a), d)
            groups = math.prod(d[:-2])
            transposed = emit(Op.BATCH_TRANSPOSE, a, batches=groups)
            normalized = emit(Op.SOFTMAX, transposed)
            # Keep the row softmax in its native orientation when restoring
            # the input order would immediately be undone. Both FX nodes
            # still pass their own argument, dtype and logical shape checks.
            user = node.next
            if (len(node.users) == 1 and user in node.users and user.op == "call_function"
                    and user.target == aten.transpose.int and user.args and user.args[0] is node
                    and _transpose_axes(user, rank) == [rank - 2, rank - 1]):
                return _Tensor(normalized, d, pretransposed=True)
            return _Tensor(emit(Op.BATCH_TRANSPOSE, normalized, batches=groups), d)
        if target in (aten.bmm.default, aten.mm.default):
            _, other = _arguments(node, "self mat2")
            rhs = self.tensor(other)
            _check(rank == len(rhs.dims) == (3 if target == aten.bmm.default else 2)
                   and d[:-2] == rhs.dims[:-2] and d[-1] == rhs.dims[-2], "invalid matrix product")
            v = emit(Op.BATCH_MATMUL, a, rhs.value, batches=math.prod(d[:-2]))
            return _Tensor(v, d[:-1] + (rhs.dims[-1],))
        if target == aten.linear.default:
            _, weight, bias = _arguments(node, "input weight bias", None)
            w = self.tensor(weight)
            _check(len(w.dims) == 2 and d[-1] == w.dims[1], "invalid linear shape")
            v = emit(Op.BATCH_MATMUL_T, a, w.value)
            if bias is not None:
                param = self.tensor(bias)
                _check(param.dims == (w.dims[0],), "expected bias vector")
                v = emit(Op.ADD_BIAS, v, param.value)
            return _Tensor(v, d[:-1] + (w.dims[0],))
        if target == aten.layer_norm.default:
            _, normalized, weight, bias, eps, cudnn = _arguments(
                node, "input normalized_shape weight bias eps cudnn_enable", None, None, 1e-5, True)
            _check(normalized == [d[-1]] and cudnn is True, "unsupported layer normalization")
            def affine(t):
                if t is None:
                    return None
                p = self.tensor(t)
                _check(p.dims == (d[-1],), "expected normalization vector")
                return p.value
            return _Tensor(emit(Op.LAYER_NORM, a, affine(weight), affine(bias), epsilon=eps), d)
        if target == aten.softplus.default:
            _, beta, threshold = _arguments(node, "self beta threshold", 1, 20)
            _check(beta == 1 and threshold == 20, "expected default softplus")
            return _Tensor(emit(Op.SOFTPLUS, a), d)
        if target == aten.gelu.default:
            _, mode = _arguments(node, "self approximate", "none")
            _check(mode == "none", "expected exact gelu")
            return _Tensor(emit(Op.GELU, a), d)
        unary = {aten.relu.default: Op.RELU, aten.silu.default: Op.SILU,
                 aten.tanh.default: Op.TANH, aten.sigmoid.default: Op.SIGMOID}
        if target in unary:
            _arguments(node, "self")
            return _Tensor(emit(unary[target], a), d)
        raise ValueError(f"AXIR v1: unsupported packed operator {target}")


def lower(program, path):
    g = _Lower(program)
    g.g.save(path, g.result.value)
