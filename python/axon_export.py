"""Convert a trusted CPU torch.export program to a static AXON IR v1 file.

Only tensor *values* cross the native boundary. A transpose is materialized,
and all results are packed, including results of operations on views. The
program converter records no Python code, names or source paths. The optional
export_model helper traces a trusted module via torch.export before conversion.
Loading a .pt2 file with PyTorch requires trusting its producer.
"""
import argparse
import math
from pathlib import Path


_NONE = 2**64 - 1


def _check(ok, reason):
    if not ok:
        raise ValueError(f"AXIR v1: {reason}")


def _shape(value, *, external=False, vector=False):
    import torch
    _check(isinstance(value, torch.Tensor) and value.dtype == torch.float32
           and value.layout == torch.strided and value.device.type == "cpu",
           "expected a dense FP32 CPU tensor")
    dims = tuple(value.shape)
    _check((len(dims) == 2 or (vector and len(dims) == 1))
           and all(type(d) is int and d > 0 for d in dims) and math.prod(dims) <= 2**28,
           "expected static positive matrix dimensions or a weight vector within limits")
    if external:
        expected = (1,) if len(dims) == 1 else (dims[1], 1)
        _check(value.stride() == expected, "expected packed external strides")
    return dims


def _arguments(node, names, *defaults):
    """Bind the supported schema explicitly. Never ignore an extra argument."""
    names = names.split()
    count = len(node.args)
    _check(count <= len(names) and node.kwargs.keys() <= set(names[count:]),
           f"unsupported arguments for {node.target}")
    args = dict(zip(names[len(names) - len(defaults):], defaults))
    args.update(zip(names, node.args))
    args.update(node.kwargs)
    _check(len(args) == len(names), f"missing argument for {node.target}")
    return tuple(args[k] for k in names)


def _children(spec):
    # Older torch.export releases used a property on TreeSpec.
    return spec.children() if hasattr(spec, "children") else spec.children_specs


class _Graph:
    def __init__(self, program):
        import torch
        _check(isinstance(program, torch.export.ExportedProgram), "expected torch.export.ExportedProgram")
        _check(not program.range_constraints, "dynamic dimensions are unsupported")
        program.validate()
        inputs = program.graph_signature.input_specs
        outputs = program.graph_signature.output_specs
        _check(len(outputs) == 1 and outputs[0].kind.name == "USER_OUTPUT"
               and program.call_spec.out_spec.is_leaf(), "expected one tensor output and no mutations")
        # A flattened graph signature alone also accepts nested containers.
        # Inspect both the positional and keyword arguments of the public call.
        args = [a for group in _children(program.call_spec.in_spec) for a in _children(group)]
        _check(len(args) == 1 and args[0].is_leaf(), "expected a single tensor argument")
        graph = list(program.graph.nodes)
        user = [i for i, spec in enumerate(inputs) if spec.kind.name == "USER_INPUT"]
        _check(len(user) == 1 and len(inputs) <= 4097, "expected one input and at most 4096 weights")
        self.ids = {}
        self.shapes = []
        self.weights = []
        self.ops = []
        self.used = set()
        size = 0
        # Number the changing input first even when the graph lifts weights first.
        changing, = user
        for i in [changing] + [j for j in range(len(inputs)) if j != changing]:
            node, spec = graph[i], inputs[i]
            _check(node.op == "placeholder" and node.name == spec.arg.name, "invalid argument binding")
            dims = _shape(node.meta.get("val"), external=True, vector=i != changing)
            if i != changing:
                _check(spec.kind.name in ("PARAMETER", "BUFFER", "CONSTANT_TENSOR"),
                       "unsupported non-tensor or mutable input")
                src = program.constants if (spec.kind.name == "CONSTANT_TENSOR"
                                            or spec.persistent is False) else program.state_dict
                value = src.get(spec.target)
                _check(_shape(value, external=True, vector=True) == dims,
                       "weight shape does not match the program")
                size += math.prod(dims) * 4
                _check(size <= 2**30, "weight budget exceeded")
                _check(torch.isfinite(value).all().item(), "non-finite weight")
                self.weights.append(value.detach().numpy().astype("<f4", copy=False).tobytes())
            self.ids[node] = len(self.shapes)
            self.shapes.append(dims)

        for node in graph[len(inputs):-1]:
            _check(node.op == "call_function", f"unsupported node {node.op}")
            self.ids[node] = self.lower(node)
            _check(_shape(node.meta.get("val")) == self.shapes[-1], "inconsistent output shape")
        _check(self.ops and graph[-1].op == "output" and graph[-2].name == outputs[0].arg.name
               and self.used == set(range(len(self.shapes)-1)), "unused value or invalid graph result")
        _check(len(self.ops) == 1 or all(op[0] != 19 for op in self.ops),
               "attention requires a standalone graph")

    def ref(self, node):
        _check(node in self.ids, "expected tensor operand")
        return self.ids[node]

    def emit(self, shape, op, a, b=_NONE, c=_NONE, eps=1e-5):
        _check(len(self.ops) < 4096 and math.prod(shape) <= 2**28, "graph or matrix exceeds limits")
        self.used.update(x for x in (a, b, c) if x != _NONE)
        self.ops.append((op, 1, a, b, c, eps, 1.0))
        self.shapes.append(shape)
        return len(self.shapes)-1

    def lower(self, node):
        from torch.ops import aten
        target = node.target
        # Numeric IDs follow include/axon/abi/operators.h. AXIR reserves 19
        # for a standalone SplitAttention plan.
        unary = {aten.relu.default: 11, aten.silu.default: 13,
                 aten.tanh.default: 20, aten.sigmoid.default: 21}
        reductions = {aten.sum.dim_IntList: 1, aten.mean.dim: 2,
                      aten.amax.default: 3, aten.amin.default: 4}

        def matrix(x):
            i = self.ref(x)
            _check(len(self.shapes[i]) == 2, f"{target} requires a matrix")
            return i, self.shapes[i]

        if target in unary:
            x, = _arguments(node, "self")
            a, shape = matrix(x)
            return self.emit(shape, unary[target], a)
        if target is aten.gelu.default:
            x, mode = _arguments(node, "self approximate", "none")
            _check(mode == "none", "only exact GELU is supported")
            a, shape = matrix(x)
            return self.emit(shape, 12, a)
        if target is aten.softplus.default:
            x, beta, threshold = _arguments(node, "self beta threshold", 1, 20)
            _check(beta == 1 and threshold == 20, "only default softplus is supported")
            a, shape = matrix(x)
            return self.emit(shape, 23, a)
        if target in reductions:
            if reductions[target] <= 2:
                x, dims, keep, dtype = _arguments(node, "self dim keepdim dtype", False, None)
                _check(dtype is None, "reduction dtype override")
            else:
                x, dims, keep = _arguments(node, "self dim keepdim", (), False)
            _check(keep is True and dims in ([-1], [1]), "expected a last-axis keepdim reduction")
            a, (m, _) = matrix(x)
            return self.emit((m, 1), reductions[target], a)
        if target is aten.softmax.int:
            x, dim, dtype = _arguments(node, "self dim dtype", None)
            _check(dim in (-1, 1) and dtype is None, "expected last-axis FP32 softmax")
            a, shape = matrix(x)
            return self.emit(shape, 5, a)
        if target is aten.layer_norm.default:
            x, normalized, weight, bias, eps, cudnn = _arguments(
                node, "input normalized_shape weight bias eps cudnn_enable", None, None, 1e-5, True)
            a, shape = matrix(x)
            _check(normalized == [shape[1]] and cudnn is True and type(eps) in (float, int)
                   and 2**-149 <= eps <= float.fromhex("0x1.fffffep+127"), "unsupported LayerNorm")
            b, c = (self.ref(v) if v is not None else _NONE for v in (weight, bias))
            _check(all(j == _NONE or self.shapes[j] == (shape[1],) for j in (b, c)),
                   "expected LayerNorm vectors")
            return self.emit(shape, 8, a, b, c, eps)
        if target in (aten.add.Tensor, aten.mul.Tensor):
            if target is aten.add.Tensor:
                x, y, alpha = _arguments(node, "self other alpha", 1)
                _check(alpha == 1, "scaled add is unsupported")
            else:
                x, y = _arguments(node, "self other")
            a, shape = matrix(x)
            b = self.ref(y)
            if target is aten.add.Tensor and self.shapes[b] in ((shape[1],), (1, shape[1])):
                return self.emit(shape, 18, a, b)
            _check(self.shapes[b] == shape, "unsupported broadcasting")
            return self.emit(shape, 14 if target is aten.add.Tensor else 22, a, b)
        if target in (aten.t.default, aten.numpy_T.default, aten.transpose.int, aten.permute.default):
            if target is aten.transpose.int:
                x, i, j = _arguments(node, "self dim0 dim1")
                _check(i in (-2, -1, 0, 1) and j in (-2, -1, 0, 1) and i % 2 != j % 2,
                       "expected a matrix transpose")
            elif target is aten.permute.default:
                x, dims = _arguments(node, "self dims")
                _check(dims == [1, 0], "expected a matrix transpose")
            else:
                x, = _arguments(node, "self")
            a, shape = matrix(x)
            return self.emit(shape[::-1], 15, a)
        if target in (aten.mm.default, aten.matmul.default):
            x, y = _arguments(node, "self mat2" if target is aten.mm.default else "self other")
            a, (m, k) = matrix(x)
            b, (inner, n) = matrix(y)
            _check(k == inner, "matrix product shape")
            return self.emit((m, n), 16, a, b)
        if target is aten.linear.default:
            x, weight, bias = _arguments(node, "input weight bias", None)
            a, (m, k) = matrix(x)
            b, (n, inner) = matrix(weight)
            _check(k == inner, "linear shape")
            out = self.emit((m, n), 17, a, b)
            if bias is None:
                return out
            c = self.ref(bias)
            _check(self.shapes[c] == (n,), "linear bias shape")
            return self.emit((m, n), 18, out, c)
        if target is aten.scaled_dot_product_attention.default:
            q, k, v, mask, dropout, causal, scale, gqa = _arguments(
                node, "query key value attn_mask dropout_p is_causal scale enable_gqa",
                None, 0.0, False, None, False)
            a, shape = matrix(q)
            b, keys = matrix(k)
            c, values = matrix(v)
            _check(mask is None and dropout == 0 and causal is False and scale is None
                   and gqa is False and a == 0 and 1 <= b <= len(self.weights)
                   and 1 <= c <= len(self.weights) and keys == values
                   and keys[1] == shape[1] <= 32 * 65535,
                   "expected unmasked default-scale attention with constant K and V")
            return self.emit(shape, 19, a, b, c)
        raise ValueError(f"AXIR v1: unsupported operator {target}")


def export(program, path):
    """Write a validated ExportedProgram as a packed little-endian inference file."""
    graph = _Graph(program)
    from axon_packed import _write
    _write(path, graph.shapes, graph.ops, graph.weights)


def export_packed(program, path):
    """Lower static tensor operations to packed AXIR. Requires one rank-2 input and output."""
    from axon_tensor import lower
    lower(program, path)


def export_model(model, example, path, *, packed=False):
    """Trace a trusted CPU eval module with one FP32 matrix and write AXIR.

    Tracing executes user code. No device, dtype or training mode is changed
    by this helper. For an existing ExportedProgram use export or export_packed.
    """
    import torch
    _check(isinstance(model, torch.nn.Module), "expected a torch.nn.Module")
    _check(not any(module.training for module in model.modules()),
           "call model.eval() before export_model")
    _check(isinstance(packed, bool), "packed must be True or False")
    _shape(example, external=True)
    for tensors in (model.parameters(), model.buffers()):
        _check(all(t.device.type == "cpu" for t in tensors),
               "expected all model parameters and buffers on CPU")
    convert = export_packed if packed else export
    convert(torch.export.export(model, (example,)), path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", help="trusted torch.export.save archive (.pt2)")
    parser.add_argument("output", help="destination .axir file")
    parser.add_argument("--packed", action="store_true", help="allow packed static tensor operators")
    args = parser.parse_args()
    if Path(args.program).resolve() == Path(args.output).resolve():
        parser.error("the output would overwrite the source program")
    import torch
    try:
        convert = export_packed if args.packed else export
        convert(torch.export.load(args.program), args.output)
    except ValueError as exc:
        parser.error(str(exc))
