"""Opt-in static tensor lowering, CLI export and native CPU parity."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from axon_export import export, export_model, export_packed
from axon_packed import Op


INFER = None


class Columns(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(5, 7)
        self.register_buffer("mask", torch.tensor([True, False, True]), persistent=False)
        self.register_buffer("gains", torch.tensor([0.25, -1.5, 2.0]))

    def forward(self, x):
        y = self.linear(x.unsqueeze(0).expand(3, -1, -1))
        values = torch.where(self.mask, y[..., 1:4], y[..., 4:7])
        return (self.gains * values + 0.5).sum(dim=-2)


class AxisSwap(nn.Module):
    def forward(self, x):
        y = x.reshape(3, 2, 5).transpose(0, 1)
        return (y.softmax(dim=-2) * y).sum(dim=-1)


class SplitProduct(nn.Module):
    def forward(self, x):
        left, right = torch.split(x, [3, 4], dim=-1)
        y = torch.bmm(left.reshape(2, 3, 3), right.reshape(2, 3, 4))
        return y[-1]


class RowWeights(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.tensor([[[2.0]], [[-1.0]], [[0.5]]]))
        self.register_buffer("shift", torch.randn(2, 1, 1, 4))

    def forward(self, x):
        y = x.view(2, 3, 2, 4)
        return (y * self.scale + self.shift).sum(-2, keepdim=True).reshape(6, 4)


class Function(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


class TensorExport(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(243)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.model = self.root / "sample.axir"

    def test_export_model_matches_explicit_export(self):
        x = torch.randn(6, 5)
        for module, packed, convert in ((nn.Linear(5, 3), False, export),
                                        (Columns(), True, export_packed)):
            module.eval()
            convert(torch.export.export(module, (x,)), self.model)
            expected = self.model.read_bytes()
            self.model.unlink()
            export_model(module, x, self.model, packed=packed)
            self.assertEqual(self.model.read_bytes(), expected)
            self.assertFalse(module.training)

    def test_export_model_preflight(self):
        x = torch.randn(6, 5)
        module = nn.Sequential(nn.Linear(5, 3)).eval()
        module[0].train()
        with self.assertRaisesRegex(ValueError, "model.eval"):
            export_model(module, x, self.model)
        self.assertTrue(module[0].training)
        module.eval()
        for invalid in (x.double(), x.T, x.unsqueeze(0), x.to("meta")):
            with self.assertRaises(ValueError):
                export_model(module, invalid, self.model)
        with self.assertRaisesRegex(ValueError, "packed must"):
            export_model(module, x, self.model, packed="false")
        with self.assertRaisesRegex(ValueError, "parameters and buffers"):
            export_model(module.to("meta"), x, self.model)
        with self.assertRaisesRegex(ValueError, "unsupported operator"):
            export_model(Function(torch.sin).eval(), x, self.model)
        self.assertFalse(self.model.exists())

    def compare(self, module, x, required, *, cli=False, sequence=None):
        module.eval()
        program = torch.export.export(module, (x,))
        export_packed(program, self.model)
        artifact = self.model.read_bytes()
        magic, version, dtype, weights, nodes, _, digest = struct.unpack("<8sIIIIQ32s", artifact[:64])
        self.assertEqual((magic, version, dtype), (b"AXONIR1\0", 1, 32))
        self.assertEqual(digest, hashlib.sha256(artifact[64:]).digest())
        start = 64 + 12 * (1 + weights + nodes)
        operations = [struct.unpack_from("<I", artifact, start + i * 48)[0] for i in range(nodes)]
        codes = set(operations)
        self.assertTrue(required <= codes, f"missing packed operations {required - codes}")
        if sequence is not None:
            self.assertEqual(operations, sequence)
        if cli:
            source = self.root / "program.pt2"
            torch.export.save(program, source)
            self.model.unlink()
            subprocess.run([sys.executable, "-B", "-m", "axon_export", "--packed", source, self.model],
                           check=True)
            self.assertEqual(self.model.read_bytes(), artifact)
            with self.assertRaises(ValueError):
                export(program, self.model)
            self.assertEqual(self.model.read_bytes(), artifact)
        if INFER is None:
            return
        data, result = self.root / "input.bin", self.root / "output.bin"
        x.numpy().tofile(data)
        run = subprocess.run([INFER, self.model, data, result, "1", "2", "-1"],
                             check=True, stdout=subprocess.PIPE, text=True)
        info = json.loads(run.stdout)
        self.assertEqual(info["diagnostics"]["device"], -1)
        self.assertEqual(info["diagnostics"]["payload_sha256"], digest.hex())
        with torch.no_grad():
            expected = module(x).numpy()
        self.assertEqual(struct.unpack_from("<III", artifact, start - 12),
                         (*expected.shape, expected.shape[1]))
        actual = np.fromfile(result, np.float32).reshape(expected.shape)
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=1e-4)
        self.assertAlmostEqual(info["checksum"], float(actual.sum(dtype=np.float64)))

    def test_column_mask_and_expansion(self):
        self.compare(Columns(), torch.randn(4, 5),
                     {Op.REPEAT_ROWS, Op.BATCH_MATMUL_T, Op.ADD_BIAS, Op.SLICE_COLS,
                      Op.WHERE_COLS, Op.BROADCAST_MUL, Op.GROUP_SUM}, cli=True)

    def test_swap_and_penultimate_softmax(self):
        self.compare(AxisSwap(), torch.randn(6, 5),
                     {Op.SWAP_GROUPS, Op.BATCH_TRANSPOSE, Op.SOFTMAX, Op.MUL, Op.SUM})

    def test_softmax_transpose_cancels_inverse_pair(self):
        x = torch.randn(6, 5)
        for fn in (
            lambda x: x.softmax(-2).transpose(-1, -2),
            lambda x: x.view(2, 3, 5).softmax(1).transpose(1, 2).reshape(10, 3),
            lambda x: x.view(2, 1, 3, 5).softmax(-2).transpose(3, 2).reshape(10, 3),
        ):
            with self.subTest(fn=fn):
                self.compare(Function(fn), x, set(), sequence=[Op.BATCH_TRANSPOSE, Op.SOFTMAX])

    def test_softmax_transpose_keeps_other_consumers_and_axes(self):
        def shared(x):
            p = x.softmax(-2)
            return p.transpose(-2, -1) + p

        def not_adjacent(x):
            p = x.softmax(-2)
            y = x.relu()
            return p.transpose(-2, -1) + y

        t, s = Op.BATCH_TRANSPOSE, Op.SOFTMAX
        for fn, sequence in (
            (shared, [t, s, t, t, Op.ADD]),
            (not_adjacent, [t, s, t, Op.RELU, t, Op.ADD]),
            (lambda x: x.softmax(-1).transpose(1, 0), [s, t]),
            (lambda x: x.softmax(0).transpose(1, 1), [t, s, t]),
            (lambda x: x.view(2, 2, 4).softmax(-2).transpose(0, 1).reshape(4, 4),
             [t, s, t, Op.SWAP_GROUPS]),
        ):
            with self.subTest(fn=fn):
                self.compare(Function(fn), torch.randn(4, 4), set(), sequence=sequence)

    def test_softmax_transpose_checks_both_shapes(self):
        for target in (torch.ops.aten.softmax.int, torch.ops.aten.transpose.int):
            with self.subTest(target=target):
                program = torch.export.export(Function(lambda x: x.softmax(0).transpose(0, 1)),
                                              (torch.randn(3, 5),))
                node = next(n for n in program.graph.nodes if n.target == target)
                node.meta["val"] = node.meta["val"].transpose(0, 1)
                self.reject(program)

    def test_split_and_product(self):
        self.compare(SplitProduct(), torch.randn(6, 7),
                     {Op.SLICE_COLS, Op.BATCH_MATMUL, Op.SLICE_ROWS})

    def test_rank_four_broadcast(self):
        self.compare(RowWeights(), torch.randn(8, 6),
                     {Op.RESHAPE, Op.BROADCAST_ADD, Op.BROADCAST_MUL, Op.GROUP_SUM})

    def reject(self, program):
        self.model.write_bytes(b"previous")
        with self.assertRaises(ValueError):
            export_packed(program, self.model)
        self.assertEqual(self.model.read_bytes(), b"previous")

    def test_reject_unsupported(self):
        x = torch.randn(6, 5)
        for fn in (
            lambda x: x.cos(),
            lambda x: x[:, ::2],
            lambda x: x[1:],
            lambda x: x.view(2, 3, 5),
            lambda x: x.view(2, 3, 5).transpose(0, 2).reshape(5, 6),
            lambda x: x.view(2, 3, 5).softmax(dim=0).reshape(6, 5),
            lambda x: x.softmax(0, dtype=torch.float32).transpose(0, 1),
            lambda x: torch.split(x, [2, 4], dim=0)[0],
            lambda x: x.unsqueeze(1).expand(-1, 2, -1).sum(1),
            lambda x: torch.where(x > 0, x, x * 2),
            lambda x: torch.add(x, x, alpha=2),
            lambda x: x.sum((0, 1), keepdim=True),
            lambda x: (x.relu(),),
        ):
            with self.subTest(fn=fn):
                self.reject(torch.export.export(Function(fn), (x,)))

    def test_reject_signature_and_weights(self):
        x = torch.randn(4, 5)
        for bad in (x.t(), x.double(), x.unsqueeze(0)):
            with self.subTest(shape=bad.shape, dtype=bad.dtype):
                self.reject(torch.export.export(nn.ReLU(), (bad,)))
        self.reject(torch.export.export(nn.ReLU(), (x,), dynamic_shapes=({0: torch.export.Dim("rows")},)))
        for key, value in (("gains", torch.ones(2)), ("gains", torch.ones(3, dtype=torch.float64)),
                           ("gains", torch.tensor([0., float("inf"), 1.])),
                           ("linear.weight", torch.randn(5, 7).t())):
            with self.subTest(key=key, shape=value.shape):
                program = torch.export.export(Columns(), (x,))
                program.state_dict[key] = nn.Parameter(value)
                self.reject(program)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        arg = sys.argv.pop(1)
        INFER = None if arg == "--converter-only" else arg
    unittest.main()
