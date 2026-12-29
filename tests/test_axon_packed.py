"""Run builder checks, optionally followed by native CPU or explicit CUDA checks."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from axon_packed import Graph, Op


INFER = None
DEVICE = -1


class Packed(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.model = self.root / "model.axir"

    def test_interleaved_weights(self):
        graph = Graph((3, 2))
        y = graph.emit(11, graph.input)
        array = np.array([2, -3], dtype=np.float32)
        bias = graph.weight(array)
        self.assertEqual(bias.shape, (1, 2))
        original = array.tobytes()
        array.fill(0)
        result = graph.emit(Op.ADD_BIAS, y, bias)
        graph.save(self.model, output=result)
        data = self.model.read_bytes()
        header = struct.unpack_from("<8sIIIIQ32s", data)
        self.assertEqual(header, (b"AXONIR1\0", 1, 32, 1, 2, 8, hashlib.sha256(data[64:]).digest()))
        self.assertEqual(data[-8:], original)
        self.assertEqual(struct.unpack_from("<III", data, 64 + 12), (1, 2, 2))
        # External input 0, interleaved weight 1, first result 2.
        self.assertEqual(struct.unpack_from("<IIQQQdd", data, 64 + 4 * 12 + 48),
                         (18, 1, 2, 1, 2**64 - 1, 1e-5, 1.0))
        graph.save(self.model)
        self.assertEqual(self.model.read_bytes(), data)

    def test_bounds(self):
        for shape in ((1,), (2, 3, 4), (True, 1), (2, 3.0), (0, 4), (1, -1), (2**27, 3)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                Graph(shape)
        g = Graph((6, 4))
        for array in (np.ones((2, 2)), np.ones((2, 3), np.float32).T, np.ones((0,), np.float32),
                      np.array([np.nan], np.float32), np.array([np.inf], np.float32),
                      np.ones((2, 2, 3), np.float32), np.ones(2, np.float32)[::-1]):
            with self.subTest(shape=array.shape, dtype=array.dtype), self.assertRaises(ValueError):
                g.weight(array)
        x = g.input
        for args, kwargs in (
            ((0, x), {}), ((True, x), {}), ((Op.RELU, None), {}),
            ((Op.ADD, x, Graph(x.shape).input), {}), ((Op.ADD, x), {}),
            ((Op.BATCH_MATMUL, x, x), {"batches": 2}),
            ((Op.BATCH_MATMUL_T, x, x), {"batches": 4}),
            ((Op.BATCH_MATMUL_T, x, x), {"batches": 0}),
            ((Op.RESHAPE, x), {"batches": 7}), ((Op.RESHAPE, x, x), {}),
            ((Op.REPEAT_ROWS, x), {"batches": 2**27}),
            ((Op.BATCH_TRANSPOSE, x), {"batches": 5}),
            ((Op.SWAP_GROUPS, x), {"batches": True}),
            ((Op.GROUP_SUM, x), {"batches": 4}),
            ((Op.RELU, x), {"batches": 3}), ((Op.RELU, x), {"epsilon": 0.2}),
            ((Op.RESHAPE, x), {"scale": 0}), ((Op.LAYER_NORM, x), {"epsilon": float("nan")}),
            ((Op.BROADCAST_ADD, x, x), {"batches": 3}),
            ((Op.BROADCAST_MUL, x, g.weight(np.ones((2, 2), np.float32))), {}),
            ((Op.WHERE_COLS, x, x, x), {}), ((Op.WHERE_COLS, x, x), {}),
            ((Op.ATTENTION, x, x, x), {}),
        ):
            with self.subTest(args=args, kwargs=kwargs), self.assertRaises(ValueError):
                g.emit(*args, **kwargs)
        for op, dim in [(Op.SLICE_ROWS, 6), (Op.SLICE_COLS, 4)]:
            for bad in [-1, 0.5, True, float("inf"), float("nan"), dim - 1]:
                with self.subTest(op=op, offset=bad), self.assertRaises(ValueError):
                    g.emit(op, x, scale=bad, batches=2)
        large = Graph((2**15, 1))
        with self.assertRaises(ValueError):
            large.emit(Op.BATCH_MATMUL_T, large.input, large.input)

    def test_count_limits(self):
        g = Graph((1, 1))
        x = g.input
        for _ in range(4096):
            x = g.emit(Op.RELU, x)
        with self.assertRaises(ValueError):
            g.emit(Op.RELU, x)
        g.save(self.model)
        weights = Graph((1, 1))
        w = np.zeros(1, np.float32)
        for _ in range(4096):
            weights.weight(w)
        with self.assertRaises(ValueError):
            weights.weight(w)

    def test_reject_unused_and_wrong_output(self):
        self.model.write_bytes(b"previous")
        graph = Graph((1, 2))
        with self.assertRaises(ValueError):
            graph.save(self.model)
        a = graph.emit(Op.TANH, graph.input)
        graph.emit(Op.SIGMOID, a)
        with self.assertRaises(ValueError):
            graph.save(self.model, a)
        graph.emit(Op.RELU, a)
        with self.assertRaises(ValueError):
            graph.save(self.model)
        other = Graph((1, 2))
        other.weight(np.ones(2, np.float32))
        other.emit(Op.RELU, other.input)
        with self.assertRaises(ValueError):
            other.save(self.model)
        self.assertEqual(self.model.read_bytes(), b"previous")

    def compare(self, graph, x, expected, output):
        self.assertEqual(output.shape, expected.shape)
        graph.save(self.model, output)
        if INFER is None:
            return
        data, result = self.root / "input.bin", self.root / "output.bin"
        x.tofile(data)
        run = subprocess.run([INFER, self.model, data, result, "1", "2", str(DEVICE)],
                             check=True, stdout=subprocess.PIPE, text=True)
        info = json.loads(run.stdout)
        self.assertEqual(info["diagnostics"]["device"], DEVICE)
        self.assertFalse(info["diagnostics"]["contract"]["failed"])
        if DEVICE >= 0:
            self.assertEqual(info["diagnostics"]["backend"]["kind"], "cuda")
        actual = np.fromfile(result, np.float32).reshape(expected.shape)
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=1e-4)
        self.assertAlmostEqual(info["checksum"], float(actual.sum(dtype=np.float64)))

    def test_packed_groups(self):
        x = np.arange(24, dtype=np.float32).reshape(6, 4) - 8
        a = np.array([[1, 3, -5], [2, -2, 4]], np.float32)
        b = np.array([[2], [-1]], np.float32)
        mask = np.array([0, -1, 2], np.float32)
        graph = Graph(x.shape)
        y = graph.emit(Op.SLICE_ROWS, graph.input, batches=4, scale=0)
        y = graph.emit(Op.SLICE_COLS, y, batches=3, scale=1)
        y = graph.emit(Op.REPEAT_ROWS, y, batches=3)
        y = graph.emit(Op.SWAP_GROUPS, y, batches=3)
        z = graph.emit(Op.BROADCAST_ADD, y, graph.weight(a), batches=2)
        z = graph.emit(Op.BROADCAST_MUL, z, graph.weight(b), batches=3)
        z = graph.emit(Op.WHERE_COLS, z, y, graph.weight(mask))
        z = graph.emit(Op.GROUP_SUM, z, batches=3)
        z = graph.emit(Op.RESHAPE, z, batches=6)

        rows = np.repeat(x[:4, 1:], 3, axis=0)
        shifted = rows + np.tile(np.repeat(a, 2, axis=0), (3, 1))
        scaled = shifted * np.tile(np.repeat(b, 3, axis=0), (2, 1))
        expected = np.where(mask, scaled, rows).reshape(4, 3, 3).sum(axis=1).reshape(2, 6)
        self.compare(graph, x, expected, z)

    def test_packed_products(self):
        rng = np.random.default_rng(123)
        x = rng.standard_normal((6, 4), dtype=np.float32)
        rhs = rng.standard_normal((8, 5), dtype=np.float32)
        graph = Graph(x.shape)
        w = graph.weight(rhs)
        y = graph.emit(Op.BATCH_MATMUL, graph.input, w, batches=2)
        wt = graph.emit(Op.BATCH_TRANSPOSE, w, batches=2)
        self.assertEqual(wt.shape, (10, 4))
        z = graph.emit(Op.BATCH_MATMUL_T, graph.input, wt, batches=2)
        static = rhs.reshape(2, 4, 5).transpose(0, 2, 1).copy().reshape(10, 4)
        u = graph.emit(Op.BATCH_MATMUL_T, graph.input, graph.weight(static), batches=2)
        out = graph.emit(Op.ADD, graph.emit(Op.ADD, y, z), u)
        expected = x.reshape(2, 3, 4) @ rhs.reshape(2, 4, 5)
        self.compare(graph, x, 3 * expected.reshape(6, 5), out)

    def test_native_reject_invalid_slice(self):
        if INFER is None:
            self.skipTest("native CLI not requested")
        graph = Graph((5, 4))
        graph.emit(Op.SLICE_ROWS, graph.input, batches=2, scale=3)
        graph.save(self.model)
        original = self.model.read_bytes()
        data, result = self.root / "input.bin", self.root / "output.bin"
        np.ones((5, 4), np.float32).tofile(data)
        for offset in (3.5, 4.0, -1.0, float("nan")):
            data_bytes = bytearray(original)
            struct.pack_into("<d", data_bytes, len(data_bytes) - 8, offset)
            data_bytes[32:64] = hashlib.sha256(data_bytes[64:]).digest()
            self.model.write_bytes(data_bytes)
            run = subprocess.run([INFER, self.model, data, result, "0", "1", str(DEVICE)],
                                 capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("invalid packed AXIR", run.stderr)
            self.assertFalse(result.exists())


if __name__ == "__main__":
    if len(sys.argv) > 1:
        path = sys.argv.pop(1)
        if path != "--converter-only":
            INFER = path
    if len(sys.argv) > 1:
        ordinal = sys.argv.pop(1)
        if INFER is None or not ordinal.isdecimal():
            raise SystemExit("usage: test_axon_packed.py [AXON_INFER [CUDA_ORDINAL]]")
        DEVICE = int(ordinal)
    unittest.main()
