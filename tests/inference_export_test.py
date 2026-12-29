"""Optional PyTorch conversion and native CLI parity. Run on CPU only."""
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
from torch.nn import functional as F

from axon_export import export


INFER = None


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(5, 7), nn.GELU(), nn.Linear(7, 5))
        self.norm = nn.LayerNorm(5, eps=1e-4)
        with torch.no_grad():
            self.norm.weight.uniform_(0.5, 1.5)
            self.norm.bias.uniform_(-0.5, 0.5)

    def forward(self, x):
        return self.norm(x + self.project(x)).softmax(dim=-1)


class Products(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("a", torch.randn(5, 3))
        self.register_buffer("b", torch.randn(3, 4))

    def forward(self, x):
        return x @ self.a @ self.b


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("keys", torch.randn(7, 5))
        self.register_buffer("values", torch.randn(7, 5), persistent=False)

    def forward(self, x):
        return F.scaled_dot_product_attention(x, self.keys, self.values)


class Function(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


class WithExtra(nn.Module):
    def forward(self, x, scale):
        return x * scale


class Conversion(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(407)
        self.x = torch.randn(3, 5)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.model = self.root / "graph.axir"

    def compare(self, module, cli=False):
        module.eval()
        program = torch.export.export(module, (self.x,))
        export(program, self.model)
        data = self.model.read_bytes()
        magic, version, dtype, weights, nodes, nbytes, digest = struct.unpack("<8sIIIIQ32s", data[:64])
        self.assertEqual((magic, version, dtype), (b"AXONIR1\0", 1, 32))
        self.assertEqual(digest, hashlib.sha256(data[64:]).digest())
        self.assertEqual(len(data), 64 + 12*(weights+nodes+1) + 48*nodes + nbytes)
        if cli:
            source = self.root / "graph.pt2"
            torch.export.save(program, source)
            subprocess.run([sys.executable, "-m", "axon_export", source, self.model], check=True)
            self.assertEqual(data, self.model.read_bytes())
        if INFER:
            src, dst = self.root / "x.raw", self.root / "y.raw"
            for x in (self.x, -self.x):
                x.numpy().astype("<f4").tofile(src)
                with torch.inference_mode():
                    ref = module(x).numpy()
                options = [()]
                if cli:
                    options.extend([("--fuse-cpu",), ("--fuse-cpu", "--tune")])
                for flags in options:
                    dst.unlink(missing_ok=True)
                    raw = subprocess.check_output([INFER, self.model, src, dst, *flags])
                    summary = json.loads(raw)
                    diagnostics = summary["diagnostics"]
                    self.assertEqual(diagnostics["payload_sha256"], digest.hex())
                    if flags:
                        self.assertGreaterEqual(diagnostics["parity_probes"], 2)
                        if diagnostics["candidate_selected"]:
                            self.assertEqual(diagnostics["backend"]["fused_pairs"], 2)
                    out = np.fromfile(dst, dtype="<f4").reshape(ref.shape)
                    self.assertAlmostEqual(summary["checksum"], out.sum(dtype=np.float64))
                    np.testing.assert_allclose(out, ref, rtol=2e-5, atol=2e-6, equal_nan=False)

    def test_residual_roundtrip(self):
        self.compare(Residual(), cli=True)

    def test_cli_errors(self):
        if not INFER:
            self.skipTest("native CLI not requested")
        export(torch.export.export(nn.Linear(5, 2), (self.x,)), self.model)
        src, dst = self.root / "input", self.root / "output"
        src.write_bytes(b"short")
        dst.write_bytes(b"unmodified")
        cmd = [INFER, self.model, src, dst]

        def rejected(command):
            result = subprocess.run(command, capture_output=True)
            self.assertGreater(result.returncode, 0)
            self.assertTrue(result.stderr)
            self.assertEqual(dst.read_bytes(), b"unmodified")

        rejected(cmd)
        self.x.numpy().astype("<f4").tofile(src)
        src_bytes = src.read_bytes()
        rejected([INFER, self.model, src, src])
        self.assertEqual(src.read_bytes(), src_bytes)
        rejected(cmd + ["--unknown"])
        data = bytearray(self.model.read_bytes())
        data[-1] ^= 1
        self.model.write_bytes(data)
        rejected(cmd)

    def test_attention(self):
        self.compare(Attention())

    def test_products(self):
        self.compare(Products())

    def test_operators(self):
        for fn in (
            lambda x: F.softplus(F.silu(x)) * (x.sigmoid() + x.tanh().relu()),
            lambda x: x @ x.t(),
            lambda x: F.linear(x, x),
            lambda x: x.transpose(0, 1),
            lambda x: x.sum(-1, True) + x.mean(1, True) + x.amax(-1, True) + x.amin(1, True),
            lambda x: F.layer_norm(x, (5,)),
        ):
            with self.subTest(function=fn):
                self.compare(Function(fn))

    def test_unsupported(self):
        # Never overwrite a previous artifact on validation failure.
        self.model.write_bytes(b"previous")
        for mod in (
            nn.Softmax(dim=0), nn.GELU(approximate="tanh"), nn.Softplus(beta=2),
            nn.ReLU(inplace=True), nn.LayerNorm((3, 5)), nn.Dropout(p=0.2),
            Function(lambda x: x.cos()), Function(lambda x: x + 1), Function(lambda x: x * 2),
            Function(lambda x: torch.add(x, x, alpha=2)),
            Function(lambda x: x.sum(dim=-1)), Function(lambda x: x.mean(0, True)),
            Function(lambda x: x / x), Function(lambda x: (x.relu(), x.sigmoid())),
            Function(lambda x: F.scaled_dot_product_attention(x, x, x)),
            nn.Sequential(Attention(), nn.ReLU()),
        ):
            with self.subTest(module=mod):
                program = torch.export.export(mod, (self.x,))
                with self.assertRaises(ValueError):
                    export(program, self.model)
                self.assertEqual(self.model.read_bytes(), b"previous")

    def test_signature(self):
        for module, args in (
            (Function(lambda x: x[0].relu()), ([self.x],)),
            (Function(lambda x: (x.tanh(),)), (self.x,)),
            (WithExtra(), (self.x, 1.0)),
            (WithExtra(), (self.x, self.x.clone())),
            (nn.ReLU(), (torch.tensor(1.0),)),
        ):
            program = torch.export.export(module, args)
            with self.assertRaises(ValueError):
                export(program, self.model)

    def test_layout(self):
        for x in (self.x.t(), self.x.double(), self.x.half(), self.x[0], self.x[:0], self.x[None]):
            program = torch.export.export(nn.ReLU(), (x,))
            with self.assertRaises(ValueError):
                export(program, self.model)
        dyn = torch.export.export(nn.ReLU(), (self.x,), dynamic_shapes=({0: torch.export.Dim("batch")},))
        with self.assertRaises(ValueError):
            export(dyn, self.model)

    def test_stale_or_invalid_weight(self):
        for value in (torch.randn(5, 4), torch.randn(5, 4).t(), torch.randn(4, 5).double(),
                      torch.full((4, 5), float("nan"))):
            program = torch.export.export(nn.Linear(5, 4), (self.x,))
            program.state_dict["weight"] = nn.Parameter(value)
            with self.assertRaises(ValueError):
                export(program, self.model)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: inference_export_test.py AXON_INFER | --converter-only")
    arg = sys.argv.pop(1)
    INFER = None if arg == "--converter-only" else arg
    unittest.main()
