"""Exercise the native Session runner, including an installed SDK executable."""

import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OMP_NUM_THREADS="1")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "inference"))
sys.path.insert(0, str(ROOT / "python"))
import compare
import axon_adaptive


class SessionCLI(unittest.TestCase):
    outputs = itertools.count()

    @classmethod
    def setUpClass(cls):
        from axon_export import export
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        torch.manual_seed(compare.SEED)
        cls.net = compare.model(64, "gemm")
        x = torch.randn(8, 64)
        export(torch.export.export(cls.net, (x,)), cls.root / "model.axir")
        # Same shape, topology and execution settings, different payload.
        other = compare.model(64, "gemm")
        export(torch.export.export(other, (x,)), cls.root / "other.axir")
        cls.refs = {}
        for i, val in enumerate((x, torch.randn_like(x))):
            val.numpy().tofile(cls.root / f"x{i}")
            for name, net in (("model", cls.net), ("other", other)):
                cls.refs[name, i] = net(val).numpy()

    def invoke(self, *args):
        env = dict(os.environ, PYTHONPATH="", PYTHONHOME="", CUDA_VISIBLE_DEVICES="")
        return subprocess.run([BINARY, *args], cwd=self.root, env=env,
                              capture_output=True, text=True, timeout=60)

    def infer(self, *options, model="model", index=0):
        output = self.root / f"output{next(self.outputs)}"
        p = self.invoke(model+".axir", f"x{index}", output, "--samples", "16", "--warmup", "2",
                        *options)
        self.assertEqual(p.returncode, 0, p.stderr)
        row = json.loads(p.stdout)
        info = row["explain"]
        self.assertEqual(info["schema"], "axon.inference.session.v1")
        self.assertRegex(info["key"], r"^[0-9a-f]{64}$")
        self.assertEqual(axon_adaptive.workload_key(**info["binding"]), info["key"])
        self.assertTrue(info["selected"])
        self.assertFalse(info["hard_rt"])
        self.assertFalse(info["wcet_proven"])
        self.assertFalse(info["machine"]["cuda"])
        self.assertFalse(info["machine"]["scheduler_changed"])
        self.assertEqual(info["validation"]["n"], 16)
        chosen, = [c for c in info["candidates"] if c["name"] == info["selected"]]
        self.assertEqual(chosen["reason"], "selected")
        self.assertEqual([r["n"] for r in chosen["rounds"]], [16, 16])
        self.assertEqual(info["queued"], row["queued"])
        self.assertEqual(info["trace"]["recorded"], 1)
        self.assertEqual(info["trace"]["dropped"], 0)
        self.assertGreater(info["observed_max_ns"], 0)
        self.assertEqual(row["async"], "--async" in options)
        self.assertEqual(row["trace_written"], "--trace" in options)
        self.assertFalse(row["synthetic"])
        got = np.fromfile(output, np.float32).reshape(8, 64)
        self.assertAlmostEqual(got.sum(dtype=np.float64), row["checksum"])
        np.testing.assert_allclose(got, self.refs[model, index], atol=compare.ATOL,
                                   rtol=compare.RTOL, equal_nan=False)
        return row

    def test_real_requests(self):
        direct = self.infer("--shape", "8x64", "--mode", "latency", "--latency-us", "100000")
        self.assertEqual(direct["explain"]["cache"], "disabled")
        self.assertFalse(direct["queued"])
        key = direct["explain"]["key"]
        opts = ("--latency-us", "100000", "--require-key", key, "--require-route", "cpu")
        self.assertEqual(self.infer(*opts)["explain"]["key"], key)
        for args, reason in ((opts + ("--contention", "other"), "required session key mismatch"),
                             ((*opts[:-1], "cpu-fused"), "required session route mismatch")):
            p = self.invoke("model.axir", "x0", "rejected.f32", "--samples", "16", "--warmup", "2", *args)
            self.assertIn(reason, p.stderr)
            self.assertGreater(p.returncode, 0)
            self.assertFalse((self.root / "rejected.f32").exists())
        self.assertEqual(direct["explain"]["latency_ns"], 100_000_000)
        if sys.platform == "linux":
            pinned = self.infer("--affinity", "--max-work", "32768", "--max-dma-bytes", "1")
            self.assertTrue(pinned["queued"])
            self.assertEqual(pinned["explain"]["work_limit"], 32768)
            self.assertEqual(pinned["explain"]["dma_limit"], 1)
        for flags in ((), ("--async",)):
            trace = self.root / f"trace-{len(flags)}"
            row = self.infer("--mode", "strict", "--deadline-us", "100000", "--concurrency", "2",
                             "--trace", trace, *flags, index=1)
            self.assertTrue(row["queued"])
            self.assertEqual(row["explain"]["deadline_ns"], 100_000_000)
            self.assertGreater(row["explain"]["admission_ns"], 0)
            if flags:
                self.assertGreater(row["service_ns"], 0)
                self.assertGreaterEqual(row["queue_ns"], 0)
            event, = map(json.loads, trace.read_text().splitlines())
            self.assertEqual(event["kind"], 5)
            analysis = axon_adaptive.analyze([event], seen=1, dropped=0)
            self.assertEqual(analysis["delivery_ns"], [event["end_ns"]-event["begin_ns"]+event["queue_ns"]])
            self.assertFalse(analysis["alias_hints"])
            for bad in (dict(failed=True), dict(queue_ns=event["begin_ns"]+1),
                        dict(bytes=1), dict(correlation=2)):
                with self.assertRaises(ValueError):
                    axon_adaptive.analyze([{**event, **bad}], seen=1, dropped=0)
            self.assertFalse(event["failed"])
            self.assertEqual(event["device"], -1)
            self.assertGreaterEqual(event["end_ns"], event["begin_ns"])

    def test_local_profile(self):
        profiles = self.root / "cache"
        profiles.mkdir(mode=0o700)
        opts = ("--mode", "throughput", "--profiles", profiles)
        first = self.infer(*opts)["explain"]
        self.assertNotEqual(first["cache"], "hit")
        receipt = profiles / (first["key"] + ".inference")
        self.assertEqual(receipt.stat().st_mode & 0o077, 0)
        reloaded = self.infer(*opts)["explain"]
        self.assertEqual(reloaded["key"], first["key"])
        self.assertEqual(reloaded["cache"], "hit")
        for other in (self.infer(*opts, "--contention", "mixed"),
                      self.infer(*opts, "--period-us", "100"),
                      self.infer(*opts, index=1), self.infer(*opts, model="other")):
            self.assertNotEqual(other["explain"]["key"], first["key"])
            self.assertNotEqual(other["explain"]["cache"], "hit")
        receipt.write_bytes(b"corrupt")
        self.assertNotEqual(self.infer(*opts)["explain"]["cache"], "hit")
        profiles.chmod(0o755)
        p = self.invoke("model.axir", "x0", "untrusted", *opts)
        self.assertGreater(p.returncode, 0)
        self.assertFalse((self.root / "untrusted").exists())

    def test_shape_only(self):
        p = self.invoke("model.axir", "--shape", "8x64", "--samples", "8")
        self.assertEqual(p.returncode, 0, p.stderr)
        row = json.loads(p.stdout)
        self.assertTrue(row["synthetic"])
        x = ((torch.arange(8*64) % 31 - 15).float()/16).reshape(8, 64)
        self.assertAlmostEqual(row["checksum"], self.net(x).double().sum().item(), delta=1e-3)

    def test_rejected(self):
        original = (self.root / "x0").read_bytes()
        for flags in (("--mode", "strict"), ("--mode", "unknown"), ("--max-work", "1"),
                      ("--shape", "16x32"), ("--shape", "8x64x1"), ("--warmup", "0"),
                      ("--samples", "1"), ("--concurrency", "0"), ("--cuda-idle",),
                      ("--samples", "4097"), ("--require-split",), ("--ttl-seconds", "604801"),
                      ("--async", "--slot-bytes", "1"), ("--period-us", "18446744073709552"),
                      ("--mode", "latency", "--mode", "strict"), ("--trace", "x0"),
                      ("--trace", "./bad"), ("--unknown",)):
            with self.subTest(flags=flags):
                p = self.invoke("model.axir", "x0", "bad", *flags)
                self.assertGreater(p.returncode, 0)
                self.assertTrue(p.stderr)
                self.assertFalse((self.root / "bad").exists())
        self.assertGreater(self.invoke("model.axir", "x0", "x0").returncode, 0)
        self.assertEqual((self.root / "x0").read_bytes(), original)
        (self.root / "short").write_bytes(original[:-4])
        self.assertGreater(self.invoke("model.axir", "short", "bad").returncode, 0)
        self.assertFalse((self.root / "bad").exists())
        np.full((8, 64), np.nan, np.float32).tofile(self.root / "nonfinite")
        self.assertGreater(self.invoke("model.axir", "nonfinite", "bad").returncode, 0)
        self.assertFalse((self.root / "bad").exists())


if __name__ == "__main__":
    BINARY = Path(sys.argv.pop(1)).resolve(strict=True)
    sdk = BINARY.parent.parent / "share" / "axon"
    sys.path.insert(0, str(sdk if (sdk / "axon_export.py").is_file() else ROOT / "python"))
    unittest.main()
