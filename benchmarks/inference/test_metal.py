"""Offline coverage of comparison and reporting failures, no hardware calls."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import metal
from metal_verify import summarize


def trials():
    records = []
    for i in range(10):
        for j, m in enumerate(("eager", "fused")[:: 1 if not i % 2 else -1]):
            records.append(
                dict(
                    mode=m,
                    route=m,
                    device="cpu",
                    round=i,
                    position=j,
                    threads=1,
                    samples=100,
                    fixture="mlp",
                    input_sha256="a" * 64,
                    model_sha256="b" * 64,
                    max_abs=0,
                    vram_sampled_bytes=None,
                    checksum=100.0,
                    rss_kib=1,
                    prepare_ns=2,
                    first_ns=3,
                    warm_total_ns=200,
                    warm_ns={"p50": 2, "p95": 3, "p99": 4, "max": 5},
                    elapsed_ns=[6, 100, 500, 1000 if m == "eager" else 800, 5000],
                )
            )
    return records


class Results(unittest.TestCase):
    def test_pairing(self):
        rows = trials()
        value = summarize(rows)["comparisons"]["eager"]
        self.assertEqual(value["ci95"], [1.25, 1.25])
        self.assertEqual(value["total_wins"], 10)
        rows[3]["warm_ns"]["p99"] = 3
        self.assertEqual(summarize(rows)["comparisons"]["eager"]["p99_regressions"], 1)

    def test_followup_requires_the_original_benchmark_inputs(self):
        from optimized_report import inference_tables

        records = {"mlp": [dict(t, samples=2000, audit_order=False) for t in trials()]}
        cases = {"mlp": ("mlp", 1, ("eager", "fused"), "fused")}
        tables = inference_tables(records, cases, previous=records)
        self.assertEqual(len(tables["pairs"]), 2)
        for key, value in (("input_sha256", "c" * 64), ("model_sha256", "d" * 64),
                           ("threads", 4), ("gpu_model", "GPU")):
            prior = {"mlp": [{**records["mlp"][0], key: value}]}
            with self.subTest(key=key), self.assertRaises(ValueError):
                inference_tables(records, cases, previous=prior)

    def test_arrival_denominator_and_qualification(self):
        from optimized_report import ROOT, arrival_rows, read_archive

        records = read_archive(ROOT.with_name("kernel-results"))["arrivals"]
        rows = arrival_rows(records)
        self.assertEqual(len(rows), 33)
        self.assertTrue(all(r["p99_ns"] == "" for r in rows if r["delivered"] == 0))
        failed = next(c for c in records[0]["candidates"] if any(not v["passed"] for v in c["checks"]))
        window = next(v for v in failed["checks"] if not v["passed"])
        for row, key, value in ((window, "misses", 0), (window, "passed", True),
                                (records[1], "qualified", True),
                                (records[1]["candidates"][0]["checks"][0]["foreground"], "skipped", 0)):
            old = row[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                row[key] = value
                arrival_rows(records)
            row[key] = old

    def test_no_mixed_or_short_reports(self):
        with self.assertRaises(ValueError):
            summarize(trials()[:-1])
        for key, v in (
            ("mode", "eager"),
            ("device", "cuda"),
            ("input_sha256", "b" * 64),
            ("route", "cpu-q1"),
            ("samples", True),
            ("round", False),
            ("threads", 4),
            ("model_sha256", "a" * 64),
            ("position", 0),
            ("checksum", 2.0),
            ("max_abs", np.nan),
            ("elapsed_ns", [6, 7, 7, 9, 10]),
        ):
            rows = trials()
            rows[1][key] = v
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize(rows)

    def test_mixed_products_and_instrumentation(self):
        rows = trials()
        for row in rows:
            row.update(device="cuda", gpu_model="example A", audit_order=True, vram_sampled_bytes=10)
        self.assertEqual(summarize(rows)["device"], "cuda")
        for key, value in (("gpu_model", "example B"), ("audit_order", False), ("audit_order", 1)):
            broken = rows.copy()
            broken[-1] = {**broken[-1], key: value}
            with self.assertRaises(ValueError):
                summarize(broken)

    def test_invalid_output(self):
        ref = np.arange(32 * 6, dtype=np.float32).reshape(32, 3, 2)
        got = np.concatenate([ref, ref[:1]])
        total = sum(float(ref[t % 32].sum()) for n in (4096, 100, 3) for t in range(n))
        for bad in (got[:-1], got.transpose(0, 2, 1), got[::-1], -got, np.full_like(got, np.inf)):
            with self.assertRaises(ValueError):
                metal.verify(ref, bad, [1, 2, 3], 3, total)
        with self.assertRaises(ValueError):
            metal.verify(ref, got, [1, 2, 3], 3, total + 1)
        self.assertEqual(metal.verify(ref, got, [1, 2, 3], 3, total), 0.0)

    def test_wrong_repeat_even_when_sum_matches(self):
        ref = np.eye(32, dtype=np.float32)[:, None, :]
        got = np.concatenate([ref, ref[1:2]])
        with self.assertRaises(ValueError):
            metal.verify(ref, got, [1, 2, 3], 3, 4199)

    def test_sum_preserving_swap_in_time(self):
        ref = np.arange(32, dtype=np.float32).reshape(32, 1, 1)
        got = np.concatenate([ref, ref[:1]])
        values = np.concatenate([np.resize(ref.ravel().astype(float), n) for n in (4096, 100, 3)])
        total = values.sum()
        metal.verify(ref, got, [1, 2, 1], 3, total, values)
        values[[0, 1]] = values[[1, 0]]
        with self.assertRaisesRegex(ValueError, "per-request"):
            metal.verify(ref, got, [1, 2, 1], 3, total, values)

    def test_bank(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            for f in ("x.bin", "y.bin", "weights.pt", "model.axir", "model.onnx"):
                np.arange(32, dtype=np.float32).tofile(d / f)
            dig = lambda: {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in d.iterdir()}
            meta = dict(count=32, shape=[1, 1], output=[1, 1], hashes=dig())
            self.assertEqual(metal.validate(d, meta).shape, (32, 1, 1))
            np.ones(32, dtype=np.float32).tofile(d / "x.bin")
            with self.assertRaises(ValueError):
                metal.validate(d, meta)
            meta["hashes"] = dig()
            with self.assertRaises(ValueError):
                metal.validate(d, meta)

    def test_invalid_kernel_requests_fail_before_loading_the_fixture(self):
        for device, mode, threads in (("cpu", "warp", 1), ("cuda", "vectorized", 1),
                                      ("cuda", "panel64", 1), ("cpu", "fixed-python", 4)):
            with self.subTest(mode=mode):
                proc = subprocess.run(
                    [sys.executable, "-B", metal.__file__, "absent", "--bin", ".", "--device", device,
                     "--modes", mode, "--threads", str(threads)],
                    capture_output=True, text=True, timeout=20,
                )
                self.assertEqual(proc.returncode, 2)
                self.assertNotIn("Traceback", proc.stderr)

    def test_no_implicit_parallelism(self):
        self.assertEqual(metal.thread_count(dict(workload="attention", shape=[32, 64]), "axon", 4), 1)
        self.assertEqual(metal.thread_count(dict(workload="mlp", shape=[1, 64]), "fused", 4), 1)
        self.assertEqual(metal.thread_count(dict(workload="mlp", shape=[8, 64]), "fused", 4), 4)

    @unittest.skipUnless(os.environ.get("AXON_METAL_BRIDGE"), "set AXON_METAL_BRIDGE to a local build")
    def test_host_entry(self):
        # CPU-only AXIR fixture with no torch, ONNX or external model files.
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
        from inference_warp import fixture

        library = Path(os.environ["AXON_METAL_BRIDGE"]).resolve()
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            bank = np.arange(32 * 4 * 5, dtype=np.float32).reshape(32, 4, 5)
            bank.tofile(d / "x.bin")
            bank.sum(-1, keepdims=True).tofile(d / "y.bin")
            (d / "model.axir").write_bytes(fixture(1, 4, 5)[0])
            for name in ("weights.pt", "model.onnx"):
                (d / name).write_bytes(b"unused")
            hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in d.iterdir()}
            (d / "meta.json").write_text(
                json.dumps(dict(count=32, shape=[4, 5], output=[4, 1], hashes=hashes, workload="sum"))
            )
            cmd = [
                sys.executable,
                "-B",
                metal.__file__,
                folder,
                "--bin",
                str(library.parent),
                "--rounds",
                "2",
                "--samples",
                "100",
                "--modes",
                "axon",
                "bridge",
            ]
            cmd.insert(3, "--audit-order")
            got = subprocess.check_output(cmd, text=True, timeout=90)
            rows = [json.loads(line) for line in got.splitlines()]
            self.assertEqual(summarize(rows, rounds=2)["target"], "bridge")
            self.assertTrue(all(r["max_abs"] == 0 for r in rows))
            self.assertTrue(all(r["audit_order"] for r in rows))
            meta = json.loads((d / "meta.json").read_text())
            meta["output"] = [1, 4]
            (d / "meta.json").write_text(json.dumps(meta))
            wrong = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            self.assertNotEqual(wrong.returncode, 0)
            self.assertIn("shape mismatch", wrong.stderr)
            (d / "x.bin").write_bytes(b"changed")
            self.assertNotEqual(subprocess.run(cmd, capture_output=True, timeout=10).returncode, 0)

    def test_monitor_deadline(self):
        nv = Mock()
        nv.nvmlInit_v2.return_value = nv.nvmlDeviceGetHandleByUUID.return_value = 0
        with (
            patch.object(metal.ct, "CDLL", return_value=nv),
            patch.dict(metal.os.environ, CUDA_VISIBLE_DEVICES="test"),
        ):
            with self.assertRaises(TimeoutError):
                metal.monitor(SimpleNamespace(poll=lambda: None), 0)
        nv.nvmlShutdown.assert_called_once()


if __name__ == "__main__":
    unittest.main()
