"""Latency matrix validation tests. CUDA evidence here is deliberately synthetic."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import tempfile
import unittest

import latency


BINARY = None
if "--binary" in sys.argv:
    i = sys.argv.index("--binary")
    BINARY = Path(sys.argv[i+1]).resolve(strict=True)
    del sys.argv[i:i+2]


def cases(device="cuda"):
    return latency.matrix(SimpleNamespace(device=device, queue=4, deadline_ns=100000, latency_sms=8,
                                          chunk_bytes=512, chunks_per_wait=2, background_period_ns=20000))


def receipt(p):
    contract = dict(background=p.mixed, replay=p.replay, lanes=p.lanes, hard_rt=False,
                    requested_latency_sms=p.latency_sms, chunk_bytes=p.chunk_bytes, failed=False,
                    chunks_per_wait=p.chunks_per_wait, latency_polls=p.latency_polls,
                    bulk_polls=p.bulk_polls, flags=4 if p.blas_lt else 0, lt_slot=p.lt_slot,
                    lt_workspace_mib=p.lt_workspace_mib)
    gpu = dict(device=0, green=bool(p.latency_sms), requested_latency_sms=p.latency_sms,
               latency_sms=16, bulk_sms=64, total_sms=80, deadline_guarantee=False,
               chunk_bytes=p.chunk_bytes, chunks_per_wait=p.chunks_per_wait,
               bulk_polls=0, latency_polls=0, bulk_chunks=4000)
    plan = dict(device=0, bulk=False, gemm=dict(backend="cublaslt" if p.blas_lt else "cublas",
                                               slot=1, workspace_bytes=0, budget_bytes=0),
                operator_kernels=["strided_batched"], replay_requested=p.replay,
                capture_failures=0, replay_calls=int(p.replay), chained_calls=1)
    backend = dict(kind="cuda_lanes" if p.lanes else "cuda", context=dict(cuda=gpu), plan=plan,
                   bulk_plan=dict(plan, bulk=True) if p.mixed else None)
    return dict(device=0, contract=contract, parity_probes=2, backend=backend, payload_sha256="fixture")


class Matrix(unittest.TestCase):
    def test_single_change(self):
        for device in ("cpu", "cuda"):
            rows = cases(device)
            for name, (base, plan) in rows.items():
                if base:
                    parent = rows[base][1]
                    self.assertEqual(sum(v != vars(parent)[k] for k, v in vars(plan).items()), 1, name)

    def test_reject_fallbacks(self):
        for name, area, field, change in (
            ("green", "gpu", "latency_sms", 0), ("credit", "gpu", "chunks_per_wait", 1),
            ("chunk", "gpu", "bulk_chunks", 0), ("replay", "plan", "replay_calls", 0),
            ("lt", "gemm", "backend", "cublas"), ("lt_slot", "gemm", "slot", 2),
            ("lt_zero", "gemm", "workspace_bytes", 1), ("service_unlimited", "bulk", "device", 1),
            ("chain", "gpu", "deadline_guarantee", True)):
            with self.subTest(name=name):
                p = cases()[name][1]
                d = receipt(p)
                latency.check_path(p, d, "fixture")
                b = d["backend"]
                parts = dict(gpu=b["context"]["cuda"], plan=b["plan"],
                             gemm=b["plan"]["gemm"], bulk=b["bulk_plan"])
                parts[area][field] = change
                with self.assertRaises(ValueError):
                    latency.check_path(p, d, "fixture")

    def test_expired_requests_count_as_misses(self):
        p = cases("cpu")["service"][1]
        times = dict(p50=10, p95=20, p99=30, p999=40, max=50)
        row = dict(deadline_guarantee=False, service=True, mixed=False, queue_depth=1,
                   deadline_ns=p.deadline_ns, admission_ns=0, background_period_ns=0,
                   offered=10, submitted=9, completed=8, busy=0, denied=1, expired=1, failed=0,
                   uncertain=0, deadline_misses=2, miss_rate=0.2, reserved_bytes=1024,
                   background_completed=0, delivered_ns=times, decision_ns=times, queue_ns=times,
                   service_ns=times)
        latency.check_counts(row, p, 10)
        with self.assertRaises(ValueError):
            latency.check_counts(dict(row, deadline_misses=1, miss_rate=0.1), p, 10)

    @unittest.skipUnless(BINARY, "supply --binary for the CPU export and native matrix")
    def test_cpu(self):
        cmd = [sys.executable, "-B", Path(latency.__file__), "--binary", BINARY,
               "--samples", "512", "--warmup", "10", "--deadline-ns", "10000000"]
        if len(os.sched_getaffinity(0)) == 1:
            cmd += ["--cases", "cpu", "service", "service_bounded", "queue"]
        doc = json.loads(subprocess.check_output(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES="")))
        self.assertIn("service_bounded", doc["rows"])
        self.assertTrue(all(row["status"] == "ok" for row in doc["rows"].values()))
        with tempfile.TemporaryDirectory() as tmp:
            for options in (["--queue", "2"], ["--service", "--replay"], ["--samples", "0"],
                            ["--payload-sha256", ""], ["--payload-sha256", "z"*64]):
                failure = subprocess.run([BINARY, "a", "b", "c", *options], cwd=tmp, capture_output=True)
                self.assertNotEqual(failure.returncode, 0)
                self.assertIn(b"option", failure.stderr)


if __name__ == "__main__":
    unittest.main()
