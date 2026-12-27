"""Validate CUDA records on any host. AXON_TEST_CUDA=1 enables actual GPU work."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import benchmark_python_device as bench
from benchmark_python import fingerprint


def fixture():
    """Synthetic 2×3 @ 3×4 record. The tuned path selects CPU."""
    gpu = dict.fromkeys(bench.GPU_KEYS, 1)
    gpu.update(name="fixture", device=0)
    doc = dict(schema=bench.SCHEMA, status="complete", verified=True, shape=[2, 3, 4],
               quick=True, seed=51, boot_token=None, benchmark_sha256="c"*64,
               precision=32, rounds=1, iterations=1, expected_calls=1, gpu=gpu,
               conditions=dict(extension_sha256="a"*64, math_build_id="fixture", allowed_cpus=[0]),
               runtime_c_sha256="b"*64, results={})
    for name in bench.PATHS:
        gpu_path = name not in ("auto", "cpu")
        row = dict(binding="ctypes" if name.startswith("ctypes_") else "extension",
                   device="cuda" if gpu_path else "cpu", provider="cublas" if gpu_path else "axon",
                   kernel="cublas" if gpu_path else "baseline", setup_ns=30, first_call_ns=20,
                   first_readback_ns=0, setup_to_first_host_ns=50, calls=1, elapsed_ns=1000,
                   cpu_ns=500, cpu_percent=50.0, throughput_calls_s=1e6, round_wall_cpu_ns=[[1000, 500]],
                   latency_ns=dict(samples=[100], p50=100, p95=100, p99=100, max=100))
        if name != "cpu":
            plan = dict.fromkeys(bench.TRAFFIC, 0)
            if gpu_path and name != "ctypes_resident":
                # Three executions, 72 input bytes and 32 output bytes each.
                plan.update(h2d_bytes=216, d2h_bytes=96,
                            host_copy_bytes=0 if name == "ctypes_pinned" else 312)
            if name.startswith("ctypes_"):
                context = dict(plan, pinned_peak_bytes=1024, device_peak_bytes=4096)
                if name == "ctypes_pinned":
                    context.update(host_copy_bytes=168)
                if name == "ctypes_resident":
                    context.update(h2d_bytes=72, d2h_bytes=96, host_copy_bytes=168)
                row["context"] = context
            row["plan"] = dict(plan, calls=3, selection="calibrated" if name == "auto" else "explicit",
                               calibration_rounds=7 if name == "auto" else 0, expected_calls=1,
                               cpu_ns=10, gpu_ns=20)
        doc["results"][name] = row
    doc["fingerprint"] = fingerprint(doc)
    return doc


class DeviceTests(unittest.TestCase):
    command = [sys.executable, "-B", str(TOOLS/"benchmark_python_device.py"), "--quick", "--json"]

    def test_cpu_and_no_device(self):
        code = """
import axon, numpy as np
a = np.eye(8, dtype=np.float32)
p = axon.prepare_matmul(a, a, device="cpu")
if p.device != "cpu":
    raise AssertionError("CPU request changed device")
np.testing.assert_array_equal(p.execute(), a)
for name in ("cuda", "auto"):
    try:
        axon.prepare_matmul(a, a, device=name)
    except RuntimeError:
        continue
    raise AssertionError("missing CUDA device must be reported")
"""
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1")
        subprocess.run([sys.executable, "-B", "-c", code], check=True, env=env)
        result = subprocess.run(self.command, env=env, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout)

    def test_measurement_validation(self):
        doc = fixture()
        self.assertEqual(bench.validate_device(doc), 6)
        for path, key in (("auto", "plan"), ("cpu", "kernel"),
                          ("cuda_pageable", "device"), ("ctypes_pinned", "context")):
            altered = copy.deepcopy(doc)
            del altered["results"][path][key]
            altered["fingerprint"] = fingerprint(altered)
            with self.assertRaises(ValueError):
                bench.validate_device(altered)
        for path, section, key in (("ctypes_resident", "plan", "h2d_bytes"),
                                   ("ctypes_pinned", "plan", "host_copy_bytes"),
                                   ("cuda_pageable", "plan", "d2h_bytes"),
                                   ("ctypes_resident", "context", "h2d_bytes"),
                                   ("auto", "plan", "expected_calls"), ("cpu", "latency_ns", "p99")):
            altered = copy.deepcopy(doc)
            altered["results"][path][section][key] += 1
            altered["fingerprint"] = fingerprint(altered)
            with self.assertRaises(ValueError):
                bench.validate_device(altered)

    def test_invalid_shapes(self):
        result = subprocess.run(self.command + ["--shape", "1", "0", "8"], capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout)

    @unittest.skipUnless(os.environ.get("AXON_TEST_CUDA") == "1", "set AXON_TEST_CUDA=1 to use CUDA")
    def test_cuda(self):
        import axon
        import numpy as np
        a = np.eye(8, dtype=np.float32)
        b = np.ones((8, 1), dtype=np.float32)
        for target in ("cuda", "auto"):
            plan = axon.Runtime(device=target).prepare_matmul(a, b, expected_calls=123)
            if target == "auto":
                self.assertEqual(json.loads(plan.diagnostics())["expected_calls"], 123)
            else:
                self.assertEqual((plan.device, plan.provider), ("cuda", "cublas"))
            for value in (1, 7):
                b[0] = value
                np.testing.assert_array_equal(plan.execute(), a @ b)
        doc = json.loads(subprocess.check_output(self.command + ["--shape", "32", "16", "24"]))
        self.assertEqual(bench.validate_device(doc), 6)
        self.assertEqual(doc["results"]["ctypes_pinned"]["plan"]["host_copy_bytes"], 0)
        self.assertEqual(doc["results"]["ctypes_resident"]["plan"]["d2h_bytes"], 0)
        self.assertEqual(doc["results"]["auto"]["plan"]["selection"], "calibrated")


if __name__ == "__main__":
    unittest.main()
