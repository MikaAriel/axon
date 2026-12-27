"""Check the measurement protocol independently of which path wins."""
import copy
import errno
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import axon
import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import benchmark_features as features
import benchmark_python as bench


def collect(*flags):
    cmd = [sys.executable, "-B", str(TOOLS / "benchmark_python.py"), "--quick", "--json",
           "--counts", "1", "8", "--pairs", "1", "--iterations", "3", "--rounds", "2", *flags]
    return json.loads(subprocess.check_output(cmd, timeout=30))


class PythonBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = collect()

    def test_shape_checks_and_timing_units(self):
        doc = self.doc
        self.assertEqual(doc["schema"], bench.SCHEMA)
        self.assertTrue(doc["quick"])
        self.assertEqual(doc["math_build"], axon.math_build_id)
        self.assertEqual(doc["products_per_round"], 12)
        self.assertEqual(doc["layout"]["b_ndim"], 2)
        self.assertIn("python", doc["results"])
        self.assertIn("runtime_auto", doc["results"])
        self.assertEqual(bench.validate_python(doc), len(doc["results"]))
        for name, result in doc["results"].items():
            self.assertEqual(result["products_per_call"], 4 if name in bench.GROUPED else 1)
            self.assertEqual(len(result["elapsed_ns"]), 2)
            self.assertEqual(len(result["latency_ns"]["samples"]), 101)
        for row in doc["break_even"]["trials"]:
            self.assertEqual(row["direct_method"], "bound")
            for phase in ("direct", "warm_direct", "warm", "cold"):
                pieces = sum(row[phase + suffix] for suffix in ("_setup_ns", "_first_ns", "_destroy_ns"))
                self.assertLessEqual(pieces, row[phase + "_ns"])
        self.assertNotIn(str(Path(axon.__file__).parent), json.dumps(doc))

    def test_fp64_matrix_and_affinity(self):
        cpu = min(os.sched_getaffinity(0))
        doc = collect("--precision", "64", "--rows", "7", "--cols", "3", "--k", "11",
                      "--batch", "1", "--cpu", str(cpu))
        self.assertEqual(doc["allowed_cpus"], [cpu])
        self.assertNotIn("python", doc["results"])
        self.assertEqual(doc["precision"], 64)
        with self.assertRaises(ValueError):
            features.validate_python_file("python-f32.json", doc)
        self.assertEqual(features.validate_python_file("python-f64.json", doc), len(doc["results"]))

    def test_summary_and_pair_tampering(self):
        for mutate in (
            lambda d: d.update(status="incomplete"),
            lambda d: d["layout"].update(lda=999),
            lambda d: d["results"].pop("graph"),
            lambda d: d["results"]["direct"]["elapsed_ns"].pop(),
            lambda d: d["results"]["prepared"]["latency_ns"].update(p99=0),
            lambda d: d["break_even"]["trials"].pop(),
            lambda d: d["break_even"]["trials"][0].update(warm_ns=1),
            lambda d: d["break_even"]["trials"][0].pop("warm_direct_ns"),
            lambda d: d["break_even"].update(cold_calls=99),
        ):
            doc = copy.deepcopy(self.doc)
            mutate(doc)
            doc["fingerprint"] = bench.fingerprint(doc)
            with self.assertRaises(ValueError):
                bench.validate_python(doc)
        doc = dict(self.doc, seed=0)
        with self.assertRaises(ValueError):
            bench.validate_python(doc)

    def test_observed_crossing_and_percentiles(self):
        counts = [1, 4, 16, 64]
        rows = [dict(calls=n, direct_ns=1000, warm_direct_ns=100, warm_ns=cost)
                for n, cost in zip(counts, (90, 101, 94, 91)) for _ in range(3)]
        self.assertEqual(bench.crossing(rows, counts, "warm"), 16)
        rows[-1]["warm_ns"] = rows[-2]["warm_ns"] = 99
        self.assertIsNone(bench.crossing(rows, counts, "warm"))
        self.assertEqual(bench.latency(list(range(100, 0, -1)))["p99"], 99)

    def test_no_blas_inspector(self):
        with patch.dict(sys.modules, {"threadpoolctl": None}):
            env = bench.get_environment(axon, np)
        self.assertFalse(env["blas_inspected"])
        self.assertEqual(env["blas"], [])

    def test_native_counter_scope_and_plan_reuse(self):
        a = np.arange(33, dtype=np.float32).reshape(11, 3)
        b = np.array([3, 2, 1], dtype=np.float32)
        out = np.empty(11, dtype=np.float32)
        for method in ("direct", "prepared"):
            plan = axon.prepare_matmul(a, b, out=out, method=method)
            for count in (0, -1, True, 1.5, 2**70):
                with self.assertRaises((ValueError, TypeError, OverflowError)):
                    plan.counters(count)
            out.setflags(write=False)
            with self.assertRaises(ValueError):
                plan.counters(1)
            out.setflags(write=True)
            out.fill(np.nan)
            row = plan.counters(5)
            self.assertEqual(row["iterations"], 5)
            self.assertGreater(row["elapsed_ns"], 0)
            self.assertEqual(set(row["events"]), bench.EVENTS)
            np.testing.assert_array_equal(out, a @ b)
            b[0] += 1
            np.testing.assert_array_equal(plan.execute(), a @ b)

    def test_missing_counters_are_not_zero_counts(self):
        doc = copy.deepcopy(self.doc)
        self.assertTrue(doc["counters_available"])
        for path in ("direct", "prepared"):
            for event in doc["counters"][path]["events"].values():
                event.update(status="denied", errno=errno.EACCES, enabled_ns=0, running_ns=0,
                             raw=None, scaled=None)
        doc["counters"]["status"] = "denied"
        bench.validate_counters(doc)
        cycles = doc["counters"]["direct"]["events"]["cycles"]
        cycles.update(raw=0, scaled=0.0)
        with self.assertRaises(ValueError):
            bench.validate_counters(doc)
        cycles.update(status="multiplexed", errno=0, raw=5, scaled=10.0, enabled_ns=10, running_ns=5)
        doc["counters"]["status"] = "mixed"
        bench.validate_counters(doc)
        cycles["scaled"] = 5.0
        with self.assertRaises(ValueError):
            bench.validate_counters(doc)
        doc["counters"] = {"status": "unavailable"}
        with self.assertRaises(ValueError):
            bench.validate_counters(doc)
        doc["counters_available"] = False
        bench.validate_counters(doc)

    def test_optional_suite(self):
        build = Path(axon.__file__).parent
        self.assertEqual(features.python_extension(build), Path(axon.__file__))
        jobs = list(features.python_instruments(quick=True))
        self.assertEqual([job[1] for job in jobs], ["python-f32.json", "python-f64.json",
                                                   "python-workloads.json", "python-fft.json"])
        self.assertTrue(all("--quick" in job for job in jobs))
        self.assertEqual(list(features.python_instruments(cuda=True))[-1][1], "python-device.json")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertIsNone(features.python_extension(root))
            proc = subprocess.run([sys.executable, "-B", str(TOOLS / "benchmark_features.py"),
                                   str(root), str(root / "out"), "--suite", "python"], capture_output=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(b"AXON_WITH_PYTHON", proc.stderr)


if __name__ == "__main__":
    unittest.main()
