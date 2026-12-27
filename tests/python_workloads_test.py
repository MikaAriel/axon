"""Exercise actual AXON operations, per-call clocks and evidence validation."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import benchmark_python_workloads as bench
from benchmark_python import fingerprint


class WorkloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cmd = [sys.executable, "-B", str(TOOLS/"benchmark_python_workloads.py"), "--quick", "--json"]
        cls.cpu = min(os.sched_getaffinity(0))
        cls.report = json.loads(subprocess.check_output(cls.cmd + ["--cpu", str(cls.cpu)]))

    def test_measurements(self):
        doc = self.report
        self.assertEqual(bench.validate_workloads(doc), 25)
        self.assertEqual(doc["allowed_cpus"], [self.cpu])
        self.assertEqual(doc["pool"]["exhausted"]["misses"], 1)
        self.assertEqual(doc["pool"]["released"]["free_slots"], 4)
        self.assertEqual(doc["pool"]["final"]["in_use_blocks"], 0)
        self.assertEqual(doc["results"]["shared_graph"]["products_per_call"], 4)
        self.assertEqual(doc["results"]["independent_prepared"]["products_per_call"], 4)
        self.assertEqual(doc["results"]["strided_fill"]["products_per_call"], 0)
        for n in (1, 2, 4):
            row = doc["results"][f"thread_{n}"]
            count = n*doc["iterations"]*doc["rounds"]
            self.assertEqual(len(row["latency_ns"]["samples"]), count)
            self.assertAlmostEqual(row["throughput_calls_s"], count*1e9/row["elapsed_ns"])

    def test_inconsistent_results(self):
        for keys in (("results", "thread_4"), ("conditions", "numpy"), ("memory", "after_release"),
                     ("boot_token",), ("benchmark_sha256",),
                     ("pool", "exhaustion"), ("product", "pool"), ("results", "copied_fill", "cpu_ns")):
            report = copy.deepcopy(self.report)
            obj = report
            for key in keys[:-1]:
                obj = obj[key]
            del obj[keys[-1]]
            report["fingerprint"] = fingerprint(report)
            with self.assertRaises(ValueError):
                bench.validate_workloads(report)
        report = copy.deepcopy(self.report)
        report["results"]["pool_lease"]["latency_ns"]["p99"] += 1
        report["fingerprint"] = fingerprint(report)
        with self.assertRaises(ValueError):
            bench.validate_workloads(report)

    def test_individual_percentiles(self):
        q = bench.percentiles(list(range(100, 0, -1)))
        self.assertEqual([q[k] for k in ("p50", "p95", "p99", "max")], [50, 95, 99, 100])

    def test_bad_parameters(self):
        for key, value in (("--cpu", "-1"), ("--rounds", "0"), ("--iterations", "-1"), ("--seed", "-1")):
            failed = subprocess.run(self.cmd + [key, value], capture_output=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse(failed.stdout)


if __name__ == "__main__":
    unittest.main()
