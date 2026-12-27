"""Validate lifecycle accounting and matched comparisons independently of the fastest path."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import benchmark_python_total as bench

CMD = [sys.executable, "-B", str(TOOLS / "benchmark_python_total.py")]


def collect(*flags):
    env = os.environ.copy()
    env.pop("AXON_PYTHON_PROFILE", None)
    return json.loads(subprocess.check_output(CMD + ["--quick", "--json", *flags], env=env, timeout=40))


class PythonTotalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = collect("--counts", "1", "24", "--calibrate")

    def test_phases_and_cache(self):
        doc = self.doc
        self.assertEqual(bench.validate_total(doc), 12)
        self.assertEqual(doc["layout"]["b"]["shape"], [3, 1])
        self.assertNotIn(str(TOOLS.parent), json.dumps(doc))
        for r in doc["trials"]:
            for phase in bench.PHASES:
                p = r[phase]
                self.assertEqual(p["total_ns"], sum(p[key] for key in bench.COMPONENTS))
                self.assertEqual(p["remaining_ns"] == 0, r["calls"] == 1)
            if r["path"] in bench.RUNTIMES and r["profile_status"] == "no_profile":
                states = [r[p]["selection"]["cache"] for p in bench.PHASES]
                if r["calls"] == 1:
                    self.assertEqual(states, ["disabled"] * 2)
                elif r["path"] == "calibrated":
                    # A missing vendor or transient failure is deliberately retried.
                    self.assertIn(states, (["miss", "hit"], ["miss", "miss"]))
                else:
                    self.assertEqual(states, ["miss", "hit"])
                if r["calls"] > 1:
                    self.assertEqual(r["first"]["selection"]["reason"],
                                     "calibration" if r["path"] == "calibrated" else "unmeasured")
        for item in doc["summary"]:
            if item["path"] == "numpy":
                self.assertEqual(item["first"]["vs_numpy"], 1)
                self.assertEqual(item["reused"]["vs_numpy"], 1)

    def test_batch_vector_and_file(self):
        cpu = min(os.sched_getaffinity(0))
        doc = collect("--precision", "64", "--vector", "--rows", "7", "--k", "5",
                      "--batch", "3", "--counts", "2", "--cpu", str(cpu))
        self.assertEqual(bench.validate_total(doc), 6)
        self.assertEqual(doc["conditions"]["allowed_cpus"], [cpu])
        self.assertEqual(doc["layout"]["out"]["shape"], [3, 7])
        flat = next(r for r in doc["summary"] if r["path"] == "numpy_flat")
        self.assertEqual(flat["first"]["vs_numpy_flat"], 1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.json"
            path.write_text(json.dumps(doc))
            self.assertIn(b"validated 6 trials", subprocess.check_output(CMD + ["--check", str(path)]))

    def test_schedule_reverses_pairs(self):
        args = argparse.Namespace(**self.doc["options"])
        args.rounds = 2
        order = list(bench.schedule(args))
        for calls in args.counts:
            first, second = ([p for i, n, p in order if i == r and n == calls] for r in (1, 2))
            self.assertEqual(first, second[::-1])

    def test_held_lifetime_and_measured_gate(self):
        import axon
        import numpy as np
        import _axon_policy as policy
        from unittest.mock import patch
        # A real three-round sweep supplies the scoped estimate. The test never
        # assumes which kernel wins or whether this device benefits from tuning.
        env = os.environ.copy()
        env.pop("AXON_PYTHON_PROFILE", None)
        doc = json.loads(subprocess.check_output(
            CMD + ["--json", "--counts", "10", "--rounds", "3", "--calibrate", "--same-plan"],
            env=env, timeout=40))
        self.assertEqual(bench.validate_total(doc), 18)
        for row in doc["trials"]:
            self.assertEqual(row["first"]["teardown_ns"], 0)
            self.assertEqual(row["reused"]["setup_ns"], 0)
            self.assertGreater(row["first_result_ns"], row["startup_ns"])
            if row["path"] in bench.RUNTIMES:
                self.assertEqual(row["reused"]["selection"]["reason"], "same_plan")
        bad = copy.deepcopy(doc)
        bad["trials"][0]["first_result_ns"] = 0
        bad["fingerprint"] = bench.fingerprint(bad)
        with self.assertRaises(ValueError):
            bench.validate_total(bad)
        if not doc["boot_token"] or any(row.get("profile_status") not in (None, "no_profile")
                                        for row in doc["trials"]):
            self.skipTest("cost export needs a boot identity and no profile overrides")
        costs = bench.tuning_costs(doc, 10)
        self.assertEqual(costs["scope"]["calls"], 20)
        with self.assertRaises(ValueError):
            bench.tuning_costs(doc, 11)
        with self.assertRaises(ValueError):
            bench.tuning_costs(doc, 10, tune_kernels=True)
        a, b, c, ref = bench.inputs(np, argparse.Namespace(**doc["options"]))
        runtime = axon.Runtime(profile="off")
        def bind(n, estimate):
            plan = runtime.prepare_matmul(a[0], b, c[0], expected_calls=n, tuning_costs=estimate)
            np.testing.assert_array_equal(plan.execute(), ref[0])
            return runtime.last_selection
        self.assertEqual(bind(21, costs)["reason"], "cost_unmatched")
        self.assertIn(bind(20, costs)["reason"], ("cost_unprofitable", "cost_unmatched", "calibration"))
        altered = copy.deepcopy(costs)
        altered["costs"].update(baseline_ns=10**9, candidate_ns=1, fixed_ns=0)
        with self.assertRaises(ValueError):
            bind(20, altered)
        altered["fingerprint"] = bench.fingerprint(altered)
        runtime.clear_cache()
        with patch.object(policy, "get_environment", return_value=costs["scope"]["conditions"]):
            result = bind(20, altered)
            self.assertEqual(result["reason"], "calibration")
            self.assertGreater(result["cost_check_ns"], 0)
        runtime.clear_cache()
        with patch.object(policy, "get_environment", return_value={}):
            self.assertEqual(bind(20, altered)["reason"], "cost_unmatched")

    def test_opt_in_kernel_trials(self):
        doc = collect("--tune-kernels", "--rows", "32", "--cols", "32", "--k", "32",
                      "--counts", "24")
        self.assertEqual(bench.validate_total(doc), 6)
        self.assertNotIn("calibrated", {r["path"] for r in doc["trials"]})
        tuned = next(r for r in doc["trials"] if r["path"] == "tuned")
        selected = tuned["first"]["selection"]
        if tuned["profile_status"] == "no_profile":
            self.assertEqual(selected["reason"], "calibration")
            self.assertEqual(selected["avx512_candidates"] == "available",
                             "avx512_4_fma" in selected["kernel_trials"])
            selected["avx512_candidates"] = "unknown"
            doc["fingerprint"] = bench.fingerprint(doc)
            with self.assertRaises(ValueError):
                bench.validate_total(doc)

    def test_legacy_no_tuning_switch(self):
        legacy = copy.deepcopy(self.doc)
        legacy["options"].pop("tune_kernels")
        legacy["fingerprint"] = bench.fingerprint(legacy)
        self.assertEqual(bench.validate_total(legacy), len(legacy["trials"]))

    def test_packing_accounting_without_requiring_simd(self):
        args = argparse.Namespace(**self.doc["options"])
        args.packing = True
        with self.assertRaises(ValueError):
            bench.check_options(args)
        args.rows, args.k, args.cols = 128, 128, 127
        bench.check_options(args)
        self.assertEqual(set(bench.paths(args)) & set(bench.PACKING), set(bench.PACKING))
        for path, kernel, size in (("pack_always", "packed_b", 128 * 64 * 4),
                                   ("pack_snapshot", "packed_b_snapshot", 128 * 127 * 4)):
            selection = dict(method="prepared", provider="axon", kernel=kernel, reason=path,
                             cache="disabled", prepare_ns=8, panel_width=64, panel_depth=64,
                             pack_b=bench.PACKING[path], workspace_bytes=size, packed_bytes=size)
            data = dict(verified=True, setup_ns=12, first_call_ns=5, remaining_ns=0,
                        teardown_ns=3, total_ns=20, selection=selection, provider_verify_ns=0,
                        provider_inspection_ns=0)
            bench.check_phase(path, data, 1, args)
            for bad in (dict(workspace_bytes=size - 1), dict(pack_b="invalid"),
                        dict(kernel="baseline"), dict(packed_bytes=0), dict(cache="hit")):
                with self.assertRaises(ValueError):
                    bench.check_phase(path, dict(data, selection=dict(selection, **bad)), 1, args)
            with self.assertRaises(ValueError):
                bench.check_phase("openblas", data, 1, args)

    def test_bad_reports_even_after_resealing(self):
        for mutate in (
            lambda d: d["trials"].pop(),
            lambda d: d["trials"][0].update(lifecycle_ns=0),
            lambda d: d["trials"][0]["first"].update(verified=False),
            lambda d: d["trials"][0]["first"].update(provider_verify_ns=-1),
            lambda d: d["trials"][0]["reused"].update(provider_inspection_ns=-1),
            lambda d: d["options"].update(same_plan=True),
            lambda d: d["trials"][0]["reused"].update(remaining_ns=-1),
            lambda d: d["trials"][0]["first"]["selection"].update(method="unknown"),
            lambda d: d["summary"][0]["first"].update(vs_numpy=0),
            lambda d: d["layout"]["a"].update(mod64=8),
            lambda d: d["options"].update(counts=[1, 1]),
            lambda d: d["options"].update(rounds=0),
            lambda d: d["options"].update(vector=True, cols=2),
            lambda d: d["options"].update(providers=["unknown"]),
        ):
            doc = copy.deepcopy(self.doc)
            mutate(doc)
            doc["fingerprint"] = bench.fingerprint(doc)
            with self.assertRaises(ValueError):
                bench.validate_total(doc)
        with self.assertRaises(ValueError):
            bench.validate_total(dict(self.doc, fingerprint=""))


if __name__ == "__main__":
    unittest.main()
