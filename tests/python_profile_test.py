"""Profile replay and policy gates. Synthetic timing fixtures are never exported."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import axon
import numpy as np
import _axon_policy as selection

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import python_profile as profiles
from benchmark_python import fingerprint


def seal(doc):
    doc["fingerprint"] = fingerprint(doc)
    return doc


class RuntimeTests(unittest.TestCase):
    def test_search_costs_and_threshold(self):
        a = np.eye(8, dtype="f")
        out = np.empty_like(a)
        rt = axon.Runtime(profile="off", calibrate=True)
        costs = dict(baseline_ns=100, candidate_ns=40, repack_ns=10, fixed_ns=1000)
        def bind(calls, estimate=costs, **options):
            p = rt.prepare_matmul(a, a, out, expected_calls=calls, tuning_costs=estimate, **options)
            np.testing.assert_array_equal(p.execute(), a)
            return rt.last_selection
        self.assertEqual(bind(19)["reason"], "unmeasured")
        exact = bind(20)
        self.assertEqual(exact["reason"], "cost_unprofitable")
        self.assertEqual((exact["break_even_calls"], exact["estimated_net_ns"]), (21, 0))
        search = bind(21)
        self.assertEqual((search["reason"], search["estimated_net_ns"]), ("calibration", 50))
        self.assertEqual(bind(21, {})["reason"], "cost_unknown")
        self.assertEqual(bind(21, dict(costs, candidate_ns=110))["break_even_calls"], None)
        self.assertEqual(bind(20, provider="axon")["reason"], "explicit")
        self.assertEqual(bind(19, provider="auto")["reason"], "explicit")
        rt = axon.Runtime(profile="off", prepare_budget_us=1)
        self.assertEqual(bind(100, dict(costs, fixed_ns=1001))["reason"], "cost_budget")
        rt = axon.Runtime(profile="off", cache_only=True)
        self.assertEqual(bind(100)["reason"], "cache_only")
        rt = axon.Runtime(realtime=True)
        self.assertEqual(bind(100)["reason"], "realtime")

    def test_device_cost_gate_does_not_open_cuda(self):
        a = np.eye(4, dtype="f")
        rt = axon.Runtime(profile="off", device="auto")
        hint = dict(baseline_ns=100, candidate_ns=20, fixed_ns=1)
        with patch.object(rt, "_device", side_effect=AssertionError("unexpected probe")):
            for costs, reason in ((hint, "cost_unknown"),
                                  (dict(hint, transfer_ns=80), "cost_unprofitable")):
                p = rt.prepare_matmul(a, a, expected_calls=500, tuning_costs=costs)
                self.assertEqual((p.device, p.provider), ("cpu", "axon"))
                self.assertEqual(rt.last_selection["reason"], reason)
                np.testing.assert_array_equal(p.execute(), a)
            for invalid in (False, [], dict(hint, fixed_ns=-1), dict(hint, transfer_ns=True),
                            dict(hint, baseline_ns=0), dict(hint, candidate_ns=1.5),
                            dict(hint, unexpected=5)):
                with self.assertRaises(ValueError):
                    rt.prepare_matmul(a, a, expected_calls=500, tuning_costs=invalid)

    def test_bound_direct_and_prepared(self):
        runtime = axon.Runtime(profile="off")
        a = np.ones((2, 4, 3), np.float32)
        b = np.ones((2, 3, 2), np.float32)
        direct = runtime.prepare_matmul(a, b)
        self.assertEqual((direct.method, direct.provider, direct.device), ("direct", "axon", "cpu"))
        self.assertTrue(direct.kernel)
        prepared = runtime.prepare_matmul(a, b, expected_calls=7)
        self.assertEqual((prepared.method, prepared.provider), ("prepared", "axon"))
        self.assertEqual(json.loads(prepared.diagnostics())["expected_calls"], 7)
        b[0] *= 2
        graph = axon.graph([direct, prepared])
        np.testing.assert_array_equal(graph.execute(), a @ b)
        np.testing.assert_array_equal(direct.out, a @ b)
        direct.out.flags.writeable = False
        with self.assertRaises(ValueError):
            graph.execute()
        for bad in (True, 0, -1, 1.5):
            with self.assertRaises(ValueError):
                runtime.prepare_matmul(a, b, expected_calls=bad)
        for kw in (dict(device="bad"), dict(method="bad"), dict(method="direct", provider="auto"),
                   dict(provider="axon", device="cuda")):
            with self.assertRaises(ValueError):
                runtime.prepare_matmul(a, b, **kw)

    def test_fixed_pool_and_rt(self):
        pool = axon.BufferPool(16, 1)
        a, b = np.ones((4, 3), np.float32), np.ones(3, np.float32)
        rt = axon.Runtime(pool=pool, realtime=True)
        plan = rt.prepare_matmul(a, b)
        self.assertEqual((plan.method, plan.provider), ("prepared", "axon"))
        np.testing.assert_array_equal(plan.execute(), a @ b)
        with self.assertRaises(BlockingIOError):
            rt.prepare_matmul(a, b)
        self.assertEqual(pool.stats()["growths"], 0)
        with self.assertRaises(ValueError):
            axon.Runtime(realtime=True).prepare_matmul(a, b)
        with self.assertRaises(ValueError):
            rt.prepare_matmul(a, b, device="auto")
        out = np.empty(4, dtype=np.float32)
        self.assertIs(rt.prepare_matmul(a, b, out).execute(), out)
        del plan
        self.assertEqual(pool.stats()["free_slots"], 1)


class ProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.root = Path(cls.folder.name)
        path = cls.root / "benchmark.json"
        raw = subprocess.check_output([sys.executable, "-B", str(TOOLS / "benchmark_python.py"), "--json",
                                       "--no-counters", "--counts", "1", "16", "--pairs", "5", "--samples", "101",
                                       "--iterations", "2", "--rounds", "5"], timeout=45)
        path.write_bytes(raw)
        cls.actual = profiles.collect(path, "test-machine")
        cls.inputs = np.ones((256, 3), "f"), np.ones((3, 1), "f")
        # Keep the gate tests independent of BLAS installation and clock noise.
        fixture = copy.deepcopy(cls.actual)
        report = fixture["measurements"]["python-f32"]
        blas = [dict(internal_api="openblas", version="test", architecture="test", num_threads=1)]
        report["conditions"].update(blas=blas, blas_inspected=True)
        report["active_blas"] = blas
        sweep = report["break_even"]
        for row in sweep["trials"]:
            row.update(direct_blas=blas, prepared_blas=blas)
            for phase in ("direct", "warm_direct", "cold", "warm"):
                row[phase + "_ns"] = 10**10
            if row["calls"] == 16:
                row["warm_ns"] //= 2
        sweep.update(cold_calls=None, warm_calls=16)
        cls.docs = []
        for i in range(3):
            fixture["boot_token"] = report["boot_token"] = f"{i+1:064x}"
            seal(report)
            cls.docs.append(copy.deepcopy(seal(fixture)))

    def test_review_gates(self):
        self.assertTrue(profiles.check(self.actual))
        for inputs in ([self.actual], self.docs[:2], [self.docs[0]] * 3):
            with self.assertRaises(ValueError):
                profiles.review(inputs)
        doc = copy.deepcopy(self.docs[0])
        report = doc["measurements"]["python-f32"]
        doc["quick"] = report["quick"] = True
        seal(report)
        with self.assertRaises(ValueError):
            profiles.review([seal(doc)], local=True)
        doc = copy.deepcopy(self.docs[0])
        report = doc["measurements"]["python-f32"]
        report["break_even"]["trials"][0]["cold_kernel"] = "different"
        seal(report)
        with self.assertRaises(ValueError):
            profiles.review([seal(doc)], local=True)
        report["break_even"]["warm_calls"] = 1
        seal(report)
        with self.assertRaises(ValueError):
            profiles.check(seal(doc))

    def test_replay_on_measured_machine(self):
        if not self.actual["conditions"]["hardware_key"] or not self.actual["boot_token"] or not (
                self.actual["measurements"]["python-f32"]["active_blas"]):
            self.skipTest("needs identifiable hardware, boot and BLAS")
        raw, policy = self.root / "data.json", self.root / "replay-policy.json"
        raw.write_text(json.dumps(self.actual))
        local = profiles.review([self.actual], local=True)
        policy.write_text(json.dumps(local))
        command = [sys.executable, "-B", str(TOOLS / "replay_python_profile.py"),
                   "--local", "--policy", str(policy), str(raw)]
        replay = json.loads(subprocess.check_output(command, timeout=30))
        self.assertEqual(replay["fingerprint"], fingerprint(replay))
        self.assertEqual(replay["policy_sha256"], local["fingerprint"])
        self.assertEqual([c["verified_outputs"] for c in replay["rules"][0]["cases"]], [3, 3])
        policy.write_text(json.dumps(seal(dict(local, target="another-target"))))
        result = subprocess.run(command, capture_output=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"policy differs", result.stderr)

    def test_local_policy_restricted_to_same_boot(self):
        local = profiles.review(self.docs[:1], local=True)
        path = self.root / "local.json"
        path.write_text(json.dumps(local))
        with patch.object(selection, "get_boot_token", return_value="other"):
            self.assertEqual(axon.Runtime(profile=path).profile_status, "boot_mismatch")
        with patch.dict(os.environ, AXON_PYTHON_PROFILE=str(path)), self.assertRaises(ValueError):
            axon.Runtime()
        with patch.object(selection, "get_boot_token", return_value=self.docs[0]["boot_token"]), \
                patch.object(selection, "get_environment", return_value=local["conditions"]):
            self.assertEqual(axon.Runtime(profile=path).profile_status, "local")

    def test_selection_by_environment_calls_and_layout(self):
        policy = profiles.review(self.docs)
        path = self.root / "reviewed.json"
        path.write_text(json.dumps(policy))
        self.assertEqual(axon.Runtime(profile=path).profile_status, "environment_mismatch")
        pool = axon.BufferPool(4096, 3)
        a = pool.empty((256, 3))
        b = pool.empty((3, 1))
        out = pool.empty((256, 1))
        a.fill(2)
        b.fill(3)
        with patch.dict(os.environ, AXON_PYTHON_PROFILE=str(path)), \
                patch.object(selection, "get_environment", return_value=policy["conditions"]):
            runtime = axon.Runtime(profile="auto")
            self.assertEqual(runtime.profile_status, "reviewed")
            def plan(calls, **kwargs):
                return runtime.prepare_matmul(a, b, out, expected_calls=calls, **kwargs)
            with patch.object(axon, "_runtime_ready", return_value=False):
                self.assertEqual(plan(16).method, "direct")
                self.assertEqual(plan(17).method, "prepared")
            with patch.object(axon, "_runtime_ready", return_value=True):
                self.assertEqual(plan(15).method, "direct")
                with patch.object(selection.os, "sched_getaffinity", return_value={999999}):
                    self.assertEqual(plan(15).method, "prepared")
                with patch.object(selection, "provider_identity", return_value={"version": "changed"}):
                    with self.assertRaisesRegex(RuntimeError, "provider or kernel changed"):
                        plan(16)
                self.assertEqual(plan(16).method, "prepared")
                self.assertEqual(plan(15, provider="axon").method, "prepared")
                self.assertEqual(plan(16, method="direct").method, "direct")
                np.testing.assert_array_equal(plan(16).execute(), a @ b)
                different = runtime.prepare_matmul(a[:128], b, out[:128], expected_calls=15)
                self.assertEqual(different.method, "prepared")
        policy["rules"][0]["warm_calls"] = 1
        path.write_text(json.dumps(policy))
        with self.assertRaises(ValueError):
            axon.Runtime(profile=path)

    def test_bad_manifest(self):
        (self.root / "manifest.json").write_text('{"complete":false}')
        with self.assertRaises(ValueError):
            profiles.collect(self.root, "test-machine")


if __name__ == "__main__":
    unittest.main()
