"""End-to-end tests for preparation policy, snapshot ownership and deadline reporting."""
import copy
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import axon
import _axon_panels as panels
from _axon_planner import parse_limit

PROFILE = Path(__file__).resolve().parents[1] / "tools" / "panel_profile.py"


class RuntimePolicyTests(unittest.TestCase):
    def test_limits_and_manual_priority(self):
        self.assertEqual(parse_limit("64MB"), 64 << 20)
        self.assertEqual(parse_limit("64 MiB"), 64 << 20)
        for bad in ("12KBs", "1.5MB", 0, -1, True, "1IB", 2**64):
            with self.assertRaises(ValueError):
                axon.Runtime(memory_limit=bad)
        for bad in (dict(policy="broken"), dict(policy="throughput", realtime=True),
                    dict(policy="realtime", device="auto"), dict(deadline_us=True),
                    dict(deadline_us=-1), dict(policy="realtime", calibrate=True)):
            with self.assertRaises(ValueError):
                axon.Runtime(**bad)
        a = np.eye(16)
        for policy in ("auto", "latency", "throughput"):
            rt = axon.Runtime(policy=policy, memory_limit="1MiB")
            self.assertEqual(rt.policy, policy)
            h = rt.hardware_profile
            self.assertIn("l1d_sets", h)
            self.assertIn("l1d_ways", h)
            h["cpus"].clear()
            self.assertTrue(rt.hardware_profile["cpus"])
            p = rt.prepare_matmul(a, a, method="direct")
            self.assertEqual(p.method, "direct")
            self.assertEqual(rt.last_selection["policy"], policy)
            self.assertEqual(p.timing["deadline_us"], 0)
            np.testing.assert_array_equal(p.execute(), a)
            self.assertGreater(rt.memory_stats()["reserved_bytes"], a.nbytes)
            self.assertLessEqual(rt.memory_stats()["peak_bytes"], 1 << 20)
        with self.assertRaises(MemoryError):
            axon.Runtime(memory_limit=4096).prepare_matmul(np.eye(128), np.eye(128))

    def test_constant_and_live_input(self):
        rt = axon.Runtime()
        a, b = np.eye(32), np.eye(32)
        frozen = rt.constant(b)
        self.assertEqual((frozen.dtype, frozen.shape, frozen.nbytes), (b.dtype, b.shape, b.nbytes))
        one = rt.prepare_matmul(a, frozen)
        two = rt.prepare_matmul(a, frozen)
        if rt.last_selection.get("panel"):
            self.assertTrue(rt.last_selection["panel_reused"])
            self.assertTrue(json.loads(two.diagnostics())["shared"])
            self.assertEqual(rt.memory_stats()["in_use_blocks"], 4)
        live = rt.prepare_matmul(a, b)
        b *= -1
        a *= 2
        np.testing.assert_array_equal(one.execute(), a)
        np.testing.assert_array_equal(two.execute(), a)
        np.testing.assert_array_equal(live.execute(), -a)
        with self.assertRaises(ValueError):
            axon.Runtime().prepare_matmul(a, frozen)
        with self.assertRaises(ValueError):
            rt.prepare_matmul(a, frozen, pack_b="always")
        rt.clear_cache()
        del frozen, rt, b
        gc.collect()
        np.testing.assert_array_equal(one.execute(), a)
        np.testing.assert_array_equal(two.execute(), a)

    def test_low_memory_fallback_and_lease(self):
        rt = axon.Runtime(pool=axon.BufferPool(8192, 2))
        a = np.eye(32)
        constant = rt.constant(a)
        plan = rt.prepare_matmul(a, constant)
        self.assertIn(rt.last_selection["panel_reason"], ("memory_budget", "unsupported"))
        v = plan.execute()[0]
        del plan
        with self.assertRaises(BlockingIOError):
            rt.prepare_matmul(a, constant)
        del v
        np.testing.assert_array_equal(rt.prepare_matmul(a, constant).execute(), a)
        self.assertEqual(rt.pool.stats()["growths"], 0)

    def test_chain_and_cached_cpu_choice(self):
        a = np.eye(32)
        b = a * 2
        rt = axon.Runtime(memory_limit="2MB")
        w = rt.constant(b)
        chain = rt.prepare_chain([a, w, w, w, w])
        b.fill(0)
        np.testing.assert_array_equal(chain.execute(), 16*a)
        with self.assertRaises(ValueError):
            rt.prepare_chain([w, a])
        with self.assertRaises(ValueError):
            rt.prepare_chain([a, axon.Runtime().constant(a)])
        # Use one exact layout. A veto on new tuning should preserve a validated hit.
        out = np.empty_like(a)
        rt.prepare_matmul(a, a, out, provider="auto", expected_calls=100)
        prior = rt.prepare_matmul(a, a, out, provider="auto", expected_calls=100)
        current = rt.prepare_matmul(a, a, out, expected_calls=100, tuning_costs={})
        self.assertEqual(rt.last_selection["reason"], "cost_unknown")
        if prior.cache_hit:
            self.assertEqual(rt.last_selection["cache"], "hit")
            self.assertEqual((current.provider, current.kernel), (prior.provider, prior.kernel))
        np.testing.assert_array_equal(current.execute(), a)

    def test_required_outputs_have_priority_over_optional_panels(self):
        rt = axon.Runtime(pool=axon.BufferPool(8192, 3))
        a = np.eye(32)
        w = rt.constant(a)
        graph = rt.prepare_chain([a, w, w])
        np.testing.assert_array_equal(graph.execute(), a)
        self.assertEqual(rt.pool.stats()["free_slots"], 0)
        del graph
        slots = rt.prepare_slots([(a, w), (a, w)])
        for plan in slots:
            np.testing.assert_array_equal(plan.execute(), a)
        del slots, plan
        # A cached but now unused panel must yield to a required new value.
        rt.prepare_matmul(a, w)
        second = rt.constant(2*a)
        np.testing.assert_array_equal(rt.prepare_matmul(a, second).execute(), 2*a)

    def test_automatic_policy_thresholds(self):
        a = np.eye(32)
        rt = axon.Runtime(policy="throughput")
        plan = rt.prepare_matmul(a, a, expected_calls=10000)
        self.assertEqual(rt.last_selection["reason"], "calibration")
        np.testing.assert_allclose(plan.execute(), a)
        with patch.object(panels, "_measure", side_effect=AssertionError("unexpected search")):
            for options in (dict(policy="latency"), dict(profile="off"), dict(cache_only=True)):
                rt = axon.Runtime(**options)
                np.testing.assert_array_equal(rt.prepare_matmul(a, rt.constant(a), expected_calls=10000).execute(), a)

    def test_realtime_fixed_plan_and_deadline(self):
        a = np.eye(32)
        with patch.object(panels, "_measure", side_effect=AssertionError("RT calibration")):
            rt = axon.Runtime(policy="realtime", memory_limit="2MB", deadline_us=1000000)
            b = rt.constant(a)
            plan = rt.prepare_matmul(a, b, expected_calls=100000)
            self.assertEqual(rt.profile_status, "disabled")
            used = rt.memory_stats()
            for _ in range(5):
                np.testing.assert_array_equal(plan.execute(), a)
            self.assertEqual(rt.memory_stats(), used)
            self.assertGreater(plan.timing["last_elapsed_ns"], 0)
            self.assertEqual(plan.timing["misses"], 0)
            graph = rt.prepare_chain([a, a, a])
            np.testing.assert_array_equal(graph.execute(), a)
            self.assertEqual(graph.timing["deadline_us"], 1000000)
            with self.assertRaises(ValueError):
                rt.prepare_matmul(a, a, device="cuda")
        big = np.eye(128)
        late = axon.Runtime(policy="realtime", deadline_us=1).prepare_matmul(big, big)
        for times in (1, 2):
            with self.assertRaises(TimeoutError):
                late.execute()
            np.testing.assert_array_equal(late.out, big)
            self.assertEqual(late.timing["misses"], times)

    def test_saved_profile_and_calls_gate(self):
        a = np.eye(32)
        if not axon._panel_info(None, 64, 32, 32, 32, "tile6"):
            self.skipTest("requires SIMD panel support")
        with tempfile.TemporaryDirectory() as root:
            def prepare(runtime, calls=200):
                plan = runtime.prepare_matmul(a, runtime.constant(a), expected_calls=calls)
                np.testing.assert_array_equal(plan.execute(), a)
                return runtime.last_selection["panel_reason"]
            rt = axon.Runtime(cache_directory=root, calibrate=True, prepare_budget_us=3000000)
            self.assertEqual(prepare(rt, 1), "portable")
            self.assertEqual(prepare(rt), "measured")
            report = rt.panel_profile
            self.assertEqual(panels.check(report), report["winner"])
            report["key"]["calls"] += 1
            with self.assertRaises(ValueError):
                panels.check(report)
            self.assertEqual(prepare(rt), "cached")
            with patch.object(panels.os, "sched_getaffinity", return_value={999999}):
                self.assertEqual(prepare(rt), "affinity_changed")
            records = []
            local = json.loads(next(Path(root).glob("panel-*.json")).read_text())
            for i in range(3):
                # The affinity miss reset the public snapshot. Use the saved
                # local rows for this isolated schema/lookup simulation.
                fixture = copy.deepcopy(local)
                fixture["runs"][0]["boot"] = f"{i:064x}"
                del fixture["fingerprint"]
                fixture["fingerprint"] = panels.digest(fixture)
                records.append(fixture)
            reviewed = panels.review(records)
            path = Path(root, panels.digest(reviewed["key"]) + ".json")
            path.write_text(json.dumps(reviewed))
            with patch.dict(os.environ, AXON_PANEL_PROFILE_DIR=root):
                self.assertEqual(prepare(axon.Runtime(cache_only=True)), "reviewed")
                self.assertEqual(prepare(axon.Runtime(cache_only=True), 201), "cache_only")
            reader = axon.Runtime(cache_directory=root, cache_only=True)
            with patch.object(panels, "_measure", side_effect=AssertionError("cache-only calibration")):
                self.assertEqual(prepare(reader), "local")
                self.assertEqual(prepare(reader, 201), "cache_only")
                reader.clear_cache()
                path, = Path(root).glob("panel-*.json")
                path.write_text("{")
                self.assertEqual(prepare(reader), "cache_only")
            low = axon.Runtime(calibrate=True, calibration_budget_bytes=32)
            self.assertEqual(prepare(low), "memory_budget")
            tiny = axon.Runtime(calibrate=True, prepare_budget_us=1)
            self.assertEqual(prepare(tiny), "time_budget")

    def test_reviewer(self):
        runs = []
        a = np.eye(32)
        key = panels._key(axon.Runtime(), a, a, a, 100)
        key["hardware"].update(hardware_key="fixture", model="fixture")
        for i in range(3):
            # Synthetic fixtures only, never exported.
            doc = dict(schema=panels.SCHEMA, scope="local", key=key,
                       winner="tile6", runs=[dict(boot=f"{i:064x}", rows={
                           "plain": dict(prepare_ns=10, execute_ns=[99]*5),
                           "default": dict(prepare_ns=10, execute_ns=[100]*5),
                           "tile6": dict(prepare_ns=10, execute_ns=[75]*5)})])
            doc["fingerprint"] = panels.digest(doc)
            runs.append(doc)
        with self.assertRaises(ValueError):
            panels.review(runs[:2])
        with self.assertRaises(ValueError):
            panels.review([runs[0]]*3)
        reviewed = panels.review(runs)
        self.assertEqual(panels.check(reviewed), "tile6")
        invalid = copy.deepcopy(reviewed)
        invalid["winner"] = "default"
        del invalid["fingerprint"]
        invalid["fingerprint"] = panels.digest(invalid)
        with self.assertRaises(ValueError):
            panels.check(invalid)
        wrong = copy.deepcopy(reviewed)
        wrong["key"]["strides"][1][0] += 4
        del wrong["fingerprint"]
        wrong["fingerprint"] = panels.digest(wrong)
        with self.assertRaises(ValueError):
            panels.check(wrong)
        controls = runs[0]["runs"][0]["rows"]
        controls["plain"]["execute_ns"] = [74]*5
        self.assertEqual(panels._winner(key, controls), "plain")

    def test_arm_acpi_identity(self):
        rt = axon.Runtime()
        hw = dict(rt.hardware_profile, arch="aarch64", cpus=[19], hardware_key="")
        with patch.object(rt, "_hardware", return_value=hw), \
                patch.object(panels.sysconfig, "get_platform", return_value="linux-aarch64"), \
                patch.object(panels, "_arm_acpi_key", return_value="board") as identify:
            self.assertEqual(panels._hardware(rt)["hardware_key"], "board")
            self.assertEqual(identify.call_args.args[0], [19])
            self.assertEqual(hw["hardware_key"], "")
            identify.return_value = ""
            self.assertEqual(panels._hardware(rt)["hardware_key"], "")
            hw["hardware_key"] = "native"
            self.assertEqual(panels._hardware(rt)["hardware_key"], "native")

    def test_collect_and_validate(self):
        if not axon._panel_info(None, 64, 32, 32, 32, "default") or not panels._hardware(axon.Runtime())["hardware_key"]:
            self.skipTest("requires an identifiable CPU with a panel kernel")
        command = [sys.executable, "-B", str(PROFILE)]
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "trial.json"
            subprocess.check_output(command + ["collect", "--side", "32", "--output", str(path)])
            subprocess.check_output(command + ["check", str(path)])
            self.assertIn("plain", json.loads(path.read_text())["runs"][0]["rows"])
            invalid = subprocess.run(command + ["review", "--directory", root, *([str(path)]*3)],
                                     capture_output=True)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn(b"duplicate boot", invalid.stderr)


if __name__ == "__main__":
    unittest.main()
