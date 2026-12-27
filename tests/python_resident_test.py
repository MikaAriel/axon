"""Resident policy tests. Set AXON_TEST_CUDA=1 for the native device checks."""
import json
import os
import unittest
from unittest.mock import Mock, patch

import axon
import numpy as np
import _axon_resident as resident


class ResidentSelectionTests(unittest.TestCase):
    def test_replay_amortization_and_paired_wins(self):
        def pick(replay, calls, policy="auto"):
            return resident._decision([100] * 5, replay, 1000, calls, policy)["graph_mode"]
        self.assertEqual(pick([70] * 5, 20), "chained")
        self.assertEqual(pick([70] * 5, 1000), "replay")
        self.assertEqual(pick([96] * 5, 1000), "chained")
        self.assertEqual(pick([50, 50, 50, 110, 110], 1000), "chained")
        self.assertEqual(pick([50, 50, 50, 50, 600], 1000), "replay")
        self.assertEqual(pick([50, 50, 50, 50, 600], 1000, "throughput"), "chained")

    def test_no_trials_for_ineligible_inputs(self):
        a = np.eye(4)
        for options, calls, expected in (
                ({"profile": "off"}, 1000, "profile_off"),
                ({"policy": "latency", "calibrate": True}, 1000, "latency"),
                ({"cache_only": True}, 1000, "cache_only"),
                ({}, 999, "short_run"),
                ({"calibrate": True}, 19, "short_run"),
                ({"calibration_budget_bytes": 255}, 1000, "memory_budget"),
                ({"prepare_budget_us": 1}, 1000, "time_budget")):
            with self.subTest(options=options):
                rt = axon.Runtime(**options)
                ctx = Mock()
                ctx.graph.return_value.out = a.copy()
                with patch.object(rt, "_device", return_value=ctx):
                    resident.chain(rt, (a, a), None, calls)
                ctx.graph.assert_called_once_with((a, a), out=None, _mode="chained")
                ctx._zeros.assert_not_called()
                self.assertEqual(rt.last_selection["reason"], expected)
                self.assertFalse(rt._resident_cache)

    def test_incomplete_trials_are_not_cached(self):
        rt = axon.Runtime(calibrate=True, prepare_budget_us=1000000)
        ctx = Mock()
        a = np.eye(4)
        ctx.graph.return_value.out = a.copy()
        ctx.graph.return_value.diagnostics.return_value = '{"capture_failures":1}'
        with patch.object(rt, "_device", return_value=ctx):
            resident.chain(rt, (a, a), None, 20)
            self.assertEqual(rt.last_selection["reason"], "capture_unavailable")
            self.assertEqual(rt.last_selection["graph_mode"], "chained")
            self.assertFalse(rt._resident_cache)
            ctx._zeros.side_effect = MemoryError()
            resident.chain(rt, (a, a), None, 20)
            self.assertEqual(rt.last_selection["reason"], "memory_budget")
            self.assertFalse(rt._resident_cache)

    def test_cache_matches_binding_pattern_calls_and_lru(self):
        rt = axon.Runtime(cache_size=1, prepare_budget_us=1000000)
        ctx = Mock()
        a, b = np.eye(4), np.eye(4)
        ctx.graph.return_value.out = b.copy()
        with patch.object(rt, "_device", return_value=ctx), patch.object(
                resident, "_measure", return_value={"graph_mode": "replay"}) as trials:
            for x, y, calls, status in ((a, a, 1000, "miss"), (b, b, 1000, "hit"),
                                        (a, b, 1000, "miss"), (a, b, 2000, "miss"),
                                        (b, b, 1000, "miss")):
                resident.chain(rt, (x, y), None, calls)
                self.assertEqual(rt.last_selection["cache"], status)
                self.assertEqual(len(rt._resident_cache), 1)
            self.assertEqual(trials.call_count, 4)
            rt.clear_cache()
            self.assertFalse(rt._resident_cache)


@unittest.skipUnless(os.environ.get("AXON_TEST_CUDA") == "1", "enable AXON_TEST_CUDA for device tests")
class ResidentCudaTests(unittest.TestCase):
    def test_private_initialization_and_product(self):
        rt = axon.Runtime()
        ctx = rt.cuda
        for dtype in (np.float32, np.float64):
            a = np.eye(3, dtype=dtype)
            empty = ctx.empty(a.shape, a.dtype)
            with self.assertRaises(ValueError):
                empty.to_host()
            x = ctx._zeros(a.shape, a.dtype)
            np.testing.assert_array_equal(x.to_host(), np.zeros_like(a))
            x.copy_from(a * 3)
            plan = rt.prepare_matmul(x, x, out=empty, expected_calls=10000)
            self.assertEqual(rt.last_selection["method"], "resident")
            self.assertEqual(rt.last_selection["device"], "cuda")
            self.assertIs(plan.execute(), empty)
            np.testing.assert_array_equal(empty.to_host(), a * 9)

    def test_context_and_policy_rejections(self):
        rt = axon.Runtime()
        x = rt.cuda._zeros((3, 3))
        other = axon.Runtime().cuda._zeros((3, 3))
        for y in (other, np.eye(3, dtype="f")):
            with self.assertRaises(ValueError):
                rt.prepare_matmul(x, y)
            with self.assertRaises(ValueError):
                rt.prepare_chain((x, y), expected_calls=1000)
            with self.assertRaises(ValueError):
                rt.prepare_chain((x, x), out=y)
        for kw in ({"method": "direct"}, {"provider": "axon"}, {"device": "cpu"}):
            with self.assertRaises(ValueError):
                rt.prepare_matmul(x, x, **kw)
        with self.assertRaises(ValueError):
            rt.prepare_chain((x, x), out=x)
        for opts in ({"deadline_us": 1}, {"policy": "realtime"}):
            with self.assertRaises(ValueError):
                axon.Runtime(**opts).prepare_chain((x, x))
        self.assertFalse(rt._resident_cache)

    def test_calibration_is_private_and_does_not_transfer(self):
        rt = axon.Runtime(device="auto", tune_rounds=5, prepare_budget_us=1000000)
        ctx = rt.cuda
        a = np.arange(12, dtype="f").reshape(3, 4)
        b = np.arange(8, dtype="f").reshape(4, 2)
        c = np.arange(10, dtype="f").reshape(2, 5)
        sentinel = np.full((3, 5), -1, dtype="f")
        inputs = (ctx.upload(a), ctx.empty(b.shape), ctx.upload(c))
        out = ctx.upload(sentinel)
        before = json.loads(ctx.diagnostics())
        graph = rt.prepare_chain(inputs, out, expected_calls=1000)
        info = rt.last_selection
        self.assertEqual(info["reason"], "measured")
        self.assertEqual(info["sample_pairs"], 5)
        self.assertEqual(info["graph_mode"], json.loads(graph.diagnostics())["mode"])
        self.assertGreater(info["prepare_ns"], info["calibration_ns"])
        after = json.loads(ctx.diagnostics())
        for key in ("h2d_bytes", "d2h_bytes", "d2d_bytes", "host_copy_bytes", "mapped_bytes"):
            self.assertEqual(before[key], after[key])
        self.assertGreater(after["calls"], before["calls"])
        np.testing.assert_array_equal(out.to_host(), sentinel)
        with self.assertRaises(ValueError):
            graph.execute()
        inputs[1].copy_from(b)
        for _ in range(3):
            self.assertIs(graph.execute(), out)
        np.testing.assert_array_equal(out.to_host(), a @ b @ c)
        calls = json.loads(ctx.diagnostics())["calls"]
        cached = rt.prepare_chain(inputs, expected_calls=1000)
        self.assertEqual(rt.last_selection["cache"], "hit")
        self.assertEqual(rt.last_selection["calibration_ns"], 0)
        self.assertEqual(json.loads(ctx.diagnostics())["calls"], calls)
        self.assertEqual(json.loads(cached.diagnostics())["mode"], info["graph_mode"])
        del cached, graph
        self.assertEqual(json.loads(ctx.diagnostics())["device_reserved_bytes"],
                         before["device_reserved_bytes"])


if __name__ == "__main__":
    unittest.main()
