"""Resident policy tests. Set AXON_TEST_CUDA=1 for the native device checks."""
import gc
import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

import axon
import numpy as np
import _axon_resident as resident


class ResidentSelectionTests(unittest.TestCase):
    def test_linear_rejects_invalid_inputs_before_cuda(self):
        for rt in (axon.Runtime(realtime=True), axon.Runtime(deadline_us=1)):
            with self.assertRaises(ValueError):
                rt.prepare_linear(None, None)
            self.assertFalse(rt._devices)
        rt = axon.Runtime()
        for kwargs in (dict(fuse_bias=True), dict(replay=1), dict(expected_calls=True), dict(expected_calls=0)):
            with self.assertRaises(ValueError):
                rt.prepare_linear(None, None, **kwargs)
        with self.assertRaises(TypeError):
            rt.prepare_linear(np.eye(2), np.eye(2))
        self.assertFalse(rt._devices)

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

    def test_timeout_defers_once_then_retries_and_measures(self):
        rt = axon.Runtime(defer_cuda_retry=True, prepare_budget_us=1000, tune_rounds=3)
        a = np.eye(4)
        ctx = Mock()
        graph = ctx.graph.return_value
        graph.out = a.copy()
        graph.diagnostics.return_value = '{"capture_failures":0,"captures":1,"replay_calls":5}'
        with patch.object(rt, "_device", return_value=ctx), patch.object(
                resident, "perf_counter_ns", return_value=0) as clock:
            def slow_scratch(*_):
                clock.return_value += 1000000
            ctx._zeros.side_effect = slow_scratch
            resident.chain(rt, (a, a), None, 1000)
            info = rt.last_selection
            self.assertEqual(info["reason"], "time_budget")
            self.assertEqual(info["budget_stage"], "scratch")
            self.assertEqual(info["scratch_ns"], 1000000)
            self.assertFalse(rt._resident_cache)
            ctx.empty.assert_not_called()
            graph.execute.assert_not_called()

            # Never consume a deferral on an invalid binding.
            ctx.graph.side_effect = ValueError("wrong context")
            with self.assertRaises(ValueError):
                resident.chain(rt, (a, a), None, 1000)
            ctx.graph.side_effect = None
            self.assertIs(resident.chain(rt, (a, a), None, 1000), graph)
            self.assertEqual(rt.last_selection["reason"], "retry_deferred")
            self.assertEqual(rt.last_selection["graph_mode"], "chained")
            self.assertEqual(rt.last_selection["calibration_ns"], 0)
            self.assertFalse(rt._resident_deferred)
            self.assertEqual(ctx._zeros.call_count, 1)

            ctx._zeros.side_effect = None
            def advance():
                clock.return_value += 100
            graph.execute.side_effect = advance
            resident.chain(rt, (a, a), None, 1000)
            info = rt.last_selection
            self.assertEqual(info["reason"], "measured")
            self.assertIsNone(info["budget_stage"])
            self.assertEqual(info["trial_calls"], 15)  # 3 warm-up calls per graph + 3 pairs
            self.assertEqual(info["trial_first_ns"], 300)
            self.assertEqual(info["trial_capture_ns"], 100)
            self.assertEqual(info["trial_run_ns"], 1100)
            self.assertEqual(info["calibration_ns"], 1500)
            resident.chain(rt, (a, a), None, 1000)
            self.assertEqual(rt.last_selection["reason"], "cached")
            for name in ("trial_calls", "trial_capture_ns", "trial_first_ns", "trial_run_ns",
                         "scratch_ns", "calibration_ns", "validation_ns", "validation_release_ns"):
                self.assertEqual(rt.last_selection[name], 0)

    def test_retry_deferral_is_opt_in_and_automatic_only(self):
        with self.assertRaises(ValueError):
            axon.Runtime(defer_cuda_retry=1)
        a = np.eye(4)
        for options in ({}, {"defer_cuda_retry": True, "calibrate": True},
                        {"defer_cuda_retry": True, "cache_size": 0}):
            with self.subTest(options=options):
                rt = axon.Runtime(**options)
                ctx = Mock()
                ctx.graph.return_value.out = a.copy()
                with patch.object(rt, "_device", return_value=ctx), patch.object(
                        resident, "_measure", side_effect=resident._BudgetExpired("trial_graph")) as trials:
                    for _ in range(2):
                        resident.chain(rt, (a, a), None, 1000)
                        self.assertEqual(rt.last_selection["reason"], "time_budget")
                        self.assertFalse(rt._resident_deferred)
                    self.assertEqual(trials.call_count, 2)

    def test_deferral_is_bounded_scoped_and_clearable(self):
        rt = axon.Runtime(defer_cuda_retry=True, cache_size=1, prepare_budget_us=1000000)
        ctx = Mock()
        a, b = np.eye(4), np.eye(4)
        ctx.graph.return_value.out = b.copy()
        with patch.object(rt, "_device", return_value=ctx), patch.object(
                resident, "_measure", side_effect=resident._BudgetExpired("trial_graph")):
            for x, out, calls in ((a, None, 1000), (a, b, 1000), (a, None, 1000),
                                  (b, None, 1000), (b, None, 1001)):
                resident.chain(rt, (a, x), out, calls)
                self.assertEqual(rt.last_selection["reason"], "time_budget")
                self.assertEqual(len(rt._resident_deferred), 1)
            rt.clear_cache()
            self.assertFalse(rt._resident_deferred)

    def test_timeout_in_capture_stops_before_next_call(self):
        rt = axon.Runtime(defer_cuda_retry=True, prepare_budget_us=1000, tune_rounds=3)
        ctx = Mock()
        a = np.eye(4)
        graph = ctx.graph.return_value
        graph.out = a.copy()
        with patch.object(rt, "_device", return_value=ctx), patch.object(
                resident, "perf_counter_ns", return_value=0) as clock:
            def expire_during_capture():
                if graph.execute.call_count == 6:  # 4 chained, replay first, capture
                    clock.return_value = 1000001
            graph.execute.side_effect = expire_during_capture
            resident.chain(rt, (a, a), None, 1000)
            info = rt.last_selection
            self.assertEqual(info["reason"], "time_budget")
            self.assertEqual(info["budget_stage"], "trial_capture")
            self.assertEqual(info["trial_capture_ns"], 1000001)
            self.assertEqual(info["trial_calls"], 6)
            self.assertFalse(rt._resident_cache)
            graph.diagnostics.assert_not_called()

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


class ResidentSlotTests(unittest.TestCase):
    def setUp(self):
        self.rt = axon.Runtime(prepare_budget_us=1000000)
        self.x = np.eye(3, dtype="f")
        self.w = Mock(spec=axon.DeviceArray, shape=self.x.shape, dtype=self.x.dtype)

    def test_reject_before_creating_context(self):
        x, w = self.x, self.w
        with patch.object(self.rt, "_device") as device:
            for operands in ((x,), (x, x), (w, w), (w, x, x), (x, object()),
                             (x.astype("d"), w), (x.astype("i"), w), (x.T, w),
                             (x[:, :2].copy(), w), (x[:0], w), (x.ravel(), w)):
                with self.assertRaises(ValueError):
                    self.rt.prepare_cuda_slots(operands)
            for kw in ({"mode": "unknown"}, {"slots": True}, {"slots": 0},
                       {"expected_calls": 0}, {"expected_calls": False}):
                with self.assertRaises(ValueError):
                    self.rt.prepare_cuda_slots((x, w), **kw)
            device.assert_not_called()
        for kw in ({"policy": "realtime"}, {"deadline_us": 10}):
            with self.assertRaises(ValueError):
                axon.Runtime(**kw).prepare_cuda_slots((w, x))

    def test_two_bindings_one_calibration(self):
        rt, x, w = self.rt, self.x, self.w
        ctx = Mock()
        dynamic = [Mock(spec=axon.DeviceArray, shape=x.shape, dtype=x.dtype) for _ in range(2)]
        ctx.empty.side_effect = dynamic
        binds = []

        def graph(inputs, *, _mode, out=None):
            self.assertIs(inputs[0], w)
            self.assertIs(inputs[2], w)
            binds.append((inputs[1], _mode))
            if out is None:
                out = Mock(spec=axon.DeviceArray, shape=x.shape, dtype=x.dtype)
            return Mock(out=out)

        ctx.graph.side_effect = graph
        with patch.object(rt, "_device", return_value=ctx), patch.object(
                resident, "_measure", return_value={"graph_mode": "replay"}) as trials:
            left, right = rt.prepare_cuda_slots((w, x, w), slots=2, expected_calls=1000)
        trials.assert_called_once()
        self.assertEqual(binds, [(dynamic[0], "chained"), (dynamic[0], "replay"),
                                 (dynamic[1], "replay")])
        info = rt.last_selection
        self.assertEqual((info["method"], info["input_index"], info["slots"]),
                         ("resident_slots", 1, 2))
        self.assertEqual(info["first_binding"]["reason"], "measured")
        for buffer in dynamic:
            buffer.copy_from.assert_not_called()
        left.execute(x)
        right.execute(x)
        for buffer in dynamic:
            buffer.copy_from.assert_called_once_with(x)
        self.assertEqual(ctx.graph.call_count, 3)

    def test_slot_lease_survives_failures_and_rejects_concurrent_use(self):
        ctx = Mock()
        with patch.object(self.rt, "_device", return_value=ctx):
            slot, = self.rt.prepare_cuda_slots((self.x, self.w), mode="chained")
        upload = ctx.empty.return_value.copy_from
        execute = ctx.graph.return_value.execute
        download = execute.return_value.to_host
        with ThreadPoolExecutor(max_workers=1) as workers:
            with slot.borrow(self.x):
                with self.assertRaisesRegex(RuntimeError, "already in use"):
                    workers.submit(slot.execute, self.x).result(timeout=5)
                self.assertEqual(upload.call_count, 1)
        for failing in (upload, execute, download):
            failing.side_effect = RuntimeError("injected")
            with self.assertRaisesRegex(RuntimeError, "injected"):
                slot.execute(self.x)
            failing.side_effect = None
            self.assertIs(slot.execute(self.x), download.return_value)
        with self.assertRaisesRegex(ValueError, "consumer"):
            with slot.borrow(self.x):
                raise ValueError("consumer")
        self.assertIs(slot.execute(self.x), download.return_value)

    def test_partial_preparation_does_not_report_success(self):
        ctx = Mock()
        ctx.graph.side_effect = [Mock(), MemoryError("second graph")]
        with patch.object(self.rt, "_device", return_value=ctx):
            with self.assertRaisesRegex(MemoryError, "second graph"):
                self.rt.prepare_cuda_slots((self.x, self.w), slots=2)
            self.assertIsNone(self.rt.last_selection)


@unittest.skipUnless(os.environ.get("AXON_TEST_CUDA") == "1", "enable AXON_TEST_CUDA for device tests")
class ResidentCudaTests(unittest.TestCase):
    def test_resident_linear_orientation_bias_and_replay(self):
        rng = np.random.default_rng(23043)
        for dtype in (np.float32, np.float64):
            rt = axon.Runtime(profile="off")
            ctx = rt.cuda
            for m, k, n in ((1,3,5), (9,11,7), (64,32,128), (7,13,1)):
                x = rng.integers(-2, 3, size=(m,k)).astype(dtype)
                w = rng.integers(-2, 3, size=(n,k)).astype(dtype)
                b = np.arange(n, dtype=dtype).reshape(1,n)
                a, weight, bias = [ctx.upload(v) for v in (x, w, b)]
                out = ctx.empty((m,n), dtype)
                without = rt.prepare_linear(a, weight, out=out)
                self.assertEqual(rt.last_selection["kernel"], "matmul_t")
                self.assertEqual(json.loads(without.diagnostics())["intermediate_bytes"], 0)
                np.testing.assert_array_equal(without.execute().to_host(), x @ w.T)
                for fuse in (False, True):
                    p = rt.prepare_linear(a, weight, bias, out=out, fuse_bias=fuse, replay=True)
                    info = json.loads(p.diagnostics())
                    fused = info["fused_biases"]
                    self.assertEqual(info["removed_transposes"], 1)
                    self.assertEqual(len(info["linear_algorithms"]), fused)
                    if not fuse or n == 1:
                        self.assertFalse(fused)
                    if fuse and not fused:
                        self.assertEqual(rt.last_selection["reason"], "bias_fallback")
                    for change in (0,1,2):
                        weight.copy_from(w - change)
                        bias.copy_from(b + change)
                        self.assertIs(p.execute(), out)
                        np.testing.assert_array_equal(out.to_host(), x @ (w-change).T + (b+change))
                    self.assertEqual(json.loads(p.diagnostics())["replay_calls"], 2)
                with self.assertRaises(TypeError):
                    p.execute(inputs=[a, weight])
                with self.assertRaises(ValueError):
                    rt.prepare_linear(a, weight, ctx.empty((2,n), dtype))
                with self.assertRaises(ValueError):
                    rt.prepare_linear(a, ctx.empty((n,k+1), dtype))
                with self.assertRaises(ValueError):
                    rt.prepare_linear(a, weight, axon.Runtime().cuda.upload(b))

    def test_resident_linear_strict_separate_rounding(self):
        ctx = (rt := axon.Runtime()).cuda
        for dtype in (np.float32, np.float64):
            # (1 + eps) * (1 - eps) rounds to 1 before subtraction.
            eps = np.finfo(dtype).eps
            x = np.array([[1+eps]], dtype)
            weight = np.array([[1-eps], [np.inf], [-0.0], [np.nan], [1.5],
                               [np.finfo(dtype).max]], dtype)
            b = np.array([[-1., 0., -0., 1., -1.5, -1.]], dtype)
            a, w, bias = [ctx.upload(v) for v in (x, weight, b)]
            p = rt.prepare_linear(a, w, bias)
            self.assertEqual(rt.last_selection["kernel"], "matmul_t_add_bias")
            with np.errstate(over="ignore"):
                reference = (x @ weight.T) + b
            result = p.execute_many(2).to_host()
            np.testing.assert_array_equal(result, reference)
            # A product halfway between two representable values rounds
            # to even before subtracting 1.5. Check signed zero against
            # the same cuBLAS product with an explicit second addition.
            self.assertEqual(result[0, 4], 2*eps)
            separate = rt.prepare_linear(a, w).execute().to_host() + b
            self.assertEqual(np.signbit(result[0, 2]), np.signbit(separate[0, 2]))
            with self.assertRaises(ValueError):
                rt.prepare_linear(a, w, bias, out=w)

    def test_pageable_staging_reuses_private_buffers(self):
        for dtype in (np.float32, np.float64):
            rt = axon.Runtime()
            ctx = rt.cuda
            x = np.arange(6, dtype=dtype).reshape(2, 3)
            w = np.arange(15, dtype=dtype).reshape(3, 5)
            weight = ctx.upload(w)
            y = x @ w
            out = np.empty_like(y)
            pinned = lambda: json.loads(ctx.diagnostics())["pinned_reserved_bytes"]
            before = pinned()
            with self.assertRaises(ValueError):
                rt.prepare_cuda_slots((x, weight), stage_host=1)
            slot, = rt.prepare_cuda_slots((x, weight), mode="replay", stage_host=True)
            self.assertEqual(rt.last_selection["staging_bytes_per_slot"], x.nbytes + y.nbytes)
            reserved = before + 2 * max(4096, os.sysconf("SC_PAGESIZE"))
            self.assertEqual(pinned(), reserved)
            a = slot.execute(x)
            self.assertIs(slot.execute(x * 2, out=out), out)
            np.testing.assert_array_equal(out, y * 2)
            np.testing.assert_array_equal(a, y)
            for bad in (x[:1], x.astype(np.int32), x[:, ::-1]):
                with self.assertRaises(ValueError):
                    slot.execute(bad, out=out)
            out.flags.writeable = False
            with self.assertRaises(ValueError):
                slot.execute(x, out=out)
            with slot.borrow(x * 3) as result:
                np.testing.assert_array_equal(result.to_host(), y * 3)
            self.assertEqual(pinned(), reserved)
            del result, slot
            self.assertEqual(pinned(), before)

    def test_slot_updates_reuse_storage_and_transfer_only_boundaries(self):
        rt = axon.Runtime()
        ctx = rt.cuda
        for dtype in (np.float32, np.float64):
            x = np.arange(6, dtype=dtype).reshape(2, 3)
            w = np.arange(9, dtype=dtype).reshape(3, 3)
            weight = ctx.upload(w)
            before = json.loads(ctx.diagnostics())
            left, right = rt.prepare_cuda_slots((x, weight, weight), slots=2, mode="replay")
            prepared = json.loads(ctx.diagnostics())
            self.assertEqual(prepared["h2d_bytes"], before["h2d_bytes"])
            first = left.execute(x)
            second = left.execute(x * 2)
            np.testing.assert_array_equal(second, (x * 2) @ w @ w)
            updated = w + 1
            weight.copy_from(updated)
            rt.clear_cache()
            out = np.empty_like(x)
            self.assertIs(left.execute(x * 3, out=out), out)
            np.testing.assert_array_equal(out, (x * 3) @ updated @ updated)
            with left.borrow(x * 4) as result:
                with self.assertRaises(RuntimeError):
                    left.execute(x)
                np.testing.assert_array_equal(right.execute(x * 5), (x * 5) @ updated @ updated)
                np.testing.assert_array_equal(result.to_host(), (x * 4) @ updated @ updated)
            np.testing.assert_array_equal(first, x @ w @ w)
            after = json.loads(ctx.diagnostics())
            self.assertEqual(after["h2d_bytes"] - before["h2d_bytes"], 5 * x.nbytes + w.nbytes)
            self.assertEqual(after["d2h_bytes"] - before["d2h_bytes"], 5 * out.nbytes)
            self.assertEqual(after["device_reserved_bytes"], prepared["device_reserved_bytes"])
            stats = json.loads(left.diagnostics())
            self.assertEqual(stats["chained_calls"] + stats["replay_calls"], 4)
            del left, right, result
            gc.collect()
            self.assertEqual(json.loads(ctx.diagnostics())["device_reserved_bytes"],
                             before["device_reserved_bytes"])

    def test_slot_rejects_foreign_context_and_recovers_after_input_and_output_errors(self):
        rt = axon.Runtime()
        ctx = rt.cuda
        x = np.eye(3, dtype="f")
        foreign = axon.Runtime().cuda.upload(x)
        with self.assertRaises(ValueError):
            rt.prepare_cuda_slots((foreign, x))
        weight = ctx.empty(x.shape, x.dtype)
        slot, = rt.prepare_cuda_slots((weight, x))
        with self.assertRaises(ValueError):
            slot.execute(x)  # uninitialized fixed input
        weight.copy_from(x * 3)
        for bad in (x[:2], x.astype("d"), x.T):
            with self.assertRaises(ValueError):
                slot.execute(bad)
            with self.assertRaises(ValueError):
                slot.execute(x, out=bad)
            np.testing.assert_array_equal(slot.execute(x * 2), x * 6)

    def test_partial_slot_failure_releases_native_buffers(self):
        rt = axon.Runtime()
        ctx = rt.cuda
        x = np.eye(3, dtype="f")
        weight = ctx.upload(x)
        before = json.loads(ctx.diagnostics())["device_reserved_bytes"]

        class LimitedContext:
            allocations = 0
            graph = ctx.graph

            def empty(self, shape, dtype):
                self.allocations += 1
                if self.allocations == 2:
                    raise MemoryError("second slot")
                return ctx.empty(shape, dtype)

        with patch.object(rt, "_device", return_value=LimitedContext()):
            with self.assertRaisesRegex(MemoryError, "second slot"):
                rt.prepare_cuda_slots((weight, x), slots=2)
        self.assertIsNone(rt.last_selection)
        gc.collect()
        self.assertEqual(json.loads(ctx.diagnostics())["device_reserved_bytes"], before)
        slot, = rt.prepare_cuda_slots((weight, x))
        np.testing.assert_array_equal(slot.execute(x), x)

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
