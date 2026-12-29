import json
import os
import unittest
from unittest.mock import patch, Mock, PropertyMock
from threading import Lock
from pathlib import Path
import sys

import numpy as np
import axon


def product(x, w):
    return (x @ w) @ w


class Execution(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(15, dtype="f").reshape(5, 3)
        self.w = np.eye(3, dtype="f") * 2

    def check_plan(self, device):
        rt = axon.Runtime(device=device)
        x, w = self.x, self.w
        live = rt.prepare(product, x, w)
        frozen = rt.prepare(product, x, w, constants=(1,))
        y = live(x, w)
        np.testing.assert_array_equal(y, 4*x)
        w[0, 1] = 3
        self.assertIs(y, live(x, w))
        np.testing.assert_array_equal(y, product(x, w))
        dest = np.empty_like(x)
        self.assertIs(frozen(x, out=dest), dest)
        np.testing.assert_array_equal(dest, 4*x)
        frozen(2*x)
        np.testing.assert_array_equal(dest, 4*x)
        self.assertEqual(frozen.selection["device"], device)
        with self.assertRaises(ValueError):
            live(x)
        with self.assertRaises(TypeError):
            frozen(x.astype("d"))
        for bad in (x[:, ::-1], x.T, x[:1]):
            with self.assertRaises(ValueError):
                frozen(bad)
        dest.flags.writeable = False
        with self.assertRaises(ValueError):
            frozen(x, out=dest)
        self.assertIs(frozen(x, out=x), x)
        np.testing.assert_array_equal(x, 4*np.arange(15).reshape(5, 3))

    def test_cpu(self):
        self.check_plan("cpu")

    def test_prepare_product_snapshot_and_output(self):
        x, w = self.x, self.w
        rt = axon.Runtime()
        plan = rt.prepare_product(x, w)
        self.assertEqual(plan.selection["device"], "cpu")
        self.assertEqual(plan.selection["arguments"], (0,))
        self.assertEqual(plan.selection["descriptor_cache"], "bypass")
        self.assertFalse(rt._expression_cache)
        w.fill(0)
        y = plan(x)
        np.testing.assert_array_equal(y, 2*x)
        self.assertIs(plan(2*x), y)
        np.testing.assert_array_equal(y, 4*x)
        dest = np.empty_like(x)
        self.assertIs(plan(x, out=dest), dest)
        np.testing.assert_array_equal(dest, 2*x)
        np.testing.assert_array_equal(y, 4*x)
        self.assertIs(plan(x, out=x), x)
        np.testing.assert_array_equal(x, dest)

    def test_prepare_product_chain_matches_expression(self):
        rt = axon.Runtime()
        x, w = self.x.astype("d"), self.w.astype("d")
        v = np.arange(6, dtype="d").reshape(3, 2)

        def chain(x, w, v):
            return x @ w @ v

        expected = chain(x, w, v)
        explicit = rt.prepare_product(x, w, v, tile_rows=4, expected_calls=12)
        self.assertEqual(explicit.selection["tail_rows"], 1)
        self.assertEqual(explicit.selection["expected_calls"], 12)
        plans = [rt.prepare(chain, x, w, v, constants=spec)
                 for spec in (("w", "v"), [1, "v"], (1, 2))]
        w.fill(0)
        v.fill(0)
        for plan in [explicit, *plans]:
            np.testing.assert_array_equal(plan(x), expected)
            np.testing.assert_array_equal(plan(2*x), 2*expected)

    def test_prepare_product_preserves_guards(self):
        x, w = self.x, self.w
        rt = axon.Runtime()
        with self.assertRaises(TypeError):
            rt.prepare_product(x)
        with self.assertRaises(TypeError):
            rt.prepare_product(x, w.astype("d"))
        for bad in (w[:2], w.T, w.ravel()):
            with self.assertRaises(ValueError):
                rt.prepare_product(x, bad)
        for options in (dict(tile_rows=4), dict(device="unknown"), dict(expected_calls=0)):
            with self.assertRaises(ValueError):
                rt.prepare_product(x, w, **options)
        with self.assertRaises(ValueError):
            axon.Runtime(realtime=True).prepare_product(x, w)
        with self.assertRaises((MemoryError, BlockingIOError)):
            axon.Runtime(memory_limit=8).prepare_product(x, w)
        plan = rt.prepare_product(x, w, device="auto", expected_calls=1)
        self.assertEqual(plan.selection["device"], "cpu")
        with self.assertRaises(ValueError):
            plan(x[:1])
        with self.assertRaises(ValueError):
            plan(x, out=x[:1])
        with self.assertRaises(TypeError):
            plan(x, out=x.astype("d"))
        with self.assertRaises(ValueError):
            plan(x, w)

    def test_auto(self):
        rt = axon.Runtime(device="auto", calibration_budget_bytes=0)
        plan = rt.prepare(product, self.x, self.w, expected_calls=128)
        self.assertEqual(rt.last_selection["reason"], "memory_budget")
        self.assertFalse(rt._devices)
        np.testing.assert_array_equal(plan(self.x, self.w), 4*self.x)
        rt = axon.Runtime(device="auto", prepare_budget_us=500000)
        plan = rt.prepare(product, self.x, self.w, expected_calls=128)
        np.testing.assert_array_equal(plan(self.x, self.w), 4*self.x)

    def test_auto_budget_and_unavailable(self):
        x = np.eye(4, dtype="f")
        rt = axon.Runtime(device="auto", prepare_budget_us=500000)
        with patch.object(axon.Runtime, "cuda", new_callable=PropertyMock) as device:
            device.side_effect = MemoryError()
            plan = rt.prepare(lambda x, w: x @ w, x, x, expected_calls=128)
            self.assertEqual(plan.selection["reason"], "memory_budget")
            np.testing.assert_array_equal(plan(x, x), x)
            with self.assertRaises(MemoryError):
                rt.prepare(lambda x, w: x @ w, x, x, device="cuda")
            device.reset_mock()
            rt = axon.Runtime(device="auto", calibration_budget_bytes=24576)
            a = np.eye(32, dtype="f")
            plan = rt.prepare(lambda x: x @ x, a, expected_calls=128)
            self.assertEqual(plan.selection["reason"], "memory_budget")
            device.assert_not_called()
            # Exactly two pinned endpoints fit after deduplicating the input.
            budget = 6 * a.nbytes + 2 * max(4096, os.sysconf("SC_PAGE_SIZE"))
            rt = axon.Runtime(device="auto", calibration_budget_bytes=budget, prepare_budget_us=500000)
            plan = rt.prepare(lambda x: x @ x, a, expected_calls=128)
            device.assert_called_once_with()
            self.assertEqual(plan.selection["reason"], "memory_budget")

    def test_auto_charges_cuda_context_once(self):
        rt = axon.Runtime(device="auto")
        now = 0

        def advance(ns):
            nonlocal now
            now += ns

        cold = True

        def context():
            nonlocal cold
            if cold:
                advance(30_000)
                cold = False

        def bind(runtime, arrays, order, changing, device, calls):
            setup, run = (700, 2_000) if device == "cpu" else (1_300, 200)
            advance(setup)
            dest = np.empty_like(self.x)

            def execute(x, w):
                advance(run)
                dest[:] = product(x, w)
                return dest

            return Mock(_dest=dest, selection=dict(device=device, binding_ns=setup), side_effect=execute)

        with patch("_axon_runtime.perf_counter_ns", new=lambda: now), \
                patch("_axon_runtime._Execution", new=bind), \
                patch.object(axon.Runtime, "cuda", new=PropertyMock(side_effect=context)):
            for overhead, winner in ((30_000, "cpu"), (0, "cuda")):
                plan = rt.prepare(product, self.x, self.w, expected_calls=10)
                self.assertEqual(plan.selection["device"], winner)
                self.assertEqual(plan.selection["cpu_projected_ns"], 700 + 10 * 2_000)
                self.assertEqual(plan.selection["cuda_context_ns"], overhead)
                self.assertEqual(plan.selection["cuda_projected_ns"], overhead + 1_300 + 10 * 200)

                probe = plan.selection["probe"]
                self.assertEqual(probe["checked_pairs"], 4 if overhead else 8)
                self.assertEqual(probe["origin"], "local_cpu_cuda_probe")
                self.assertEqual(probe["scope"], "same_plans_default_output")
                self.assertEqual(probe["lifecycle"], "unmeasured")
                self.assertEqual(probe["consumer"], "host_fp64_sum")
                self.assertEqual(probe["validation"], "not_run" if overhead else "negated_first_argument")
                json.dumps(plan.selection, allow_nan=False)

    def test_auto_comparison_stays_out_of_the_execution_loop(self):
        rt = axon.Runtime(device="auto", prepare_budget_us=2_000_000)
        dest = np.empty_like(self.x)
        fake = Mock(_dest=dest, selection=dict(device="cuda", binding_ns=10**12),
                    side_effect=lambda frame: np.matmul(frame, self.w, out=dest))
        with patch.object(axon.Runtime, "cuda", new_callable=PropertyMock), \
                patch("_axon_runtime._CudaExecution", return_value=fake):
            plan = rt.prepare_product(self.x, self.w, expected_calls=10)
        self.assertEqual(plan.selection["device"], "cpu")
        self.assertEqual(plan.selection["probe"]["checked_pairs"], 4)
        expected = self.x @ self.w
        self.assertIs(plan(self.x, out=self.x), self.x)
        np.testing.assert_array_equal(self.x, expected)
        self.assertEqual(fake.call_count, 4)

    def test_auto_checks_cuda_against_native_cpu_before_publication(self):
        # Equal sums can conceal errors in the final partial comparison block.
        for dtype in ("f", "d"):
            x = np.ones((8193, 2), dtype=dtype)
            w = np.eye(2, dtype=dtype)
            for failure in ("mismatch", "partial", "alias", "foreign"):
                rt = axon.Runtime(device="auto", prepare_budget_us=2_000_000)
                dest = x.view() if failure == "alias" else np.empty_like(x)

                def execute(frame):
                    dest[:-1] = frame[:-1]
                    if failure == "mismatch":
                        dest[-1] = (2, 0)
                    return frame if failure == "foreign" else dest

                fake = Mock(_dest=dest, selection=dict(device="cuda", binding_ns=1), side_effect=execute)
                with self.subTest(dtype=dtype, failure=failure), \
                        patch.object(axon.Runtime, "cuda", new_callable=PropertyMock), \
                        patch("_axon_runtime._CudaExecution", return_value=fake):
                    with self.assertRaisesRegex(RuntimeError, "expression probe"):
                        rt.prepare_product(x, w, expected_calls=10)
                    self.assertIsNone(rt.last_selection)
                    np.testing.assert_array_equal(x, 1)
                    if failure == "alias":
                        fake.assert_not_called()

    def test_auto_requires_fresh_cuda_win_and_preserves_aliased_inputs(self):
        x = self.w
        x.flags.writeable = False
        for case in ("slower", "wrong", "timeout", "no_slot"):
            rt = axon.Runtime(device="auto", prepare_budget_us=100)
            now = 0
            order_seen = []

            def bind(runtime, arrays, order, changing, device, calls):
                dest = np.empty_like(x)

                def execute(left, right):
                    nonlocal now
                    order_seen.append(device)
                    fresh = len(order_seen) > 8
                    np.testing.assert_array_equal(left, -x if fresh else x)
                    self.assertIs(right, x)
                    dest[:] = left @ right
                    now += 2000 if device == "cpu" else 200
                    if fresh and device == "cuda":
                        if case == "slower":
                            now += 3000
                        if case == "timeout":
                            now += 100_000
                        if case == "wrong":
                            dest.fill(0)
                    return dest

                return Mock(_dest=dest, selection=dict(device=device, binding_ns=1), side_effect=execute)

            allocation = rt._allocate if case != "no_slot" else Mock(side_effect=BlockingIOError())
            with self.subTest(case=case), patch("_axon_runtime.perf_counter_ns", new=lambda: now), \
                    patch("_axon_runtime._Execution", new=bind), patch.object(rt, "_allocate", allocation), \
                    patch.object(axon.Runtime, "cuda", new_callable=PropertyMock):
                def prepare():
                    return rt.prepare(lambda left, right: left @ right, x, x, expected_calls=10)
                if case == "wrong":
                    with self.assertRaisesRegex(RuntimeError, "numerical mismatch"):
                        prepare()
                    self.assertIsNone(rt.last_selection)
                    continue
                plan = prepare()
                self.assertEqual(plan.selection["device"], "cpu")
                probe = plan.selection["probe"]
                if case == "slower":
                    self.assertEqual(probe["checked_pairs"], 8)
                    self.assertEqual(order_seen[8:], ["cuda", "cpu", "cpu", "cuda"] * 2)
                    self.assertEqual(plan.selection["cuda_projected_ns"], 32_001)
                    self.assertEqual(probe["validation_samples_ns"][1], [3200] * 4)
                else:
                    reason = "time_budget" if case == "timeout" else "memory_budget"
                    self.assertEqual(plan.selection["reason"], reason)
                    self.assertEqual(probe["validation"], "incomplete")
            np.testing.assert_array_equal(x, np.eye(3) * 2)

    def test_failed_slot_cannot_be_borrowed(self):
        from _axon_runtime import _HostChain
        inner = Mock(_busy=Lock(), _stage=(self.x, self.x.copy()))
        slot = _HostChain(inner, 0)
        pending = slot.borrow(self.x)
        inner._plan._exchange.side_effect = RuntimeError("simulated failed transfer")
        with self.assertRaises(RuntimeError):
            slot.execute(self.x)
        with self.assertRaisesRegex(RuntimeError, "discard"):
            with pending:
                self.fail("a failed slot must not publish data")
        inner._input.copy_from.assert_not_called()

    def test_paired_regression(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        try:
            import benchmark_gpu_competition as bench
        finally:
            sys.path.pop(0)
        scores = {"control": dict(block_ns=[100]*6), "plan": dict(block_ns=[90]*4 + [110]*2)}
        bench.gate(scores, "plan", "control")
        with self.assertRaises(ValueError):
            bench.gate(scores, "control", "plan")
        scores["plan"]["block_ns"] = [70]*3 + [101]*3
        with self.assertRaises(ValueError):
            bench.gate(scores, "plan", "control")

    def test_unsupported(self):
        rt = axon.Runtime()
        for op in (lambda x, w: x @ (w @ w), lambda x, w: x + w, lambda x, w: x @ x,
                   lambda x, w: x @ w if w else x, lambda x, w: x, None):
            with self.assertRaises(ValueError):
                rt.prepare(op, self.x, self.w)
        for indices in ((2,), (0, 1), (-1,), (True,), (1, 1)):
            with self.assertRaises(ValueError):
                rt.prepare(product, self.x, self.w, constants=indices)
        with self.assertRaises(ValueError):
            axon.Runtime(realtime=True).prepare(product, self.x, self.w)
        with self.assertRaises((MemoryError, BlockingIOError)):
            axon.Runtime(memory_limit=8).prepare(product, self.x, self.w)

    @unittest.skipUnless(os.getenv("AXON_TEST_CUDA") == "1", "CUDA test")
    def test_cuda(self):
        self.check_plan("cuda")
        rt = axon.Runtime(device="cuda")
        a, b, c = (np.arange(i*j, dtype="d").reshape(i, j) for i, j in [(3, 4), (4, 5), (5, 2)])
        plan = rt.prepare(lambda x, y, z: x @ y @ z, a, b, c, constants=(0, 2))
        np.testing.assert_array_equal(plan(b+1), a @ (b+1) @ c)
        square = rt.prepare(lambda x: x @ x, self.w)
        np.testing.assert_array_equal(square(2*self.w), 4*self.w @ self.w)

    @unittest.skipUnless(os.getenv("AXON_TEST_CUDA") == "1", "CUDA test")
    def test_upload_per_parameter(self):
        rt = axon.Runtime(device="cuda")
        ctx = rt.cuda
        for dtype in (np.float32, np.float64):
            x = np.arange(9, dtype=dtype).reshape(3, 3)
            for op, arity in ((lambda x: x @ x, 1), (lambda x: x @ x @ x, 1),
                              (lambda x, y: y @ x @ x @ y, 2), (lambda x, y: x @ y @ y, 2)):
                before = json.loads(ctx.diagnostics())
                # Same address at prepare time must not couple distinct arguments.
                p = rt.prepare(op, *([x] * arity))
                self.assertEqual(p.selection["extra_uploads"], arity - 1)
                self.assertEqual(p.selection["upload_bytes_per_call"], arity * x.nbytes)
                self.assertEqual(p.selection["download_bytes_per_call"], x.nbytes)
                self.assertEqual(p.selection["waits_per_call"], arity)
                self.assertEqual(p.selection["staging_bytes_per_call"], (arity + 1) * x.nbytes)
                self.assertEqual(json.loads(ctx.diagnostics())["h2d_bytes"], before["h2d_bytes"])
                for i in range(3):
                    args = (x + i, np.eye(3, dtype=dtype) * (i + 2))[:arity]
                    np.testing.assert_array_equal(p(*args), op(*args))
                after = json.loads(ctx.diagnostics())
                self.assertEqual(after["h2d_bytes"] - before["h2d_bytes"], 3 * arity * x.nbytes)
                self.assertEqual(after["d2h_bytes"] - before["d2h_bytes"], 3 * x.nbytes)
                self.assertEqual(after["exchange_waits"] - before["exchange_waits"], 3)
            # A normal graph keeps independent positions for replacement operands.
            a, b = ctx.upload(x), ctx.upload(x + 1)
            graph = ctx.graph([a, a])
            np.testing.assert_array_equal(graph.execute([a, b]).to_host(), x @ (x + 1))

    @unittest.skipUnless(os.getenv("AXON_TEST_CUDA") == "1", "CUDA test")
    def test_direct_pinned_exchange(self):
        rt = axon.Runtime()
        ctx = rt.cuda
        for mode in ("chained", "replay"):
            for dtype in (np.float32, np.float64):
                w = np.eye(3, dtype=dtype) * 2
                x = ctx.pinned((8, 3), dtype)
                out = ctx.pinned((6, 3), dtype)[1:4]
                slot, = rt.prepare_cuda_slots([ctx.upload(w), x[:3]], stage_host=False, mode=mode)
                before = json.loads(ctx.diagnostics())
                for i in range(3):
                    x[1:4] = np.arange(9).reshape(3, 3) + i
                    self.assertIs(slot.execute(x[1:4], out=out), out)
                    np.testing.assert_array_equal(out, w @ x[1:4])
                after = json.loads(ctx.diagnostics())
                d = json.loads(slot.diagnostics())
                self.assertEqual((d["pinned_exchanges"], d["exchange_waits"], d["stage_copy_bytes"]),
                                 (3, 3, 0))
                self.assertEqual(d["captures"], int(mode == "replay"))
                self.assertEqual(after["pinned_exchanges"] - before["pinned_exchanges"], 3)
                for key in ("host_copy_bytes", "pinned_reserved_bytes", "stage_copy_bytes"):
                    self.assertEqual(after[key], before[key])
                with slot.borrow(x[1:4]) as resident:
                    with self.assertRaises(RuntimeError):
                        slot.execute(x[1:4], out=out)
                    np.testing.assert_array_equal(resident.to_host(), w @ x[1:4])
                out.flags.writeable = False
                with self.assertRaises(ValueError):
                    slot.execute(x[:3], out=out)
                out.flags.writeable = True
                # All these must fall back before enqueueing a direct exchange.
                source = x[1:4]
                foreign = axon.Runtime().cuda.pinned(source.shape, dtype)
                foreign[...] = source
                for src, dst in ((foreign, out), (source.copy(), out), (source, x[5:]),
                                 (source, np.empty_like(out)), (source, source)):
                    expected = w @ src
                    self.assertIs(slot.execute(src, out=dst), dst)
                    np.testing.assert_array_equal(dst, expected)
                self.assertEqual(json.loads(slot.diagnostics())["pinned_exchanges"], 3)

    @unittest.skipUnless(os.getenv("AXON_TEST_CUDA") == "1", "CUDA test")
    def test_host_exchange(self):
        rt = axon.Runtime()
        a, b, c = (np.arange(i*j, dtype="d").reshape(i, j) for i, j in [(3, 4), (4, 5), (5, 2)])
        frames = np.stack([b+i for i in range(7)])
        for mode in ("chained", "replay"):
            slot, = rt.prepare_cuda_slots([rt.cuda.upload(a), b, rt.cuda.upload(c)],
                                          mode=mode, stage_host=True)
            dest = np.empty((7, 3, 2))
            self.assertIs(slot.execute_batch(frames, out=dest), dest)
            np.testing.assert_array_equal(dest, a @ frames @ c)
            d = json.loads(slot.diagnostics())
            self.assertEqual((d["host_exchanges"], d["upload_bytes"], d["download_bytes"]),
                             (7, frames.nbytes, dest.nbytes))
            self.assertEqual((d["pinned_exchanges"], d["exchange_waits"], d["stage_copy_bytes"]),
                             (0, 7, frames.nbytes + dest.nbytes))
            self.assertEqual(d["captures"], int(mode == "replay"))
            with self.assertRaises(ValueError):
                slot.execute_batch(frames, out=dest[:6])
            with slot.borrow(b) as current:
                with self.assertRaises(RuntimeError):
                    slot.execute(b)
                np.testing.assert_array_equal(current.to_host(), a @ b @ c)
            np.testing.assert_array_equal(slot.execute(b+1), a @ (b+1) @ c)
        x = self.w
        slot, = rt.prepare_cuda_slots([x, rt.cuda.upload(x)], mode="chained", stage_host=True)
        frames = np.stack([x, x])
        with self.assertRaises(ValueError):
            slot.execute_batch(frames, out=frames)
        self.assertIs(slot.execute(x, out=x), x)
        np.testing.assert_array_equal(x, 4*np.eye(3))


if __name__ == "__main__":
    unittest.main()
