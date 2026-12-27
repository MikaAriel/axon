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
            return Mock(_dest=self.x, selection=dict(device=device, binding_ns=setup),
                        side_effect=lambda *args: advance(run))

        with patch("_axon_runtime.perf_counter_ns", new=lambda: now), \
                patch("_axon_runtime._Execution", new=bind), \
                patch.object(axon.Runtime, "cuda", new=PropertyMock(side_effect=context)):
            for overhead, winner in ((30_000, "cpu"), (0, "cuda")):
                plan = rt.prepare(product, self.x, self.w, expected_calls=10)
                self.assertEqual(plan.selection["device"], winner)
                self.assertEqual(plan.selection["cpu_projected_ns"], 700 + 10 * 2_000)
                self.assertEqual(plan.selection["cuda_context_ns"], overhead)
                self.assertEqual(plan.selection["cuda_projected_ns"], overhead + 1_300 + 10 * 200)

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
