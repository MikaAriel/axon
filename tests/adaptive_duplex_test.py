"""CPU-only policy and failure tests, never import or probe a CUDA driver."""
import json
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import axon_adaptive as policy
import axon_duplex as duplex


class FakePlan:
    def __init__(self, rows, weights, *, slots, budget_bytes, **kw):
        self.b = weights.copy()
        self.frame = 4*rows*sum(weights.shape)
        self.stats = dict(slots=slots, reserved_budget_bytes=budget_bytes,
                          weight_version=1, weight_h2d_bytes=weights.nbytes)
        self.calls = 0

    def reserve_async(self, count, *, transfer, pinned_budget_bytes):
        size = self.frame*count
        fallback = size + self.frame*self.stats["slots"] > pinned_budget_bytes
        fixed = self.stats["slots"] * self.frame
        self.stats.update(transfer="staged" if fallback else transfer,
                          fallback="pinned_budget" if fallback else "none", async_bytes=size,
                          allocations=1, pinned_slot_bytes=fixed, pinned_startup_bytes=fixed+self.b.nbytes,
                          async_pinned_bytes=0 if fallback else size,
                          peak_bytes=self.stats["reserved_budget_bytes"]-size)

    def diagnostics(self):
        return json.dumps(self.stats)

    def submit(self, x, *, out):
        self.calls += 1
        result = x @ self.b
        self.stats.update(h2d_bytes=x.nbytes, d2h_bytes=result.nbytes,
                          host_copy_bytes=x.nbytes+result.nbytes)

        class Ticket:
            def wait(self):
                np.copyto(out, result)
                return out

        return Ticket()


class Runtime:
    realtime = False
    deadline_us = pool = None
    _budget, _only, _budgets = object(), False, [0, 0]
    policy = "auto"

    def __init__(self):
        self._devices = {}
        self.reserved = self.plans = 0

    @property
    def cuda(self):
        self._devices["cuda"] = self
        return self

    def memory_stats(self):
        return dict(limit_bytes=8 << 20, reserved_bytes=self.reserved)

    def prepare_gemm_pipeline(self, *args, **kw):
        self.plans += 1
        self.last = FakePlan(*args, **kw)
        return self.last


class Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.env = dict(gpu=dict(device_key="private-device", driver="d"*64,
                                 green=False, mapped_io=False),
                        page=4096, engines=2, topology={"local_cpulist": "3"})
        mock = patch.object(duplex.transfer, "environment", return_value=self.env)
        self.environment = mock.start()
        self.addCleanup(mock.stop)
        self.x = np.arange(5*3*2, dtype="f").reshape(5, 3, 2)
        self.b = np.arange(8, dtype="f").reshape(2, 4)
        self.out = np.empty((5, 3, 4), dtype="f")
        self.kw = dict(calls=128, budget_bytes=8 << 20, pinned_budget_bytes=1 << 20,
                       mode="apply", app="fixed-weight", root=self.root)

    def prepare(self, rt=None, **kw):
        return duplex.prepare(rt or Runtime(), self.x, self.b, self.out, **(self.kw | kw))

    def publish(self, gain=30, p99=70):
        first = self.prepare()
        self.assertEqual(first.reason, "no_match")
        self.assertIsNotNone(first.key)

        def pair(session):
            def run(alt):
                c = policy.Candidate("duplex" if alt else "pinned", 10,
                                     60 if alt else 90, p99 if alt else 100, 128,
                                     pinned_bytes=504 if alt else 432,
                                     device_bytes=(4 << 20)+32+(2 if alt else 1)*72,
                                     correct=True, ordered=True, available=True)
                return policy.TotalRun(c, 10+128*(100-int(alt)*gain), c.p99_ns,
                                       first.key, session, "fresh", warm_p50_ns=c.p50_ns)
            return run(False), run(True)

        return policy.publish_total(self.root, first.key, [pair(1)], [pair(i) for i in range(2, 8)],
                                    state="fresh", calls=128, mode="tune", pinned_bytes=1 << 20,
                                    device_bytes=8 << 20)

    def test_off_and_preflight(self):
        self.assertEqual(self.prepare(mode="off").reason, "disabled")
        self.assertEqual(self.prepare(pinned_budget_bytes=450).reason, "budget")
        self.assertEqual(self.prepare(pinned_budget_bytes=400).reason, "pinned_budget")
        for kw in (dict(calls=True), dict(mode="probe"), dict(budget_bytes=0)):
            with self.assertRaises(ValueError):
                self.prepare(**kw)
        for kw in (dict(budget_bytes=1), dict(pinned_budget_bytes=1)):
            with self.assertRaises(MemoryError):
                self.prepare(**kw)
        for field, value in (("deadline_us", 1), ("realtime", True)):
            rt = Runtime()
            setattr(rt, field, value)
            with self.assertRaises(ValueError):
                self.prepare(rt)
            self.assertFalse(rt.plans)
        single = duplex.prepare(Runtime(), self.x[:1], self.b, self.out[:1], **self.kw)
        self.assertEqual(single.reason, "ineligible")
        rt = Runtime()
        rt._devices["auto"] = object()
        self.assertEqual(self.prepare(rt).reason, "ineligible")
        self.environment.assert_not_called()

    def test_qualified_fixed_capacity(self):
        self.assertEqual(self.publish(), "duplex")
        rt = Runtime()
        plan = self.prepare(rt)
        self.assertEqual(plan.reason, "reviewed")
        self.assertEqual(plan.diagnostics()["slots"], 2)
        self.assertEqual(plan.diagnostics()["transfer"], "duplex")
        reference = self.x @ self.b
        self.b.fill(-1)
        self.environment.reset_mock()
        with self.assertRaises(ValueError):
            plan.submit(self.x[::-1], out=self.out)
        with self.assertRaises(ValueError):
            plan.submit(self.x[:2], out=self.out[:2])
        ticket = plan.submit(self.x, out=self.out)
        self.x.fill(0)
        self.assertIs(ticket.wait(), self.out)
        np.testing.assert_array_equal(self.out, reference)
        self.environment.assert_not_called()
        self.assertEqual(rt.last.calls, 1)
        self.assertEqual(self.prepare(rt).reason, "no_match")  # fresh vs existing context

    def test_gain_and_tail(self):
        self.assertIsNone(self.publish(gain=9))
        self.assertIsNone(self.publish(p99=101))
        self.assertEqual(self.prepare().reason, "no_match")

    def test_benchmark_application(self):
        # Exercise the actual benchmark entry without importing a driver.
        path = Path(__file__).resolve().parents[1]/"tools"/"benchmark_adaptive_duplex.py"
        spec = importlib.util.spec_from_file_location("duplex_benchmark", path)
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)
        args = SimpleNamespace(size=4, batch=3, calls=100, device=0)
        host = SimpleNamespace(Runtime=lambda **kw: Runtime())
        with patch.dict(sys.modules, axon=host):
            base, probe, apply = [bench.sample(bench.measure(args, self.root, arm, 1))
                                  for arm in ("off", "probe", "apply")]
        self.assertEqual(base.key, probe.key)
        self.assertEqual(base.key, apply.key)
        self.assertEqual(base.candidate.route, "pinned")
        self.assertEqual(probe.candidate.route, "duplex")
        self.assertEqual(apply.candidate.route, "pinned")
        self.assertEqual(probe.candidate.n, args.calls)
        self.assertGreater(probe.total_ns, probe.first_ns + probe.candidate.setup_ns)

    def test_match_guards(self):
        self.assertEqual(self.publish(), "duplex")
        for kw in (dict(calls=127), dict(app="other"), dict(pinned_budget_bytes=65536)):
            self.assertEqual(self.prepare(**kw).reason, "no_match")
        self.env["engines"] = 1
        self.assertEqual(self.prepare().reason, "unavailable")
        self.env["engines"] = 2
        self.env["gpu"]["device_key"] = "different"
        self.assertEqual(self.prepare().reason, "no_match")
        self.env["gpu"]["device_key"] = "private-device"
        rt = Runtime()
        rt.reserved = 1
        self.assertEqual(self.prepare(rt).reason, "no_match")
        rt.reserved = (8 << 20) - 1024
        self.assertEqual(self.prepare(rt).reason, "budget")
        self.env["topology"] = {"integrated": True}
        rt.reserved = 5 << 20
        self.assertEqual(self.prepare(rt).reason, "budget")
        self.env["topology"] = {"local_cpulist": "3"}
        with patch("axon_adaptive.time.time", return_value=2**62):
            self.assertEqual(self.prepare().reason, "no_match")
        next(self.root.glob("*.json")).write_text("{}")
        self.assertEqual(self.prepare().reason, "no_match")

    def test_no_resubmit(self):
        self.assertEqual(self.publish(), "duplex")
        rt = Runtime()
        plan = self.prepare(rt)
        with patch.object(rt.last, "submit", side_effect=RuntimeError("uncertain")) as submit:
            with self.assertRaisesRegex(RuntimeError, "uncertain"):
                plan.submit(self.x, out=self.out)
            self.assertEqual(submit.call_count, 1)
        with patch.object(FakePlan, "reserve_async", side_effect=RuntimeError("bad stream")):
            with self.assertRaisesRegex(RuntimeError, "bad stream"):
                self.prepare(Runtime())

    def test_input_contract(self):
        inputs = self.x
        for invalid in (inputs[:, ::-1], inputs.astype("d"), inputs[0]):
            self.x = invalid
            with self.assertRaises(ValueError):
                self.prepare()
        self.x = inputs
        self.out.flags.writeable = False
        with self.assertRaises(ValueError):
            self.prepare()
        self.b = self.b[:, :2].copy()
        self.out = inputs
        with self.assertRaises(ValueError):
            self.prepare()
        self.environment.assert_not_called()


if __name__ == "__main__":
    unittest.main()
