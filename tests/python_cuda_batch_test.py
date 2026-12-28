"""Fixed-B pipeline batch correctness, lifetime and CPU-visible completion."""
import gc
import json
import os
import unittest
import weakref

import axon
import numpy as np


class Options(unittest.TestCase):
    def test_reject_before_cuda(self):
        b = np.ones((3, 3), dtype=np.float32)
        for rt in (axon.Runtime(realtime=True), axon.Runtime(deadline_us=5)):
            with self.assertRaises(ValueError):
                rt.prepare_gemm_pipeline(3, b)
            self.assertFalse(rt._devices)
        rt = axon.Runtime()
        for kw in (dict(slots=0), dict(slots=True), dict(slots=3), dict(budget_bytes=-1),
                   dict(async_capacity=True), dict(async_capacity=-1), dict(pinned_budget_bytes=-1)):
            with self.assertRaises(ValueError):
                rt.prepare_gemm_pipeline(3, b, **kw)
        for kw in (dict(async_capacity=1, budget_bytes=1), dict(pinned_budget_bytes=0)):
            with self.assertRaises(MemoryError):
                rt.prepare_gemm_pipeline(3, b, **kw)
        self.assertFalse(rt._devices)


@unittest.skipUnless(os.environ.get("AXON_TEST_CUDA") == "1", "requires CUDA")
class Device(unittest.TestCase):
    def setUp(self):
        self.rt = axon.Runtime(profile="off")
        self.a = np.arange(9 * 7 * 3, dtype=np.float32).reshape(9, 7, 3)
        self.b = np.arange(3 * 5, dtype=np.float32).reshape(3, 5)
        self.ref = self.a @ self.b

    def test_sync_and_async_ownership(self):
        for depth in (1, 2):
            b = self.b.copy()
            plan = self.rt.prepare_gemm_pipeline(7, b, slots=depth)
            b.fill(0)
            for size in (1, 2, 3, 9, 5):
                a = self.a[:size].copy()
                np.testing.assert_array_equal(plan.execute(a), self.ref[:size])
                out = np.full_like(self.ref[:size], -1)
                ticket = plan.submit(a, out=out)
                a.fill(0)
                self.assertIs(type(ticket.done()), bool)
                with self.assertRaises(RuntimeError):
                    plan.submit(a)
                with self.assertRaises(RuntimeError):
                    plan.execute(a)
                self.assertTrue((out == -1).all())
                self.assertIs(ticket.wait(), out)
                self.assertTrue(ticket.done())
                self.assertIs(ticket.wait(), out)
                np.testing.assert_array_equal(out, self.ref[:size])
            self.assertEqual(json.loads(plan.diagnostics())["async_bytes"], self.a.nbytes + self.ref.nbytes)

    def test_private_transfers_and_reuse(self):
        frame = self.a[0].nbytes + self.ref[0].nbytes
        for depth in (1, 2):
            plan = self.rt.prepare_gemm_pipeline(7, self.b, slots=depth, async_capacity=9)
            for mode in ("events", "pinned", "staged"):
                plan.reserve_async(9, _transfer=mode)
                start = json.loads(plan.diagnostics())
                self.assertEqual(start["async_pinned_bytes"], 0 if mode == "staged" else frame*9)
                for count in (1, 9, 5, 2):
                    src = self.a[:count].copy()
                    out = np.full_like(self.ref[:count], -1)
                    ticket = plan.submit(src, out)
                    src.fill(-1)
                    with self.assertRaises(RuntimeError):
                        plan.reserve_async(1)
                    self.assertTrue((out == -1).all())
                    self.assertIs(ticket.wait(), out)
                    np.testing.assert_array_equal(out, self.ref[:count])
                    d = json.loads(plan.diagnostics())
                    self.assertFalse(d["pending"])
                    self.assertEqual(d["transfer"], mode)
                    self.assertEqual(d["allocations"], start["allocations"])
                    self.assertEqual(d["host_copy_bytes"], frame*count*(2 if mode == "staged" else 1))
                    self.assertEqual(d["host_waits"], min(count, depth) if mode == "events" else count)
                    self.assertEqual(d["reuse_stream_waits"],
                                     max(0, count-2) if mode == "events" and depth == 2 else 0)
                out.fill(-7)
                del ticket
                ticket = plan.submit(self.a[:2], out)
                del ticket
                gc.collect()
                self.assertTrue((out == -7).all())

    def test_duplex(self):
        plan = self.rt.prepare_gemm_pipeline(7, self.b, slots=1)
        with self.assertRaises(ValueError):
            plan.reserve_async(9, transfer="duplex")
        plan = self.rt.prepare_gemm_pipeline(7, self.b, slots=2)
        with self.assertRaises(ValueError):
            plan.reserve_async(9, transfer="duplex", _transfer="events")
        frame = self.a[0].nbytes + self.ref[0].nbytes
        plan.reserve_async(9, transfer="duplex", pinned_budget_bytes=11*frame-1)
        self.assertEqual(json.loads(plan.diagnostics())["fallback"], "pinned_budget")
        np.testing.assert_array_equal(plan.submit(self.a).wait(), self.ref)
        plan.reserve_async(9, transfer="duplex", pinned_budget_bytes=11*frame)
        reserved = json.loads(plan.diagnostics())
        self.assertEqual(reserved["async_pinned_bytes"], 9*frame)
        for count in (9, 2, 1, 7):
            src = self.a[:count].copy()
            out = np.full_like(self.ref[:count], -22)
            ticket = plan.submit(src, out)
            src.fill(-2)
            with self.assertRaises(RuntimeError):
                plan.submit(src)
            self.assertTrue((out == -22).all())
            self.assertIs(ticket.wait(), out)
            np.testing.assert_array_equal(out, self.ref[:count])
            with self.assertRaises(RuntimeError):
                ticket.discard()
            d = json.loads(plan.diagnostics())
            self.assertEqual(d["transfer"], "duplex")
            self.assertEqual(d["allocations"], reserved["allocations"])
            self.assertEqual(d["host_waits"], 1)
            self.assertEqual(d["reuse_stream_waits"], 2*max(0, count-2))
            self.assertEqual(d["host_copy_bytes"], frame*count)
        out = np.full_like(self.ref, -7)
        ticket = plan.submit(self.a, out)
        ticket.discard()
        self.assertTrue(ticket.done())
        with self.assertRaises(RuntimeError):
            ticket.wait()
        self.assertTrue((out == -7).all())
        ticket = plan.submit(self.a, out)
        out.flags.writeable = False
        with self.assertRaises(ValueError):
            ticket.wait()
        self.assertTrue((out == -7).all())
        plan.reserve_async(9)
        self.assertEqual(json.loads(plan.diagnostics())["transfer"], "events")
        np.testing.assert_array_equal(plan.submit(self.a).wait(), self.ref)

    def test_weight_slices(self):
        # The patch spans multiple staging chunks for M=1.
        src = self.a[:, :1].copy()
        for slots, transfer in ((1, "staged"), (1, "pinned"), (2, "duplex")):
            weights = self.b.copy()
            plan = self.rt.prepare_gemm_pipeline(1, weights, slots=slots)
            plan.reserve_async(9, transfer=transfer)
            before = json.loads(plan.diagnostics())
            ticket = plan.submit(src)
            with self.assertRaises(RuntimeError):
                plan.update_weights(weights.ravel(), offset=0, expected_version=1)
            np.testing.assert_array_equal(ticket.wait(), src @ weights)
            patch = -weights.ravel()[2:-1].copy()
            for values, offset in [(patch, 4), (patch[::-1], 0), (weights, 0),
                                   (patch.astype(np.float64), 0), (patch[:0], 0)]:
                with self.assertRaises(ValueError):
                    plan.update_weights(values, offset, 1)
            self.assertEqual(plan.update_weights(patch, 2, 1), 2)
            weights.ravel()[2:-1] = patch
            patch.fill(0)
            with self.assertRaises(ValueError):
                plan.update_weights(patch, 2, 1)
            np.testing.assert_array_equal(plan.submit(src).wait(), src @ weights)
            np.testing.assert_array_equal(plan.execute(src), src @ weights)
            after = json.loads(plan.diagnostics())
            self.assertEqual(after["weight_version"], 2)
            self.assertEqual(after["weight_h2d_bytes"], weights.nbytes + patch.nbytes)
            self.assertEqual(after["allocations"], before["allocations"])
            self.assertEqual(after["reserved_budget_bytes"], before["reserved_budget_bytes"])

    def test_capacity_and_pinned_limit(self):
        frame = self.a[0].nbytes + self.ref[0].nbytes
        base = (4 << 20) + 2*self.b.nbytes + 4*frame
        plan = self.rt.prepare_gemm_pipeline(7, self.b, async_capacity=5, budget_bytes=base+5*frame,
                                             pinned_budget_bytes=7*frame)
        for call in (lambda: plan.reserve_async(6), lambda: plan.submit(self.a),
                     lambda: plan.reserve_async(1, pinned_budget_bytes=0)):
            with self.assertRaises(MemoryError):
                call()
        np.testing.assert_array_equal(plan.submit(self.a[:5]).wait(), self.ref[:5])
        self.assertEqual(json.loads(plan.diagnostics())["async_pinned_bytes"], 5*frame)
        plan = self.rt.prepare_gemm_pipeline(7, self.b, async_capacity=5, pinned_budget_bytes=7*frame-1)
        plan.reserve_async(5, pinned_budget_bytes=100*frame)
        self.assertEqual(json.loads(plan.diagnostics())["fallback"], "pinned_budget")
        np.testing.assert_array_equal(plan.submit(self.a).wait(), self.ref)
        self.assertEqual(json.loads(plan.diagnostics())["async_pinned_bytes"], 0)
        for invalid in (0, True, 1.2, -1):
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                plan.reserve_async(invalid)
        with self.assertRaises(ValueError):
            plan.reserve_async(3, _transfer="bad")

    def test_ticket_keeps_destination_alive(self):
        out = np.empty_like(self.ref)
        ref = weakref.ref(out)
        plan = self.rt.prepare_gemm_pipeline(7, self.b)
        ticket = plan.submit(self.a, out)
        del self.rt, plan, out, self.a, self.b
        gc.collect()
        self.assertIsNotNone(ref())
        np.testing.assert_array_equal(ticket.wait(), self.ref)
        del ticket
        gc.collect()
        self.assertIsNone(ref())

    def test_ticket_discard_and_invalid_output(self):
        plan = self.rt.prepare_gemm_pipeline(7, self.b)
        out = np.full_like(self.ref, -7)
        ticket = plan.submit(self.a, out)
        del ticket
        gc.collect()
        self.assertTrue((out == -7).all())
        ticket = plan.submit(self.a, out)
        out.flags.writeable = False
        with self.assertRaises(ValueError):
            ticket.wait()
        with self.assertRaises(RuntimeError):
            ticket.wait()
        self.assertTrue((out == -7).all())
        out.flags.writeable = True
        ticket = plan.submit(self.a, out)
        out.resize((9, 35), refcheck=False)
        with self.assertRaises(ValueError):
            ticket.wait()
        np.testing.assert_array_equal(plan.submit(self.a).wait(), self.ref)

    def test_shared_runtime_host_budget(self):
        page = max(4096, os.sysconf("SC_PAGE_SIZE"))
        rt = axon.Runtime(memory_limit=16*page, profile="off")
        ctx = rt.cuda
        base = rt.memory_stats()["reserved_bytes"]
        plan = ctx.prepare_gemm_pipeline(7, self.b, slots=2)
        slots = base + 4*page
        self.assertEqual(rt.memory_stats()["reserved_bytes"], slots)
        self.assertGreaterEqual(rt.memory_stats()["peak_bytes"], slots+page)
        plan.reserve_async(9, transfer="duplex")
        self.assertEqual(rt.memory_stats()["reserved_bytes"], slots+page)
        plan.reserve_async(9, transfer="staged")
        self.assertEqual(rt.memory_stats()["reserved_bytes"], slots+self.a.nbytes+self.ref.nbytes)
        # Drop idle scratch before reserving new capacity. Neither form of the
        # larger reservation fits, and neither may keep a charge after failure.
        with self.assertRaises(MemoryError):
            plan.reserve_async(page, transfer="duplex")
        self.assertEqual(rt.memory_stats()["reserved_bytes"], slots)
        plan.reserve_async(9, transfer="duplex")
        ticket = plan.submit(self.a)
        del plan
        self.assertEqual(rt.memory_stats()["reserved_bytes"], slots+page)
        np.testing.assert_array_equal(ticket.wait(), self.ref)
        del ticket
        gc.collect()
        self.assertEqual(rt.memory_stats()["reserved_bytes"], base)
        with self.assertRaises(MemoryError):
            rt.prepare_gemm_pipeline(page, self.b)
        self.assertEqual(rt.memory_stats()["reserved_bytes"], base)

    def test_budget(self):
        peak = 4 * 1024**2 + 2 * self.b.nbytes + 4 * (self.a[0].nbytes + self.ref[0].nbytes)
        with self.assertRaises(MemoryError):
            self.rt.prepare_gemm_pipeline(7, self.b, budget_bytes=peak - 1)
        budget = peak + self.a.nbytes + self.ref.nbytes
        plan = self.rt.prepare_gemm_pipeline(7, self.b, budget_bytes=budget - 1)
        with self.assertRaises(MemoryError):
            plan.submit(self.a)
        self.assertEqual(json.loads(plan.diagnostics())["async_bytes"], 0)
        np.testing.assert_array_equal(plan.execute(self.a), self.ref)
        plan = self.rt.prepare_gemm_pipeline(7, self.b, budget_bytes=budget)
        np.testing.assert_array_equal(plan.submit(self.a).wait(), self.ref)
        self.assertEqual(json.loads(plan.diagnostics())["reserved_budget_bytes"], budget)

    def test_invalid_layout_and_overlap(self):
        plan = self.rt.prepare_gemm_pipeline(7, self.b)
        for call in (plan.submit, plan.execute):
            for v in (self.a.astype('d'), self.a[0], self.a[::-1], self.a[:, :, :2], self.a[:0]):
                with self.assertRaises(ValueError):
                    call(v)
            overlap = np.zeros(self.ref.size, dtype='f')
            with self.assertRaises(ValueError):
                call(overlap[:self.a.size].reshape(self.a.shape), out=overlap.reshape(self.ref.shape))
            out = np.empty_like(self.ref)
            out.flags.writeable = False
            with self.assertRaises(ValueError):
                call(self.a, out)
        for v in (self.b[::-1], self.b.astype('d'), self.b[0]):
            with self.assertRaises(ValueError):
                self.rt.prepare_gemm_pipeline(7, v)

    def test_resident_repetitions(self):
        ctx = self.rt.cuda
        a = ctx.upload(self.a[0])
        b = ctx.upload(self.b)
        p = ctx.prepare_matmul(a, b)
        chain = ctx.graph([a, b])
        for plan in (p, chain):
            for bad in (0, -1, 3.5, True):
                with self.assertRaises((ValueError, TypeError)):
                    plan.execute_many(bad)
            self.assertIs(plan.execute_many(count=4), plan.out)
            np.testing.assert_array_equal(plan.out.to_host(), self.ref[0])
        self.assertEqual(json.loads(p.diagnostics())["calls"], 4)
        stats = json.loads(chain.diagnostics())
        self.assertEqual(stats["chained_calls"] + stats["replay_calls"], 4)


if __name__ == "__main__":
    unittest.main()
