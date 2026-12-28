"""Bound CPU expressions must retain preparation policy without retaining examples."""
from concurrent.futures import ThreadPoolExecutor
import gc
import threading
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import axon


def product(a, b):
    return a @ b


class Boundary(unittest.TestCase):
    def test_first_cpu_arena_is_local_and_respects_limits(self):
        x = np.eye(7, dtype='f')
        first, other = (axon.Runtime(profile='off', cache_size=0) for _ in range(2))
        with patch.object(axon, "_hardware_profile", side_effect=AssertionError("second probe")), \
             patch.object(axon, "_cpu_arena", wraps=axon._cpu_arena) as create:
            plan = first.prepare(product, x, x, expected_calls=8)
            again = first.prepare(product, x, x, expected_calls=8)
            another = other.prepare(product, x, x, expected_calls=8)
            self.assertEqual(create.call_count, 2)
            self.assertIsNot(first._budget, other._budget)
            self.assertEqual(first.memory_limit, first.memory_stats()["limit_bytes"])
            self.assertGreater(first.memory_stats()["reserved_bytes"], x.nbytes * 6)
            self.assertEqual(again.selection["descriptor_cache"], "disabled")
        first.clear_cache()
        for p in (plan, again, another):
            np.testing.assert_array_equal(p(x, x), x)
        with patch.object(axon, "_cpu_arena", side_effect=AssertionError("policy bypass")):
            with self.assertRaises(MemoryError):
                axon.Runtime(memory_limit=12).prepare(product, x, x, expected_calls=100)
            with patch.object(axon.Runtime, "_hardware", return_value={
                    "physical_memory": 4096, "memory_limit": 0}):
                with self.assertRaises(MemoryError):
                    axon.Runtime(memory_limit=4096)
            rt = axon.Runtime(profile="off", memory_limit=1<<20)
            limited = rt.prepare(product, x, x, expected_calls=100)
            self.assertLessEqual(rt.memory_stats()["peak_bytes"], 1<<20)
            np.testing.assert_array_equal(limited(x, x), x)

    def test_memory_limit_during_first_context_publication(self):
        rt = axon.Runtime(device="cpu", profile="off")
        x = np.eye(8, dtype="f")
        limits = []

        class Observe(dict):
            def __setitem__(self, key, value):
                # Simulate a concurrent property read while the context table
                # is being populated and the arena is not yet visible.
                limits.append(rt.memory_limit)
                super().__setitem__(key, value)

        rt._contexts = Observe()
        p = rt.prepare(product, x, x, expected_calls=8)
        self.assertEqual(limits, [rt.memory_limit])
        np.testing.assert_array_equal(p(x, x), x)

    def test_concurrent_first_reservation_uses_one_budget(self):
        rt = axon.Runtime(device="cpu", profile="off")
        x = np.eye(16, dtype="f")
        gate = threading.Barrier(4)
        native = axon._cpu_arena

        def slow_create(*args):
            threading.Event().wait(0.02)
            return native(*args)

        def prepare(_):
            gate.wait(timeout=10)
            return rt.prepare(product, x, x, expected_calls=8)

        with patch.object(axon, "_cpu_arena", side_effect=slow_create) as create:
            with ThreadPoolExecutor(4) as executor:
                plans = list(executor.map(prepare, range(4)))
            self.assertEqual(create.call_count, 1)
        self.assertGreaterEqual(rt.memory_stats()["reserved_bytes"], 12*x.nbytes)
        for plan in plans:
            np.testing.assert_array_equal(plan(x, x), x)

    def test_constant_snapshot_alias_then_new_output(self):
        for dtype in ('f','d'):
            x = np.arange(49, dtype=dtype).reshape(7, 7)
            w = np.eye(7, dtype=dtype)*2
            rt = axon.Runtime(device="cpu", profile="off")
            fixed = rt.prepare_matmul(x, w, expected_calls=8)
            before = rt._contexts[False]
            op = rt.prepare(product, x, w, constants=(1,), expected_calls=1000)
            self.assertIsNot(rt._contexts[False], before)
            np.testing.assert_array_equal(fixed.execute(), 2*x)
            w.fill(0)
            expected = 2*x
            self.assertIs(op(x, out=x), x)
            np.testing.assert_array_equal(x, expected)
            self.assertEqual(op.transfer_stats['last_snapshot_bytes'], x.nbytes)
            out = np.empty_like(x)
            x.flags.writeable = False
            np.testing.assert_array_equal(op(x, out=out), 2*x)
            self.assertEqual(op.transfer_stats['last_snapshot_bytes'], 0)

    def test_rebind_identity_constants_and_dtype(self):
        for dtype in ('f', 'd'):
            rt = axon.Runtime(profile="off")
            a = np.arange(16, dtype=dtype).reshape(4, 4)
            b = np.eye(4, dtype=dtype) * 2
            plan = rt.prepare(product, a, a)
            self.assertTrue(plan.selection['direct_cpu'])
            self.assertIs(rt.last_selection, plan.selection)
            dest = np.empty_like(b)
            a.flags.writeable = False
            self.assertIs(plan(a, b, out=dest), dest)
            np.testing.assert_array_equal(dest, a @ b)
            self.assertEqual(plan.transfer_stats, dict(calls=1, last_snapshot_bytes=0))
            a_ref = weakref.ref(a)
            del a
            gc.collect()
            self.assertIsNone(a_ref())
            for _ in range(4):
                x = np.arange(16, dtype=dtype).reshape(4, 4).copy()
                ref = weakref.ref(x)
                np.testing.assert_array_equal(plan(x, b), x @ b)
                del x
                self.assertIsNone(ref())
            frozen = rt.prepare(lambda a, b: b @ a @ b, b, b, constants=(1,))
            b.fill(1)
            np.testing.assert_array_equal(frozen(b), b * 4)

    def test_malformed_arrays_before_any_write(self):
        a = np.arange(16, dtype='f').reshape(4, 4)
        plan = axon.Runtime().prepare(product, a, a)
        out = np.full_like(a, -7)
        for bad, error in ((a.T, ValueError), (a[:2], ValueError),
                           (a.astype('d'), TypeError), (a.astype('>f4'), TypeError),
                           (a.tolist(), TypeError), (a.reshape(2, 2, 4), ValueError),
                           (np.ndarray(a.shape, 'f', buffer=bytearray(65), offset=1), ValueError)):
            with self.assertRaises(error):
                plan(a, bad, out=out)
            with self.assertRaises(error):
                plan(a, a, out=bad)
        with self.assertRaises(TypeError):
            plan(a, a, output=out)
        with self.assertRaises(ValueError):
            plan(a, a, out)
        out.flags.writeable = False
        with self.assertRaises(ValueError):
            plan(a, a, out=out)
        self.assertTrue((out == -7).all())
        out.flags.writeable = True
        np.testing.assert_array_equal(plan(a, a, out=out), a @ a)
        previous = plan(a, a)
        previous.flags.writeable = False
        with self.assertRaises(ValueError):
            plan(a, a)

    def test_partial_and_exact_alias_preserve_inputs(self):
        for dtype in ('f', 'd'):
            rt = axon.Runtime()
            data = np.arange(18, dtype=dtype)
            a, b = data[:16].reshape(4, 4), data[2:].reshape(4, 4)
            out = data[1:17].reshape(4, 4)
            plan = rt.prepare(product, a, b)
            expected = a @ b
            self.assertIs(plan(a, b, out=out), out)
            np.testing.assert_array_equal(out, expected)
            self.assertEqual(plan.transfer_stats['last_snapshot_bytes'], a.nbytes + b.nbytes)
            square = rt.prepare(lambda a: a @ a, a)
            original = a.copy()
            self.assertIs(square(a, out=a), a)
            self.assertEqual(square.transfer_stats['last_snapshot_bytes'], a.nbytes)
            np.testing.assert_array_equal(a, original @ original)
            prev = square(np.eye(4, dtype=dtype) * 2)
            self.assertIs(square(prev), prev)
            np.testing.assert_array_equal(prev, np.eye(4, dtype=dtype) * 16)

    def test_internal_storage_and_duplicate_bindings(self):
        a = np.eye(3, dtype='f')
        b, mid, out = a.copy(), a.copy(), a.copy()
        graph = axon.graph([axon.prepare_matmul(a, b, mid), axon.prepare_matmul(mid, b, out)])
        with self.assertRaises(ValueError):
            axon._bind_expression(graph, (a, a), {})
        plan = axon._bind_expression(graph, (a,), {})
        for buf in [a, b, mid]:
            with self.assertRaises(ValueError):
                plan(buf)
            with self.assertRaises(ValueError):
                plan(out.copy(), out=buf)
        a.flags.writeable = False
        with self.assertRaises(ValueError):
            plan(out, out=out)

    def test_snapshot_slot_cannot_clobber_another_graph_view(self):
        for dtype in ("f", "d"):
            buf = np.arange(5, dtype=dtype)
            a = buf[:4].reshape(2, 2)
            for b in (a.view(), buf[1:].reshape(2, 2)):
                graph = axon.graph([axon.prepare_matmul(a, b, np.empty_like(a))])
                for variables in ((a,), (b,), (a, b)):
                    with self.assertRaisesRegex(ValueError, "input slot overlaps"):
                        axon._bind_expression(graph, variables, {})
                # The public facade reserves separate slots for both views.
                p = axon.Runtime().prepare(product, a, b)
                x = a.copy()
                expected = x @ b
                np.testing.assert_array_equal(p(x, b, out=x), expected)
                np.testing.assert_array_equal(buf, np.arange(5, dtype=dtype))

    def test_const_panel_and_long_chain(self):
        x = np.eye(128, dtype='f')
        b = x * 2
        rt = axon.Runtime()
        plan = rt.prepare(lambda a, b: a @ b @ b @ b @ b @ b, x, b,
                          constants=(1,), expected_calls=1000)
        b.fill(0)
        np.testing.assert_array_equal(plan(x), 32*x)
        self.assertEqual(plan.transfer_stats['last_snapshot_bytes'], 0)

    def test_pool_quota_leases_and_gc(self):
        x = np.eye(8, dtype='d')
        with self.assertRaises((BlockingIOError, MemoryError)):
            axon.Runtime(memory_limit=64).prepare(product, x, x)
        pool = axon.BufferPool(x.nbytes, slots=3)
        rt = axon.Runtime(pool=pool)
        p = rt.prepare(product, x, x)
        with self.assertRaises((BlockingIOError, MemoryError)):
            rt.prepare(product, x, x)
        returned = p(x, x)
        self.assertEqual(pool.stats()['growths'], 0)
        del rt, p
        gc.collect()
        np.testing.assert_array_equal(returned, x)
        del returned
        gc.collect()
        q = axon.Runtime(pool=pool).prepare(product, x, x)
        np.testing.assert_array_equal(q(x, x), x)

    def test_floating_results_and_replacement(self):
        rng = np.random.default_rng(187)
        for dtype in ("f", "d"):
            x, w, v = [rng.normal(size=shape).astype(dtype)
                       for shape in ((39, 7), (7, 32), (32, 7))]
            rt = axon.Runtime()
            p = rt.prepare(lambda x, w, v: x @ w @ v, x, w, v, constants=(1, 2))
            ref = x @ w @ v
            w.fill(0)
            v.fill(0)
            out = np.empty_like(x)
            self.assertIs(p(x, out=out), out)
            tol = 3e-5 if dtype == "f" else 1e-12
            np.testing.assert_allclose(out, ref, rtol=tol, atol=tol)
            x = x.reshape(7, 39)
            with self.assertRaises(ValueError):
                p(x, out=out)
            x = x.reshape(39, 7)
            x = x.view(np.int32 if dtype == "f" else np.int64)
            with self.assertRaises(TypeError):
                p(x, out=out)
            np.testing.assert_allclose(out, ref, rtol=tol, atol=tol)

    def test_narrow_default_never_overrides_constraints(self):
        x = np.zeros((32768, 8), dtype="f")
        b = np.ones((8, 7), dtype="f")
        out = np.empty((len(x), 7), dtype="f")
        constraints = [dict(profile="off"), dict(cache_only=True), dict(prepare_budget_us=1),
                       dict(policy="latency"), dict(calibration_budget_bytes=0),
                       dict(memory_limit=16 << 20), dict(realtime=True)]
        with patch.object(axon, "_cpu_blas", True, create=True), patch.object(
                axon.Runtime, "_narrow_provider", side_effect=AssertionError("unexpected search")):
            for options in constraints:
                axon.Runtime(**options).prepare_matmul(x, b, out, expected_calls=1000)
            rt = axon.Runtime()
            rt.prepare_matmul(x, b, out, expected_calls=8)
            rt.prepare_matmul(x, b, out, expected_calls=1000, provider="axon")
            rt.prepare_matmul(x, b, out, expected_calls=1000, method="direct")

    def test_narrow_probe_cost_and_errors(self):
        from types import SimpleNamespace
        x = np.empty((32768, 8), dtype="f")
        b = np.ones((8, 7), dtype="f")
        out = np.empty((len(x), 7), dtype="f")
        rt = axon.Runtime()
        base = SimpleNamespace(out=out)
        def fake(left, right, target, provider, **kwargs):
            def run():
                target.fill(8)
                return target
            return SimpleNamespace(provider="axon" if provider == "axon" else "openblas",
                                   execute=run, out=target)
        with patch.object(axon, "prepare_matmul", side_effect=fake):
            def probe(setup):
                times = [0] + [0, 1000]*5 + [0, 200]*5 + [setup]
                with patch("_axon_policy.perf_counter_ns", side_effect=times):
                    return rt._narrow_provider(base, x, b, 100, None)
            selected, stats = probe(6400)
            self.assertEqual(stats["break_even_calls"], 2)
            self.assertEqual(selected.provider, "openblas")
            self.assertIs(probe(500000)[0], base)
        with patch.object(axon, "prepare_matmul", side_effect=MemoryError):
            self.assertIs(rt._narrow_provider(base, x, b, 100, None)[0], base)

    def test_concurrent_usage(self):
        x = np.ones((192, 192), dtype='f')
        plan = axon.Runtime().prepare(product, x, x)
        start = threading.Barrier(4)
        def worker(i):
            a = x * (i+1)
            out = np.empty_like(a)
            start.wait(timeout=10)
            successes = 0
            for _ in range(12):
                try:
                    y = plan(a, x, out=out)
                except RuntimeError as e:
                    self.assertIn('already in use', str(e))
                else:
                    self.assertIs(y, out)
                    self.assertTrue((out == 192*(i+1)).all())
                    successes += 1
            return successes
        with ThreadPoolExecutor(4) as executor:
            self.assertGreater(sum(executor.map(worker, range(4))), 0)
        np.testing.assert_array_equal(plan(x, x), x*192)


if __name__ == '__main__':
    unittest.main()
