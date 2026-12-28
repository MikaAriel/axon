"""Explicit row tiles for a two-product CPU expression."""
from concurrent.futures import ThreadPoolExecutor
import gc
import threading
import unittest
import weakref

import numpy as np

import axon


def chain(x, w, v):
    return (x @ w) @ v


class Tile(unittest.TestCase):
    def test_tail_constant_snapshot_alias_then_disjoint(self):
        rng = np.random.default_rng(1225)
        for dtype in ("f", "d"):
            for rows in (4, 21, 42, 43):
                rt = axon.Runtime(profile="off")
                x, w, v = [rng.integers(-3, 4, size=shape).astype(dtype)
                           for shape in ((42, 7), (7, 32), (32, 7))]
                expected = chain(x, w, v)
                w.flags.writeable = False
                plan = rt.prepare(chain, x, w, v, constants=(1, 2), expected_calls=100, tile_rows=rows)
                v.fill(0)
                view = x.copy()
                self.assertIs(plan(view, out=view), view)
                np.testing.assert_array_equal(view, expected)
                self.assertEqual(plan.transfer_stats["last_snapshot_bytes"], x.nbytes)
                out = np.empty_like(x)
                x.flags.writeable = False
                self.assertIs(plan(x, out=out), out)
                np.testing.assert_array_equal(out, expected)
                self.assertEqual(plan.transfer_stats["last_snapshot_bytes"], 0)
                self.assertEqual(plan.selection["tile_rows"], min(rows, len(x)))
                self.assertEqual(plan.selection["tail_rows"], len(x) % min(rows, len(x)))
                self.assertEqual(plan.selection["intermediate_bytes"], min(rows, len(x))*32*x.itemsize)

    def test_one_row_tail_keeps_the_same_rounding_path(self):
        # A one-row scalar remainder can overflow before the cancellation
        # that a fused multiply-add would perform in the regular window.
        for dtype in ("f", "d"):
            x = np.tile(np.array([[1, 2]], dtype), (5, 1))
            w = np.empty((2, 8), dtype)
            w[0], w[1] = -np.finfo(dtype).max, np.finfo(dtype).max
            v = np.eye(8, dtype=dtype)
            rt = axon.Runtime(profile="off")
            full = rt.prepare(chain, x, w, v)
            tiled = rt.prepare(chain, x, w, v, tile_rows=4)
            np.testing.assert_array_equal(tiled(x, w, v), full(x, w, v))
            # A whole short frame is still a single window.
            p = rt.prepare(chain, x[:1], w, v, tile_rows=1)
            self.assertEqual(p(x[:1], w, v).shape, (1, 8))

    def test_mutable_overlapping_arguments_and_parameter_order(self):
        rt = axon.Runtime()
        # Each argument partly overlaps the output. All snapshots must finish
        # before tile zero overwrites source rows or the next tile's weights.
        for dtype in ("f", "d"):
            buf = ((np.arange(100) % 5) - 2).astype(dtype)
            x = buf[:90].reshape(30, 3)
            w = buf[2:17].reshape(3, 5)
            v = buf[60:75].reshape(5, 3)
            out = buf[10:].reshape(30, 3)
            p = rt.prepare(lambda w, x, v: x @ w @ v, w, x, v, tile_rows=7)
            ref = chain(x, w, v)
            self.assertIs(p(w, x, v, out=out), out)
            np.testing.assert_array_equal(out, ref)
            self.assertEqual(p.transfer_stats["last_snapshot_bytes"], x.nbytes + w.nbytes + v.nbytes)
            np.testing.assert_array_equal(p(w, x, v), chain(x, w, v))
            square = np.eye(3, dtype=dtype)*2
            q = rt.prepare(lambda x, b: x @ b @ b, x, square, tile_rows=7)
            np.testing.assert_array_equal(q(x, square), 4*x)

    def test_no_reassociation_and_float_accuracy(self):
        rt = axon.Runtime()
        rng = np.random.default_rng(123)
        for dtype, scale, tol in (("f", 1e25, 4e-5), ("d", 1e210, 1e-12)):
            # W @ V would overflow, but the required left association is finite.
            x = np.full((15, 1), 1/scale, dtype=dtype)
            w = np.full((1, 1), scale, dtype=dtype)
            p = rt.prepare(chain, x, w, w, tile_rows=8, constants=(1, 2))
            np.testing.assert_allclose(p(x), chain(x, w, w), rtol=tol)
            x, w, v = [rng.normal(size=s).astype(dtype)
                       for s in ((257, 7), (7, 32), (32, 7))]
            p = rt.prepare(chain, x, w, v, tile_rows=64, expected_calls=32)
            np.testing.assert_allclose(p(x, w, v), chain(x, w, v), atol=tol, rtol=tol)

    def test_budget_lifetime_and_pool_leases(self):
        x = np.ones((2048, 7), dtype="f")
        w = np.ones((7, 128), dtype="f")
        v = w.T.copy()
        limit = 384*1024
        rt = axon.Runtime(memory_limit=limit, profile="off")
        with self.assertRaises((MemoryError, BlockingIOError)):
            rt.prepare(chain, x, w, v)
        rt = axon.Runtime(memory_limit=limit, profile="off")
        p = rt.prepare(chain, x, w, v, tile_rows=63)
        self.assertLessEqual(rt.memory_stats()["peak_bytes"], limit)
        self.assertEqual(p.selection["intermediate_bytes"], 63*128*4)
        self.assertTrue((p(x, w, v) == 896).all())
        # Full input and result, two weights, one shared intermediate.
        pool = axon.BufferPool(x.nbytes, slots=5)
        rt = axon.Runtime(pool=pool, profile="off")
        p = rt.prepare(chain, x, w, v, tile_rows=63)
        self.assertEqual(pool.stats()["in_use_blocks"], 5)
        ref = weakref.ref(x)
        result = p(x, w, v)
        del x
        gc.collect()
        self.assertIsNone(ref())
        self.assertEqual(pool.stats()["growths"], 0)
        del p, rt
        gc.collect()
        self.assertTrue((result == 896).all())
        self.assertEqual(pool.stats()["in_use_blocks"], 1)
        del result
        gc.collect()
        self.assertEqual(pool.stats()["in_use_blocks"], 0)

    def test_explicit_only_and_validation_before_writes(self):
        rt = axon.Runtime()
        x = np.eye(7, dtype="f")
        self.assertNotIn("tile_rows", rt.prepare(chain, x, x, x).selection)
        for width in (-1, 0, 1, 3, False, 1.5, 1 << 100):
            with self.assertRaises(ValueError):
                rt.prepare(chain, x, x, x, tile_rows=width)
        for device in ("auto", "cuda"):
            with self.assertRaises(ValueError):
                rt.prepare(chain, x, x, x, device=device, tile_rows=4)
        with self.assertRaises(ValueError):
            rt.prepare(chain, x, x, x, constants=(0,), tile_rows=4)
        with self.assertRaises(ValueError):
            rt.prepare(lambda x: x @ x @ x, x, tile_rows=4)
        with self.assertRaises(ValueError):
            rt.prepare(lambda a, b: a @ b, x, x, tile_rows=4)
        p = rt.prepare(chain, x, x, x, tile_rows=4)
        out = np.full_like(x, -1)
        for bad in (x.T, x[:-1], x.astype("d")):
            with self.assertRaises((ValueError, TypeError)):
                p(x, x, bad, out=out)
        out.flags.writeable = False
        with self.assertRaises(ValueError):
            p(x, x, x, out=out)
        self.assertTrue((out == -1).all())
        np.testing.assert_array_equal(p(x, x, x), x)

    def test_native_rejects_inconsistent_tail_and_storage(self):
        x = np.ones((11, 3), dtype="d")
        b = np.eye(3, dtype="d")
        y = np.empty_like(x)
        mid = np.empty_like(x[:6])

        def pair(rows, scratch=mid):
            m = scratch[:rows]
            return [axon.prepare_matmul(x[:rows], b, m),
                    axon.prepare_matmul(m, b, y[:rows])]

        first = pair(6)
        for steps in (pair(3), first+pair(4), first+pair(5, mid.copy())):
            with self.assertRaises(ValueError):
                axon._bind_expression(axon.graph(steps), (x,), {}, x, y)
        graph = axon.graph(first)
        for src, dst in ((x.copy(), y), (x, y.copy()), (x, y[:-1])):
            with self.assertRaises(ValueError):
                axon._bind_expression(graph, (src,), {}, src, dst)
        p = axon._bind_expression(graph, (x,), {}, x, y)
        np.testing.assert_array_equal(p(x.copy()), x)
        y.flags.writeable = False
        with self.assertRaises(ValueError):
            p(x.copy(), out=np.empty_like(y))

    def test_concurrent_calls_do_not_mix_tiles(self):
        x = np.ones((1025, 7), dtype="f")
        w = np.ones((7, 32), dtype="f")
        v = w.T.copy()
        p = axon.Runtime().prepare(chain, x, w, v, tile_rows=31, constants=(1, 2))
        gate = threading.Barrier(3)

        def worker(i):
            frame = x*i
            out = np.full_like(frame, -1)
            gate.wait(timeout=10)
            try:
                p(frame, out=out)
            except RuntimeError as e:
                self.assertIn("already in use", str(e))
                self.assertTrue((out == -1).all())
                return 0
            self.assertTrue((out == 224*i).all())
            return 1

        with ThreadPoolExecutor(3) as executor:
            self.assertGreater(sum(executor.map(worker, (1, 2, 3))), 0)
        self.assertTrue((p(x) == 224).all())


if __name__ == "__main__":
    unittest.main()
