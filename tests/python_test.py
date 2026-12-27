"""Exercise the compiled extension with real NumPy arrays. No ctypes fallback."""
import concurrent.futures
import gc
import unittest
import warnings
import weakref

import numpy as np

import axon


class PythonMathTest(unittest.TestCase):
    def test_readme(self):
        a = np.arange(1, 769, dtype=np.float32).reshape(256, 3)
        x = np.empty((3, 1), dtype=np.float32)
        pool = axon.BufferPool(block_bytes=1024, slots=1)
        out = pool.empty((256, 1))
        plan = axon.prepare_matmul(a, x, out=out)
        self.assertIs(plan.out, out)
        self.assertEqual(plan.provider, "axon")
        self.assertTrue(plan.kernel)
        self.assertTrue(axon.math_build_id)
        for weights in ((1, 2, 3), (3, 2, 1)):
            x[:, 0] = weights
            expected = a @ x
            out.fill(np.nan)
            self.assertIs(plan.execute(), out)
            np.testing.assert_array_equal(out, expected)
            out.fill(np.nan)
            self.assertIs(axon.matmul(a, x, out=out), out)
            np.testing.assert_array_equal(out, expected)
        self.assertEqual(pool.stats()["growths"], 0)

    def test_shapes(self):
        rng = np.random.default_rng(31)
        for dtype in (np.float32, np.float64):
            for m, k, n in ((1, 1, 1), (7, 2, 1), (35, 3, 1), (8, 4, 3),
                            (17, 8, 1), (6, 11, 7), (33, 32, 1)):
                for left, right in (((m, k), (k,)), ((m, k), (k, n)),
                                    ((3, m, k), (k,)), ((3, m, k), (k, n)),
                                    ((3, m, k), (3, k, n))):
                    with self.subTest(dtype=dtype, a=left, b=right):
                        a = rng.normal(size=left).astype(dtype)
                        b = rng.normal(size=right).astype(dtype)
                        a.flags.writeable = b.flags.writeable = False
                        ref = a @ b
                        direct = axon.matmul(a, b)
                        plan = axon.prepare_matmul(a, b)
                        for out in (direct, plan.execute()):
                            self.assertEqual(out.dtype, ref.dtype)
                            self.assertEqual(out.shape, ref.shape)
                            tol = 5e-6 if dtype == np.float32 else 1e-12
                            np.testing.assert_allclose(out, ref, rtol=tol, atol=tol)

    def test_bad_inputs(self):
        a = np.eye(4, dtype="f4")
        misaligned = np.ndarray((4, 4), dtype="f4", buffer=bytearray(65), offset=1)
        swapped = a.astype(a.dtype.newbyteorder("S"))
        readonly = np.empty_like(a)
        readonly.flags.writeable = False
        masked = np.ma.array(a, mask=a > 0)
        for f in (axon.matmul, axon.prepare_matmul):
            for args in ((a,), (1, a), (a, []), (a, a, a), (a, a, a.view()),
                         (masked, a), (a, masked), (a, a, masked),
                         (a, a, readonly), (a, a, np.empty_like(a).T),
                         (a, a, np.empty(16, "f4")), (a, a, np.empty((4, 4), "f8")),
                         (a.T, a), (a[::-1], a), (misaligned, a), (swapped, swapped),
                         (a, a.astype("f8")), (np.empty((0, 4), "f4"), a),
                         (a.ravel(), a), (a, a[1:]), (a, a[None]),
                         (np.empty((2, 1, 4), "f4"), a[None])):
                with self.assertRaises((TypeError, ValueError)):
                    f(*args)
            with self.assertRaises(TypeError):
                f(a, a, unknown=True)
        with self.assertRaises(ValueError):
            axon.prepare_matmul(a, a, provider="fake")
        with self.assertRaises(TypeError):
            axon.matmul(a, a, None, out=a)

    def test_cross_batch_alias(self):
        storage = np.ones((3, 4, 4), dtype=np.float32)
        for f in (axon.matmul, axon.prepare_matmul):
            with self.assertRaises(ValueError):
                f(storage[:2], storage[:2], out=storage[1:])

    def test_metadata_checked_again(self):
        a = np.eye(4, dtype="f4")
        plan = axon.prepare_matmul(a, a)
        a.resize((2, 8), refcheck=False)
        with self.assertRaises(ValueError):
            plan.execute()
        a.resize((4, 4), refcheck=False)
        # Exercise legacy callers that change dtype in place (deprecated in NumPy 2.5).
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            a.dtype = np.int32
            with self.assertRaises(ValueError):
                plan.execute()
            a.dtype = np.float32
        plan.out.flags.writeable = False
        with self.assertRaises(ValueError):
            plan.execute()
        plan.out.flags.writeable = True
        np.testing.assert_array_equal(plan.execute(), a)
        a.resize((512, 512), refcheck=False)
        with self.assertRaises(ValueError):
            plan.execute()

    def test_graph_dependencies_and_preflight(self):
        a = np.arange(12, dtype="f8").reshape(3, 4)
        b = np.arange(8, dtype="f8").reshape(4, 2)
        c = np.array([2, 3], dtype="f8")
        first = axon.prepare_matmul(a, b)
        second = axon.prepare_matmul(first.out, c)
        graph = axon.graph([first, second])
        for _ in range(3):
            a += 1
            self.assertIs(graph.execute(), second.out)
            np.testing.assert_array_equal(first.out, a @ b)
            np.testing.assert_array_equal(second.out, a @ b @ c)
        first.out.fill(-1)
        second.out.flags.writeable = False
        with self.assertRaises(ValueError):
            graph.execute()
        np.testing.assert_array_equal(first.out, -1)
        with self.assertRaises(ValueError):
            axon.graph([])
        with self.assertRaises(TypeError):
            axon.graph([first, object()])
        for cls in (axon.Graph, axon.MatmulPlan):
            with self.assertRaises(TypeError):
                cls()

    def test_graph_owns_plans_and_pool_leases(self):
        pool = axon.BufferPool(64, 1)
        a = np.eye(4, dtype="f4")
        out = pool.empty((4, 4))
        plan = axon.prepare_matmul(a, a, out=out)
        ref = weakref.ref(a)
        graph = axon.graph([plan, plan])
        del plan, a, out
        gc.collect()
        self.assertIsNotNone(ref())
        with self.assertRaises(BlockingIOError):
            pool.empty(1)
        view = graph.execute()[::2]
        del graph
        gc.collect()
        self.assertIsNone(ref())
        self.assertEqual(pool.stats()["free_slots"], 0)
        np.testing.assert_array_equal(view, np.eye(4)[::2])
        del view
        self.assertEqual(pool.stats()["free_slots"], 1)

    def test_separate_outputs_across_threads(self):
        a = np.ones((256, 3), dtype="f4")
        plans = [axon.prepare_matmul(a, np.full(3, v, dtype="f4")) for v in range(4)]
        def run(plan):
            for _ in range(256):
                plan.execute()
            return plan.out
        with concurrent.futures.ThreadPoolExecutor(4) as workers:
            for i, result in enumerate(workers.map(run, plans)):
                np.testing.assert_array_equal(result, i * 3)


if __name__ == "__main__":
    unittest.main()
