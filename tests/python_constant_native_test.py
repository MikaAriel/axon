"""Native CPU planner cache, ownership and shared panel checks."""
import json
import sys
import tempfile
import unittest
import weakref

import axon
import numpy as np
from _axon_planner import HostArena


class PreparationResourceTests(unittest.TestCase):
    def test_last_idle_pool_is_released_before_retry(self):
        arena = HostArena(16384, None)
        small = arena.empty((1024,), np.float64)
        del small
        # Either size fits separately. The old slot cannot fit the new
        # array, and both slots together would exceed the arena budget.
        large = arena.empty((1500,), np.float64)
        self.assertEqual(arena.stats()["blocks"], 1)
        self.assertLessEqual(arena.stats()["peak_bytes"], 16384)
        with self.assertRaises(MemoryError):
            arena.empty((1024,), np.float64)
        del large
        arena.release_idle()
        self.assertEqual(arena.stats()["reserved_bytes"], 0)

    def test_preallocated_pool_counts_native_metadata(self):
        budget = axon._memory_budget(1 << 20)
        other = axon.BufferPool(128, 2, budget_bytes=budget)
        before = axon._budget_stats(budget)["reserved_bytes"]
        pool = axon.BufferPool(64, 64, budget_bytes=budget)
        actual = axon._budget_stats(budget)["reserved_bytes"] - before
        del other
        self.assertEqual(axon._budget_stats(budget)["reserved_bytes"], actual)
        for p in (pool, axon.BufferPool(64, 64), axon.BufferPool(64, 64, budget_bytes=1 << 20)):
            payload = p.stats()["reserved_bytes"]
            self.assertGreater(actual, payload)
            self.assertEqual(p.stats(include_metadata=True)["managed_bytes"], actual)
            with self.assertRaises(MemoryError):
                axon.Runtime(pool=p, memory_limit=payload + 1)
            rt = axon.Runtime(pool=p, memory_limit=1 << 20)
            self.assertEqual(rt.memory_stats()["reserved_bytes"], actual)
            self.assertEqual(rt.memory_stats()["limit_bytes"], 1 << 20)

    def test_manual_graph_inherits_shortest_deadline(self):
        a = np.eye(128, dtype=np.float64)
        fast = axon.Runtime(deadline_us=1).prepare_matmul(a, a)
        slow = axon.Runtime(deadline_us=1000000).prepare_matmul(a, a)
        untimed = axon.prepare_matmul(a, a)
        self.assertEqual(axon.graph([untimed]).timing["deadline_us"], 0)
        for plans in ((fast, slow, untimed), (untimed, slow, fast)):
            graph = axon.graph(plans)
            self.assertEqual(graph.timing["deadline_us"], 1)
            graph.out.fill(-1)
            with self.assertRaises(TimeoutError):
                graph.execute()
            self.assertEqual(graph.timing["misses"], 1)
            self.assertGreaterEqual(graph.timing["last_elapsed_ns"], 1000)
            np.testing.assert_array_equal(graph.out, a)
        # Only the graph has executed as a request.
        self.assertEqual(fast.timing["misses"], 0)


class AutomaticCacheTests(unittest.TestCase):
    def test_reuse_only_respects_key_and_does_not_cache_misses(self):
        context = axon._cpu_context(1, "", False, False, 0, 4194304)
        a = np.eye(16, dtype=np.float32)
        out = np.full_like(a, -1)

        def bind(n, reuse=True):
            return axon.prepare_matmul(a, a, out, provider="auto", expected_calls=n,
                                       _context=context, _reuse_only=reuse)

        cold = bind(100)
        self.assertFalse(cold.cache_hit)
        self.assertEqual(json.loads(cold.diagnostics())["reason"], "cost_unknown")
        self.assertEqual(json.loads(cold.diagnostics())["calibration_peak_bytes"], 0)
        self.assertFalse(bind(100).cache_hit)
        # A short lifetime makes the normal selection reusable with or
        # without vendor libraries. A different horizon must not evict it.
        self.assertFalse(bind(8, False).cache_hit)
        self.assertFalse(bind(100).cache_hit)
        warm = bind(8)
        self.assertTrue(warm.cache_hit)
        np.testing.assert_array_equal(out, -1)
        np.testing.assert_array_equal(cold.execute(), a)
        np.testing.assert_array_equal(warm.execute(), a)

    def test_reuse_only_restores_disk_choice_without_trials(self):
        a = np.eye(32, dtype=np.float32)
        out = np.empty_like(a)
        with tempfile.TemporaryDirectory() as folder:
            def bind(reuse):
                context = axon._cpu_context(0, folder, False, True, 0, 4194304)
                return axon.prepare_matmul(a, a, out, provider="auto", expected_calls=512,
                                           _context=context, _reuse_only=reuse)

            missed = json.loads(bind(True).diagnostics())
            self.assertEqual(missed["calibration_peak_bytes"], 0)
            trained = json.loads(bind(False).diagnostics())
            self.assertEqual(trained["kernel_cache"], "written")
            reused = bind(True)
            report = json.loads(reused.diagnostics())
            self.assertEqual(report["kernel_cache"], "hit")
            self.assertEqual(report["calibration_peak_bytes"], 0)
            np.testing.assert_array_equal(reused.execute(), a)


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.context = axon._cpu_context(2, "", False, False, 0, 4194304)

    def test_size_checks_before_allocation(self):
        query = axon._panel_info
        self.assertIsNone(query(self.context, 32, 128, 128, 128, "tile3x16"))
        self.assertIsNone(query(self.context, 64, 127, 128, 128, "tile3x16"))
        self.assertIsNone(query(self.context, 64, 128, 128, 128, "unknown"))
        for dim in (-1, 0):
            with self.assertRaises(ValueError):
                query(self.context, 64, dim, 8, 8, "default")
        with self.assertRaises(ValueError):
            query(self.context, 64, 8, 8, 8, "default", -1)
        with self.assertRaises(OverflowError):
            query(self.context, 64, 8, sys.maxsize, 8, "default")

    def test_variants_and_budget(self):
        tested = 0
        for dtype in (np.float32, np.float64):
            rng = np.random.default_rng(347)
            a, b = rng.integers(-2, 3, (2, 128, 128)).astype(dtype)
            # Match the public constant's owned, read-only ndarray.
            b = b.copy()
            b.flags.writeable = False
            reference = a @ b
            for name in ("default", "tile6", "tile3x16", "padded", "prefetch2",
                         "prefetch4", "prefetch8"):
                args = (self.context, b.itemsize * 8, 128, 128, 128, name)
                info = axon._panel_info(*args)
                if info is None:
                    continue
                with self.subTest(dtype=dtype, variant=name):
                    tested += 1
                    self.assertIsNone(axon._panel_info(*args, info["packed_bytes"] - 1))
                    self.assertEqual(axon._panel_info(*args, info["packed_bytes"]), info)
                    size = info["packed_bytes"] // b.itemsize
                    storage = np.empty(size, dtype)
                    packed = axon._pack_constant(self.context, b, storage, 128, name)
                    self.assertFalse(storage.flags.writeable)
                    p = axon.prepare_matmul(a, b, _context=self.context, _packing=("shared", packed))
                    np.testing.assert_array_equal(p.execute(), reference)
                    d = json.loads(p.diagnostics())
                    self.assertTrue(d["shared"])
                    for key in ("variant", "rows", "stride", "padded_stride", "kernel",
                                "panel_width", "panel_depth", "prefetch", "packed_bytes"):
                        self.assertEqual(d[key], info[key])
                    own = axon.prepare_matmul(a, b, _packing=("snapshot", np.empty_like(storage), name))
                    np.testing.assert_array_equal(own.execute(), reference)
                    self.assertFalse(json.loads(own.diagnostics())["shared"])
                    if name == "tile3x16":
                        with self.assertRaises(ValueError):
                            axon.prepare_matmul(a[:-1], b, _packing=("shared", packed))
        if not tested:
            self.skipTest("SIMD panel kernels unavailable")

    def test_shared_batch_and_tail_do_not_touch_storage_guards(self):
        rng = np.random.default_rng(103)
        tested = 0
        for dtype in (np.float32, np.float64):
            a = rng.integers(-2, 3, (3, 7, 129)).astype(dtype)
            b = rng.integers(-2, 3, (129, 131)).astype(dtype)
            b.flags.writeable = False
            reference = a @ b
            for variant in ("default", "tile6", "padded", "prefetch4"):
                info = axon._panel_info(self.context, b.itemsize * 8, 21, *b.shape, variant)
                if info is None:
                    continue
                tested += 1
                size = info["packed_bytes"] // b.itemsize
                block = np.full(size + 2, -3, dtype=dtype)
                token = axon._pack_constant(self.context, b, block[1:-1], 21, variant)
                p = axon.prepare_matmul(a, b, _context=self.context, _packing=("shared", token))
                np.testing.assert_array_equal(p.execute(), reference)
                np.testing.assert_array_equal(block[[0, -1]], -3)
        if not tested:
            self.skipTest("SIMD panel kernels unavailable")

    def test_shared_block_outlives_constant(self):
        if axon._panel_info(self.context, 32, 32, 32, 32, "default") is None:
            self.skipTest("SIMD panel kernels unavailable")
        a = np.eye(32, dtype="f")
        b = a.copy()
        b.flags.writeable = False
        source = weakref.ref(b)
        pool = axon.BufferPool(b.nbytes, 1)
        workspace = pool.empty(b.shape, b.dtype)
        packed = axon._pack_constant(self.context, b, workspace, len(a), "default")
        left = axon.prepare_matmul(a, b, _packing=("shared", packed))
        right = axon.prepare_matmul(-a, b, _packing=("shared", packed))
        del packed, workspace, b
        self.assertIsNone(source())
        self.assertEqual(pool.stats()["in_use_blocks"], 1)
        np.testing.assert_array_equal(left.execute(), a)
        del left
        self.assertEqual(pool.stats()["in_use_blocks"], 1)
        np.testing.assert_array_equal(right.execute(), -a)
        del right
        self.assertEqual(pool.stats()["in_use_blocks"], 0)

    def test_storage_source_and_alias_validation(self):
        if axon._panel_info(self.context, 32, 32, 32, 32, "default") is None:
            self.skipTest("SIMD panel kernels unavailable")
        a = np.eye(32, dtype="f")
        b = a.copy()
        storage = np.empty_like(a)
        write_alias = storage.view()
        def pack(array):
            return axon._pack_constant(self.context, b, array, 32, "default")
        with self.assertRaises(ValueError):
            pack(storage)
        source_alias = b.view()
        b.flags.writeable = False
        skew = np.ndarray(b.shape, b.dtype, buffer=bytearray(b.nbytes + 1), offset=1)
        for invalid in (storage[:-1], skew, source_alias):
            with self.assertRaises(ValueError):
                pack(invalid)
        packing = ("shared", pack(storage))
        with self.assertRaises(ValueError):
            axon.prepare_matmul(a, b, _packing=("shared", storage))
        with self.assertRaises(ValueError):
            axon.prepare_matmul(a, b, out=write_alias, _packing=packing)
        other = b.copy()
        other.flags.writeable = False
        with self.assertRaises(ValueError):
            axon.prepare_matmul(a, other, _packing=packing)
        plan = axon.prepare_matmul(a, b, _packing=packing)
        storage.flags.writeable = True
        with self.assertRaises(ValueError):
            plan.execute()
        # NumPy 2.6 requires a writable array even for a same-size resize.
        # Restore read-only storage so only the stale shape invalidates the plan.
        storage.resize((64, 16), refcheck=False)
        storage.flags.writeable = False
        self.assertEqual(storage.shape, (64, 16))
        with self.assertRaises(ValueError):
            plan.execute()
        with self.assertRaises(ValueError):
            axon.prepare_matmul(a, b, _packing=packing)


if __name__ == "__main__":
    unittest.main()
