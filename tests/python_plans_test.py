"""CPU scheduling, packed input ownership, cache isolation and fixed-pool chains."""
import gc
import json
import os
from pathlib import Path
import tempfile
import unittest
import weakref

import numpy as np
import axon


class RuntimeTests(unittest.TestCase):
    def test_dense_default_and_constraints(self):
        if not axon._dense_blas:
            self.skipTest("requires AVX2 and FMA")
        for dtype in (np.float32, np.float64):
            a = np.eye(256, dtype=dtype)
            b = np.arange(a.size, dtype=dtype).reshape(a.shape)
            out = np.empty_like(a)
            rt = axon.Runtime()
            p = rt.prepare_matmul(a, b, out=out, expected_calls=1000)
            self.assertEqual(rt.last_selection["reason"], "dense_default")
            info = json.loads(p.diagnostics())
            self.assertEqual(info["calibration_peak_bytes"], 0)
            self.assertIn(info["reason"], ("dense_blas", "no_compatible_vendor"))
            self.assertEqual(p.provider == "axon", info["reason"] == "no_compatible_vendor")
            np.testing.assert_array_equal(p.execute(), b)
            b[1] += 1
            np.testing.assert_array_equal(p.execute(), b)
            q = rt.prepare_matmul(a, b, out=out, provider="axon", expected_calls=1000)
            self.assertEqual(q.provider, "axon")
            self.assertFalse(q.cache_hit)
            for options in (dict(realtime=True), dict(profile="off"), dict(cache_only=True),
                            dict(memory_limit="8MiB"), dict(calibration_budget_bytes=0)):
                p = axon.Runtime(**options).prepare_matmul(a, b, out=out, expected_calls=1000)
                self.assertEqual(p.provider, "axon")
                self.assertEqual(json.loads(p.diagnostics())["calibration_peak_bytes"], 0)

    def test_default_does_not_calibrate_or_retain_leases(self):
        pool = axon.BufferPool(4096, 3)
        rt = axon.Runtime(pool=pool)
        for reuse in (False, True):
            a = pool.empty((16, 8))
            b = pool.empty((8, 16))
            a.fill(1 + int(reuse))
            b.fill(2)
            plan = rt.prepare_matmul(a, b, expected_calls=4000)
            self.assertEqual(plan.cache_hit, reuse)
            self.assertEqual(rt.last_selection["cache"], "hit" if reuse else "miss")
            self.assertEqual(plan.provider, "axon")
            self.assertEqual(json.loads(plan.diagnostics())["calibration_peak_bytes"], 0)
            np.testing.assert_array_equal(plan.execute(), a @ b)
            a.fill(3)
            np.testing.assert_array_equal(plan.execute(), a @ b)
            del a, b, plan
            gc.collect()
            self.assertEqual(pool.stats()["free_slots"], 3)

    def test_lru_affinity_and_runtime_isolation(self):
        rt = axon.Runtime(cache_size=1)
        a = np.eye(16, dtype=np.float64)
        b = a.copy()
        c = np.empty_like(b)
        def bind(runtime=rt, calls=8):
            return runtime.prepare_matmul(a, b, c, expected_calls=calls)
        old = bind()
        self.assertFalse(old.cache_hit)
        self.assertTrue(bind().cache_hit)
        self.assertFalse(bind(axon.Runtime()).cache_hit)
        self.assertFalse(bind(calls=9).cache_hit)
        self.assertFalse(bind().cache_hit)
        other = axon.Runtime(cache_size=0)
        for _ in range(2):
            self.assertFalse(bind(other).cache_hit)
        affinity = os.sched_getaffinity(0)
        if len(affinity) > 1:
            try:
                os.sched_setaffinity(0, {min(affinity)})
                self.assertFalse(bind().cache_hit)
            finally:
                os.sched_setaffinity(0, affinity)
        rt.clear_cache()
        self.assertFalse(bind().cache_hit)
        np.testing.assert_array_equal(old.execute(), a @ b)
        for bad in (-1, True, 2.5):
            with self.assertRaises(ValueError):
                axon.Runtime(cache_size=bad)
        for options in (dict(calibrate=True, cache_only=True), dict(realtime=True, tune_kernels=True),
                        dict(realtime=True, calibrate=True), dict(prepare_budget_us=-1)):
            with self.assertRaises(ValueError):
                axon.Runtime(**options)
        with self.assertRaises((TypeError, ValueError)):
            axon.prepare_matmul(a, b, _context=object())

    def test_disk_only_and_budget(self):
        a = np.ones((32, 32), dtype=np.float32)
        b = a.copy()
        c = np.empty_like(b)
        def run(**settings):
            rt = axon.Runtime(profile="off", tune_kernels=True, **settings)
            p = rt.prepare_matmul(a, b, c, expected_calls=512)
            np.testing.assert_array_equal(p.execute(), a @ b)
            return json.loads(p.diagnostics())
        with tempfile.TemporaryDirectory() as folder:
            args = dict(cache_directory=folder)
            reader = axon.Runtime(cache_directory=folder, tune_kernels=True, cache_only=True)
            def read_cached():
                return reader.prepare_matmul(a, b, c, expected_calls=512)
            self.assertFalse(read_cached().cache_hit)
            self.assertFalse(read_cached().cache_hit)
            cold = run(**args)
            self.assertEqual(cold["kernel_comparison"], "cache_miss")
            self.assertEqual(list(Path(folder).iterdir()), [])
            self.assertEqual(run(**args, calibrate=True, prepare_budget_us=1)["kernel_comparison"], "time_budget")
            self.assertIn("calibration_budget", run(calibration_budget_bytes=1)["kernel_comparison"])
            trained = run(**args, calibrate=True)
            self.assertEqual(trained["kernel_cache"], "written")
            if trained["kernel"] != "baseline" and "panel_4" in trained["kernel_trials"]:
                self.assertTrue({"panel_4", "panel_6", "packed_b"} <= set(trained["kernel_trials"]))
            read = json.loads(read_cached().diagnostics())
            if read["cache"] == "hit":
                self.assertTrue(read_cached().cache_hit)
            reader.clear_cache()
            self.assertEqual(read["kernel_cache"], "hit")
            self.assertEqual(read["calibration_peak_bytes"], 0)
            for path in Path(folder).iterdir():
                path.write_bytes(b"truncated")
            self.assertEqual(run(**args)["kernel_comparison"], "cache_miss")

    def test_chain_fixed_capacity_and_early_rejection(self):
        rng = np.random.default_rng(71)
        dims = [7, 4, 9, 5, 11, 8, 13, 6]
        operands = [rng.integers(-1, 2, (m, n)).astype("f") for m, n in zip(dims, dims[1:])]
        pool = axon.BufferPool(512, 3)
        rt = axon.Runtime(pool=pool, realtime=True)
        graph = rt.prepare_chain(operands, expected_calls=64)
        self.assertEqual(pool.stats()["in_use_blocks"], 3)
        for v in (0, 1, -1):
            operands[0].fill(v)
            value = operands[0]
            for right in operands[1:]:
                value = value @ right
            self.assertIs(graph.execute(), graph.out)
            np.testing.assert_array_equal(graph.out, value)
        self.assertEqual(pool.stats()["hits"], 3)
        self.assertEqual(pool.stats()["growths"], 0)
        held = graph.out[:, :2]
        del graph
        self.assertEqual(pool.stats()["in_use_blocks"], 1)
        with self.assertRaises(BlockingIOError):
            rt.prepare_chain(operands)
        del held
        self.assertEqual(pool.stats()["free_slots"], 3)
        x = np.eye(8, dtype="f")
        with self.assertRaises(ValueError):
            rt.prepare_chain([x, x.copy(), x.copy()], out=x)
        with self.assertRaises(ValueError):
            rt.prepare_chain([x, np.ones((3, 1), "f")])
        with self.assertRaises(ValueError):
            axon.Runtime(realtime=True).prepare_chain(operands, out=np.empty((7, 6), "f"))
        slots = rt.prepare_slots([(x, x)] * 3)
        self.assertEqual(pool.stats()["in_use_blocks"], 3)
        for slot in slots:
            np.testing.assert_array_equal(slot.execute(), x)
        self.assertFalse(np.shares_memory(slots[0].out, slots[1].out))

    def test_packing_current_vs_snapshot(self):
        rng = np.random.default_rng(91)
        for dtype in (np.float32, np.float64):
            for n in (63, 65, 127, 128, 131):
                a = rng.standard_normal((2, 13, 67)).astype(dtype)
                b = rng.standard_normal((67, n)).astype(dtype)
                if axon.prepare_matmul(a, b).kernel == "baseline":
                    continue
                pool = axon.BufferPool(67 * n * 8, 4)
                rt = axon.Runtime(pool=pool, realtime=True)
                live = rt.prepare_matmul(a, b, pack_b="always")
                snap = rt.prepare_matmul(a, b, pack_b="snapshot")
                self.assertEqual(pool.stats()["in_use_blocks"], 4)
                self.assertEqual(json.loads(snap.diagnostics())["packed_bytes"], b.nbytes)
                original = axon.matmul(a, b)
                b *= -1
                np.testing.assert_array_equal(live.execute(), axon.matmul(a, b))
                np.testing.assert_array_equal(snap.execute(), original)
                ref = weakref.ref(b)
                del b, live
                self.assertIsNone(ref())
                a *= -1
                np.testing.assert_array_equal(snap.execute(), -original)
                self.assertEqual(pool.stats()["in_use_blocks"], 2)
                del snap
                self.assertEqual(pool.stats()["in_use_blocks"], 0)

    def test_packing_fits_actual_stripe(self):
        a = np.ones((8, 1024), dtype="f")
        b = np.ones((1024, 64), dtype="f")
        out = np.empty((8, 64), dtype="f")
        if axon.prepare_matmul(a, b).kernel == "baseline":
            self.skipTest("no SIMD GEMM")
        trial = axon.Runtime().prepare_matmul(a, b, out, pack_b="always")
        required = json.loads(trial.diagnostics())["packed_bytes"]
        pool = axon.BufferPool(required, 1)
        rt = axon.Runtime(realtime=True, pool=pool)
        p = rt.prepare_matmul(a, b, out, pack_b="always")
        self.assertEqual(json.loads(p.diagnostics())["workspace_bytes"], required)
        np.testing.assert_array_equal(p.execute(), a @ b)
        b.fill(-1)
        np.testing.assert_array_equal(p.execute(), a @ b)
        self.assertEqual(pool.stats()["hits"], 1)
        self.assertEqual(pool.stats()["growths"], 0)

    def test_packing_contracts(self):
        a = np.eye(32, dtype="f")
        rt = axon.Runtime()
        for kw in (dict(method="direct"), dict(provider="openblas"), dict(device="auto")):
            with self.assertRaises(ValueError):
                rt.prepare_matmul(a, a, pack_b="snapshot", **kw)
        with self.assertRaises(ValueError):
            rt.prepare_matmul(a, a[:, 0], pack_b="always")
        with self.assertRaises(ValueError):
            axon.prepare_matmul(a, a, _packing=("snapshot", a))
        with self.assertRaises(ValueError):
            axon.prepare_matmul(a, a, _packing=("always", np.empty(1, dtype="f")))


if __name__ == "__main__":
    unittest.main()
