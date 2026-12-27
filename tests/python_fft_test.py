"""Check AXON FFT plans, NumPy ABI boundaries and timed report integrity."""
from concurrent.futures import ThreadPoolExecutor
import copy
import gc
import json
from pathlib import Path
import subprocess
import sys
import threading
import unittest
import warnings
import weakref

import numpy as np

import axon


class FFTTest(unittest.TestCase):
    def test_mixed_graph_reuses_pool_and_preflights_all_buffers(self):
        for dtype, spectrum in (("float32", "complex64"), ("float64", "complex128")):
            pool = axon.BufferPool(block_bytes=4096, slots=3)
            x = np.arange(192, dtype=dtype).reshape(64, 3)
            weights = np.array([1, 2, -1], dtype=dtype)
            work = pool.empty(64, dtype=dtype)
            spec = pool.empty(33, dtype=spectrum)
            out = pool.empty(64, dtype=dtype)
            mat = axon.prepare_matmul(x, weights, out=work)
            fwd = axon.prepare_fft(work, spec, op="rfft")
            inv = axon.prepare_fft(spec, out, op="irfft")
            graph = axon.graph([mat, fwd, inv])
            self.assertIs(graph.out, out)
            del mat, fwd, inv
            for offset in (0, 3, -7):
                x += offset
                self.assertIs(graph.execute(), out)
                np.testing.assert_allclose(out, x @ weights, atol=1e-4)
                np.testing.assert_allclose(spec, np.fft.rfft(x @ weights), atol=1e-3, rtol=1e-5)
            work.fill(37)
            out.flags.writeable = False
            with self.assertRaises(ValueError):
                graph.execute()
            np.testing.assert_array_equal(work, 37)
            self.assertEqual(pool.stats()["growths"], 0)
            del work, spec, out, graph
            gc.collect()
            self.assertEqual(pool.stats()["in_use_blocks"], 0)

    def test_fft_graph_type_identity_and_repeated_plan(self):
        a = np.arange(32, dtype="f4")
        plan = axon.prepare_fft(a, op="rfft")
        original = axon.FFTPlan
        try:
            axon.FFTPlan = object
            with self.assertRaises(TypeError):
                axon.graph([object()])
            graph = axon.graph([plan, plan])
            self.assertIs(graph.execute(), plan.out)
            np.testing.assert_allclose(graph.out, np.fft.rfft(a), atol=1e-4)
        finally:
            axon.FFTPlan = original

    def test_numpy_parity(self):
        rng = np.random.default_rng(21)
        for real, comp in ((np.float32, np.complex64), (np.float64, np.complex128)):
            for n in (1, 2, 4, 8, 16, 64, 1024):
                for op in ("fft", "ifft", "rfft", "irfft"):
                    with self.subTest(dtype=real, op=op, n=n):
                        size = n // 2 + 1 if op == "irfft" else n
                        a = rng.standard_normal(size).astype(real)
                        if op != "rfft":
                            a = (a + 1j * rng.standard_normal(size)).astype(comp)
                        saved = a.copy()
                        a.flags.writeable = False
                        ref = getattr(np.fft, op)(a, n=n)
                        plan = axon.prepare_fft(a, op=op)
                        self.assertIsInstance(plan, axon.FFTPlan)
                        self.assertTrue(gc.is_tracked(plan))
                        self.assertEqual((plan.op, plan.n), (op, n))
                        self.assertEqual(plan.provider, "axon")
                        self.assertTrue(plan.kernel)
                        self.assertEqual(plan.out.dtype, real if op == "irfft" else comp)
                        self.assertIs(plan.execute(), plan.out)
                        self.assertEqual(plan.out.shape, ref.shape)
                        tol = (2e-6 if real == np.float32 else 3e-14) * max(1, np.abs(ref).max())
                        np.testing.assert_allclose(plan.out, ref, atol=tol, rtol=0)
                        np.testing.assert_array_equal(a, saved)

    def test_pool_round_trip_and_lifetime(self):
        n = 128
        pool = axon.BufferPool(block_bytes=2048, slots=3)
        x = pool.empty(n, dtype="float64")
        spec = pool.empty(n//2 + 1, dtype="complex128")
        y = pool.empty(n, dtype="float64")
        fwd = axon.prepare_fft(x, spec, op="rfft", n=np.int64(n), provider="auto")
        inv = axon.prepare_fft(spec, op="irfft", n=n, out=y)
        self.assertIs(fwd.out, spec)
        self.assertIs(inv.out, y)
        refs = [weakref.ref(v) for v in (x, spec, y)]
        del x, spec, y
        gc.collect()
        for phase in (0., 3.5, 1.2):
            ref = np.cos(np.arange(n)/10 + phase)
            refs[0]()[:] = ref
            self.assertIs(fwd.execute(), refs[1]())
            np.testing.assert_allclose(inv.execute(), ref, atol=1e-12, rtol=0)
        self.assertEqual(pool.stats()["in_use_blocks"], 3)
        self.assertEqual(pool.stats()["growths"], 0)
        del fwd, inv
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))
        self.assertEqual(pool.stats()["in_use_blocks"], 0)

    def test_invalid_formats(self):
        a = np.ones(16, dtype=np.complex64)
        with self.assertRaises(TypeError):
            axon.FFTPlan()
        with self.assertRaises(TypeError):
            axon.prepare_fft(a, op="rfft")
        for bad in ([], np.ones(16, dtype=np.float32), np.ones(16, dtype=np.int64),
                    a.view(np.ndarray).view(type("Derived", (np.ndarray,), {}))):
            with self.assertRaises(TypeError):
                axon.prepare_fft(bad)
        for bad in (a[:0], a[:3], a[::-1], a.reshape(2, 8), a[::2],
                    a.view(a.dtype.newbyteorder()), np.ndarray(16, "c8", buffer=bytearray(129), offset=1)):
            with self.assertRaises(ValueError):
                axon.prepare_fft(bad)
        for options in (dict(op="wrong"), dict(provider="openblas"), dict(provider="wrong"),
                        dict(n=0), dict(n=-1), dict(n=8), dict(n=31), dict(op="irfft", n=30)):
            with self.assertRaises(ValueError):
                axon.prepare_fft(a, **options)
        with self.assertRaises(OverflowError):
            axon.prepare_fft(a, n=2**120)
        for bad in (True, 16.0):
            with self.assertRaises(TypeError):
                axon.prepare_fft(a, n=bad)

    def test_reject_alias_and_invalid_output(self):
        a = np.arange(17, dtype="c8")
        readonly = np.empty_like(a[:16])
        readonly.flags.writeable = False
        for out in (a[:16], a[1:], np.empty(15, "c8"), np.empty(16, "c16"),
                    np.empty(32, "c8")[::2], np.empty(16, "c8").reshape(4, 4), readonly):
            with self.assertRaises(ValueError):
                axon.prepare_fft(a[:16], out)
        with self.assertRaises(ValueError):
            axon.prepare_fft(a.view("f4")[:16], out=a[:9], op="rfft")
        with self.assertRaises(ValueError):
            axon.prepare_fft(a[:9], out=a.view("f4")[4:20], op="irfft")
        np.testing.assert_array_equal(a, np.arange(17))

    def test_guard_bound_buffers(self):
        a = np.ones(16, dtype="c8")
        out = np.zeros_like(a)
        plan = axon.prepare_fft(a, out=out)
        out.flags.writeable = False
        with self.assertRaises(ValueError):
            plan.execute()
        out.flags.writeable = True
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            a.dtype = "f8"
            with self.assertRaises(ValueError):
                plan.execute()
            a.dtype = "c8"
        out.resize(64, refcheck=False)
        with self.assertRaises(ValueError):
            plan.execute()
        np.testing.assert_array_equal(out, 0)
        with self.assertRaises(AttributeError):
            plan.out = a

    def test_threads(self):
        x = np.arange(16384, dtype="f4")
        plans = [axon.prepare_fft(x, op="rfft") for _ in range(2)]
        start = threading.Barrier(2)
        def run(plan):
            start.wait(timeout=5)
            for _ in range(8):
                plan.execute()
            return plan.out
        with ThreadPoolExecutor(2) as executor:
            left, right = executor.map(run, plans)
        np.testing.assert_array_equal(left, right)

    @unittest.skipIf(int(np.__version__.split(".")[0]) < 2, "NumPy 2 FFT out= required")
    def test_signal_frame(self):
        tools = Path(__file__).resolve().parents[1] / "tools"
        sys.path.insert(0, str(tools))
        try:
            from benchmark_signal import digest, validate
        finally:
            sys.path.pop(0)
        for precision in ("32", "64"):
            result = subprocess.check_output([sys.executable, "-B", str(tools / "benchmark_signal.py"),
                                              "--size", "32", "--precision", precision,
                                              "--rounds", "2", "--samples", "4"])
            doc = json.loads(result)
            validate(doc)
            with self.assertRaises(ValueError):
                validate(dict(doc, seed=doc["seed"] + 1))
            for key, invalid in (("peaks", [3, 5, 7, 8]), ("max_abs_error", 5.),
                                 ("max_relative_l2", 5.), ("ns", [1, 2, 3, 4])):
                changed = copy.deepcopy(doc)
                changed["runs"][0][key] = invalid
                changed["digest"] = digest(changed)
                with self.assertRaises(ValueError):
                    validate(changed)

    def test_benchmark(self):
        tools = Path(__file__).resolve().parents[1] / "tools"
        sys.path.insert(0, str(tools))
        try:
            from benchmark_python_fft import fingerprint, validate_fft
        finally:
            sys.path.pop(0)
        result = subprocess.check_output([sys.executable, "-B", str(tools / "benchmark_python_fft.py"),
                                          "--json", "--quick", "--rounds", "2", "--iterations", "3"])
        doc = json.loads(result)
        self.assertTrue(validate_fft(doc))
        self.assertEqual(len(doc["results"]), 16)
        with self.assertRaises(ValueError):
            validate_fft(dict(doc, seed=doc["seed"] + 1))
        for field, bad in (("max_abs_error", 1e20), ("max_abs_error", float("nan")),
                           ("provider", "openblas"), ("samples_ns", {}), ("median_ns", {})):
            invalid = copy.deepcopy(doc)
            invalid["results"][0][field] = bad
            with self.assertRaises(ValueError):
                invalid["fingerprint"] = fingerprint(invalid)
                validate_fft(invalid)
        doc["results"].pop()
        doc["fingerprint"] = fingerprint(doc)
        with self.assertRaises(ValueError):
            validate_fft(doc)


if __name__ == "__main__":
    unittest.main()
