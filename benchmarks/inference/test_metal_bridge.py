"""Offline CPU ABI checks. Run python test_metal_bridge.py /path/to/libaxon_metal_bridge.so."""

import copy
import ctypes as ct
import gc
import os
import sys
import tempfile
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from inference_warp import fixture

import metal_bridge
from metal_bridge import Bridge

LIBRARY = Path(os.environ.get("AXON_METAL_BRIDGE", "build/libaxon_metal_bridge.so"))
SHAPE = 4, 5


class BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not LIBRARY.is_file():
            raise unittest.SkipTest("set AXON_METAL_BRIDGE or pass the compiled helper to this script")
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.model = Path(tmp.name) / "relu.axir"
        cls.model.write_bytes(fixture(11, *SHAPE)[0])
        cls.reduce = Path(tmp.name) / "sum.axir"
        cls.reduce.write_bytes(fixture(1, *SHAPE)[0])

    def setUp(self):
        self.x = (np.arange(20, dtype=np.float32) - 7).reshape(SHAPE)
        self.engine = Bridge(LIBRARY, self.model, SHAPE)
        self.addCleanup(self.engine.close)

    def test_borrowed_result_and_shape(self):
        x, app = self.x, self.engine
        x.flags.writeable = False
        a = app(x)
        self.assertIs(a, app.out)
        snapshot = a.copy()
        np.testing.assert_array_equal(snapshot, np.maximum(x, 0))
        self.assertIs(app(-x), a)
        np.testing.assert_array_equal(a, np.maximum(-x, 0))
        np.testing.assert_array_equal(app(x), snapshot)
        with Bridge(LIBRARY, self.reduce, SHAPE, output_width=1) as other:
            np.testing.assert_array_equal(other(x), x.sum(axis=1, keepdims=True))

    def test_invalid_model_shape_or_path(self):
        with self.assertRaisesRegex(RuntimeError, "shape mismatch"):
            Bridge(LIBRARY, self.reduce, SHAPE)
        for shape in [SHAPE[::-1], (4, 0), (0, 5), (1 << 65, 5), (4, 5.0), (True, 5), (4,)]:
            with self.subTest(shape=shape), self.assertRaises((RuntimeError, ValueError)):
                Bridge(LIBRARY, self.model, shape)
        with self.assertRaises(ValueError):
            Bridge(LIBRARY, str(self.model) + "\0suffix", SHAPE)

    def test_input_rejections(self):
        x = self.x
        unaligned = np.ndarray(SHAPE, np.float32, buffer=bytearray(81), offset=1)
        cases = [
            x.tolist(),
            x.astype(np.float64),
            x.astype(np.uint32),
            x.T.copy(),
            x[:, ::-1],
            np.asfortranarray(x),
            unaligned,
            self.engine.out,
            self.engine.out.view(),
        ]
        for arg in cases:
            with self.assertRaisesRegex(ValueError, "input"):
                self.engine(arg)
        np.testing.assert_array_equal(self.engine(x), np.maximum(x, 0))

    def test_replaced_or_aliased_output(self):
        x, app = self.x, self.engine
        original = app.out
        for arg in [
            None,
            x,
            x.view(),
            np.empty_like(x),
            x.astype(np.uint8),
            np.asfortranarray(x),
            x[:, ::-1],
        ]:
            app.out = arg
            with self.assertRaisesRegex(ValueError, "output"):
                app(x)
        app.out = original
        np.testing.assert_array_equal(app(x), np.maximum(x, 0))

    def test_modified_output_metadata(self):
        x, app = self.x, self.engine
        out = app(x)
        out.flags.writeable = False
        with self.assertRaisesRegex(ValueError, "output"):
            app(x)
        out.flags.writeable = True
        # Deliberately exercise mutations that NumPy 2.5 has deprecated but
        # still allows. A view would not alter the borrowed object's metadata.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", "Setting the (dtype|shape) on a NumPy array", DeprecationWarning
            )
            out.dtype = np.uint32
            with self.assertRaisesRegex(ValueError, "output"):
                app(x)
            out.dtype = np.float32
            out.shape = SHAPE[::-1]
            with self.assertRaisesRegex(ValueError, "output"):
                app(x)
            out.shape = SHAPE
        with self.assertRaises(ValueError):
            out.resize((100,), refcheck=False)
        np.testing.assert_array_equal(app(x), np.maximum(x, 0))

    def test_native_rejects_invalid_spans(self):
        x, app = self.x, self.engine
        a, b, n = x.ctypes.data, app.out.ctypes.data, x.size
        for px, nx, py, ny in [
            (a, n, a, n),
            (a, n, b, n - 1),
            (a, n - 1, b, n),
            (a + 1, n, b, n),
            (a, n, b + 1, n),
            (None, n, b, n),
            (ct.c_size_t(-4).value, n, b, n),
        ]:
            self.assertEqual(app.lib.metal_run(app.ptr, px, nx, py, ny), -1)
        np.testing.assert_array_equal(app(x), np.maximum(x, 0))

    def test_close_is_idempotent_and_cannot_redirect_pointer(self):
        app = self.engine
        app.ptr.value = None
        for clone in [copy.copy, copy.deepcopy]:
            with self.assertRaises(TypeError):
                clone(app)
        app(self.x)
        app.close()
        app.close()
        self.assertIsNone(app.ptr)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            app(self.x)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            app.__enter__()

    def test_finalizer_releases_only_once(self):
        with patch.object(metal_bridge, "_release", wraps=metal_bridge._release) as destroy:
            app = Bridge(LIBRARY, self.model, SHAPE)
            del app
            gc.collect()
            self.assertEqual(destroy.call_count, 1)
            app = Bridge(LIBRARY, self.model, SHAPE)
            app.close()
            del app
            gc.collect()
            self.assertEqual(destroy.call_count, 2)

    def test_child_cannot_use_or_free_parent_handle(self):
        app = self.engine
        with patch.object(metal_bridge.os, "getpid", return_value=os.getpid() + 1):
            with self.assertRaisesRegex(RuntimeError, "fork"):
                app(self.x)
            with self.assertRaisesRegex(RuntimeError, "fork"):
                app.close()
        np.testing.assert_array_equal(app(self.x), np.maximum(self.x, 0))

    def test_close_waits_and_second_caller_cannot_overwrite(self):
        app = self.engine
        run = app.lib.metal_run
        entered, resume, closing = Event(), Event(), Event()

        def block(*args):
            entered.set()
            self.assertTrue(resume.wait(5))
            return run(*args)

        def close():
            closing.set()
            app.close()

        with patch.object(app.lib, "metal_run", block), ThreadPoolExecutor(2) as pool:
            first = pool.submit(app, self.x)
            try:
                self.assertTrue(entered.wait(5))
                with self.assertRaisesRegex(RuntimeError, "busy"):
                    app(-self.x)
                pending = pool.submit(close)
                self.assertTrue(closing.wait(5))
                self.assertFalse(pending.done())
            finally:
                resume.set()
            np.testing.assert_array_equal(first.result(5), np.maximum(self.x, 0))
            pending.result(5)
            self.assertIsNone(app.ptr)


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        LIBRARY = Path(sys.argv.pop(1))
    LIBRARY = LIBRARY.resolve(strict=True)
    unittest.main()
