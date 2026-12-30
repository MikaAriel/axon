"""Run in an isolated virtual environment after installing the CPU wheel."""
from importlib.metadata import distribution
from pathlib import Path
import unittest

import numpy as np

import axon
import axon_frames
import _axon_environment
import _axon_gpu
import _axon_runtime
import _axon_streaming
import _axon_transfer
import _axon_policy
import _axon_panels
import _axon_planner
import _axon_resident
import axon_execution
import axon_adaptive
import axon_duplex
import axon_export
import axon_packed
import axon_tensor


class InstalledWheel(unittest.TestCase):
    def test_modules_are_from_this_distribution(self):
        package = distribution("axon-runtime")
        payload = {f.locate().resolve() for f in package.files
                   if ".dist-info" not in f.parts[0] and "__pycache__" not in f.parts}
        modules = (axon, axon_frames, _axon_environment, _axon_gpu, _axon_runtime, _axon_streaming,
                   _axon_transfer, _axon_policy, _axon_panels, _axon_planner, _axon_resident,
                   axon_execution, axon_adaptive, axon_duplex, axon_export, axon_packed, axon_tensor)
        expected = {Path(module.__file__).resolve() for module in modules}
        expected.add(Path(axon.__file__).with_name("libaxon_math.so").resolve())
        self.assertEqual(payload, expected)
        self.assertTrue(all(path.is_file() for path in expected))

    def test_cpu_expression_uses_installed_runtime(self):
        x = np.eye(4, dtype=np.float32)
        plan = axon.Runtime().prepare(lambda x: x @ x, x)
        x *= 3
        np.testing.assert_array_equal(plan(x), x @ x)
        self.assertEqual(plan.selection["device"], "cpu")
        self.assertTrue(plan.selection["direct_cpu"])
        result = np.empty_like(x)
        self.assertIs(plan(x, out=result), result)
        self.assertEqual(plan.transfer_stats["last_snapshot_bytes"], 0)
        with axon_frames.FrameWriter(x.shape, x.dtype).publish(lambda dst: dst.fill(3)) as fd:
            view = axon_frames.FrameWriter(x.shape, x.dtype).read(fd)
        np.testing.assert_array_equal(plan(view), view @ view)

    def test_prepare_product(self):
        rt = axon.Runtime(device="cpu")
        x = np.ones((4, 3), dtype=np.float32)
        w = np.arange(6, dtype=x.dtype).reshape(3, 2)
        product = rt.prepare_product(x, w)
        named = rt.prepare(lambda frame, weights: frame @ weights, x, w, constants="weights")
        reference = (2 * x) @ w
        w.fill(0)
        for plan in (product, named):
            np.testing.assert_array_equal(plan(2 * x), reference)
        self.assertTrue(callable(axon_export.export_model))

    def test_reused_cpu_buffers(self):
        for dtype in ("float32", "float64"):
            pool = axon.BufferPool(4096, slots=3)
            data = pool.empty((64, 3), dtype=dtype)
            weights = pool.empty((3,), dtype=dtype)
            out = pool.empty((64,), dtype=dtype)
            data[:] = np.arange(data.size).reshape(data.shape)
            weights[:] = [1, 2, -1]
            runtime = axon.Runtime(profile="off", realtime=True)
            product = runtime.prepare_matmul(data, weights, out)
            spectrum = axon.prepare_fft(out, op="rfft")
            for increment in (0, 7):
                data += increment
                expected = data @ weights
                self.assertIs(product.execute(), out)
                np.testing.assert_array_equal(out, expected)
                np.testing.assert_allclose(spectrum.execute(), np.fft.rfft(expected),
                                           rtol=2e-5, atol=1e-3)
            self.assertEqual(pool.stats()["growths"], 0)


if __name__ == "__main__":
    unittest.main()
