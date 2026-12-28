"""Linux sealed frame publication, verification and lifetime tests."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gc
import json
import os
from pathlib import Path
import sys
import unittest
import warnings

import numpy as np

import axon
from axon_frames import FrameWriter, _SEALS
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import benchmark_cpu_frames as bench


class FrameTests(unittest.TestCase):
    def test_sealed_output_and_reuse(self):
        for dtype in (np.float32, np.float64):
            shape = (8, 7)
            writer = FrameWriter(shape, dtype)
            sample = np.arange(56, dtype=dtype).reshape(shape)
            with writer.publish(lambda x: np.copyto(x, sample), tag=b"first") as fd:
                self.assertFalse(os.get_inheritable(fd))
                self.assertEqual(fcntl.fcntl(fd, fcntl.F_GET_SEALS) & _SEALS, _SEALS)
                with self.assertRaises(OSError):
                    os.pwrite(fd, b"x", 0)
                first = writer.read(fd, tag=b"first")
                with self.assertRaises(ValueError):
                    first.flags.writeable = True
                self.assertTrue(first.flags.aligned and first.flags.c_contiguous)
                with self.assertRaises(ValueError):
                    writer.read(fd, tag=b"other")
                with self.assertRaises(ValueError):
                    FrameWriter((7, 8), dtype).read(fd, tag=b"first")
            with self.assertRaises(OSError):
                os.fstat(fd)
            with writer.publish(lambda x: x.fill(5)) as fd:
                self.assertTrue((writer.read(fd) == 5).all())
            plan = axon.Runtime(profile="off").prepare_matmul(first, np.eye(7, dtype=dtype))
            del first, writer
            gc.collect()
            np.testing.assert_array_equal(plan.execute(), sample)

    def test_resources_and_shape_contract(self):
        for shape in ((), (True, 2), (2, -1), (4,), (3, 2, 1), [2, 2]):
            with self.assertRaises(ValueError):
                FrameWriter(shape)
        with self.assertRaises(TypeError):
            FrameWriter((3, 2), "i4")
        with self.assertRaises(MemoryError):
            FrameWriter((sys.maxsize, 1))
        writer = FrameWriter((3, 2), budget_bytes=64)
        with self.assertRaises(MemoryError):
            with writer.publish(lambda x: self.fail(), tag=b"1"):
                self.fail()
        with writer.publish(lambda x: x.fill(2)) as fd:
            self.assertEqual(os.fstat(fd).st_size, 64)
        with warnings.catch_warnings(), self.assertRaises(ValueError):
            warnings.simplefilter("ignore", DeprecationWarning)
            with writer.publish(lambda x: setattr(x, "shape", (2, 3))):
                self.fail()

    def test_no_partial_frame_or_expired_view(self):
        writer = FrameWriter((17, 1))
        for fill in (lambda x: x[:-1].fill(1), lambda x: x.fill(np.inf)):
            with self.assertRaises(ValueError):
                with writer.publish(fill):
                    self.fail()

        def fail(x):
            raise RuntimeError("producer aborted")

        with self.assertRaisesRegex(RuntimeError, "producer aborted"):
            with writer.publish(fail):
                self.fail()

        retained = []

        def escape(x):
            x.fill(3)
            retained.append(x[2:])

        with self.assertRaises(BufferError):
            with writer.publish(escape):
                self.fail()
        # No stale pointer after a rejected publication.
        retained[0].fill(5)
        with writer.publish(lambda x: x.fill(7)) as fd:
            self.assertTrue((writer.read(fd) == 7).all())
        self.assertTrue((retained[0] == 5).all())

    def test_unsealed_malformed_and_nonfinite_reader(self):
        writer = FrameWriter((4, 2))
        prefix, size = writer._prefix(b"")
        for raw in (b"x" * size, prefix, prefix + np.full((4, 2), np.nan, "f").tobytes()):
            fd = os.memfd_create("test-frame", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
            try:
                os.write(fd, raw)
                with self.assertRaisesRegex(ValueError, "unsealed"):
                    writer.read(fd)
                fcntl.fcntl(fd, fcntl.F_ADD_SEALS, _SEALS)
                with self.assertRaises(ValueError):
                    writer.read(fd)
                self.assertEqual(os.fstat(fd).st_size, len(raw))
            finally:
                os.close(fd)

    def test_independent_frames(self):
        writer = FrameWriter((128, 7))

        def publish(i):
            tag = bytes([i])
            with writer.publish(lambda x: x.fill(i), tag=tag) as fd:
                return writer.read(fd, tag=tag)

        with ThreadPoolExecutor(max_workers=2) as pool:
            frames = list(pool.map(publish, range(8)))
        self.assertTrue(all((a == i).all() for i, a in enumerate(frames)))

    def test_numpy_control_uses_snapshot_and_matching_result(self):
        doc = bench.collect(31, 32, 2, 12, 0, with_numpy=True)
        summary = bench.verify(json.loads(json.dumps(doc)))
        self.assertEqual(summary["numpy"]["snapshot_copy_bytes"], 31*7*4)
        self.assertEqual(summary["direct"]["snapshot_copy_bytes"], 0)
        doc["bindings"]["numpy"][31]["provider"] = "axon"
        doc["fingerprint"] = bench.fingerprint(doc)
        with self.assertRaisesRegex(ValueError, "missing NumPy control"):
            bench.verify(doc)

    def test_offline_pair_verification(self):
        doc = bench.collect(31, 64, 2, 12, 11)
        self.assertEqual(set(bench.verify(doc)), {"snapshot", "direct", "direct_chunked"})
        doc["samples"][0]["result"] = "0" * 64
        doc["fingerprint"] = bench.fingerprint(doc)
        with self.assertRaisesRegex(ValueError, "result mismatch"):
            bench.verify(doc)


if __name__ == "__main__":
    unittest.main()
