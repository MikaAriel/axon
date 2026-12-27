"""Lifetime, layout and budget checks for the optional CPython pool."""
import gc
import sys
import threading
import unittest

import numpy as np

import axon


class BufferPoolTest(unittest.TestCase):
    def test_fixed_capacity_and_zeroed_reuse(self):
        pool = axon.BufferPool(block_bytes=68, slots=2, budget_bytes=4096)
        first = pool.empty((2, 8))
        second = pool.empty(shape=17, dtype="float32")
        self.assertEqual(first.dtype, np.float32)
        self.assertEqual(first.ctypes.data % 64, 0)
        self.assertEqual(second.ctypes.data % 64, 0)
        self.assertFalse(np.shares_memory(first, second))
        second.fill(4)
        with self.assertRaises(BlockingIOError):
            pool.empty(1)
        ptr = second.ctypes.data
        del second
        other = pool.empty([17])
        self.assertEqual(ptr, other.ctypes.data)
        np.testing.assert_array_equal(other, 0)
        self.assertEqual(pool.stats(), dict(
            slots=2, free_slots=0, block_bytes=68, in_use_blocks=2,
            reserved_bytes=256, in_use_bytes=256, peak_bytes=256, hits=3,
            misses=1, growths=0))
        del other, first
        self.assertEqual(pool.stats()["free_slots"], 2)

    def test_last_export_controls_release(self):
        pool = axon.BufferPool(128, 1)
        base = pool.empty((4, 4), dtype=np.float64)
        view = base[1:, :].reshape(-1)
        exported = memoryview(view)
        del base, view
        gc.collect()
        with self.assertRaises(BlockingIOError):
            pool.empty(1)
        exported[0] = 27.0
        self.assertEqual(exported[0], 27.0)
        exported.release()
        self.assertEqual(pool.stats()["in_use_blocks"], 0)

    def test_view_outlives_pool(self):
        pool = axon.BufferPool(64, 1)
        a = pool.empty(16)
        a[:] = np.arange(16)
        view = a[1::2]
        del a, pool
        gc.collect()
        np.testing.assert_array_equal(view, np.arange(1, 16, 2))
        view *= 2
        self.assertEqual(view[-1], 30)

    def test_remote_return(self):
        pool = axon.BufferPool(64, 1)
        held = [pool.empty(2)]
        worker = threading.Thread(target=held.clear)
        worker.start()
        worker.join()
        self.assertEqual(pool.stats()["free_slots"], 1)

    def test_supported_layouts(self):
        pool = axon.BufferPool(128, 1)
        for dtype in (np.float32, np.float64, np.int64, np.complex64, np.complex128):
            with self.subTest(dtype=dtype):
                a = pool.empty((2, 4), np.dtype(dtype))
                self.assertEqual(a.dtype, dtype)
                self.assertEqual(a.shape, (2, 4))
                self.assertTrue(a.flags.c_contiguous and a.flags.writeable and a.flags.aligned)
                self.assertFalse(a.flags.owndata)
                with self.assertRaises(ValueError):
                    a.resize((16, 16), refcheck=False)
                with self.assertRaises(TypeError):
                    type(a.base)()
                del a

    def test_invalid_requests_do_not_consume_slots(self):
        pool = axon.BufferPool(12, 1)
        for shape in ((), (1, 0), -1, 4, (sys.maxsize, 2)):
            with self.assertRaises(ValueError):
                pool.empty(shape)
        for dtype in (np.float16, np.dtype('float32').newbyteorder('S'), object,
                      [('field', 'f4')], (np.float32, 3)):
            with self.assertRaises(TypeError):
                pool.empty(1, dtype=dtype)
        self.assertEqual(pool.stats()["hits"], 0)
        self.assertEqual(pool.empty(3).nbytes, 12)

    def test_limits(self):
        for args in ((0, 1), (1, 0), (-1, 1), (64, 2, -1)):
            with self.assertRaises(ValueError):
                axon.BufferPool(*args)
        for args in ((sys.maxsize, 1), (64, sys.maxsize)):
            with self.assertRaises(OverflowError):
                axon.BufferPool(*args)
        # Even a budget that covers payload alone does not cover metadata.
        for limit in (0, 128):
            with self.assertRaises(MemoryError):
                axon.BufferPool(64, 2, budget_bytes=limit)


if __name__ == '__main__':
    unittest.main()
