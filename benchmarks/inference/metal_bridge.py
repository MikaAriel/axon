"""Benchmark-only Python front end for one synchronous AXIR engine."""

import ctypes as ct
import os
from operator import index
from threading import Lock
from weakref import finalize

import numpy as np


def _release(pid, free, ptr):
    # A fork child must neither call nor destroy its parent's native backend.
    if os.getpid() == pid:
        free(ptr)


def _dimension(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("invalid benchmark dimension")
    n = index(value)
    if not 1 <= n <= 1 << 28:
        raise ValueError("invalid benchmark dimension")
    return n


class Bridge:
    """One caller per handle. Keep inputs stable during a call.

    The returned host array is borrowed until the next call. Copy results to
    retain them. Neither its storage nor its metadata may be replaced.
    """

    def __init__(
        self, library, path, shape, device="cpu", replay=False, fused=False, output_width=None
    ):
        if hasattr(self, "_gate"):
            raise RuntimeError("cannot reinitialize benchmark engine")
        try:
            rows, width = map(_dimension, shape)
            output = width if output_width is None else _dimension(output_width)
        except (ValueError, TypeError) as exc:
            raise ValueError("invalid benchmark shape") from exc
        model = os.fsencode(path)
        if (
            device not in ("cpu", "cuda")
            or not model
            or b"\0" in model
            or rows * max(width, output) > 1 << 28
        ):
            raise ValueError("invalid benchmark engine")
        self._pid = os.getpid()
        self._gate = Lock()
        self._shape = rows, width
        self._output_shape = rows, output
        v, size = ct.c_void_p, ct.c_size_t
        self.lib = lib = ct.CDLL(os.fspath(library))
        lib.metal_error.restype = ct.c_char_p
        lib.metal_load.argtypes = [
            ct.POINTER(v),
            ct.c_char_p,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            size,
            size,
            size,
        ]
        lib.metal_run.argtypes = [v, v, size, v, size]
        lib.metal_free.argtypes = [v]
        lib.metal_free.restype = None
        handle = v()
        if lib.metal_load(
            ct.byref(handle), model, 0 if device == "cuda" else -1, replay, fused, rows, width, output
        ):
            raise RuntimeError(lib.metal_error().decode())
        self._ptr = handle.value
        try:
            self._release = finalize(self, _release, self._pid, lib.metal_free, self._ptr)
        except BaseException:
            lib.metal_free(handle)
            raise
        try:
            # Only allocate after the native model has confirmed both extents.
            # Hold a buffer export so even resize(refcheck=False) on the public
            # view cannot move its backing storage during a ctypes call.
            self._storage = memoryview(bytearray(rows * output * 4))
            self.out = self._result = np.ndarray(self._output_shape, np.float32, buffer=self._storage)
        except BaseException:
            self.close()
            raise

    @property
    def shape(self):
        return self._shape

    @property
    def ptr(self):
        # Mutating the ctypes value exposed to a caller must not redirect a run.
        return ct.c_void_p(self._ptr) if self._ptr else None

    def __copy__(self):
        raise TypeError("cannot copy benchmark engine")

    def __deepcopy__(self, memo):
        raise TypeError("cannot copy benchmark engine")

    def _check_owner(self):
        if os.getpid() != self._pid:
            raise RuntimeError("cannot reuse benchmark engine after fork")

    def __call__(self, x):
        self._check_owner()
        if not self._gate.acquire(blocking=False):
            raise RuntimeError("benchmark engine busy")
        try:
            if not self._ptr:
                raise RuntimeError("closed benchmark engine")
            y = self.out
            if (
                y is not self._result
                or y.shape != self._output_shape
                or y.dtype != np.float32
                or not y.flags.c_contiguous
                or not y.flags.aligned
                or not y.flags.writeable
            ):
                raise ValueError("expected original writable packed FP32 output")
            if (
                type(x) is not np.ndarray
                or x.shape != self._shape
                or x.dtype != np.float32
                or not x.flags.c_contiguous
                or not x.flags.aligned
                or np.shares_memory(x, y)
            ):
                raise ValueError("expected disjoint packed FP32 input")
            if self.lib.metal_run(self._ptr, x.ctypes.data, x.size, y.ctypes.data, y.size):
                raise RuntimeError(self.lib.metal_error().decode())
            return y
        finally:
            self._gate.release()

    def close(self):
        self._check_owner()
        # ctypes releases the GIL around both run and free. Wait for a pending
        # run, and let exactly one close or finalizer release the handle.
        with self._gate:
            if self._ptr:
                self._ptr = None
                self._release()

    def __enter__(self):
        self._check_owner()
        if not self._ptr:
            raise RuntimeError("closed benchmark engine")
        return self

    def __exit__(self, *args):
        self.close()
