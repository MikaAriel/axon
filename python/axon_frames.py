"""Opt-in Linux hand-off for a producer that can write a whole numeric matrix.

A writer reuses its layout. Each publication owns a fresh sealed descriptor,
so readers can keep old frames without blocking the next production step.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import errno
import fcntl
import mmap
import os
import stat
import struct
import sys

import numpy as np


_HEADER = struct.Struct("<8sQQQQ")
_SEALS = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL


def _finite(matrix):
    # Keep temporary validation masks bounded independently of frame size.
    flat = matrix.reshape(-1)
    for start in range(0, flat.size, 65536):
        if not np.isfinite(flat[start:start + 65536]).all():
            raise ValueError("incomplete or non-finite frame")


@dataclass(frozen=True, slots=True)
class FrameWriter:
    """Reusable fixed shape and per-frame byte limit, including prefix and tag.

    The budget applies to one file. Retained readers, concurrent publications
    and temporary NumPy allocations consume additional memory. Use matching
    shape, dtype and application-supplied tag in producer and reader.
    """
    shape: tuple[int, int]
    dtype: object = np.float32
    budget_bytes: int = sys.maxsize

    def __post_init__(self):
        if (type(self.shape) is not tuple or len(self.shape) != 2
                or any(type(n) is not int or n <= 0 for n in self.shape)):
            raise ValueError("expected two positive dimensions")
        dtype = np.dtype(self.dtype)
        if dtype not in (np.dtype("float32"), np.dtype("float64")) or dtype.metadata:
            raise TypeError("expected a native float32 or float64 matrix")
        if type(self.budget_bytes) is not int or not 0 <= self.budget_bytes <= sys.maxsize:
            raise ValueError("invalid frame budget")
        object.__setattr__(self, "dtype", dtype)
        self._prefix(b"")

    def _prefix(self, tag):
        if type(tag) is not bytes:
            raise TypeError("frame tag must be bytes")
        padding = -len(tag) % 8
        size = self.shape[0] * self.shape[1] * self.dtype.itemsize
        total = _HEADER.size + len(tag) + padding + size
        if total > self.budget_bytes:
            raise MemoryError("frame exceeds byte budget")
        header = _HEADER.pack(b"AXONMAT1", *self.shape, self.dtype.itemsize, len(tag))
        return header + tag + bytes(padding), total

    @contextmanager
    def publish(self, fill, *, tag=b""):
        """Call fill(matrix) synchronously, then lend a sealed fd until exit.

        Fill every element and retain no writable views. Do not close the fd.
        To send it elsewhere, use descriptor passing or duplicate it first.
        """
        prefix, total = self._prefix(tag)
        fd = os.memfd_create("axon-matrix", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
        try:
            os.posix_fallocate(fd, 0, total)
            mapping = mmap.mmap(fd, total, access=mmap.ACCESS_WRITE)
            matrix = np.frombuffer(mapping, self.dtype, offset=len(prefix)).reshape(self.shape)
            try:
                matrix.fill(np.nan)
                fill(matrix)
                if matrix.shape != self.shape or matrix.dtype != self.dtype or not matrix.flags.c_contiguous:
                    raise ValueError("producer changed matrix layout")
                _finite(matrix)
                mapping[:len(prefix)] = prefix
            finally:
                # Drop our references instead of forcibly closing a mapping
                # still owned by a producer's view. F_SEAL_WRITE fails if
                # that producer left any writable shared mapping alive.
                del matrix, mapping
            try:
                fcntl.fcntl(fd, fcntl.F_ADD_SEALS, _SEALS)
            except OSError as exc:
                if exc.errno == errno.EBUSY:
                    raise BufferError("producer retained a writable mapping") from exc
                raise
            yield fd
        finally:
            os.close(fd)

    def read(self, fd, *, tag=b""):
        """Map a matching sealed local frame. The ndarray retains the mapping."""
        prefix, total = self._prefix(tag)
        # Work on our own descriptor throughout validation and mapping.
        duplicate = fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 3)
        try:
            if fcntl.fcntl(duplicate, fcntl.F_GET_SEALS) & _SEALS != _SEALS:
                raise ValueError("unsealed frame")
            info = os.fstat(duplicate)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                    or info.st_nlink or info.st_size != total
                    or os.pread(duplicate, len(prefix), 0) != prefix):
                raise ValueError("frame identity, layout or length mismatch")
            mapping = mmap.mmap(duplicate, total, access=mmap.ACCESS_READ)
        finally:
            os.close(duplicate)
        matrix = np.frombuffer(mapping, self.dtype, offset=len(prefix)).reshape(self.shape)
        _finite(matrix)
        return matrix
