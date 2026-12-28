"""Private preparation resources. Execution only holds native plans and leases."""
import math
import re
import sys


def parse_limit(value):
    if type(value) is str:
        match = re.fullmatch(r"([1-9][0-9]*)\s*([KMGT]?I?B)?", value.strip().upper())
        if match:
            unit = match[2] or "B"
            if unit in ("B", "KB", "KIB", "MB", "MIB", "GB", "GIB", "TB", "TIB"):
                value = int(match[1]) * 1024 ** ("BKMGT".index(unit[0]))
    if type(value) is not int or not 0 < value <= sys.maxsize:
        raise ValueError("memory_limit must be positive bytes or a size such as 64MiB")
    return value


class HostArena:
    """One accounting domain for native contexts and leased, aligned NumPy buffers.

    Each size class grows by one fixed slot at preparation, never during execution.
    A view retains the original native lease. Only empty classes may be evicted.
    """
    def __init__(self, limit, pool, *, budget=None):
        import axon
        self.pool = pool
        self.prepaid = pool.stats(include_metadata=True)["managed_bytes"] if pool is not None else 0
        if self.prepaid >= limit:
            raise MemoryError("preallocated pool consumes the memory limit")
        self.budget = axon._memory_budget(limit - self.prepaid) if budget is None else budget
        self.blocks = []

    def stats(self):
        import axon
        info = axon._budget_stats(self.budget)
        for name in ("limit_bytes", "reserved_bytes", "peak_bytes"):
            info[name] += self.prepaid
        pools = self.blocks if self.pool is None else [self.pool]
        info["blocks"] = sum(p.stats()["slots"] for p in pools)
        info["in_use_blocks"] = sum(p.stats()["in_use_blocks"] for p in pools)
        return info

    def release_idle(self):
        self.blocks[:] = [p for p in self.blocks if p.stats()["in_use_blocks"]]

    def _best_free(self, size):
        # Keep the loop variable out of empty(). The last idle pool must
        # be released before retrying an allocation under a tight budget.
        best = None
        for slot in self.blocks:
            stats = slot.stats()
            if stats["free_slots"] and stats["block_bytes"] >= size:
                if best is None or stats["block_bytes"] < best.stats()["block_bytes"]:
                    best = slot
        return best

    def empty(self, shape, dtype):
        import axon
        import numpy as np
        if self.pool is not None:
            return self.pool.empty(shape, dtype=dtype)
        size = math.prod(shape) * np.dtype(dtype).itemsize
        if not 0 < size <= sys.maxsize - 63:
            raise ValueError("invalid or overflowing array dimensions")
        size = (size + 63) & ~63
        best = self._best_free(size)
        if best is None:
            try:
                best = axon.BufferPool(size, 1, budget_bytes=self.budget)
            except MemoryError:
                self.release_idle()
                best = axon.BufferPool(size, 1, budget_bytes=self.budget)
            self.blocks.append(best)
        return best.empty(shape, dtype=dtype)


class Constant:
    """Private immutable value. One shared, replaceable panel per right operand."""
    __slots__ = ("_owner", "_array", "_panel", "_key", "__weakref__")

    def __init__(self, owner, array):
        self._owner = owner
        self._array = array
        self._panel = self._key = None

    @property
    def shape(self):
        return self._array.shape

    @property
    def dtype(self):
        return self._array.dtype

    @property
    def nbytes(self):
        return self._array.nbytes

    def clear(self):
        # Existing native plans retain the old capsule until their final use.
        self._panel = self._key = None

    def bind(self, rt, ctx, m, info):
        import axon
        variant = info["variant"]
        key = (variant, info["panel_width"], info["stride"])
        if self._key == key:
            return self._panel, True
        self.clear()
        size = info["packed_bytes"] // self.dtype.itemsize
        storage = rt._allocate((size,), self.dtype, optional=True)
        panel = axon._pack_constant(ctx, self._array, storage, m, variant)
        self._panel, self._key = panel, key
        return panel, False
