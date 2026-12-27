"""Prepare bounded CUDA transfers alongside the existing single-input graph."""
from contextlib import contextmanager
import json
from time import perf_counter_ns

from _axon_policy import require


class _TiledSlot:
    __slots__ = ("_slot", "_binding", "_route", "_tile", "_failed")

    def __init__(self, slot, index, route, tile):
        self._slot, self._route, self._tile = slot, route, tile
        self._binding = slot._plan._prepare_transfer(index, tile, route == "tile_private")
        self._failed = False

    @contextmanager
    def _run(self, array, out=None, *, batch=False, resident=False):
        slot = self._slot
        if not slot._busy.acquire(blocking=False):
            raise RuntimeError("CUDA slot is already in use")
        try:
            if self._failed:
                raise RuntimeError("discard a failed CUDA slot")
            try:
                result = slot._plan._transfer(self._binding, array, out, batch, resident)
            except RuntimeError:
                self._failed = True
                raise
            yield result
        finally:
            slot._busy.release()

    def execute(self, array, out=None):
        """tile_private publishes a fresh result and rejects an external out."""
        with self._run(array, out) as result:
            return result

    def execute_batch(self, array, out=None):
        """Transfer and publish in frame order, preserving the batch alias rule."""
        with self._run(array, out, batch=True) as result:
            return result

    def borrow(self, array):
        """Keep this slot leased until the synchronous device consumer returns."""
        return self._run(array, resident=True)

    def diagnostics(self):
        data = json.loads(self._slot.diagnostics())
        data.update(transfer=self._route, tile_bytes=self._tile)
        return json.dumps(data, separators=(",", ":"))


def streaming_slots(rt, matrices, slots, calls, mode, stage_host, transfer, tile_bytes):
    """Return None to preserve the ordinary binding path without any extra allocation."""
    rt.last_selection = None
    start = perf_counter_ns()
    automatic = transfer == "auto"
    if automatic:
        require(tile_bytes is None, "an explicit tile requires tile_in or tile_private")
        if (stage_host is not True or mode == "staged" or not rt._panel_enabled or
                rt.realtime or rt.deadline_us is not None or rt._only or rt.pool is not None or
                rt.policy not in ("auto", "throughput") or slots != 1 or
                type(calls) is not int or calls < 1000 or len(matrices) != 3):
            return None
        from _axon_transfer import directory, select
        try:
            if not directory().is_dir():
                return None
        except (RuntimeError, OSError):
            return None
    else:
        require(transfer in ("tile_in", "tile_private") and stage_host is True and
                mode != "staged", "tiled transfer requires host staging and a chained or replay graph")
        require(type(tile_bytes) is int and 4096 <= tile_bytes <= 16 << 20 and
                tile_bytes % 4096 == 0, "tile_bytes must be a multiple of 4096 in [4 KiB, 16 MiB]")
    # First bind the device graph only. No whole-frame pinning before the
    # decision, and no second calibration when the resolved mode is replay.
    bound = rt.prepare_cuda_slots(matrices, slots=slots, expected_calls=calls, mode=mode,
                                  stage_host=False, transfer="whole")
    decision, rt.last_selection = rt.last_selection, None
    index = decision["input_index"]
    reason = "explicit"
    if automatic:
        transfer, tile_bytes, reason = select(rt, matrices, mode=decision["graph_mode"],
                                             slots=slots, expected_calls=calls)
    result = None
    if transfer != "whole":
        try:
            result = tuple(_TiledSlot(slot, index, transfer, tile_bytes) for slot in bound)
        except MemoryError:
            if not automatic:
                raise
            transfer, tile_bytes, reason = "whole", 0, "memory_budget"
        else:
            output = bound[0]._plan.out
            payload = 2*tile_bytes
            if transfer == "tile_in":
                payload += output.shape[0]*output.shape[1]*output.dtype.itemsize
    if result is None:
        from _axon_runtime import _HostChain
        for slot in bound:
            x, y = matrices[index], slot._plan.out
            slot._stage = (rt.cuda.pinned(x.shape, x.dtype), rt.cuda.pinned(y.shape, x.dtype))
        payload = sum(a.nbytes for a in bound[0]._stage)
        result = tuple(_HostChain(slot, index) for slot in bound)
    decision.update(transfer=transfer, tile_bytes=tile_bytes, transfer_reason=reason,
                    staging_bytes_per_slot=payload, prepare_ns=perf_counter_ns()-start)
    rt.last_selection = decision
    return result
