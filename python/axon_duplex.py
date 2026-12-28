"""Explicit fixed-weight FP32 host batches. No probing or tuning on import.

One immutable plan per batch layout. Execution uses the existing native
ticket and its snapshot, completion, discard and output ownership rules.
"""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

import axon_adaptive as policy
import _axon_transfer as transfer
from _axon_gpu import batch_key
from axon_execution import digest, integer, require

_WORKSPACE = 4 << 20  # CudaGemmPipeline::required_bytes, checked after reserving.


@lru_cache(maxsize=1)
def _sources():
    return digest([sha256(Path(name).read_bytes()).hexdigest()
                   for name in (__file__, policy.__file__)])


def _layout(x, b, out):
    import numpy as np
    require(all(type(a) is np.ndarray and a.ndim == rank and a.dtype == np.float32
                and a.flags.c_contiguous and a.flags.aligned and min(a.shape) > 0
                for a, rank in ((x, 3), (b, 2), (out, 3))), "packed FP32 batches required")
    count, m, k = x.shape
    n = b.shape[1]
    require(max(m, k, n) <= 2**31-1 and k == b.shape[0] and out.shape == (count, m, n)
            and out.flags.writeable and not np.shares_memory(x, out)
            and not np.shares_memory(b, out), "incompatible or overlapping batch")
    return count, m, k, n


def _payload(b, frame, count, slots):
    # Native cap includes startup weight staging even after it is released.
    return _WORKSPACE + 2*b.nbytes + (2*slots + count)*frame


def _review(rt, x, b, out, *, app, state, calls, budget_bytes, pinned_budget_bytes):
    count, m, k, n = _layout(x, b, out)
    data = transfer.environment(rt)
    gpu = data["gpu"]
    require(integer(data["engines"], 2) and gpu["green"] is False
            and gpu["mapped_io"] is False, "duplex unavailable")
    page = max(4096, data["page"])

    def charge(size):
        return (size + page - 1)//page * page

    frame = 4*m*(k+n)
    scratch = count*frame
    peak = 2*(charge(4*m*k) + charge(4*m*n)) + max(charge(b.nbytes), charge(scratch))
    stats = rt.memory_stats()
    free = stats["limit_bytes"] - stats["reserved_bytes"]
    device = _WORKSPACE + b.nbytes + 2*frame
    # Also enforce a combined, page-rounded physical cap on integrated devices.
    if peak > free or (data["topology"].get("integrated") and
                       device + peak > min(free, budget_bytes)):
        raise MemoryError("insufficient host or shared capacity")
    batch = batch_key(m, k, n, batch=count, slots=2, mode="pinned1-duplex2",
                      ownership="snapshot", visibility="wait-caller", weight="fixed",
                      layout="packed", calls=calls, budget=budget_bytes,
                      pinned_budget=pinned_budget_bytes)
    graph = digest([batch, x.strides, b.strides, out.strides, rt.policy, state,
                    stats["limit_bytes"], stats["reserved_bytes"], rt._budgets])
    return policy.workload_key(app=app, graph=graph, dtype="f32", shape=(count, m, k, n),
                               workload="cuda-gemm-batch", device=gpu["device_key"],
                               driver=gpu["driver"], abi=digest([data, _sources()]),
                               topology=digest(data["topology"]), calls=calls)


@dataclass(frozen=True, slots=True)
class _Batch:
    _plan: object
    _input: tuple
    _output: tuple
    key: str | None
    state: str
    reason: str

    def submit(self, frames, *, out):
        """Snapshot one packed batch. Only ticket.wait() publishes to out."""
        if ((frames.shape, frames.strides) != self._input or
                (out.shape, out.strides) != self._output):
            raise ValueError("batch layout changed")
        # Native capture checks dtype, alignment, aliasing and writeability.
        # Native wait rechecks output metadata immediately before publication.
        return self._plan.submit(frames, out=out)

    def diagnostics(self):
        return json.loads(self._plan.diagnostics())


def prepare(rt, frames, fixed_b, out, *, app, calls, budget_bytes, pinned_budget_bytes,
            mode="off", root=None):
    """Prepare one pinned slot or, on opt-in and matched evidence, two duplex slots.

    Use a Runtime with a finite shared memory_limit for the latter. Batch items
    are independent. The input template and output are not retained. The B
    snapshot is immutable on this path. No retries after submission.
    """
    require(mode in ("off", "apply") and (mode == "off" or root is not None),
            "expected off or apply with a profile directory")
    return _prepare(rt, frames, fixed_b, out, app=app, calls=calls, budget_bytes=budget_bytes,
                    pinned_budget_bytes=pinned_budget_bytes, root=root, mode=mode)


def _prepare(rt, x, b, out, *, app, calls, budget_bytes, pinned_budget_bytes, root, mode):
    require(not rt.realtime and rt.deadline_us is None, "CUDA batches do not support deadlines")
    require(all(integer(v, 1) and v <= sys.maxsize for v in
                (calls, budget_bytes, pinned_budget_bytes)), "invalid calls or batch budget")
    count, m, k, n = _layout(x, b, out)
    frame = 4*m*(k+n)
    if (_payload(b, frame, count, 1) > budget_bytes or
            frame + b.nbytes > pinned_budget_bytes):
        raise MemoryError("single slot cannot fit")
    state = "new_shape" if "cuda" in rt._devices else "fresh"
    route, key, reason = "pinned", None, "disabled"
    if mode != "off":
        if (count < 2 or rt.pool is not None or rt._budget is None or rt._only
                or "auto" in rt._devices
                or rt.policy not in ("auto", "throughput")):
            reason = "ineligible"
        elif (_payload(b, frame, count, 2) > budget_bytes or
              2*frame + max(b.nbytes, count*frame) > pinned_budget_bytes):
            reason = "budget"
        else:
            # Explicit CUDA context creation is required for either route.
            # Propagate initialization errors, even during optional profiling.
            _ = rt.cuda
            try:
                key = _review(rt, x, b, out, app=app, state=state, calls=calls,
                              budget_bytes=budget_bytes, pinned_budget_bytes=pinned_budget_bytes)
                route = policy.resolve_total(root, key, "pinned", allowed=("pinned", "duplex"),
                                             state=state, calls=calls, mode="apply",
                                             pinned_bytes=pinned_budget_bytes, device_bytes=budget_bytes)
                reason = "reviewed" if route == "duplex" else "no_match"
            except MemoryError:
                reason = "budget"
            except (AttributeError, OSError, ValueError, RuntimeError, KeyError, TypeError, OverflowError):
                reason = "unavailable"
        if mode == "probe":
            # Offline measurements alone can force a candidate, and only
            # after every eligibility and budget check above has succeeded.
            require(key is not None and reason in ("reviewed", "no_match"),
                    "cannot measure duplex: " + reason)
            route, reason = "duplex", "probe"

    slots = 2 if route == "duplex" else 1
    capacity = _payload(b, frame, count, slots)
    # Even a racing resize cannot grow the native allocation past this batch.
    plan = rt.prepare_gemm_pipeline(m, b, slots=slots, budget_bytes=capacity,
                                    pinned_budget_bytes=pinned_budget_bytes)
    plan.reserve_async(count, transfer=route, pinned_budget_bytes=pinned_budget_bytes)
    stats = json.loads(plan.diagnostics())
    require(stats["reserved_budget_bytes"] == capacity and stats["slots"] == slots
            and stats["weight_version"] == 1 and stats["weight_h2d_bytes"] == b.nbytes
            and stats["async_bytes"] == count*frame, "wrong pipeline reservation")
    if stats["transfer"] != route:
        require(stats["transfer"] == "staged" and stats["fallback"] in
                ("pinned_budget", "pinned_oom"), "unexpected transfer route")
        reason = stats["fallback"]
    return _Batch(plan, (x.shape, x.strides), (out.shape, out.strides), key, state, reason)
