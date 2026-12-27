"""Public preparation and host execution APIs over the shared runtime policy."""
from contextlib import contextmanager
from copy import copy
from statistics import median
from threading import Lock
from time import perf_counter_ns
import os
import sys

import numpy as np
from _axon_policy import Runtime as _Policy, require


def _operands(fn, count):
    """Read the straight-line @ expression without executing arbitrary Python."""
    import dis
    from types import FunctionType

    message = "expected a function containing only left-associated @ operations"
    require(type(fn) is FunctionType, message)
    code = fn.__code__
    require(code.co_argcount == count and not code.co_kwonlyargcount and not code.co_flags & 12,
            "provide one example per positional parameter")
    names = code.co_varnames[:count]
    order = []
    pending = 0
    for op in dis.get_instructions(fn):
        if op.opname in ("RESUME", "CACHE", "NOP", "EXTENDED_ARG"):
            continue
        if op.opname in ("LOAD_FAST", "LOAD_FAST_BORROW"):
            order.append(names.index(op.argval))
            pending += 1
        elif op.opname in ("LOAD_FAST_LOAD_FAST", "LOAD_FAST_BORROW_LOAD_FAST_BORROW"):
            order.extend((op.arg >> 4, op.arg & 15))
            pending += 2
        elif op.opname == "BINARY_MATRIX_MULTIPLY" or (op.opname == "BINARY_OP" and op.argrepr == "@"):
            require(pending == 2, message)
            pending -= 1
        elif op.opname == "RETURN_VALUE":
            require(pending == 1 and len(order) >= 2 and set(order) == set(range(count)), message)
            return order
        else:
            raise ValueError(message)
    raise ValueError(message)


def _matrix(a, shape, dtype, output=False):
    if type(a) is not np.ndarray or a.dtype != dtype:
        raise TypeError("expected a plain NumPy array with the prepared dtype")
    require(a.shape == shape and a.flags.c_contiguous and a.flags.aligned and
            (not output or a.flags.writeable), "incompatible matrix shape, layout or access")


class _Execution:
    """One reusable output per plan. Supply out= to retain multiple results."""
    def __init__(self, rt, arrays, order, changing, device, calls):
        start = perf_counter_ns()
        self._lock = Lock()
        self._specs = [(arrays[i].shape, arrays[i].dtype) for i in changing]
        self._shape = (arrays[order[0]].shape[0], arrays[order[-1]].shape[1])
        self._dtype = dtype = arrays[0].dtype
        self._dest = rt._allocate(self._shape, dtype)
        self._uploads = []
        if device == "cpu":
            # Share the original budget, pool, contexts and provider policies.
            host = copy(rt)
            host.device = "cpu"
            data = []
            for i, a in enumerate(arrays):
                if i in changing:
                    buf = host._allocate(a.shape, dtype)
                    buf[...] = a
                    self._uploads.append((changing.index(i), buf, None))
                elif i == order[0]:
                    buf = host._allocate(a.shape, dtype)
                    buf[...] = a
                else:
                    buf = host.constant(a)
                data.append(buf)
            self._plan = host.prepare_chain([data[i] for i in order], out=self._dest, expected_calls=calls)
            binding = host.last_selection
        else:
            ctx = rt.cuda
            # One input joins the graph submission. A repeated mutable weight
            # has one shared device allocation and is refreshed once per call.
            main = min(changing, key=order.count)
            index = order.index(main)
            self._main = changing.index(main)
            data = {}
            for i, a in enumerate(arrays):
                if i == main and order.count(i) == 1:
                    continue
                data[i] = ctx.upload(a)
                if i in changing:
                    self._uploads.append((changing.index(i), ctx.pinned(a.shape, dtype), data[i]))
            chain = [arrays[i] if j == index else data[i] for j, i in enumerate(order)]
            self._plan, = rt.prepare_cuda_slots(chain, expected_calls=calls, stage_host=True)
            binding = rt.last_selection
        self._cuda = device == "cuda"
        self.selection = dict(device=device, method="expression", binding=binding,
                              expected_calls=calls, arguments=changing, reason="explicit",
                              extra_uploads=len(self._uploads) if self._cuda else 0,
                              binding_ns=perf_counter_ns() - start)

    def __call__(self, *args, out=None):
        if (self._cuda and not self._uploads and len(args) == 1 and
                type(args[0]) is np.ndarray and args[0].dtype == self._dtype):
            # The native exchange validates both arrays and the slot owns the
            # only mutable storage. Avoid duplicate Python checks and locks.
            return self._plan.execute(args[0], out=self._dest if out is None else out)
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("prepared expression is already in use")
        try:
            require(len(args) == len(self._specs), "supply all nonconstant arguments in parameter order")
            for a, (shape, dtype) in zip(args, self._specs):
                _matrix(a, shape, dtype)
            dest = self._dest if out is None else out
            _matrix(dest, self._shape, self._dtype, True)
            for i, stage, device in self._uploads:
                stage[...] = args[i]
                if device is not None:
                    device.copy_from(stage)
            if self._cuda:
                return self._plan.execute(args[self._main], out=dest)
            value = self._plan.execute()
            if value is not dest:
                dest[...] = value
            return dest
        finally:
            self._lock.release()


def _choose(rt, arrays, order, changing, calls, start):
    cpu = _Execution(rt, arrays, order, changing, "cpu", calls)
    micros, limit = rt._budgets
    stop = start + (micros or 50000) * 1000
    size = sum(a.nbytes for a in arrays)
    size += sum(arrays[order[0]].shape[0] * arrays[i].shape[1] * arrays[i].itemsize for i in order[1:])
    def fallback(reason):
        cpu.selection.update(reason=reason)
        return cpu
    if rt.policy == "latency":
        return fallback("latency")
    if rt._only or not rt._panel_enabled or calls < 8:
        return fallback("comparison_disabled" if calls >= 8 else "short_run")
    # Include whole pages for both staging endpoints and mutable weights.
    page = max(4096, os.sysconf("SC_PAGE_SIZE"))
    stages = [arrays[i].nbytes for i in changing] + [cpu._dest.nbytes]
    if min(map(order.count, changing)) > 1:
        stages.append(arrays[min(changing, key=order.count)].nbytes)
    pinned = sum((n+page-1)//page*page for n in stages)
    if size * 3 + pinned > limit:
        return fallback("memory_budget")
    before_cuda = perf_counter_ns()
    if before_cuda >= stop:
        return fallback("time_budget")
    try:
        rt.cuda
    except (MemoryError, BlockingIOError):
        return fallback("memory_budget")
    except (RuntimeError, OSError, NotImplementedError) as exc:
        cpu.selection["cuda_error"] = str(exc)
        return fallback("cuda_unavailable")
    ready = perf_counter_ns()
    context_ns = ready - before_cuda
    cpu.selection["cuda_context_ns"] = context_ns
    if ready >= stop:
        return fallback("time_budget")
    try:
        gpu = _Execution(rt, arrays, order, changing, "cuda", calls)
    except (MemoryError, BlockingIOError):
        return fallback("memory_budget")
    except RuntimeError as exc:
        from _axon_gpu import workspace_exhausted
        if not workspace_exhausted(exc):
            raise
        return fallback("memory_budget")
    args = tuple(arrays[i] for i in changing)
    timings = [[], []]
    for j in range(4):
        for k in (j % 2, 1 - j % 2):
            plan = (cpu, gpu)[k]
            before = perf_counter_ns()
            if before >= stop:
                return fallback("time_budget")
            plan(*args)
            timings[k].append(perf_counter_ns() - before)
    if perf_counter_ns() >= stop:
        return fallback("time_budget")
    projected = [p.selection["binding_ns"] + t[0] + median(t[1:]) * (calls - 1)
                 for p, t in zip((cpu, gpu), timings)]
    # The initial context lookup precedes GPU binding. Include it once
    # in the cold projection, and only charge lookup time on later binds.
    projected[1] += context_ns
    winner = gpu if projected[1] <= .95 * projected[0] else cpu
    winner.selection.update(reason="measured", cpu_projected_ns=projected[0],
                            cuda_projected_ns=projected[1], cuda_context_ns=context_ns,
                            samples_ns=timings)
    return winner


class _HostChain:
    """Keep the original slot lock across both host and resident execution."""
    __slots__ = ("_slot", "_index", "_failed")

    def __init__(self, slot, index):
        self._slot = slot
        self._index = index
        self._failed = False

    def _run(self, array, out, batch):
        slot = self._slot
        if not slot._busy.acquire(blocking=False):
            raise RuntimeError("CUDA slot is already in use")
        try:
            if self._failed:
                raise RuntimeError("discard a failed CUDA slot")
            try:
                return slot._plan._exchange(self._index, array, slot._stage[0], slot._stage[1], out, batch)
            except RuntimeError:
                self._failed = True
                raise
        finally:
            slot._busy.release()

    def execute(self, array, out=None):
        """Upload one matrix, execute all steps, then publish the host result."""
        return self._run(array, out, False)

    def execute_batch(self, array, out=None):
        """Repeat the round trip per frame in native code, in order."""
        return self._run(array, out, True)

    @contextmanager
    def borrow(self, array):
        slot = self._slot
        if not slot._busy.acquire(blocking=False):
            raise RuntimeError("CUDA slot is already in use")
        try:
            if self._failed:
                raise RuntimeError("discard a failed CUDA slot")
            staging = slot._stage[0]
            slot._check_host(array, staging)
            staging[...] = array
            try:
                slot._input.copy_from(staging)
                result = slot._plan.execute()
            except RuntimeError:
                self._failed = True
                raise
            yield result
        finally:
            slot._busy.release()

    def diagnostics(self):
        return self._slot.diagnostics()


class Runtime(_Policy):
    """Prepare CPU or GPU operations for repeated, shape-stable inputs."""

    def prepare(self, fn, *examples, constants=(), expected_calls=1, device=None):
        """Bind a plain Python function containing a left-to-right matrix product.

        Every argument is refreshed on each call unless its zero-based index is
        in constants. The default result is reused at the next call. Supply
        out= for independent storage. No reassociation or general Python tracing.
        """
        self.last_selection = None
        start = perf_counter_ns()
        target = self.device if device is None else device
        require(target in ("cpu", "cuda", "auto"), "unknown device")
        require(not self.realtime and self.deadline_us is None, "use fixed plans for deadlines")
        require(type(expected_calls) is int and 0 < expected_calls <= sys.maxsize, "invalid expected_calls")
        order = _operands(fn, len(examples))
        require(type(constants) in (tuple, list) and
                all(type(i) is int and 0 <= i < len(examples) for i in constants)
                and len(set(constants)) == len(constants), "invalid constant indices")
        changing = tuple(i for i in range(len(examples)) if i not in constants)
        require(changing, "at least one input must change")
        for a in examples:
            if type(a) is not np.ndarray or a.dtype not in (np.float32, np.float64):
                raise TypeError("expected native float32 or float64 arrays")
            require(a.ndim == 2 and min(a.shape) > 0, "expected nonempty 2-D matrices")
            _matrix(a, a.shape, examples[0].dtype)
        require(all(examples[i].shape[1] == examples[j].shape[0] for i, j in zip(order, order[1:])),
                "incompatible product dimensions")
        if self.pool is None and self._arena is None:
            self._enable_arena()
        if target == "auto":
            plan = _choose(self, examples, order, changing, expected_calls, start)
        else:
            plan = _Execution(self, examples, order, changing, target, expected_calls)
        self.last_selection = plan.selection
        plan.selection["prepare_ns"] = perf_counter_ns() - start
        return plan

    def prepare_cuda_slots(self, matrices, *, slots=1, expected_calls=1, mode="auto",
                           stage_host=False):
        """Prepare a slot for each caller. Stage ordinary host data in pinned memory.

        With stage_host=True, chained and replay plans submit both transfers
        and the entire graph before the final wait. borrow() keeps the result
        resident. Use stage_host=False for existing pinned NumPy arrays.
        """
        bound = super().prepare_cuda_slots(matrices, slots=slots, expected_calls=expected_calls,
                                           mode=mode, stage_host=stage_host)
        if stage_host and self.last_selection["graph_mode"] in ("chained", "replay"):
            index = self.last_selection["input_index"]
            return tuple(_HostChain(slot, index) for slot in bound)
        return bound
