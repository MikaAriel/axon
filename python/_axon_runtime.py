"""Public preparation and host execution APIs over the shared runtime policy."""
from contextlib import contextmanager
from copy import copy
from statistics import median
from threading import Lock
from time import perf_counter_ns
from types import FunctionType
import os
import sys
import weakref

import numpy as np
from _axon_policy import Runtime as _Policy, require
from _axon_resident import _CudaSlot


def _operands(rt, code, count):
    """Only the immutable operand order belongs to a code object, never its bindings."""
    message = "expected a function containing only left-associated @ operations"
    require(code.co_argcount == count and not code.co_kwonlyargcount and not code.co_flags & 12,
            "provide one example per positional parameter")
    if not rt._cache_size:
        return _decode_operands(code, count, message), "disabled"

    # Weak identity avoids retaining function globals, defaults or code constants.
    # Checking the referent also handles id reuse and function.__code__ replacement.
    cache, key = rt._expression_cache, id(code)
    with rt._expression_lock:
        entry = cache.get(key)
        if entry is not None and entry[0]() is code:
            cache.move_to_end(key)
            return entry[1], "hit"
    order = _decode_operands(code, count, message)
    with rt._expression_lock:
        cache[key] = weakref.ref(code), order
        if len(cache) > rt._cache_size:
            cache.popitem(last=False)
    return order, "miss"


def _decode_operands(code, count, message):
    """Read the straight-line @ expression without executing arbitrary Python."""
    import dis

    names = code.co_varnames[:count]
    order = []
    pending = 0
    for op in dis.get_instructions(code):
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
            return tuple(order)
        else:
            raise ValueError(message)
    raise ValueError(message)


def _changing_arguments(constants, names):
    """Resolve names against formal parameters, independently of product order."""
    if type(constants) in (int, str):
        constants = (constants,)
    require(type(constants) in (tuple, list), "expected constant parameter names or indices")
    fixed = set()
    for key in constants:
        if type(key) is str:
            require(key in names, f"unknown constant parameter {key!r}")
            key = names.index(key)
        require(type(key) is int and 0 <= key < len(names), "invalid constant index")
        require(key not in fixed, "duplicate constant parameter")
        fixed.add(key)
    changing = tuple(i for i in range(len(names)) if i not in fixed)
    require(changing, "at least one input must change")
    return changing


def _matrix(a, shape, dtype, output=False):
    if type(a) is not np.ndarray or a.dtype != dtype:
        raise TypeError("expected a plain NumPy array with the prepared dtype")
    require(a.shape == shape and a.flags.c_contiguous and a.flags.aligned and
            (not output or a.flags.writeable), "incompatible matrix shape, layout or access")


def _tile_graph(host, operands, dest, calls, width):
    """Bind one pair and reuse it even for the last window."""
    import axon

    x, w, v = operands
    minimum = 8 if w.shape[1] == 1 or v.shape[1] == 1 else 4
    require(width >= min(len(x), minimum), "tile_rows too small for the CPU kernel")
    scratch = host._allocate((width, w.shape[1]), x.dtype)
    return axon.graph([host.prepare_matmul(x[:width], w, scratch, expected_calls=calls),
                       host.prepare_matmul(scratch, v, dest[:width], expected_calls=calls)])


def _Execution(rt, arrays, order, changing, device, calls, tile_rows=None):
    start = perf_counter_ns()
    if device == "cuda":
        return _CudaExecution(rt, arrays, order, changing, device, calls, start)
    import axon

    # Keep the original plan selection, constant snapshots and pool leases.
    # Mutable slots also serve as bounded scratch if an output aliases an input.
    host = copy(rt)
    host.device = "cpu"
    # A fixed product receipt cannot be applied to a rebinding expression or tile.
    host._adaptive = None
    shape = arrays[order[0]].shape[0], arrays[order[-1]].shape[1]
    dest = host._allocate(shape, arrays[0].dtype)
    data = []
    for i, a in enumerate(arrays):
        if i in changing or i == order[0]:
            buf = host._allocate(a.shape, a.dtype)
            buf[...] = a
        else:
            buf = host.constant(a)
        data.append(buf)
    operands = [data[i] for i in order]
    if tile_rows is None:
        graph = host.prepare_chain(operands, out=dest, expected_calls=calls)
    else:
        graph = _tile_graph(host, operands, dest, calls, tile_rows)
    selection = dict(device=device, method="expression", binding=host.last_selection,
                     expected_calls=calls, arguments=changing, reason="explicit",
                     extra_uploads=0, direct_cpu=True)
    variables = tuple(data[i] for i in changing)
    if len(order) == 3:
        selection["intermediate_bytes"] = (tile_rows or shape[0]) * operands[1].shape[1] * dest.itemsize
    if tile_rows is None:
        plan = axon._bind_expression(graph, variables, selection)
    else:
        selection.update(tile_rows=tile_rows, tail_rows=shape[0] % tile_rows)
        plan = axon._bind_expression(graph, variables, selection, operands[0], dest)
    selection["binding_ns"] = perf_counter_ns() - start
    return plan


class _CudaExecution:
    """One reusable output per plan. Supply out= to retain multiple results."""
    def __init__(self, rt, arrays, order, changing, device, calls, start):
        self._lock = Lock()
        self._specs = [(arrays[i].shape, arrays[i].dtype) for i in changing]
        self._shape = (arrays[order[0]].shape[0], arrays[order[-1]].shape[1])
        self._dtype = dtype = arrays[0].dtype
        self._dest = rt._allocate(self._shape, dtype)
        self._uploads = []
        ctx = rt.cuda
        # Allocate per formal argument, even if two examples happen to
        # refer to the same NumPy storage. One upload joins the graph.
        main = min(changing, key=order.count)
        self._main = changing.index(main)
        data = {}
        for i, a in enumerate(arrays):
            if i == main:
                data[i] = a
            elif i in changing:
                data[i] = ctx.empty(a.shape, dtype)
                self._uploads.append((changing.index(i), ctx.pinned(a.shape, dtype), data[i]))
            else:
                data[i] = ctx.upload(a)
        if order.count(main) > 1:
            self._plan = _repeated_slot(rt, data, order, main, calls)
        else:
            chain = [data[i] for i in order]
            self._plan, = rt.prepare_cuda_slots(chain, expected_calls=calls, stage_host=True)
        binding = rt.last_selection
        self.selection = dict(device=device, method="expression", binding=binding,
                              expected_calls=calls, arguments=changing, reason="explicit",
                              extra_uploads=len(self._uploads),
                              binding_ns=perf_counter_ns() - start)
        upload = sum(arrays[i].nbytes for i in changing)
        self.selection.update(upload_bytes_per_call=upload, download_bytes_per_call=self._dest.nbytes)
        if binding.get("transfer") not in ("tile_in", "tile_private"):
            self.selection.update(staging_bytes_per_call=upload + self._dest.nbytes,
                                  waits_per_call=1 + len(self._uploads))

    def __call__(self, *args, out=None):
        if (not self._uploads and len(args) == 1 and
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
                device.copy_from(stage)
            return self._plan.execute(args[self._main], out=dest)
        finally:
            self._lock.release()


def _probe_pairs(plans, outputs, args, stop, probe, *, reverse=False):
    """Time host-visible results. Check each pair outside its sample, inside the budget."""
    timings = [[], []]
    reference, candidate = (out.reshape(-1) for out in outputs)
    # Match the native ArrayContext calibration tolerance. Chunk the comparison
    # to avoid allocating full-size temporary arrays for large outputs.
    eps = 2e-4 if reference.dtype == np.float32 else 1e-10
    for j in range(4):
        first = (j + reverse) % 2
        for k in (first, 1 - first):
            outputs[k].fill(np.nan)  # a skipped or partial write must fail
            before = perf_counter_ns()
            if before >= stop:
                return None
            result = plans[k](*args)
            if result is not outputs[k]:
                raise RuntimeError("expression probe returned unexpected storage")
            checksum = result.sum(dtype=np.float64)
            timings[k].append(perf_counter_ns() - before)
            if not np.isfinite(checksum):
                raise RuntimeError("non-finite expression probe result or sum")
        for offset in range(0, reference.size, 16384):
            block = slice(offset, offset + 16384)
            if not np.allclose(candidate[block], reference[block], rtol=eps, atol=eps):
                raise RuntimeError("CUDA expression probe numerical mismatch")
        probe["checked_pairs"] += 1
        if perf_counter_ns() >= stop:
            return None
    return timings


def _choose(rt, arrays, order, changing, calls, start):
    cpu = _Execution(rt, arrays, order, changing, "cpu", calls)
    micros, limit = rt._budgets
    stop = start + (micros or 50000) * 1000
    # This is a local dispatch estimate, never an independent lifecycle qualification.
    probe = dict(origin="local_cpu_cuda_probe", scope="same_plans_default_output",
                 lifecycle="unmeasured", consumer="host_fp64_sum", budget_us=micros or 50000,
                 checked_pairs=0, validation="not_run")
    cpu.selection["probe"] = probe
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
    # The slot binding is provisional until both plans have passed the checks.
    rt.last_selection = None
    plans = cpu, gpu
    outputs = cpu._dest, gpu._dest
    shape = arrays[order[0]].shape[0], arrays[order[-1]].shape[1]
    for k, dest in enumerate(outputs):
        _matrix(dest, shape, arrays[0].dtype, True)
        if any(np.shares_memory(dest, a) for a in arrays + outputs[:k]):
            raise RuntimeError("expression probe requires disjoint output storage")
    args = tuple(arrays[i] for i in changing)
    timings = _probe_pairs(plans, outputs, args, stop, probe)
    if timings is None:
        return fallback("time_budget")

    def project(samples):
        # Charge context creation or lookup exactly once per projected route.
        return [p.selection["binding_ns"] + (context_ns if i else 0)
                + t[0] + median(t[1:]) * (calls - 1)
                for i, (p, t) in enumerate(zip(plans, samples))]

    projected = project(timings)
    if projected[1] <= .95 * projected[0]:
        # Confirm a proposed GPU win in reverse order with a fresh, private
        # first argument. Never modify shared or read-only caller storage.
        probe["validation"] = "incomplete"
        try:
            changed = rt._allocate(args[0].shape, args[0].dtype, optional=True)
        except (MemoryError, BlockingIOError):
            return fallback("memory_budget")
        if any(np.shares_memory(changed, a) for a in arrays + outputs):
            raise RuntimeError("expression probe requires private validation input")
        np.negative(args[0], out=changed)
        fresh = _probe_pairs(plans, outputs, (changed, *args[1:]), stop, probe, reverse=True)
        if fresh is None:
            return fallback("time_budget")
        # Require the slower CUDA estimate to beat the faster CPU estimate.
        checked = project(fresh)
        projected = [min(projected[0], checked[0]), max(projected[1], checked[1])]
        probe.update(validation="negated_first_argument", validation_samples_ns=fresh,
                     projection="min_cpu_max_cuda")
    winner = gpu if projected[1] <= .95 * projected[0] else cpu
    winner.selection.update(reason="measured", cpu_projected_ns=projected[0],
                            cuda_projected_ns=projected[1], cuda_context_ns=context_ns,
                            samples_ns=timings, probe=probe)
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


def _repeated_slot(rt, data, order, main, calls):
    """Share one private input across every use of a repeated argument."""
    from _axon_resident import _record, chain
    start = perf_counter_ns()
    ctx, template = rt.cuda, data[main]
    data[main] = ctx._expression_input(template.shape, template.dtype)
    plan = chain(rt, [data[i] for i in order], None, calls)
    selection, rt.last_selection = rt.last_selection, None
    stage = ctx.pinned(template.shape, template.dtype), ctx.pinned(plan.out.shape, template.dtype)
    index = order.index(main)
    slot = _HostChain(_CudaSlot(data[main], plan, stage), index)
    return _record(rt, slot, start, calls, "resident_slots", selection["reason"], selection["cache"],
                   graph_mode=selection["graph_mode"], slots=1, input_index=index,
                   first_binding=selection, staging_bytes_per_slot=sum(x.nbytes for x in stage),
                   calibration_ns=selection["calibration_ns"])


class _DirectSlot(_CudaSlot):
    """Try a single-fence exchange only for compatible AXON pinned endpoints."""
    __slots__ = ("_index", "_failed")

    def __init__(self, slot, index):
        super().__init__(slot._input, slot._plan, None)
        self._index = index
        self._failed = False

    def execute(self, array, out=None):
        if out is None:
            return super().execute(array)
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("CUDA slot is already in use")
        try:
            if self._failed:
                raise RuntimeError("discard a failed CUDA slot")
            try:
                result = self._plan._exchange(self._index, array, None, None, out)
            except RuntimeError:
                self._failed = True
                raise
            if result is not NotImplemented:
                return result
            self._input.copy_from(array)
            return self._plan.execute().to_host(out=out)
        finally:
            self._busy.release()

    @contextmanager
    def borrow(self, array):
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("CUDA slot is already in use")
        try:
            if self._failed:
                raise RuntimeError("discard a failed CUDA slot")
            self._input.copy_from(array)
            yield self._plan.execute()
        finally:
            self._busy.release()


class Runtime(_Policy):
    """Prepare CPU or GPU operations for repeated, shape-stable inputs."""

    def prepare(self, fn, *examples, constants=(), expected_calls=1, device=None, tile_rows=None):
        """Bind a plain Python function containing a left-to-right matrix product.

        Snapshot fixed arguments by name or zero-based index, for example
        constants="w", constants=("w", "v") or constants=(1, 2). Pass the
        remaining arguments in parameter order on each call. The plan reuses
        its output. Supply out= for independent storage. Only left-associated
        matrix products are supported.
        Optional tile_rows limits intermediate storage for a two-product CPU
        chain with a changing first operand and no repeated left parameter.
        """
        return self._prepare_expression(examples, expected_calls, device, tile_rows, (fn, constants))

    def prepare_product(self, example, weight, *weights, expected_calls=1, device=None, tile_rows=None):
        """Snapshot one or more weight matrices for repeated left-to-right products.

        plan = rt.prepare_product(x, w, v) computes (frame @ w) @ v on
        plan(frame). Use aligned C-contiguous 2-D NumPy arrays with one
        native float32 or float64 dtype. Each frame must match the example.
        The plan reuses its output. Use plan(frame, out=dest) to retain it.
        Use prepare() for changing weights or repeated parameters.
        """
        return self._prepare_expression((example, weight, *weights), expected_calls, device, tile_rows)

    def _prepare_expression(self, examples, expected_calls, device, tile_rows, expression=None):
        self.last_selection = None
        start = perf_counter_ns()
        target = self.device if device is None else device
        require(target in ("cpu", "cuda", "auto"), "unknown device")
        require(not self.realtime and self.deadline_us is None, "use fixed plans for deadlines")
        require(type(expected_calls) is int and 0 < expected_calls <= sys.maxsize, "invalid expected_calls")
        if expression is None:
            order = tuple(range(len(examples)))
            changing, descriptor_cache = (0,), "bypass"
        else:
            fn, constants = expression
            require(type(fn) is FunctionType, "expected a plain Python function")
            code = fn.__code__
            order, descriptor_cache = _operands(self, code, len(examples))
            changing = _changing_arguments(constants, code.co_varnames[:len(examples)])
        if tile_rows is not None:
            require(type(tile_rows) is int and 0 < tile_rows <= sys.maxsize, "invalid tile_rows")
            require(target == "cpu" and len(order) == 3 and order[0] in changing and
                    order.count(order[0]) == 1, "tile_rows needs a two-step CPU chain with a changing left input")
        for a in examples:
            if type(a) is not np.ndarray or a.dtype not in (np.float32, np.float64):
                raise TypeError("expected native float32 or float64 arrays")
            require(a.ndim == 2 and min(a.shape) > 0, "expected nonempty 2-D matrices")
            _matrix(a, a.shape, examples[0].dtype)
        require(all(examples[i].shape[1] == examples[j].shape[0] for i, j in zip(order, order[1:])),
                "incompatible product dimensions")
        if self.pool is None and self._arena is None:
            self._enable_arena(prepared_cpu=target == "cpu" and expected_calls > 1)
        if target == "auto":
            plan = _choose(self, examples, order, changing, expected_calls, start)
        else:
            if tile_rows is not None:
                tile_rows = min(tile_rows, examples[order[0]].shape[0])
            plan = _Execution(self, examples, order, changing, target, expected_calls, tile_rows)
        self.last_selection = plan.selection
        plan.selection["descriptor_cache"] = descriptor_cache
        plan.selection["prepare_ns"] = perf_counter_ns() - start
        return plan

    def prepare_cuda_slots(self, matrices, *, slots=1, expected_calls=1, mode="auto",
                           stage_host=False, transfer="auto", tile_bytes=None):
        """Prepare a slot for each caller. Stage ordinary host data in pinned memory.

        With stage_host=True, chained and replay plans submit both transfers
        and the entire graph before the final wait. borrow() keeps the result
        resident. Use stage_host=False for existing pinned NumPy arrays.
        """
        if transfer != "whole":
            from _axon_streaming import streaming_slots
            matrices = tuple(matrices)
            special = streaming_slots(self, matrices, slots, expected_calls, mode, stage_host, transfer, tile_bytes)
            if special is not None:
                return special
        elif tile_bytes is not None:
            raise ValueError("whole transfers do not take a tile size")
        bound = super().prepare_cuda_slots(matrices, slots=slots, expected_calls=expected_calls,
                                           mode=mode, stage_host=stage_host)
        if self.last_selection["graph_mode"] in ("chained", "replay"):
            index = self.last_selection["input_index"]
            wrapper = _HostChain if stage_host else _DirectSlot
            return tuple(wrapper(slot, index) for slot in bound)
        return bound
