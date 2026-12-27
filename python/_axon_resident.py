"""Resident CUDA decisions stay local to one Runtime and never retain user arrays."""
import json
import os
from contextlib import contextmanager
from statistics import mean, median
from threading import Lock
from time import perf_counter_ns


def _record(rt, plan, start, calls, method, reason, cache="disabled", **details):
    rt.last_selection = dict(policy=rt.policy, method=method, reason=reason, cache=cache,
                             device="cuda", cuda_ordinal=rt._ordinal, provider="cublas",
                             kernel="cublas", expected_calls=calls, deadline_us=None,
                             prepare_ns=perf_counter_ns() - start, **details)
    return plan


def product(rt, a, b, out, expected_calls):
    start = perf_counter_ns()
    ctx = rt.cuda
    bind = perf_counter_ns()
    if rt._gpu_profile or rt._gpu_directory:
        from _axon_gpu import lt_signature, select, workspace_exhausted
        op = "gemv" if b.shape[1] == 1 else "gemm"
        flags, expected = select(rt, ctx, op, a, b.shape[1], expected_calls)
        if flags:
            try:
                plan = ctx.prepare_matmul(a, b, out=out, _flags=flags)
            except (MemoryError, RuntimeError) as error:
                if not workspace_exhausted(error):
                    raise
                plan = ctx.prepare_matmul(a, b, out=out)
                return _record(rt, plan, start, expected_calls, "resident", "workspace_fallback",
                               context_ns=bind - start, binding_ns=perf_counter_ns() - bind)
            if op == "gemm":
                info = json.loads(plan.diagnostics())["gemm"]
                if (info["backend"] != "cublaslt" or
                        (info["algorithm"], info["workspace_bytes"]) != expected[:2] or
                        len(expected) == 5 and lt_signature(info) != expected[4]):
                    # No computation has started. Release its workspace before rebinding.
                    del plan
                    plan = ctx.prepare_matmul(a, b, out=out)
                    return _record(rt, plan, start, expected_calls, "resident", "algorithm_changed",
                                   context_ns=bind - start, binding_ns=perf_counter_ns() - bind)
            _record(rt, plan, start, expected_calls, "resident", "gpu_profile",
                    context_ns=bind - start, binding_ns=perf_counter_ns() - bind)
            rt.last_selection.update(kernel="cublaslt" if op == "gemm" else "cublas",
                                     algorithm=expected[0] if op == "gemm" else -1, l2_requested=op == "gemv")
            return plan
    plan = ctx.prepare_matmul(a, b, out=out)
    return _record(rt, plan, start, expected_calls, "resident", "resident_inputs",
                   context_ns=bind - start, binding_ns=perf_counter_ns() - bind)


def linear(rt, x, weight, bias, out, calls, replay, fuse_bias):
    import axon
    import sys
    rt.last_selection = None
    start = perf_counter_ns()
    if rt.realtime or rt.deadline_us is not None:
        raise ValueError("resident linear plans do not support real-time deadlines")
    if type(calls) is not int or not 0 < calls <= sys.maxsize:
        raise ValueError("invalid expected_calls")
    if type(replay) is not bool or type(fuse_bias) is not bool or (fuse_bias and bias is None):
        raise ValueError("expected boolean replay and fuse_bias, and a bias when fusion is requested")
    if not all(isinstance(a, axon.DeviceArray) for a in (x, weight)) or any(
            a is not None and not isinstance(a, axon.DeviceArray) for a in (bias, out)):
        raise TypeError("expected resident AXON arrays")
    # Linear has its own layout and numerical contract. Never consume
    # ordinary GEMM rules, even if all three dimensions are equal.
    plan = rt.cuda._prepare_linear(x, weight, bias, out=out, replay=replay,
                                   _flags=256 | (512 if fuse_bias else 0))
    info = json.loads(plan.diagnostics())
    fused = info["fused_biases"] == 1
    reason = "bias_fallback" if fuse_bias and not fused else "resident_inputs"
    _record(rt, plan, start, calls, "resident", reason)
    kernel = "cublaslt_bias" if fused else "matmul_t" if bias is None else "matmul_t_add_bias"
    rt.last_selection.update(provider="cublaslt" if fused else "cublas", kernel=kernel,
                             fused_bias=fused, removed_transposes=info["removed_transposes"])
    return plan


def row(rt, op, a, mask, values, out, scale, calls):
    import axon
    import math
    import sys
    from _axon_gpu import kernel_name, select
    rt.last_selection = None
    start = perf_counter_ns()
    if rt.realtime or rt.deadline_us is not None:
        raise ValueError("resident row operators do not support real-time deadlines")
    if type(calls) is not int or not 0 < calls <= sys.maxsize or not math.isfinite(scale):
        raise ValueError("invalid expected_calls or scale")
    args = (a, mask, values) if op == "masked_pool" else (a,)
    if not all(isinstance(x, axon.DeviceArray) for x in args):
        raise TypeError("expected resident AXON arrays")
    ctx = rt.cuda
    width = values.shape[1] if op == "masked_pool" else a.shape[0]
    flags = select(rt, ctx, op, a, width, calls)[0] if scale == 1 else 0
    plan = ctx._prepare_row(op, a, mask, values, out=out, scale=scale, _flags=flags)
    kernel = json.loads(plan.diagnostics())["operator_kernels"][0]
    reason = ("gpu_profile" if kernel == kernel_name(op, flags) else "workspace_fallback") if flags else "resident_inputs"
    _record(rt, plan, start, calls, "resident", reason)
    rt.last_selection.update(kernel=kernel, provider="axon_cuda")
    return plan


def _decision(chained, replay, second_call, calls, policy):
    # The first call is chained. The second stable binding pays for capture.
    # Require both a margin and consistent paired wins after amortization.
    score = mean if policy == "throughput" else median
    control = [t * calls for t in chained]
    candidate = [x + second_call + y * (calls - 2) for x, y in zip(chained, replay)]
    a, b = score(control), score(candidate)
    wins = sum(y < x for x, y in zip(control, candidate))
    mode = "replay" if b <= a * .95 and wins * 3 >= len(control) * 2 else "chained"
    return dict(graph_mode=mode, paired_wins=wins, sample_pairs=len(control),
                replay_second_call_ns=second_call, chained_projected_ns=a, replay_projected_ns=b)


class _BudgetExpired(Exception):
    pass


def _measure(rt, ctx, examples, shape, calls, stop, stats):
    def check(stage):
        now = perf_counter_ns()
        if now >= stop:
            raise _BudgetExpired(stage)
        return now

    def prepare(stage, op, *args, **kwargs):
        begin = check(stage)
        try:
            result = op(*args, **kwargs)
        finally:
            end = perf_counter_ns()
            stats[stage + "_ns"] += end - begin
        if end >= stop:
            raise _BudgetExpired(stage)
        return result

    # Match repeated bindings, not just shapes. Never read an original input
    # (it may still be unwritten), and never bind the caller's output here.
    scratch = {}
    for x in examples:
        if id(x) not in scratch:
            scratch[id(x)] = prepare("scratch", ctx._zeros, x.shape, x.dtype)
    private = tuple(scratch[id(x)] for x in examples)
    dest = prepare("scratch", ctx.empty, shape, examples[0].dtype)

    def sample(mode, count):
        graph = prepare("trial_graph", ctx.graph, private, out=dest, _mode=mode)

        def run(stage="trial_run"):
            begin = check(stage)
            graph.execute()  # synchronous for both modes
            end = perf_counter_ns()
            stats["trial_calls"] += 1
            stats[stage + "_ns"] += end - begin
            if end >= stop:
                raise _BudgetExpired(stage)
            return end - begin

        run("trial_first")
        second = run("trial_capture" if mode == "replay" else "trial_run")
        run()  # exclude the first post-capture execution too
        samples = [run() for _ in range(count)]
        if mode == "replay":
            diag = json.loads(graph.diagnostics())
            if diag["capture_failures"] or diag["captures"] != 1 or diag["replay_calls"] != count + 2:
                return None, second
        return samples, second

    # Blocked AB/BA pairs. Release each graph (including cuBLAS workspaces)
    # before preparing the next, so there is only ever one full live graph.
    rounds = rt._rounds
    split = rounds // 2
    first, _ = sample("chained", split)
    replay, second = sample("replay", rounds)
    if replay is None:
        return None
    last, _ = sample("chained", rounds - split)
    check("selection")
    return _decision(first + last, replay, second, calls, rt.policy)


def _key(rt, inputs, calls):
    aliases = {}
    layout = tuple((x.shape, x.dtype.str, aliases.setdefault(id(x), len(aliases))) for x in inputs)
    return rt._ordinal, rt.policy, calls, layout, frozenset(os.sched_getaffinity(0))


def chain(rt, inputs, out, expected_calls):
    start = perf_counter_ns()
    ctx = rt.cuda
    ready = perf_counter_ns()
    micros, budget = rt._budgets
    stop = start + (micros or 50000) * 1000
    # Per-prepare costs must never leak into the cached selection. Trial
    # counters (including scratch) are components of calibration_ns.
    stats = dict(context_ns=ready - start, validation_ns=0, validation_release_ns=0, binding_ns=0,
                 scratch_ns=0, trial_graph_ns=0, trial_first_ns=0, trial_capture_ns=0,
                 trial_run_ns=0, trial_calls=0, budget_stage=None)
    cache = "disabled"
    details = dict(graph_mode="chained")
    plan = None
    elapsed = 0
    if not rt._panel_enabled:
        reason = "profile_off"
    elif rt.policy == "latency":
        reason = "latency"
    elif expected_calls < (20 if rt._calibrate else 1000):
        reason = "short_run"
    elif (key := _key(rt, inputs, expected_calls)) in rt._resident_cache:
        details = rt._resident_cache[key]
        rt._resident_cache.move_to_end(key)
        reason, cache = "cached", "hit"
    elif rt._only:
        reason = "cache_only"
    else:
        cache = "miss" if rt._cache_size else "disabled"
        defer = rt._defer_cuda_retry and not rt._calibrate and rt._cache_size > 0
        retry_key = key, out is None
        # Validate context ownership, layout and aliasing before spending
        # anything on calibration or consuming a one-shot deferral. This
        # graph is also the final binding whenever we skip the trials.
        before = perf_counter_ns()
        plan = ctx.graph(inputs, out=out, _mode="chained")
        stats["validation_ns"] = perf_counter_ns() - before
        out = plan.out
        arrays = {id(x): x for x in (*inputs, out)}
        scratch = sum(x.shape[0] * x.shape[1] * x.dtype.itemsize for x in arrays.values())
        if scratch > budget:
            reason = "memory_budget"
        elif defer and rt._resident_deferred.pop(retry_key, False):
            reason = "retry_deferred"
        elif perf_counter_ns() >= stop:
            reason = "time_budget"
            stats["budget_stage"] = "context" if ready >= stop else "validation"
        else:
            before = perf_counter_ns()
            plan = None
            released = perf_counter_ns()
            stats["validation_release_ns"] = released - before
            try:
                if released >= stop:
                    raise _BudgetExpired("validation_release")
                measured = _measure(rt, ctx, inputs, out.shape, expected_calls, stop, stats)
            except _BudgetExpired as exc:
                reason = "time_budget"
                stats["budget_stage"] = exc.args[0]
            except MemoryError:
                reason = "memory_budget"
            else:
                if perf_counter_ns() >= stop:
                    reason = "time_budget"
                    stats["budget_stage"] = "selection"
                elif measured is None:
                    reason = "capture_unavailable"
                else:
                    details = measured
                    reason = "measured"
                    if rt._cache_size:
                        rt._resident_cache[key] = details
                        rt._resident_cache.move_to_end(key)
                        if defer:
                            # The resulting choice works with either output
                            # allocation strategy, even after LRU eviction.
                            for allocate in (True, False):
                                rt._resident_deferred.pop((key, allocate), None)
                        if len(rt._resident_cache) > rt._cache_size:
                            rt._resident_cache.popitem(last=False)
            elapsed = perf_counter_ns() - before
        if defer and reason == "time_budget":
            rt._resident_deferred[retry_key] = True
            if len(rt._resident_deferred) > rt._cache_size:
                rt._resident_deferred.popitem(last=False)
    if plan is None:
        before = perf_counter_ns()
        plan = ctx.graph(inputs, out=out, _mode=details["graph_mode"])
        stats["binding_ns"] = perf_counter_ns() - before
    return _record(rt, plan, start, expected_calls, "resident_graph", reason, cache,
                   calibration_ns=elapsed, **stats, **details)


class _CudaSlot:
    """One changing input, one native plan and an exclusively borrowed output."""
    __slots__ = ("_input", "_plan", "_busy", "_stage")

    def __init__(self, dynamic, plan, stage):
        self._input = dynamic
        self._plan = plan
        self._busy = Lock()
        self._stage = stage

    @staticmethod
    def _check_host(array, template, *, writable=False):
        # NumPy assignment alone permits broadcasting, casts and strided views.
        # Enforce the same matrix contract as DeviceArray.copy_from/to_host.
        import numpy as np
        if type(array) is not np.ndarray:
            raise TypeError("expected a plain NumPy array")
        if (array.shape != template.shape or array.dtype != template.dtype or
                not array.flags.c_contiguous or not array.flags.aligned or
                (writable and not array.flags.writeable)):
            raise ValueError("invalid CUDA slot host matrix")

    @contextmanager
    def borrow(self, array):
        """Yield a synchronous device result valid until the next use of this slot."""
        # Copies and native execution release the GIL. Keep the lease across
        # all three operations, including any synchronous downstream consumer.
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("CUDA slot is already in use")
        try:
            if self._stage is not None:
                staging = self._stage[0]
                self._check_host(array, staging)
                staging[...] = array
                array = staging
            self._input.copy_from(array)
            yield self._plan.execute()
        finally:
            self._busy.release()

    def execute(self, array, out=None):
        """Return an independent host result or write into the supplied NumPy matrix."""
        if self._stage is not None and out is not None:
            self._check_host(out, self._stage[1], writable=True)
        with self.borrow(array) as result:
            if self._stage is None:
                return result.to_host(out=out)
            staged = result.to_host(out=self._stage[1])
            if out is None:
                return staged.copy()
            out[...] = staged
            return out

    def diagnostics(self):
        return self._plan.diagnostics()


def bind_slots(rt, operands, index, count, calls, mode, stage_host):
    # Every slot has identical binding topology. Calibrate only the first
    # slot and share its decision, never its scratch, input or output.
    start = perf_counter_ns()
    ctx = rt.cuda
    template = operands[index]
    inputs = list(operands)
    slots = []
    selection = None
    for _ in range(count):
        dynamic = inputs[index] = ctx.empty(template.shape, template.dtype)
        if mode == "auto":
            plan = chain(rt, inputs, None, calls)
            selection = rt.last_selection
            rt.last_selection = None  # publish only after every binding succeeded
            mode = selection["graph_mode"]
        else:
            plan = ctx.graph(inputs, _mode=mode)
        stage = None
        if stage_host:
            stage = (ctx.pinned(template.shape, template.dtype), ctx.pinned(plan.out.shape, template.dtype))
        slots.append(_CudaSlot(dynamic, plan, stage))
    return _record(rt, tuple(slots), start, calls, "resident_slots",
                   selection["reason"] if selection else "explicit",
                   selection["cache"] if selection else "disabled",
                   graph_mode=mode, slots=count, input_index=index, first_binding=selection,
                   staging_bytes_per_slot=sum(x.nbytes for x in stage) if stage_host else 0,
                   calibration_ns=selection["calibration_ns"] if selection else 0)
