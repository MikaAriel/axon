"""Resident CUDA decisions stay local to one Runtime and never retain user arrays."""
import json
import os
from statistics import mean, median
from time import perf_counter_ns


def _record(rt, plan, start, calls, method, reason, cache="disabled", **details):
    rt.last_selection = dict(policy=rt.policy, method=method, reason=reason, cache=cache,
                             device="cuda", cuda_ordinal=rt._ordinal, provider="cublas",
                             kernel="cublas", expected_calls=calls, deadline_us=None,
                             prepare_ns=perf_counter_ns() - start, **details)
    return plan


def product(rt, a, b, out, expected_calls):
    start = perf_counter_ns()
    plan = rt.cuda.prepare_matmul(a, b, out=out)
    return _record(rt, plan, start, expected_calls, "resident", "resident_inputs")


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


def _measure(rt, ctx, examples, shape, calls, stop):
    def check():
        if perf_counter_ns() >= stop:
            raise _BudgetExpired

    # Match repeated bindings, not just shapes. Never read an original input
    # (it may still be unwritten), and never bind the caller's output here.
    scratch = {}
    for x in examples:
        if id(x) not in scratch:
            check()
            scratch[id(x)] = ctx._zeros(x.shape, x.dtype)
    private = tuple(scratch[id(x)] for x in examples)
    check()
    dest = ctx.empty(shape, examples[0].dtype)

    def sample(mode, count):
        check()
        graph = ctx.graph(private, out=dest, _mode=mode)

        def run():
            check()
            begin = perf_counter_ns()
            graph.execute()  # synchronous for both modes
            return perf_counter_ns() - begin

        run()
        second = run()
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
    check()
    return _decision(first + last, replay, second, calls, rt.policy)


def _key(rt, inputs, calls):
    aliases = {}
    layout = tuple((x.shape, x.dtype.str, aliases.setdefault(id(x), len(aliases))) for x in inputs)
    return rt._ordinal, rt.policy, calls, layout, frozenset(os.sched_getaffinity(0))


def chain(rt, inputs, out, expected_calls):
    start = perf_counter_ns()
    ctx = rt.cuda
    micros, budget = rt._budgets
    stop = start + (micros or 50000) * 1000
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
        # Validate context ownership, layout and aliasing before spending
        # anything on calibration. Reuse the requested result allocation.
        plan = ctx.graph(inputs, out=out, _mode="chained")
        out = plan.out
        arrays = {id(x): x for x in (*inputs, out)}
        scratch = sum(x.shape[0] * x.shape[1] * x.dtype.itemsize for x in arrays.values())
        if scratch > budget:
            reason = "memory_budget"
        elif perf_counter_ns() >= stop:
            reason = "time_budget"
        else:
            before = perf_counter_ns()
            plan = None
            try:
                measured = _measure(rt, ctx, inputs, out.shape, expected_calls, stop)
            except _BudgetExpired:
                reason = "time_budget"
            except MemoryError:
                reason = "memory_budget"
            else:
                if perf_counter_ns() >= stop:
                    reason = "time_budget"
                elif measured is None:
                    reason = "capture_unavailable"
                else:
                    details = measured
                    reason = "measured"
                    if rt._cache_size:
                        rt._resident_cache[key] = details
                        rt._resident_cache.move_to_end(key)
                        if len(rt._resident_cache) > rt._cache_size:
                            rt._resident_cache.popitem(last=False)
            elapsed = perf_counter_ns() - before
    if plan is None:
        plan = ctx.graph(inputs, out=out, _mode=details["graph_mode"])
    return _record(rt, plan, start, expected_calls, "resident_graph", reason, cache,
                   calibration_ns=elapsed, **details)
