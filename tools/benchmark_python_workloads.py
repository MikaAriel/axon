#!/usr/bin/env python3
"""Measure CPython/NumPy workloads on the installed AXON extension.

Set PYTHONPATH to the directory containing axon*.so. All arithmetic uses
pre-generated inputs. Setup, warm-up, output poisoning and correctness checks
are outside the timed windows. Each round has two passes: throughput without
per-call clocks, then nearest-rank latency samples from individual synchronous
calls (including Python dispatch, clock overhead and GIL reacquisition).
Percentiles describe calls, never the averages of rounds or component products.

The thread test uses independent plans and outputs. CPU % is the sum of
measured caller-thread CPU times divided by elapsed wall time (100% = one
logical CPU). This does not measure GIL wait time, include CPU in hidden
library threads, or guarantee physical core isolation. --cpu limits ALL
workers to one logical CPU. BLAS thread counts are requested before imports.

Pool statistics count payload blocks. Linux process RSS snapshots include
the interpreter, allocator caches and shared pages. They cannot attribute
memory to a particular operation. np.empty leaves data uninitialized;
np.zeros may defer page writes. AXON zeroes each lease. Array headers are
allocated on acquisition, not on reuse. --quick only checks functionality.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import threading
from time import perf_counter_ns, thread_time_ns


SCHEMA = "axon.python-workloads.v1"
THREADS = (1, 2, 4)
BATCH = 4
SLOTS = 4
BLOCK = 1024 * 1024
ALLOC = ("numpy_empty", "numpy_zeros", "pool_lease", "pool_reuse_zero")
PRODUCTS = ("numpy_matmul", "direct_new", "direct_lease", "direct_reuse",
            "prepared_view", "prepared_copy")
BATCHES = tuple(f"{kind}_{path}" for kind in ("shared", "independent")
                for path in ("numpy", "direct", "prepared", "loop", "graph"))
FILL = ("strided_fill", "copied_fill")
SCALING = {f"thread_{n}": n for n in THREADS}
PATHS = set(ALLOC + PRODUCTS + BATCHES + FILL) | SCALING.keys()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_environment(doc):
    def digest(value):
        return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)

    require(digest(doc["conditions"]["extension_sha256"]) and digest(doc["benchmark_sha256"]),
            "invalid extension or benchmark identity")
    require(doc["boot_token"] is None or digest(doc["boot_token"]), "invalid boot token")
    require(type(doc["quick"]) is bool and type(doc["seed"]) is int and doc["seed"] >= 0,
            "invalid settings")


def rss():
    status = Path("/proc/self/status").read_text().splitlines()
    values = {row.split(":")[0]: int(row.split()[1])*1024 for row in status
              if row.startswith(("VmRSS:", "VmHWM:"))}
    return dict(rss_bytes=values["VmRSS"], peak_rss_bytes=values["VmHWM"])


def percentiles(samples):
    values = sorted(samples)
    return dict(samples=samples, p50=values[(len(values)*50-1)//100], p95=values[(len(values)*95-1)//100],
                p99=values[(len(values)*99-1)//100], max=values[-1])


def timed(call, iterations, latency, gate):
    samples = [0] * iterations if latency else []
    if gate:
        gate.wait(timeout=30)
    start = perf_counter_ns()
    cpu = thread_time_ns()
    if latency:
        for i in range(iterations):
            tick = perf_counter_ns()
            call()
            samples[i] = perf_counter_ns() - tick
    else:
        for _ in range(iterations):
            call()
    used = thread_time_ns() - cpu
    return start, perf_counter_ns(), used, samples


def measure(doc, cases, check, reset=None, workers=None):
    """Measure matched paths in shuffled order. Check every path after each pass."""
    rounds, iterations = doc["rounds"], doc["iterations"]
    names = list(cases)
    rng = random.Random(doc["seed"])
    durations = {name: [] for name in names}
    observations = {name: [] for name in names}
    for name in names:
        for call in cases[name]:
            call()
        check(name)
    for _ in range(rounds):
        rng.shuffle(names)
        for name in names:
            calls = cases[name]
            for latency in (False, True):
                if reset:
                    reset(name)
                if workers is None:
                    runs = [timed(calls[0], iterations, latency, None)]
                else:
                    gate = threading.Barrier(len(calls))
                    futures = [workers.submit(timed, f, iterations, latency, gate) for f in calls]
                    runs = [f.result() for f in futures]
                check(name)
                if latency:
                    for run in runs:
                        observations[name].extend(run[3])
                else:
                    elapsed = max(r[1] for r in runs) - min(r[0] for r in runs)
                    durations[name].append([elapsed, sum(r[2] for r in runs)])
    for name, samples in observations.items():
        elapsed, cpu = map(sum, zip(*durations[name]))
        count = iterations * rounds * len(cases[name])
        products = BATCH if name in BATCHES else 0 if name in ALLOC + FILL else 1
        doc["results"][name] = dict(
            workers=len(cases[name]), calls=count, products_per_call=products,
            elapsed_ns=elapsed, cpu_ns=cpu, cpu_percent=100*cpu/elapsed,
            throughput_calls_s=count*1e9/elapsed, latency_ns=percentiles(samples),
            latency_samples=len(samples), round_wall_cpu_ns=durations[name])


def allocation(doc, np, axon):
    shape = (BLOCK // 4,)
    memory = doc["memory"]
    memory["before_pool"] = rss()
    pool = axon.BufferPool(BLOCK, SLOTS)
    held = [pool.empty(shape) for _ in range(SLOTS)]
    for i in range(SLOTS):
        held[i].fill(i+1)
    try:
        pool.empty(1)
    except BlockingIOError:
        pass
    else:
        raise ValueError("fixed pool failed to report exhaustion")
    doc["pool"] = dict(exhaustion="BlockingIOError", exhausted=pool.stats())
    memory["all_slots_touched"] = rss()
    for i in range(SLOTS):
        require(held[i].min() == held[i].max() == i+1, "overlapping or corrupted pool blocks")
    del held
    memory["after_release"] = rss()
    doc["pool"]["released"] = pool.stats()
    retained = pool.empty(shape)
    cases = dict(numpy_empty=(lambda: np.empty(shape, dtype=np.float32),),
                 numpy_zeros=(lambda: np.zeros(shape, dtype=np.float32),),
                 pool_lease=(lambda: pool.empty(shape),),
                 pool_reuse_zero=(lambda: retained.fill(0),))

    def check(name):
        # Temporary arrays are released within the timed call. Check a fresh
        # specimen outside the interval so the timing never holds two leases.
        array = retained if name == "pool_reuse_zero" else cases[name][0]()
        require(array.nbytes == BLOCK and array.dtype == np.float32, "bad allocation")
        if name != "numpy_empty":
            np.testing.assert_array_equal(array, 0)

    measure(doc, cases, check, reset=lambda _: retained.fill(1))
    del retained
    doc["pool"]["final"] = pool.stats()


def matrices(doc, np, axon, rand):
    a, b = rand((256, 8)), rand((8, 16))
    ref = np.einsum("ik,kj->ij", a, b, dtype=np.float64)
    pool = axon.BufferPool(ref.size*4, 2)
    out = pool.empty(ref.shape)
    staging = np.empty_like(a)
    view = axon.prepare_matmul(a, b, out=out)
    copy = axon.prepare_matmul(staging, b, out=out)

    def copied():
        np.copyto(staging, a)
        return copy.execute()

    cases = dict(numpy_matmul=(lambda: np.matmul(a, b, out=out),),
                 direct_new=(lambda: axon.matmul(a, b),),
                 direct_lease=(lambda: axon.matmul(a, b, out=pool.empty(out.shape)),),
                 direct_reuse=(lambda: axon.matmul(a, b, out=out),),
                 prepared_view=(view.execute,), prepared_copy=(copied,))

    def reset(_):
        staging.fill(np.nan)
        out.fill(np.nan)

    def check(name):
        actual = cases[name][0]() if name in ("direct_new", "direct_lease") else out
        np.testing.assert_array_equal(actual, ref, err_msg=name)

    doc["product"] = dict(shape=[256, 8, 16], provider=view.provider, kernel=view.kernel,
                          explicit_copy_bytes=a.nbytes, output_bytes=out.nbytes)
    measure(doc, cases, check, reset)
    doc["product"]["pool"] = pool.stats()


def batches(doc, np, axon, rand, shared):
    kind = "shared" if shared else "independent"
    stack = rand((BATCH, 64, 16))
    rhs = rand((16, 8) if shared else (BATCH, 16, 8))
    ref = np.einsum("bik,kj->bij" if shared else "bik,bkj->bij", stack, rhs, dtype=np.float64)
    out = np.empty(ref.shape, dtype=np.float32)
    plan = axon.prepare_matmul(stack, rhs, out=out)
    plans = [axon.prepare_matmul(stack[i], rhs if shared else rhs[i], out=out[i])
             for i in range(BATCH)]
    graph = axon.graph(plans)

    def loop():
        for p in plans:
            p.execute()

    cases = {"numpy": lambda: np.matmul(stack, rhs, out=out),
             "direct": lambda: axon.matmul(stack, rhs, out=out),
             "prepared": plan.execute, "loop": loop, "graph": graph.execute}
    doc[kind] = dict(left=list(stack.shape), right=list(rhs.shape),
                     kernel=plan.kernel, graph_kernels=[p.kernel for p in plans])
    measure(doc, {f"{kind}_{key}": (fn,) for key, fn in cases.items()},
            lambda name: np.testing.assert_array_equal(out, ref, err_msg=name),
            reset=lambda _: out.fill(np.nan))


def preprocessing(doc, np, axon, rng):
    """Use the identically built math C ABI with prebound pointers in both paths."""
    u64, ptr = ct.c_uint64, ct.c_void_p

    class View(ct.Structure):
        _fields_ = [("size", ct.c_uint32), ("version", ct.c_uint32), ("data", ptr)] + [
            (x, u64) for x in ("extent", "rows", "cols", "row_stride", "col_stride")]

    def descriptor(x):
        span = x.itemsize + sum((n-1)*s for n, s in zip(x.shape, x.strides))
        return ct.pointer(View(ct.sizeof(View), 1, x.ctypes.data, span, *x.shape, *x.strides))

    lib = ct.CDLL(axon.__file__)
    lib.axon_math_build_id.restype = ct.c_char_p
    require(lib.axon_math_build_id().decode() == axon.math_build_id, "int64 ABI build mismatch")
    fill = lib.axon_math_fill_forward_positive_i64
    fill.argtypes = [ct.POINTER(View), ptr, u64, ptr, u64]
    fill.restype = ct.c_int32
    values = rng.integers(-4, 5, (256, 32, 4), dtype=np.int64)[:, :, 2]
    staging, out = np.empty_like(values, order="C"), np.empty_like(values, order="C")
    ref = np.zeros_like(out)
    for i, row in enumerate(values):
        ref[i] = np.where(row > 0, row, ref[i-1] if i else 0)
    source, packed = descriptor(values), descriptor(staging)
    dest = out.ctypes.data

    def run(view):
        if fill(view, None, 0, dest, out.size):
            raise RuntimeError("AXON int64 pre-processing failed")

    def copied():
        np.copyto(staging, values)
        run(packed)

    doc["int64"] = dict(shape=list(values.shape), strides_bytes=list(values.strides),
                        explicit_copy_bytes=values.nbytes, binding="ctypes")
    measure(doc, {"strided_fill": (lambda: run(source),), "copied_fill": (copied,)},
            lambda name: np.testing.assert_array_equal(out, ref, err_msg=name),
            reset=lambda _: out.fill(-1))


def threaded(doc, np, axon, rand):
    plans, refs = [], []
    for _ in range(max(THREADS)):
        a, b = rand((96, 96)), rand((96, 96))
        plans.append(axon.prepare_matmul(a, b))
        refs.append(np.einsum("ik,kj->ij", a, b, dtype=np.float64))

    def check(name):
        for i in range(SCALING[name]):
            np.testing.assert_array_equal(plans[i].out, refs[i], err_msg=name)

    def reset(name):
        for i in range(SCALING[name]):
            plans[i].out.fill(np.nan)

    cases = {name: tuple(p.execute for p in plans[:n]) for name, n in SCALING.items()}
    with ThreadPoolExecutor(max_workers=max(THREADS)) as executor:
        measure(doc, cases, check, reset, workers=executor)
    doc["threading"] = dict(shape=[96, 96, 96], workers=list(THREADS),
                            kernels=[p.kernel for p in plans], independent_outputs=True,
                            gil_enabled=getattr(sys, "_is_gil_enabled", lambda: True)())


def run(args, np, axon):
    from benchmark_python import fingerprint, get_boot_token, get_environment

    doc = dict(schema=SCHEMA, status="complete", python=platform.python_version(),
               conditions=get_environment(axon, np), boot_token=get_boot_token(),
               benchmark_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               numpy=np.__version__, arch=platform.machine(), allowed_cpus=sorted(os.sched_getaffinity(0)),
               blas_threads_requested=1, math_build=axon.math_build_id, seed=args.seed,
               quick=args.quick, rounds=args.rounds, iterations=args.iterations,
               precision=32, memory={}, results={})
    rng = np.random.default_rng(args.seed)

    def rand(shape):
        return rng.integers(-3, 4, shape, dtype=np.int8).astype(np.float32)

    allocation(doc, np, axon)
    matrices(doc, np, axon, rand)
    for shared in (True, False):
        batches(doc, np, axon, rand, shared)
    preprocessing(doc, np, axon, rng)
    threaded(doc, np, axon, rand)
    doc["memory"]["final"] = rss()
    doc["verified"] = True
    doc["fingerprint"] = fingerprint(doc)
    return doc


def validate_workloads(doc):
    """Return the number of complete workload paths. No NumPy import required."""
    from benchmark_python import fingerprint

    try:
        require(doc["schema"] == SCHEMA and doc["status"] == "complete" and doc["verified"] is True,
                "incomplete workload report")
        require(doc["fingerprint"] == fingerprint(doc), "workload fingerprint mismatch")
        validate_environment(doc)
        cond = doc["conditions"]
        require(cond["math_build_id"] == doc["math_build"] and cond["numpy"] == doc["numpy"] and
                cond["allowed_cpus"] == doc["allowed_cpus"] and cond["arch"] == doc["arch"] and
                doc["precision"] == 32, "environment mismatch")
        require(len(doc["allowed_cpus"]) > 0 and doc["math_build"] and doc["blas_threads_requested"] == 1,
                "missing measurement environment")
        require(all(type(doc[k]) is int and doc[k] > 0 for k in ("rounds", "iterations")), "bad run size")
        require(doc["threading"]["workers"] == list(THREADS) and doc["threading"]["independent_outputs"] is True
                and len(doc["threading"]["kernels"]) == max(THREADS), "missing concurrency checks")
        require(doc["shared"]["right"] == [16, 8] and doc["independent"]["right"] == [BATCH, 16, 8]
                and doc["int64"]["binding"] == "ctypes", "missing batch or preprocessing details")
        require(set(doc["results"]) == PATHS, "unexpected workload set")
        for name, row in doc["results"].items():
            workers = SCALING.get(name, 1)
            calls = doc["rounds"] * doc["iterations"] * workers
            products = BATCH if name in BATCHES else 0 if name in ALLOC + FILL else 1
            require(row["workers"] == workers and row["calls"] == row["latency_samples"] == calls
                    and row["products_per_call"] == products, f"call count mismatch for {name}")
            timing = row["round_wall_cpu_ns"]
            require(len(timing) == doc["rounds"] and all(
                type(w) is int and w > 0 and type(c) is int and c >= 0 for w, c in timing),
                f"invalid timing for {name}")
            elapsed, cpu = map(sum, zip(*timing))
            require(row["elapsed_ns"] == elapsed and row["cpu_ns"] == cpu and
                    math.isclose(row["throughput_calls_s"], calls * 1e9 / elapsed) and
                    math.isclose(row["cpu_percent"], cpu * 100 / elapsed), f"bad rates for {name}")
            samples = row["latency_ns"]["samples"]
            require(len(samples) == calls and all(type(q) is int and q >= 0 for q in samples)
                    and row["latency_ns"] == percentiles(samples),
                    f"invalid call latency for {name}")
        for key in ("before_pool", "all_slots_touched", "after_release", "final"):
            require(all(doc["memory"][key][k] > 0 for k in ("rss_bytes", "peak_rss_bytes")),
                    "missing memory sample")
        require(doc["pool"]["exhaustion"] == "BlockingIOError", "missing exhaustion check")
        for key, used in (("exhausted", SLOTS), ("released", 0), ("final", 0)):
            s = doc["pool"][key]
            require(s["in_use_blocks"] == used and s["free_slots"] == SLOTS-used
                    and s["block_bytes"] == BLOCK and s["slots"] == SLOTS and s["growths"] == 0
                    and s["misses"] == 1 and s["peak_bytes"] == s["reserved_bytes"] == SLOTS*BLOCK
                    and s["in_use_bytes"] == used*BLOCK, f"inconsistent pool statistics at {key}")
        s = doc["product"]["pool"]
        require(s["peak_bytes"] == s["reserved_bytes"] == 2*doc["product"]["output_bytes"]
                and s["in_use_blocks"] == 1 and s["misses"] == s["growths"] == 0, "bad product pool")
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f"malformed workload report: {exc}") from exc
    return len(PATHS)


validate = validate_workloads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="short functional run, unsuitable for estimates")
    parser.add_argument("--rounds", type=int, help="randomized rounds (default 5, quick 2)")
    parser.add_argument("--iterations", type=int, help="calls per round, pass and worker (default 200, quick 8)")
    parser.add_argument("--seed", type=int, default=51)
    parser.add_argument("--cpu", type=int, help="pin all threads to a single allowed CPU")
    parser.add_argument("--json", action="store_true", help="print JSON to stdout")
    args = parser.parse_args()
    if args.rounds is None:
        args.rounds = 2 if args.quick else 5
    if args.iterations is None:
        args.iterations = 8 if args.quick else 200
    if min(args.rounds, args.iterations) < 1 or args.seed < 0:
        parser.error("positive rounds and iterations and a nonnegative seed are required")
    if args.cpu is not None:
        if args.cpu not in os.sched_getaffinity(0):
            parser.error("CPU is outside the allowed affinity mask")
        os.sched_setaffinity(0, {args.cpu})
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    try:
        import numpy as np
        import axon
        if not hasattr(axon, "BufferPool"):
            parser.error("set PYTHONPATH to the directory containing the compiled axon module")
        doc = run(args, np, axon)
        validate_workloads(doc)
    except (ImportError, ValueError, AssertionError, OSError, RuntimeError, AttributeError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(doc, indent=2, allow_nan=False))
        return
    if args.quick:
        print("Quick functional check only")
    print("Path                calls   calls/s    CPU %   p50 us   p95 us   p99 us")
    for name, row in doc["results"].items():
        q = row["latency_ns"]
        print(f"{name:18} {row['calls']:6} {row['throughput_calls_s']:9.0f} {row['cpu_percent']:8.1f}"
              f" {q['p50']/1e3:8.2f} {q['p95']/1e3:8.2f} {q['p99']/1e3:8.2f}")
    print("Pool after release", doc["pool"]["final"])
    print("Process memory", doc["memory"])


if __name__ == "__main__":
    main()
