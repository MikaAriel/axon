#!/usr/bin/env python3
"""Measure preallocated FP32/FP64 matrix products through the AXON Python APIs.

Run with the directory containing the compiled axon extension on PYTHONPATH.
The single-product cases reuse the first matrix. The grouped cases process
distinct matrices with a shared right operand in one Python call.
"""

import argparse
import ctypes as ct
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import sys
from time import perf_counter_ns
from timeit import Timer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from _axon_environment import get_boot_token, get_environment, provider_identity
sys.path.pop(0)

SCHEMA = "axon.python-benchmark.v1"
THREAD_KEYS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
SINGLE = {"numpy", "ctypes", "direct", "prepared"}
GROUPED = {"numpy_stack", "numpy_flat", "direct_stack", "prepared_stack", "graph"}
DEFAULT_COUNTS = (1, 4, 16, 64, 256, 1024, 4096)
DIRECT = ["direct", "warm_direct"]
PLANNED = ["cold", "warm"]
EVENTS = {"cycles", "instructions", "cache-references", "cache-misses",
          "L1-dcache-loads", "L1-dcache-load-misses"}


def fingerprint(doc):
    fields = {key: value for key, value in doc.items() if key != "fingerprint"}
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def inputs(np, args):
    dtype = np.float32 if args.precision == 32 else np.float64
    rng = np.random.default_rng(args.seed)

    def aligned(*shape):
        # The base allocation stays alive via ndarray.base. Hold the same
        # address offsets across processes so one sweep has one layout.
        size = np.dtype(dtype).itemsize
        for count in shape:
            size *= count
        storage = np.empty(size + 63, dtype=np.uint8)
        offset = -storage.ctypes.data % 64
        return storage[offset:offset + size].view(dtype).reshape(shape)

    stack = aligned(args.batch, args.rows, args.k)
    b = aligned(args.k, args.cols)
    outputs = aligned(args.batch, args.rows, args.cols)
    for array in (stack, b):
        array[:] = rng.integers(-3, 4, array.shape, dtype=np.int8)
    expected = np.einsum("bmk,kn->bmn", stack, b, dtype=np.float64)
    return stack, b, outputs, expected


def paired_trial(args, np, axon):
    """Fresh interpreter, one cold plan then one warm plan. Imports are outside the timers."""
    environment = fingerprint(get_environment(axon, np))
    stack, b, outputs, expected = inputs(np, args)
    a, out = stack[0], outputs[0]
    row = {}
    direct = args.order == DIRECT
    # Load NumPy's testing helpers before either timed path.
    np.testing.assert_array_equal(expected[0], expected[0])
    for phase in args.order:
        out.fill(np.nan)
        if direct and not hasattr(axon.MatmulPlan, "method"):
            # Earlier extensions only offered the unbound call. Keep their
            # diagnostics readable, but never use these records for a policy.
            t0 = perf_counter_ns()
            axon.matmul(a, b, out=out)
            t1 = perf_counter_ns()
            for _ in range(args.calls - 1):
                axon.matmul(a, b, out=out)
            row[phase + "_ns"] = perf_counter_ns() - t0
            row[phase + "_first_ns"] = t1 - t0
        else:
            options = {"method": "direct"} if direct else {"provider": args.provider}
            if hasattr(axon.MatmulPlan, "method"):
                options["expected_calls"] = args.calls
            t0 = perf_counter_ns()
            plan = axon.prepare_matmul(a, b, out=out, **options)
            if not direct and plan.provider != "axon" and hasattr(plan, "diagnostics"):
                row[phase + "_identity"] = provider_identity(plan)
            t1 = perf_counter_ns()
            plan.execute()
            t2 = perf_counter_ns()
            for _ in range(args.calls - 1):
                plan.execute()
            t3 = perf_counter_ns()
            # Exclude metadata reads, but count deterministic CPython plan destruction.
            row[phase + "_provider"] = plan.provider
            row[phase + "_kernel"] = plan.kernel
            before_release = perf_counter_ns()
            del plan
            destroy = perf_counter_ns() - before_release
            row[phase + "_setup_ns"] = t1 - t0
            row[phase + "_first_ns"] = t2 - t1
            row[phase + "_destroy_ns"] = destroy
            row[phase + "_ns"] = t3 - t0 + destroy
        np.testing.assert_array_equal(out, expected[0], err_msg=phase)
    if direct:
        row["direct_method"] = "bound" if hasattr(axon.MatmulPlan, "method") else "unbound"
    row["environment"] = environment
    row["direct_blas" if direct else "prepared_blas"] = get_environment(axon, np)["blas"]
    return row


def crossing(trials, counts, phase):
    """First tested count from which each higher count also wins."""
    threshold = None
    for count in reversed(counts):
        baseline = "direct_ns" if phase == "cold" else "warm_direct_ns"
        ratios = [r[phase + "_ns"] / r[baseline] for r in trials if r["calls"] == count]
        if median(ratios) > .95 or sum(x < 1 for x in ratios) * 3 < 2 * len(ratios):
            break
        threshold = count
    return threshold


def sweep(args, conditions):
    # Isolate first-use runtime discovery. Do not infer a crossover from two subtracted medians.
    counts = args.counts
    trials = []
    rng = random.Random(args.seed)
    first = {n: rng.randrange(2) for n in counts}
    for i in range(args.pairs):
        for count in rng.sample(counts, len(counts)):
            # Two independent interpreters per pair. Both paths now have a true
            # first use and a subsequent use. Alternate who runs first per count.
            pair = (DIRECT, PLANNED) if (first[count] + i) % 2 else (PLANNED, DIRECT)
            row = dict(round=i+1, calls=count, order=pair[0] + pair[1])
            options = dict(rows=args.rows, cols=args.cols, k=args.k, precision=args.precision,
                           provider=args.provider, seed=args.seed, batch=args.batch, calls=count)
            for order in pair:
                child = subprocess.run([sys.executable, "-B", __file__, "--pair"],
                                       input=json.dumps(dict(options, order=order)), text=True,
                                       stdout=subprocess.PIPE, check=True, timeout=30)
                result = json.loads(child.stdout)
                if result.pop("environment") != fingerprint(conditions):
                    raise ValueError("the environment changed between paired measurements")
                row.update(result)
            row["verified"] = True
            trials.append(row)
    return dict(rounds=args.pairs, counts=counts, trials=trials, direct_method=trials[0]["direct_method"],
                cold_calls=crossing(trials, counts, "cold"), warm_calls=crossing(trials, counts, "warm"))


def latency(samples):
    ordered = sorted(samples)
    return dict(count=len(samples), samples=samples,
                **{f"p{q}": ordered[(q*len(samples)-1)//100] for q in (50, 95, 99, 100)})


def python_rows(rows, weights, output):
    for i, row in enumerate(rows):
        acc = 0.0
        for x, y in zip(row, weights):
            acc += x * y
        output[i] = acc


def measure_counters(axon, np, a, b, out, reference, prepared, iterations):
    # The native loop excludes Python dispatch and runs after all timed comparisons.
    if not hasattr(prepared, "counters"):
        return {"status": "unavailable"}
    direct = axon.prepare_matmul(a, b, out=out, method="direct")
    data = {}
    statuses = set()
    for name, plan in (("direct", direct), ("prepared", prepared)):
        out.fill(np.nan)
        row = plan.counters(iterations)
        np.testing.assert_array_equal(out, reference, err_msg=f"counters {name}")
        row.update(provider=plan.provider, kernel=plan.kernel, verified=True)
        statuses.update(e["status"] for e in row["events"].values())
        data[name] = row
    data["status"] = statuses.pop() if len(statuses) == 1 else "mixed"
    return data


def validate_counters(doc):
    data = doc["counters"]
    if doc.get("counters_requested", True) is False:
        require(data == {"status": "disabled"} and type(doc["counters_available"]) is bool,
                "disabled counters cannot include readings")
        return
    require(doc.get("counters_requested", True) is True, "invalid counter switch")
    if data == {"status": "unavailable"}:
        require(not doc["counters_available"], "missing counters")
        return
    require(doc["counters_available"] is True, "inconsistent counters availability")
    statuses = set()
    for name in ("direct", "prepared"):
        row = data[name]
        require(row["iterations"] == min(1024, doc["products_per_round"]) and row["elapsed_ns"] > 0
                and row["verified"] is True and set(row["events"]) == EVENTS, "invalid counter scope")
        require(row["kernel"] and row["provider"] == ("axon" if name == "direct" else doc["provider"]),
                "counter provider mismatch")
        for item in row["events"].values():
            error, status = item["errno"], item["status"]
            enabled, running = item["enabled_ns"], item["running_ns"]
            require(all(type(v) is int and v >= 0 for v in (error, enabled, running))
                    and running <= enabled, "invalid PMU timing")
            if error in (errno.EPERM, errno.EACCES):
                expected = "denied"
            elif error in (errno.EOPNOTSUPP, errno.ENOSYS, errno.ENODEV, errno.ENOENT):
                expected = "unsupported"
            elif error:
                expected = "error"
            elif running == 0:
                expected = "unscheduled"
            else:
                expected = "counted" if enabled == running else "multiplexed"
            require(status == expected, "inconsistent PMU status")
            statuses.add(status)
            raw, scaled = item["raw"], item["scaled"]
            if error or not running:
                require(raw is None and scaled is None and not running, "unobserved PMU count")
            else:
                require(type(raw) is int and raw >= 0 and math.isclose(scaled, raw * enabled / running),
                        "invalid scaled PMU count")
    require(data["status"] == (statuses.pop() if len(statuses) == 1 else "mixed"),
            "inconsistent counter summary")


def bind_math(axon, np, args, dtype):
    # Resolve symbols through the extension's dependency tree by default.
    lib = ct.CDLL(str(args.math.resolve()) if args.math else axon.__file__)
    lib.axon_math_build_id.argtypes = []
    lib.axon_math_build_id.restype = ct.c_char_p
    if lib.axon_math_build_id().decode() != axon.math_build_id:
        raise ValueError("the ctypes library and axon extension have different math builds")

    def matrix(rows, cols, *extra):
        return np.ctypeslib.ndpointer(dtype=dtype, shape=(rows, cols),
                                      flags=("C_CONTIGUOUS", "ALIGNED", *extra))

    m, k, n = args.rows, args.k, args.cols
    u64 = ct.c_uint64
    multiply = getattr(lib, f"axon_math_matmul_f{args.precision}")
    multiply.argtypes = [u64, u64, u64, matrix(m, k), u64, u64, matrix(k, n), u64, u64,
                         matrix(m, n, "WRITEABLE"), u64, ct.c_uint32]
    multiply.restype = ct.c_int32
    return multiply


def measure(args, np, axon):
    m, k, n = args.rows, args.k, args.cols
    conditions = get_environment(axon, np)
    stack, b, outputs, expected = inputs(np, args)
    a, out = stack[0], outputs[0]
    multiply = bind_math(axon, np, args, a.dtype)
    products = args.iterations * args.batch

    start = perf_counter_ns()
    plan = axon.prepare_matmul(a, b, out=out, provider=args.provider)
    first = perf_counter_ns()
    plans = [plan] + [axon.prepare_matmul(stack[i], b, out=outputs[i], provider=args.provider)
                      for i in range(1, args.batch)]
    ready = perf_counter_ns()
    graph = axon.graph(plans)
    linked = perf_counter_ns()
    stacked = axon.prepare_matmul(stack, b, out=outputs, provider=args.provider)
    setup = dict(single_plan=first - start, all_plans=ready - start,
                 graph_only=linked - ready, stacked_plan=perf_counter_ns() - linked)
    start = perf_counter_ns()
    reused = axon.prepare_matmul(a, b, out=out, provider=args.provider)
    setup["reused_plan"] = perf_counter_ns() - start
    del reused

    # Avoid adding an extra Python callback to every native invocation.
    single = {
        "numpy": "np.matmul(a, b, out=out)",
        "ctypes": ("if multiply(m, n, k, a, a.size, k, b, b.size, n, out, out.size, 0):"
                   " raise RuntimeError('AXON math call failed')"),
        "direct": "axon.matmul(a, b, out=out)",
        "prepared": "plan.execute()",
    }
    if n == 1 and m * k <= 4096:
        # The pure Python baseline reuses lists. Conversion is outside the timer.
        rows, weights, py_out = a.tolist(), b[:, 0].tolist(), [0.0] * m
        single["python"] = "python_rows(rows, weights, py_out)"
    auto = None
    if hasattr(axon, "Runtime"):
        start = perf_counter_ns()
        runtime = axon.Runtime(profile="auto")
        chosen = runtime.prepare_matmul(a, b, out=out, expected_calls=products)
        setup["runtime_auto"] = perf_counter_ns() - start
        auto = dict(method=chosen.method, provider=chosen.provider, kernel=chosen.kernel,
                    expected_calls=products)
        single["runtime_auto"] = "chosen.execute()"
    # AXON may fold a shared right operand into a taller matrix. Compare
    # against NumPy using both the original stack and the same packed views.
    flat = stack.reshape(-1, k)
    flat_out = outputs.reshape(-1, n)
    grouped = {
        "numpy_stack": "np.matmul(stack, b, out=outputs)",
        "numpy_flat": "np.matmul(flat, b, out=flat_out)",
        "direct_stack": "axon.matmul(stack, b, out=outputs)",
        "prepared_stack": "stacked.execute()",
        "graph": "graph.execute()",
    }
    scope = dict(locals(), python_rows=python_rows, clock=perf_counter_ns)
    statements = single | grouped
    timers = {name: Timer(stmt, globals=scope) for name, stmt in statements.items()}
    samples = {name: [] for name in timers}
    first_call = {}
    per_call = {}

    def run(name, calls, timer):
        result, reference = (out, expected[0]) if name in single else (outputs, expected)
        if name == "python":
            py_out[:] = [float("nan")] * m
            result, reference = py_out, reference[:, 0]
        else:
            result.fill(np.nan)
        elapsed = timer.timeit(number=calls)
        np.testing.assert_array_equal(result, reference, err_msg=name)
        return round(elapsed * 1e9)

    order = list(timers)
    for name in order:
        first_call[name] = run(name, 1, timers[name])
        run(name, 5, timers[name])
        # Independent per-invocation latency. No division of throughput windows into percentiles.
        raw = []
        timed = Timer(f"start = clock()\n{statements[name]}\nrecord(clock() - start)",
                      globals=dict(scope, record=raw.append))
        run(name, args.samples, timed)
        per_call[name] = latency(raw)
    shuffle = random.Random(args.seed)
    for _ in range(args.rounds):
        shuffle.shuffle(order)
        for name in order:
            calls = products if name in single else args.iterations
            samples[name].append(run(name, calls, timers[name]))

    doc = dict(
        schema=SCHEMA, status="complete", conditions=conditions, quick=args.quick, boot_token=get_boot_token(),
        active_blas=get_environment(axon, np)["blas"],
        verified=True, layout=dict(rows=m, k=k, cols=n, precision=args.precision, lda=k, ldb=n, ldout=n,
                                   b_ndim=b.ndim, a_mod64=a.ctypes.data % 64, b_mod64=b.ctypes.data % 64,
                                   out_mod64=out.ctypes.data % 64),
        benchmark_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        python=platform.python_version(), numpy=np.__version__, arch=platform.machine(),
        allowed_cpus=sorted(os.sched_getaffinity(0)), blas_threads_requested=1,
        math_build=axon.math_build_id, requested_provider=args.provider,
        provider=plan.provider, kernel=plan.kernel, stacked_provider=stacked.provider,
        stacked_kernel=stacked.kernel, graph_providers=[p.provider for p in plans],
        rows=m, k=k, cols=n, precision=args.precision, batch=args.batch, seed=args.seed,
        rounds=args.rounds, iterations=args.iterations, products_per_round=products, setup_ns=setup,
        samples=args.samples, auto=auto, break_even=sweep(args, conditions),
        counters_available=hasattr(plan, "counters"), counters_requested=not args.no_counters,
        counters=({"status": "disabled"} if args.no_counters else
                  measure_counters(axon, np, a, b, out, expected[0], plan, min(1024, products))),
        results={name: dict(products_per_call=1 if name in single else args.batch,
                            median_ns_per_product=median(times) / products, elapsed_ns=times,
                            first_call_ns=first_call[name], latency_ns=per_call[name])
                 for name, times in samples.items()},
    )
    if plan.provider != "axon" and hasattr(plan, "diagnostics"):
        doc["provider_identity"] = provider_identity(plan)
    doc["fingerprint"] = fingerprint(doc)
    return doc


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_python(doc):
    """Reject partial samples and recompute all medians, call percentiles and thresholds."""
    try:
        require(doc["schema"] == SCHEMA and doc["status"] == "complete" and doc["verified"] is True,
                "incomplete Python result")
        require(doc["fingerprint"] == fingerprint(doc), "Python fingerprint mismatch")
        require(all(type(doc[key]) is int and doc[key] > 0 for key in
                    ("rows", "k", "cols", "iterations", "rounds", "batch", "samples")),
                "invalid Python shape or run length")
        cond = doc["conditions"]
        require(doc["layout"] == dict(rows=doc["rows"], k=doc["k"], cols=doc["cols"], precision=doc["precision"],
                                      lda=doc["k"], ldb=doc["cols"], ldout=doc["cols"], b_ndim=2,
                                      a_mod64=0, b_mod64=0, out_mod64=0), "inconsistent array layout")
        require(cond["math_build_id"] == doc["math_build"] and cond["numpy"] == doc["numpy"] and
                cond["allowed_cpus"] == doc["allowed_cpus"] and cond["arch"] == doc["arch"] and
                len(cond["extension_sha256"]) == 64 and doc["precision"] in (32, 64),
                "Python environment mismatch")
        require(len(doc["graph_providers"]) == doc["batch"] and doc["provider"] and doc["kernel"],
                "invalid provider metadata")
        names = SINGLE | GROUPED
        if doc["cols"] == 1 and doc["rows"] * doc["k"] <= 4096:
            names.add("python")
        if doc["auto"] is not None:
            names.add("runtime_auto")
        require(set(doc["results"]) == names, "missing Python path")
        total = doc["products_per_round"]
        require(total == doc["iterations"] * doc["batch"], "inconsistent product count")
        validate_counters(doc)
        for name, result in doc["results"].items():
            times, lat = result["elapsed_ns"], result["latency_ns"]
            require(result["products_per_call"] == (doc["batch"] if name in GROUPED else 1) and
                    len(times) == doc["rounds"] and all(type(t) is int and t > 0 for t in times) and
                    result["median_ns_per_product"] == median(times) / total,
                    f"inconsistent throughput for {name}")
            require(result["first_call_ns"] > 0 and len(lat["samples"]) == doc["samples"] and
                    all(type(t) is int and t >= 0 for t in lat["samples"]) and lat == latency(lat["samples"]),
                    f"inconsistent call latency for {name}")
        sweep_data = doc["break_even"]
        counts, rounds, rows = sweep_data["counts"], sweep_data["rounds"], sweep_data["trials"]
        require(0 < rounds <= 10 and 0 < len(counts) <= 12 and counts == sorted(set(counts)) and
                all(type(c) is int and 1 <= c <= 65536 for c in counts), "invalid sweep range")
        require(len(rows) == len(counts)*rounds and {(r["round"], r["calls"]) for r in rows} ==
                {(i+1, count) for i in range(rounds) for count in counts}, "missing paired measurement")
        for count in counts:
            seq = [r["order"] for r in rows if r["calls"] == count]
            require(all(a != b for a, b in zip(seq, seq[1:])), "unbalanced sweep order")
        for row in rows:
            require(row["verified"] is True and row["direct_method"] == sweep_data["direct_method"] and
                    row["direct_method"] in ("bound", "unbound") and 0 < row["direct_first_ns"] <= row["direct_ns"] and
                    0 < row["warm_direct_first_ns"] <= row["warm_direct_ns"] and
                    row["order"] in (DIRECT + PLANNED, PLANNED + DIRECT), "invalid direct measurement")
            for phase in (DIRECT + PLANNED if row["direct_method"] == "bound" else PLANNED):
                components = [row[phase + key] for key in ("_setup_ns", "_first_ns", "_destroy_ns")]
                require(all(type(t) is int and t >= 0 for t in components) and
                        0 < sum(components) <= row[phase + "_ns"] and
                        row[phase + "_provider"] and row[phase + "_kernel"], "invalid plan measurement")
        for phase in ("cold", "warm"):
            require(sweep_data[phase + "_calls"] == crossing(rows, counts, phase),
                    "inconsistent break-even point")
        return len(names)
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError("invalid Python benchmark document") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--cols", type=int, default=1)
    parser.add_argument("--precision", type=int, choices=(32, 64), default=32)
    parser.add_argument("--provider", choices=("axon", "auto", "openblas", "onemkl"), default="axon",
                        help="provider for prepared plans only. Direct and ctypes use AXON")
    parser.add_argument("--batch", type=int, default=4, help="products per grouped call")
    parser.add_argument("--iterations", type=int, help="groups per timed round (default 1000)")
    parser.add_argument("--rounds", type=int, help="shuffled throughput rounds (default 15)")
    parser.add_argument("--samples", type=int, help="individual latency samples per path (default 501)")
    parser.add_argument("--counts", type=int, nargs="+", help="ascending call counts for break-even")
    parser.add_argument("--pairs", type=int, help="fresh processes per count (default 5)")
    parser.add_argument("--quick", action="store_true", help="short smoke protocol, no policy promotion")
    parser.add_argument("--seed", type=int, default=51)
    parser.add_argument("--cpu", type=int, help="pin to an allowed logical CPU")
    parser.add_argument("--no-counters", action="store_true", help="skip all CPU performance event reads")
    parser.add_argument("--math", type=Path, help="explicit libaxon_math.so path")
    parser.add_argument("--json", action="store_true", help="emit setup and all round timings")
    parser.add_argument("--pair", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    for field, quick, normal in (("iterations", 32, 1000), ("rounds", 3, 15),
                                 ("samples", 101, 501), ("pairs", 2, 5)):
        if getattr(args, field) is None:
            setattr(args, field, quick if args.quick else normal)
    if min(args.rows, args.cols, args.k, args.batch, args.iterations, args.rounds, args.samples) < 1:
        parser.error("dimensions, batch, iterations and rounds must be positive")
    if args.counts is None:
        args.counts = [1, 8, 64] if args.quick else list(DEFAULT_COUNTS)
        # Avoid multiplying large products by the full default sweep.
        args.counts = [n for n in args.counts if n == 1 or n * args.rows * args.k * args.cols <= 200_000_000]
    if (not 1 <= args.pairs <= 10 or not 1 <= len(args.counts) <= 12 or
            args.counts != sorted(set(args.counts)) or min(args.counts) < 1 or max(args.counts) > 65536):
        parser.error("use 1–10 pairs and up to 12 increasing counts from 1 to 65536")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if args.cpu is not None:
        if args.cpu not in os.sched_getaffinity(0):
            parser.error("CPU is outside the allowed affinity mask")
        os.sched_setaffinity(0, {args.cpu})
    # Apply the same thread settings before importing either numerical library.
    for key in THREAD_KEYS:
        os.environ[key] = "1"
    try:
        import numpy as np
        import axon
    except ImportError as exc:
        parser.error(f"{exc}. Install NumPy and set PYTHONPATH to the built extension directory")
    if not hasattr(axon, "prepare_matmul"):
        parser.error("set PYTHONPATH to the directory containing the built axon extension")
    try:
        if args.pair:
            print(json.dumps(paired_trial(argparse.Namespace(**json.load(sys.stdin)), np, axon)))
            return
        data = measure(args, np, axon)
        validate_python(data)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(data, indent=2))
        return
    print(f"FP{args.precision} ({args.rows},{args.k}) @ ({args.k},{args.cols})   "
          f"prepared={data['provider']}/{data['kernel']}   "
          f"stacked={data['stacked_provider']}/{data['stacked_kernel']}   "
          f"rounds={args.rounds}   products/round={data['products_per_round']}")
    print("Setup (us)   " + "  ".join(f"{name}={ns/1000:.2f}" for name, ns in data["setup_ns"].items()))
    print("Path             products/call   median us/product   first us     p50/p95/p99 us per call")
    for name, values in data["results"].items():
        pct = "/".join(f"{values['latency_ns'][q]/1000:.3f}" for q in ("p50", "p95", "p99"))
        print(f"{name:16} {values['products_per_call']:13} {values['median_ns_per_product']/1000:19.3f}"
              f" {values['first_call_ns']/1000:10.3f}   {pct}")
    print("Observed crossover (calls)   " + "  ".join(
        f"{phase}={data['break_even'][phase + '_calls'] or 'not observed'}" for phase in ("cold", "warm")))
    print("CPU event status   " + data["counters"]["status"] + " (see --json for per-event details)")


if __name__ == "__main__":
    main()
