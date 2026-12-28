"""CPU-only diagnostic for an installed wheel. Run in a fresh single-threaded process.

Build the separate measurement module with headers matching that Python:
    base=$(python -c 'import axon,pathlib; print(pathlib.Path(axon.__file__).parent)')
    dest=$(mktemp -d)
    c++ -std=c++17 -O3 -fPIC -shared -Iinclude $(python3-config --includes) \
        -I"$(python -c 'import numpy; print(numpy.get_include())')" \
        tools/diagnose_python_dispatch.cpp -L"$base" \
        -laxon_math -o "$dest/_dispatch_probe.so"
    PYTHONPATH="$dest:$base" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
        python -B tools/diagnose_python_dispatch.py collect dispatch.json
    python -B tools/diagnose_python_dispatch.py verify dispatch.json

All timed blocks use a warmed fixed input. Check each compute path's result
after each block. Report median ns per call over blocks, never per-call tails.
For individual response times with changing input use reproduce_python_calls.py.

The legacy fragment probes replay the Python operations from e465dfd
separately. They include their own loop and call costs and are not additive.
The matched empty-call differentials estimate uncontended GIL/dispatch costs.
Thread CPU time helps diagnose descheduling under idle-priority scheduling.
Each thread CPU interval also includes two wall timer reads.
The math C loop calls AUTO, not the prepared graph, and excludes GIL changes.
The NumPy data handler measures successful array data requests separately from
timing. It does not count Python objects, allocator cache misses, C++ scratch or
internal BLAS allocations. Copy sizes are logical payload derived from shapes.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
from time import perf_counter_ns, thread_time_ns

LEGACY = "20d181136c1a8e8a57275bcfb74930b23071c7a010857a3706c7a19baf3e8323"
SHAPES = ((256, 3, 1), (128, 128, 128))
TYPES = ("float32", "float64")
DIRECT = ("numpy", "native", "bound", "expr")
CONTROLS = ("loop", "fastcall", "fastcall_gil", "python_dispatch", "python_lock")
DELTAS = {"gil": ("fastcall_gil", "fastcall"), "fastcall_entry": ("fastcall", "loop"),
          "lock": ("python_lock", "python_dispatch"), "dispatch": ("python_dispatch", "loop")}
THREADS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(doc):
    return sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Echo:
    def __call__(self, *args, out=None):
        return out


class LockedEcho:
    def __init__(self):
        from threading import Lock
        self.lock = Lock()

    def __call__(self, *args, out=None):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("unexpected concurrency")
        try:
            return out
        finally:
            self.lock.release()


def fragments(fn, args, out):
    from _axon_runtime import _matrix, require

    def validate():
        require(len(args) == len(fn._specs), "supply all nonconstant arguments in parameter order")
        for a, (shape, dtype) in zip(args, fn._specs):
            _matrix(a, shape, dtype)
        _matrix(out, fn._shape, fn._dtype, True)

    def copy_inputs():
        for i, stage, device in fn._uploads:
            stage[...] = args[i]
            if device is not None:
                device.copy_from(stage)

    def copy_output():
        value = fn._dest
        if value is not out:
            out[...] = value

    check(len(fn._uploads) == 2 and fn._dest is not out, "unexpected reference path")
    return dict(validate=validate, copy_inputs=copy_inputs, copy_output=copy_output,
                graph_entry=lambda: fn._plan.execute())


def experiment(shape, dtype, rounds, seed, legacy):
    import axon
    import numpy as np
    import _dispatch_probe as probe
    m, k, n = shape
    size = 400 if n == 1 else 80
    generator = np.random.default_rng(seed)
    x = generator.integers(-3, 4, size=(m, k)).astype(dtype)
    w = generator.integers(-3, 4, size=(k, n)).astype(dtype)
    ref = (x.astype("d") @ w.astype("d")).astype(dtype)
    out = np.empty_like(ref)
    rt = axon.Runtime(device="cpu", profile="off")
    plan = rt.prepare_matmul(x, w, out, expected_calls=6*size)
    fn = rt.prepare(lambda a, b: a @ b, x, w, expected_calls=6*size)
    echo, locked = Echo(), LockedEcho()
    ops = dict(numpy=lambda: np.matmul(x, w, out=out), native=lambda: axon.matmul(x, w, out=out),
               bound=lambda: plan.execute(), expr=lambda: fn(x, w, out=out),
               loop=lambda: out, fastcall=lambda: probe.hold(x, w, out=out),
               fastcall_gil=lambda: probe.unlock(x, w, out=out),
               python_dispatch=lambda: echo(x, w, out=out), python_lock=lambda: locked(x, w, out=out))
    if legacy:
        ops.update(fragments(fn, (x, w), out))

    # Keep allocations and clock samples in separate runs. New array controls
    # prove that the installed NumPy actually invoked the handler.
    allocations = {}
    for name, call in {**{key: ops[key] for key in DIRECT},
                       "fresh_numpy": lambda: np.matmul(x, w),
                       "fresh_native": lambda: axon.matmul(x, w),
                       "fresh_expr": lambda: fn(x, w, out=np.empty_like(out))}.items():
        call()
        probe.begin()
        try:
            for _ in range(8):
                value = call()
        finally:
            requests, byte_count = probe.end()
        check(np.array_equal(value, ref), "wrong result during allocation count")
        allocations[name] = dict(calls=8, requests=requests, bytes=byte_count)

    rng = random.Random(seed)
    blocks, cpu_blocks = [], []
    order = [*ops, "c_math_auto"]
    iterations = {key: 400 if n == 1 or key in CONTROLS else 8 for key in order}
    for block in range(-1, rounds):
        if block % 2 == 0:
            rng.shuffle(order)
        else:
            order.reverse()
        if block >= 0:
            sign = 1 if block % 2 == 0 else -1
            x[0, 0] += sign
            ref[0] += sign*w[0]
        check(np.array_equal(fn(x, w, out=out), ref), "failed to prime the graph")
        times, cpu = {}, {}
        for key in order:
            count = iterations[key]
            if key == "c_math_auto":
                out.fill(np.nan)
                times[key], cpu[key] = probe.kernel(x, w, out, count)
                value = out
            else:
                call = ops[key]
                if key in DIRECT:
                    out.fill(np.nan)
                if key == "graph_entry":
                    fn._dest.fill(np.nan)
                thread = thread_time_ns()
                start = perf_counter_ns()
                for _ in range(count):
                    value = call()
                times[key] = perf_counter_ns() - start
                cpu[key] = thread_time_ns() - thread
            if key in DIRECT or key in ("graph_entry", "c_math_auto"):
                check(np.array_equal(value, ref) and (key == "graph_entry" or value is out),
                      "invalid result from " + key)
        if block >= 0:
            blocks.append(times)
            cpu_blocks.append(cpu)
    return dict(shape=shape, dtype=dtype, iterations=iterations, blocks=blocks,
                cpu_blocks=cpu_blocks, allocations=allocations,
                expression_binding=(fn.selection.get("binding") or {}).get("kernel"),
                legacy_copy_payload=([x.nbytes+w.nbytes, out.nbytes] if legacy else None))


def collect(seed, rounds):
    check(all(os.getenv(t) == "1" for t in THREADS), "set all three thread variables to 1")
    check(2 <= rounds <= 128 and rounds % 2 == 0, "expected an even block count in 2..128")
    import axon
    import numpy as np
    import _axon_runtime
    import _dispatch_probe
    here = Path(__file__).resolve()
    runtime = digest(_axon_runtime.__file__)
    math = Path(axon.__file__).with_name("libaxon_math.so").resolve()
    with Path("/proc/self/maps").open() as mappings:
        loaded = {Path(row.split(maxsplit=5)[5].strip()).resolve()
                  for row in mappings if row.rstrip().endswith("/libaxon_math.so")}
    check(loaded == {math}, "the probe and the wheel must share one math library")
    doc = dict(seed=seed, rounds=rounds, python=platform.python_version(), numpy=np.__version__,
               cpus=sorted(os.sched_getaffinity(0)), policy=os.sched_getscheduler(0),
               extension=digest(axon.__file__), runtime=runtime, collector=digest(here),
               math=digest(math),
               probe=digest(_dispatch_probe.__file__), probe_source=digest(here.with_suffix(".cpp")),
               threads={t: os.environ[t] for t in THREADS},
               cases=[experiment(shape, dtype, rounds, seed, runtime == LEGACY)
                      for shape in SHAPES for dtype in TYPES])
    return {**doc, "fingerprint": fingerprint(doc)}


def verify(doc):
    check(fingerprint({k: v for k, v in doc.items() if k != "fingerprint"}) == doc["fingerprint"],
          "changed data")
    check([(tuple(c["shape"]), c["dtype"]) for c in doc["cases"]] ==
          [(s, t) for s in SHAPES for t in TYPES], "wrong cases")
    check(2 <= doc["rounds"] <= 128 and doc["rounds"] % 2 == 0 and
          doc["threads"] == {t: "1" for t in THREADS}, "wrong thread or block count")
    legacy = doc["runtime"] == LEGACY
    names = {*DIRECT, *CONTROLS, "c_math_auto"}
    if legacy:
        names.update(("validate", "copy_inputs", "copy_output", "graph_entry"))
    result = []
    for c in doc["cases"]:
        wall, cpu, counts = c["blocks"], c["cpu_blocks"], c["iterations"]
        m, k, n = c["shape"]
        width = 4 if c["dtype"] == "float32" else 8
        check(c["legacy_copy_payload"] == ([(m*k+k*n)*width, m*n*width] if legacy else None),
              "wrong legacy byte count")
        check(counts == {key: 400 if n == 1 or key in CONTROLS else 8 for key in names},
              "wrong iteration count")
        for rows in (wall, cpu):
            check(len(rows) == doc["rounds"] and
                  all(set(row) == names and min(row.values()) > 0 for row in rows), "missing timings")
            check(all(list(a) == list(reversed(b)) for a, b in zip(rows[::2], rows[1::2])),
                  "unbalanced operation order")
        alloc = c["allocations"]
        check(set(alloc) == {*DIRECT, "fresh_numpy", "fresh_native", "fresh_expr"} and
              all(a["calls"] == 8 and min(a["requests"], a["bytes"]) >= 0 for a in alloc.values()),
              "invalid allocation totals")
        check(all(a["requests"] >= a["calls"] and a["bytes"] >= a["calls"]*m*n*width
                  for key, a in alloc.items() if key.startswith("fresh")), "missing positive control")

        def midpoint(rows, key, control=None):
            return round(median(row[key]-row.get(control, 0) for row in rows)/counts[key], 2)

        result.append(dict(shape=c["shape"], dtype=c["dtype"],
                           measured_block_median_ns={k: midpoint(wall, k) for k in sorted(names)},
                           estimated_ns={k: midpoint(wall, *pair) for k, pair in DELTAS.items()},
                           measured_thread_ns={k: midpoint(cpu, k) for k in sorted(names)},
                           estimated_thread_ns={k: midpoint(cpu, *pair) for k, pair in DELTAS.items()},
                           allocation_requests_per_call={k: a["requests"]/a["calls"] for k, a in alloc.items()}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    c = sub.add_parser("collect")
    c.add_argument("file", type=Path)
    c.add_argument("--seed", type=int, default=123)
    c.add_argument("--rounds", type=int, default=24)
    sub.add_parser("verify").add_argument("file", type=Path)
    args = parser.parse_args()
    if args.action == "collect":
        doc = collect(args.seed, args.rounds)
        summary = verify(doc)
        with args.file.open("x", encoding="ascii") as handle:
            json.dump(doc, handle, separators=(",", ":"))
    else:
        summary = verify(json.loads(args.file.read_bytes()))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
