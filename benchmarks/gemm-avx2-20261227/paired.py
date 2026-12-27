"""Time two AXON C libraries against single-threaded NumPy, or regenerate the CSV."""
import csv
import ctypes as ct
import hashlib
import itertools
import json
import os
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

SHAPES = [(x, x, x) for x in (128, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025)]
SHAPES += [(257, 271, 513), (1024, 256, 384), (256, 1024, 384)]
ORDERS = list(itertools.permutations(range(3))) * 2
SEED = 1717


def bind(lib, a, b, c):
    m, k = a.shape
    n = b.shape[1]
    suffix = f"f{8*a.dtype.itemsize}"
    u, p = ct.c_uint64, ct.c_void_p
    path = getattr(lib, "axon_math_matmul_packed_path_" + suffix)
    path.argtypes = [u, u, u, ct.c_uint32]
    path.restype = ct.c_char_p
    if path(m, n, k, 0) != b"avx2_fma":
        raise RuntimeError("expected AVX2/FMA")
    gemm = getattr(lib, "axon_math_matmul_" + suffix)
    gemm.argtypes = [u, u, u, p, u, u, p, u, u, p, u, ct.c_uint32]
    args = m, n, k, a.ctypes.data, a.size, k, b.ctypes.data, b.size, n, c.ctypes.data, c.size, 0
    return lambda: gemm(*args)


def measure(files):
    import numpy as np
    import threadpoolctl

    cpus = sorted(os.sched_getaffinity(0))
    pools = threadpoolctl.threadpool_info()
    if len(cpus) != 1 or len(pools) != 1 or pools[0]["num_threads"] != 1:
        raise RuntimeError("pin one CPU, use a single BLAS with one thread")
    pools[0].pop("filepath")
    libs = [ct.CDLL(str(f.resolve())) for f in files]
    for lib in libs:
        lib.axon_math_build_id.restype = ct.c_char_p
    builds = [lib.axon_math_build_id().decode() for lib in libs]
    if builds[0] == builds[1]:
        raise RuntimeError("identical math build IDs")
    results = dict(cpu=next(s.split(":", 1)[1].strip() for s in
                            Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name")),
                   affinity=cpus, python=platform.python_version(), numpy=np.__version__, blas=pools[0],
                   build_id=builds, library_sha256=[hashlib.sha256(f.read_bytes()).hexdigest() for f in files],
                   rng_seed=SEED, orders=ORDERS, cases=[])
    rng = np.random.default_rng(SEED)
    for m, n, k in SHAPES:
        for dtype in np.float32, np.float64:
            def aligned(r, s):
                buf = np.empty(r * s * np.dtype(dtype).itemsize + 64, np.uint8)
                return buf[(-buf.ctypes.data % 64):][:r*s*np.dtype(dtype).itemsize].view(dtype).reshape(r, s)

            a, b, c = aligned(m, k), aligned(k, n), aligned(m, n)
            for v in (a, b):
                v[:] = rng.integers(-3, 4, v.shape)
            ref = a.astype(np.float64) @ b.astype(np.float64)
            calls = [bind(lib, a, b, c) for lib in libs] + [lambda: np.matmul(a, b, out=c)]
            runs = []
            for order in [(0, 1, 2), *ORDERS]:
                times = [0] * 3
                for i in order:
                    c.fill(np.nan)
                    f = calls[i]
                    start = perf_counter_ns()
                    status = f()
                    times[i] = perf_counter_ns() - start
                    if (i < 2 and status) or not np.array_equal(c, ref):
                        raise RuntimeError((m, n, k, dtype, i))
                runs.append(times)
            results["cases"].append(dict(shape=[m, n, k], dtype=dtype.__name__,
                                         verified=True, timings_ns=runs[1:]))
            print(m, n, k, dtype.__name__, file=sys.stderr, flush=True)
    json.dump(results, sys.stdout, indent=2)
    print()


def summary(data):
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("m", "n", "k", "dtype", "before_ms", "after_ms", "numpy_ms",
                  "before_over_after", "after_vs_numpy_time_pct", "wins_over_before", "wins_over_numpy"))
    cases = data["cases"]
    if (data["orders"] != list(map(list, ORDERS)) or data["rng_seed"] != SEED or
            len(cases) != 2 * len(SHAPES) or data["blas"]["num_threads"] != 1):
        raise ValueError("protocol mismatch")
    for i, case in enumerate(cases):
        runs = case["timings_ns"]
        if (case["shape"] != list(SHAPES[i//2]) or case["dtype"] != ("float32", "float64")[i % 2]
                or not case["verified"] or len(runs) != len(ORDERS)
                or any(len(row) != 3 or min(row) <= 0 for row in runs)):
            raise ValueError("incomplete measurements")
        before, after, numpy = (statistics.median(t) / 1e6 for t in zip(*runs))
        out.writerow((*case["shape"], case["dtype"], f"{before:.6f}", f"{after:.6f}", f"{numpy:.6f}",
                      f"{before/after:.4f}", f"{100*(after/numpy-1):+.2f}",
                      sum(y < x for x, y, _ in runs), sum(y < z for _, y, z in runs)))


if __name__ == "__main__":
    if len(sys.argv) == 2:
        summary(json.loads(Path(sys.argv[1]).read_text()))
    elif len(sys.argv) == 3:
        measure(list(map(Path, sys.argv[1:])))
    else:
        raise SystemExit("paired.py BEFORE.so AFTER.so > runs.json | paired.py runs.json > summary.csv")
