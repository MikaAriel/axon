"""Isolate the inner multiply from per-call binding, validation and dispatch."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter_ns as now

from measure import inputs, workload, fingerprint, check, get_boot_token, get_environment, PRECISIONS, HERE


def run(cpu, probe):
    os.sched_setaffinity(0, {cpu})
    import numpy as np
    import axon
    raw = ct.CDLL(str(probe.resolve())).measure_gemm
    raw.argtypes = [ct.c_uint] * 3 + [ct.c_void_p] * 3 + [ct.POINTER(ct.c_uint64)]
    raw.restype = ct.c_char_p
    conditions = get_environment(axon, np)
    check(len(conditions["blas"]) == 1 and conditions["blas"][0]["num_threads"] == 1, "BLAS threads")
    math_libs = {Path(line.split(maxsplit=5)[5].strip()) for line in Path("/proc/self/maps").read_text().splitlines()
                 if line.endswith("/libaxon_math.so")}
    check(len(math_libs) == 1, "ambiguous math DSO")
    files = [Path(__file__), HERE / "repeat.cpp", probe, next(iter(math_libs))]
    out_doc = dict(env=conditions, boot=get_boot_token(), rounds=20, calls=256, trials=[],
                   binaries={p.name: sha256(p.read_bytes()).hexdigest() for p in files})
    order = random.Random(241)
    for bits in PRECISIONS:
        a, b, c, expected = inputs(np, workload(bits))
        a, c, expected = a[0], c[0], expected[0]
        for x in (a, b, c):
            check(x.shape == (128, 128) and x.dtype.itemsize == bits//8 and x.flags.c_contiguous
                  and x.ctypes.data % 64 == 0, "invalid fixed native layout")
        check(not any(np.shares_memory(x, y) for x, y in ((a, b), (a, c), (b, c))), "alias")
        ptrs = [x.ctypes.data for x in (a, b, c)]
        plan = axon.Runtime().prepare_matmul(a, b, out=c, expected_calls=1000)
        check(plan.kernel == "avx2_fma", "unexpected default")
        def measure(name, count):
            c.fill(np.nan)
            if name == "numpy":
                multiply = np.matmul
                start = now()
                for _ in range(count):
                    multiply(a, b, out=c)
                elapsed = now() - start
            elif name == "plan":
                start = now()
                for _ in range(count):
                    plan.execute()
                elapsed = now() - start
            else:
                duration = ct.c_uint64()
                kernel = raw(bits, int(name), count, *ptrs, ct.byref(duration))
                if not kernel:
                    return None
                elapsed = duration.value
                name = kernel.decode("ascii")
            np.testing.assert_array_equal(c, expected)
            return dict(bits=bits, path=name, ns=elapsed, verified=True)
        modes = [m for m in ("numpy", "plan", "0", "4", "6", "8") if measure(m, 32)]
        for index in range(out_doc["rounds"]):
            if not index % 2:
                order.shuffle(modes)
            for mode in (modes if not index % 2 else reversed(modes)):
                out_doc["trials"].append(dict(round=index, **measure(mode, out_doc["calls"])))
    out_doc["fingerprint"] = fingerprint(out_doc)
    return out_doc


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu", required=True, type=int)
    ap.add_argument("--probe", required=True, type=Path)
    args = ap.parse_args()
    check(args.cpu in os.sched_getaffinity(0), "CPU is outside process affinity")
    print(json.dumps(run(args.cpu, args.probe), allow_nan=False))
