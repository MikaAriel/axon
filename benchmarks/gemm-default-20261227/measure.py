"""Paired cold and warm Python GEMM measurements. One process per method and pair."""
import argparse
import json
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
from time import perf_counter_ns as now

SIZES = {128: 1000, 256: 100, 512: 32, 1024: 20}


def child(n, precision, method):
    import axon
    import numpy as np
    from threadpoolctl import threadpool_info
    assert len(os.sched_getaffinity(0)) == 1
    providers = [(p["internal_api"], p["architecture"], p["version"], p["num_threads"])
                 for p in threadpool_info() if p["user_api"] == "blas"]
    assert providers and all(p[-1] == 1 for p in providers)
    dtype = np.dtype(precision)
    offset = 16 if n == 512 else 0

    def allocate():
        size = n * n * dtype.itemsize
        raw = np.empty(size + 64, np.uint8)
        i = (offset - raw.ctypes.data) % 64
        return raw[i:i + size].view(dtype).reshape(n, n)

    rng = np.random.default_rng(1729)
    a, b, out = [allocate() for _ in range(3)]
    calls = SIZES[n]
    rt = None
    rows = []
    for block in range(2):
        # No BLAS call before the first timed block. Integer products and
        # partial sums are exactly representable by both precisions.
        for x in (a, b):
            x[:] = rng.integers(-3, 4, size=x.shape, dtype=np.int8)
        out.fill(np.nan)
        begin = now()
        if method == "numpy":
            ready = now()
            for _ in range(calls):
                np.matmul(a, b, out=out)
            end = now()
            kernel, provider = "matmul", "numpy"
        else:
            if rt is None:
                rt = axon.Runtime()
            plan = rt.prepare_matmul(a, b, out=out, expected_calls=calls)
            ready = now()
            for _ in range(calls):
                plan.execute()
            end = now()
            kernel, provider = plan.kernel, plan.provider
            assert json.loads(plan.diagnostics())["calibration_peak_bytes"] == 0
            del plan
        # Independent non-BLAS row checks and full double precision reference.
        np.testing.assert_array_equal(out, a.astype("d") @ b.astype("d"))
        np.testing.assert_array_equal(out[::17], np.einsum("ij,jk->ik", a[::17], b, optimize=False))
        rows.append(dict(total_ns=end - begin, prepare_ns=ready - begin,
                         kernel=kernel, provider=provider, checked=True))
    hw = axon._hardware_profile()
    host = dict(cpu=hw["model"], core=min(os.sched_getaffinity(0)), hypervisor=hw["hypervisor"],
                numpy=np.__version__, python=sys.version.split()[0], blas=providers,
                math=axon.math_build_id, runtime=axon.runtime_build_id)
    print(json.dumps(dict(host=host, rows=rows)))


def report(doc):
    assert doc["schema"] == "axon.gemm.default.v1"
    for case in doc["cases"]:
        pairs = case["pairs"]
        assert len(pairs) == doc["rounds"]
        for block in range(2):
            def values(method):
                records = [p[method][block] for p in pairs]
                assert all(r["checked"] and r["total_ns"] > r["prepare_ns"] >= 0 for r in records)
                return [r["total_ns"] / 1e6 for r in records]
            a, b = values("axon"), values("numpy")
            path = pairs[0]["axon"][block]
            ratio = median(x / y for x, y in zip(a, b))
            print(case["n"], case["dtype"], block, path["provider"], path["kernel"],
                  f"{median(a):.3f} {median(b):.3f} {ratio:.4f} {sum(x<y for x,y in zip(a,b))}/{len(pairs)}")


def run(args):
    assert args.rounds >= 2 and args.rounds % 2 == 0
    doc = dict(schema="axon.gemm.default.v1", rounds=args.rounds, cases=[])
    rng = random.Random(12345)
    for n, calls in SIZES.items():
        for dtype in ("float32", "float64"):
            case = dict(n=n, dtype=dtype, calls=calls, offset=16 if n == 512 else 0, pairs=[])
            for r in range(args.rounds):
                if r % 2 == 0:
                    order = rng.sample(["axon", "numpy"], 2)
                else:
                    order.reverse()
                pair = dict(order=order.copy())
                for method in order:
                    raw = subprocess.check_output([sys.executable, "-B", __file__, "--child",
                                                   str(n), dtype, method], text=True)
                    trial = json.loads(raw)
                    assert doc.setdefault("host", trial["host"]) == trial["host"]
                    pair[method] = trial["rows"]
                case["pairs"].append(pair)
            doc["cases"].append(case)
            print(n, dtype, "complete", flush=True)
    report(doc)
    with args.output.open("x") as handle:
        json.dump(doc, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--child", nargs=3)
    group.add_argument("--report", type=Path)
    group.add_argument("--output", type=Path)
    parser.add_argument("--rounds", type=int, default=6)
    args = parser.parse_args()
    if args.child:
        child(int(args.child[0]), *args.child[1:])
    elif args.report:
        report(json.loads(args.report.read_text()))
    else:
        run(args)
