"""Measure setup and execution separately. Default and narrow focus use a
fresh process per path. The narrow grid interleaves calls on identical buffers.
Quantiles include first execution. Verification, reference and poisoning are untimed.
"""
import argparse
import csv
import itertools
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter_ns as now

from verify_cpu_boundary import THREADS, require, unique

SHAPES = ((128, 128, 128), (94240, 32, 7), (1148550, 32, 7))


def collect(shape, provider):
    import axon
    import numpy as np
    m,k,n = shape
    rng = np.random.default_rng(560)
    a,b = [rng.integers(-3, 4, s, dtype='i1').astype('f') for s in ((m,k),(k,n))]
    out = np.empty((m,n), dtype='f')
    out.fill(np.nan)
    t = now()
    if provider == 'numpy':
        op = lambda: np.matmul(a, b, out=out)
        selected = 'numpy'
    else:
        rt=axon.Runtime()
        plan=rt.prepare_matmul(a, b, out, provider=None if provider == 'default' else provider,
                               expected_calls=1000)
        op=plan.execute
        selected=plan.provider
    setup = now()-t
    times=[]
    for i in range(9 if m > 100000 else 33):
        a[0,0] += 1
        t=now()
        y=op()
        times.append(now()-t)
        if i == 0:
            ref = (a.astype('i') @ b.astype('i')).astype('f')
        else:
            ref[0] += b[0]
        if y is not out or not np.array_equal(out,ref):
            raise ValueError('invalid output')
    return dict(shape=shape, provider=provider, selected=selected, setup_ns=setup, first_ns=times[0],
                repeats_ns=times[1:], verified=len(times), steady_ns=median(times[1:]),
                extension=hashlib.sha256(Path(axon.__file__).read_bytes()).hexdigest(),
                affinity=sorted(os.sched_getaffinity(0)))


# Grid comparisons alternate providers on exactly the same arrays. The focus
# sweep uses a fresh interpreter per provider to include cold vendor setup.
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def narrow_cases(kind):
    if kind == "grid":
        return itertools.product((3, 5, 6, 7, 8, 9, 11, 31, 4096, 94240),
                                 (7, 8, 15, 16, 32, 64), range(2, 8), (0, 1))
    return ((m, 32, 7, 0) for m in (4096, 94240, 1148550))


def schedule(config):
    names = ["axon", "numpy"]
    if config["kind"] == "focus":
        names.extend(["default", "auto"])
        if config["blas"]:
            names.extend(["openblas", "onemkl"])
    for case in narrow_cases(config["kind"]):
        for reverse in range(2 if config["kind"] == "focus" else 1):
            yield case, reverse, names[::-1] if reverse else names


def environment(axon, np):
    module = Path(axon.__file__)
    sources = [Path(__file__), module, module.with_name("_axon_policy.py"),
               module.with_name("libaxon_math.so"), module.with_name("libaxon_onemkl.so"),
               module.with_name("libaxon_openblas.so")]
    return dict(sources={f.name: digest(f) for f in sources if f.exists()},
                cpu=next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                          if s.startswith("model name")), os.uname().machine),
                affinity=sorted(os.sched_getaffinity(0)), scheduler=os.sched_getscheduler(0),
                nice=os.nice(0), python=sys.version.split()[0], numpy=np.__version__,
                threads={k: os.environ.get(k) for k in THREADS})


def narrow_case(case, names, config):
    import axon
    import numpy as np

    m, k, n, offset = case
    dtype = np.dtype("float" + str(config["bits"]))
    rng = np.random.default_rng(config["seed"])

    def matrix(rows, cols):
        base = np.empty(rows * cols + 128 // dtype.itemsize, dtype)
        start = (-base.ctypes.data % 64) // dtype.itemsize + offset
        return base[start:start+rows*cols].reshape(rows, cols)

    a, b, out = matrix(m, k), matrix(k, n), matrix(m, n)
    # Both operands have shape-independent streams for the 4096 vs full comparison.
    b[...] = rng.integers(-3, 4, size=b.shape, dtype=np.int8)
    a[...] = rng.integers(-3, 4, size=a.shape, dtype=np.int8)
    ref = (a.astype("i4") @ b.astype("i4")).astype(dtype)
    alignment = [x.ctypes.data % 64 for x in (a, b, out)]
    signature = hashlib.sha256(ref).hexdigest()
    ops, records = {}, {}
    for name in names:
        start = now()
        if name == "numpy":
            ops[name] = lambda: np.matmul(a, b, out=out)
            setup = now() - start
            selected = kernel = reason = "numpy"
        else:
            rt = axon.Runtime(device="cpu", profile=config["profile"])
            plan = rt.prepare_matmul(a, b, out, provider=None if name == "default" else name,
                                     expected_calls=config["calls"])
            ops[name] = plan.execute
            setup = now() - start
            selected, kernel, reason = plan.provider, plan.kernel, rt.last_selection["reason"]
        records[name] = dict(selected=selected, kernel=kernel, reason=reason, alignment=alignment,
                             reference=signature, setup_ns=setup, ns=[], verified=0)
    for i in range(config["calls"]):
        sign = 1 if i % 2 == 0 else -1
        a[0, 0] += sign
        ref[0] += sign*b[0]
        for name in (reversed(names) if i % 2 else names):
            out.fill(np.nan)
            op = ops[name]
            start = now()
            y = op()
            elapsed = now() - start
            if y is not out or not np.array_equal(out, ref):
                raise ValueError(f"invalid narrow result {case} {name} {i}")
            records[name]["ns"].append(elapsed)
            records[name]["verified"] += 1
    return records


def narrow_collect(config):
    import axon
    import numpy as np
    doc = dict(config=config, environment=environment(axon, np), groups=[])
    for case, reverse, names in schedule(config):
        if config["kind"] == "grid":
            records = narrow_case(case, names, config)
        else:
            records = {}
            for name in names:
                args = [sys.executable, "-B", __file__, "--worker", json.dumps([case, name, config])]
                env, data = json.loads(subprocess.check_output(args))
                require(env == doc["environment"], "worker environment changed")
                records.update(data)
        doc["groups"].append(dict(case=list(case), reverse=reverse, records=records))
    return doc


def narrow_summary(doc):
    config, env = doc["config"], doc["environment"]
    kind, bits, calls = config["kind"], config["bits"], config["calls"]
    require(kind in ("grid", "focus") and bits in (32, 64) and 2 <= calls <= 10000 and calls % 2 == 0
            and config["profile"] == ("off" if kind == "grid" else "auto")
            and config["deadline_ns"] >= 0 and (not config["blas"] or kind == "focus"),
            "invalid sweep configuration")
    require(env["sources"][Path(__file__).name] == digest(__file__) and env["threads"] == THREADS
            and len(env["affinity"]) == 1 and any(k.startswith("axon.") for k in env["sources"]),
            "mismatched collector or environment")
    fingerprints = {}
    for (case, reverse, names), group in zip(schedule(config), doc["groups"], strict=True):
        m, k, n, offset = case
        records = group["records"]
        require(group["case"] == list(case) and group["reverse"] == reverse and list(records) == names,
                "incomplete or reordered sweep")
        for name in names:
            row = records[name]
            ns = row["ns"]
            fingerprint = row["reference"]
            require(row["verified"] == calls == len(ns) and all(type(t) is int and t > 0 for t in ns)
                    and row["setup_ns"] > 0 and row["alignment"] == [offset*(bits//8)]*3
                    and len(fingerprint) == 64 and fingerprints.setdefault(case, fingerprint) == fingerprint
                    and row["kernel"] and row["selected"] in ("numpy", "axon", "openblas", "onemkl")
                    and (name in ("default", "auto") and row["selected"] != "numpy" or name == row["selected"]),
                    "wrong timings, provider, alignment, or reference")
            ordered = sorted(ns)
            total = row["setup_ns"] + sum(ns)
            numpy = records["numpy"]
            deadline = config["deadline_ns"]
            yield dict(m=m, k=k, n=n, bits=bits, offset_bytes=row["alignment"][0], reverse=reverse,
                       requested=name, selected=row["selected"], kernel=row["kernel"], reason=row["reason"],
                       calls=calls, verified=row["verified"], setup_ns=row["setup_ns"], first_ns=ns[0],
                       p50_ns=median(ns), p95_ns=ordered[(95*calls-1)//100],
                       p99_ns=ordered[(99*calls-1)//100], p999_ns=ordered[(999*calls-1)//1000],
                       max_ns=max(ns), total_ns=total, deadline_ns=deadline or "",
                       misses=sum(t > deadline for t in ns) if deadline else "",
                       total_vs_numpy=round(total/(numpy["setup_ns"]+sum(numpy["ns"])), 6))


def narrow_cli(parser, args):
    if args.verify:
        doc = json.loads(args.verify.read_bytes(), object_pairs_hook=unique)
        fingerprint = doc.pop("sha256")
    else:
        if args.worker:
            import axon
            import numpy as np
            case, name, config = json.loads(args.worker)
            print(json.dumps((environment(axon, np), narrow_case(case, [name], config))))
            return
        if not args.output or args.output.exists():
            parser.error("supply a new --output file")
        calls = args.calls if args.calls is not None else (8 if args.narrow == "grid" else 32)
        if (args.blas and args.narrow != "focus") or not 2 <= calls <= 10000 or calls % 2 or args.deadline_ns < 0:
            parser.error("use even --calls 2..10000, nonnegative deadline and --blas only with --narrow focus")
        config = dict(kind=args.narrow, profile="off" if args.narrow == "grid" else "auto",
                      calls=calls, bits=args.bits, blas=args.blas, seed=560, deadline_ns=args.deadline_ns)
        doc = narrow_collect(config)
    checksum = hashlib.sha256(json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if args.verify:
        require(checksum == fingerprint, "altered provider result")
    rows = list(narrow_summary(doc))
    if not args.verify:
        with args.output.open("x") as output:
            json.dump(dict(doc, sha256=checksum), output, separators=(",", ":"), allow_nan=False)
    if args.csv:
        with args.csv.open("x", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(dict(conditions=len(rows), verified=sum(r["verified"] for r in rows))))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', nargs=2)
    parser.add_argument('--output',type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--narrow", choices=("grid", "focus"), help="pair AXON and NumPy or compare cold plans")
    mode.add_argument("--verify", type=Path, help="verify a narrow JSON file offline")
    mode.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--bits", choices=(32, 64), default=32, type=int)
    parser.add_argument("--calls", type=int, help="even calls per plan, including first (grid 8, focus 32)")
    parser.add_argument("--deadline-ns", type=int, default=0, help="report call overruns, zero disables")
    parser.add_argument("--blas", action="store_true", help="include explicit OpenBLAS and oneMKL in focus")
    parser.add_argument("--csv", type=Path, help="save per-condition narrow summary")
    args=parser.parse_args()
    if args.verify:
        return narrow_cli(parser, args)
    if args.run:
        print(json.dumps(collect(SHAPES[int(args.run[0])],args.run[1])))
        return
    if len(os.sched_getaffinity(0)) != 1 or any(os.environ.get(k) != '1' for k in
            ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS')):
        parser.error('one CPU, one thread required')
    if args.narrow or args.worker:
        return narrow_cli(parser, args)
    with args.output.open('x') as f:
        for index in range(len(SHAPES)):
            for provider in ('axon','numpy','openblas','onemkl','auto','default'):
                result=json.loads(subprocess.check_output([sys.executable,'-B',__file__,'--run',
                                                            str(index),provider]))
                print(json.dumps(result), file=f, flush=True)


if __name__=='__main__':
    main()
