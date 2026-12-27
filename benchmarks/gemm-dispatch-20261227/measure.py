"""Compare default, calibrated and restored CPU paths with the same live operands."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns as now
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parents[1] / "tools"))
from benchmark_python import THREAD_KEYS, fingerprint, get_boot_token, get_environment, inputs

CALLS = 1000
BASE = ("numpy", "auto", "openblas", "onemkl", "tune", "disk_all", "disk_builtin")
PRECISIONS = (32, 64)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def workload(bits):
    return SimpleNamespace(batch=1, rows=128, cols=128, k=128, seed=1729, precision=bits)


def schedule(rounds, haswell):
    rng = random.Random(729)
    modes = BASE + (("numpy_haswell",) if haswell else ())
    for r in range(rounds):
        if not r % 2:
            order = rng.sample([(b, m) for b in PRECISIONS for m in modes], 2 * len(modes))
        for bits, mode in (order if not r % 2 else reversed(order)):
            yield r, bits, mode


def trial(bits, mode, directory):
    import numpy as np
    import axon

    env = get_environment(axon, np)
    check(len(env["allowed_cpus"]) == 1 and len(env["blas"]) == 1
          and env["blas"][0]["num_threads"] == 1, "require one pinned CPU and one BLAS thread")
    if mode == "numpy_haswell":
        check(env["blas"][0]["architecture"] == "Haswell", "OpenBLAS override did not apply")
    a, b, out, ref = inputs(np, workload(bits))
    a, out, ref = a[0], out[0], ref[0]
    check(all(x.ctypes.data % 64 == 0 for x in (a, b, out)), "misaligned input")
    np.testing.assert_array_equal(ref, ref)
    stages = []
    rt = None
    matmul = np.matmul
    seed = mode.startswith("seed_")
    numpy = mode.startswith("numpy")
    cache = mode.startswith("disk_")
    for phase in range(1 if seed else 2):
        # Change both operands between groups with the original allocation and layout.
        if phase:
            a[0, 0] += 1
            b[1, 0] -= 1
            ref = np.einsum("mk,kn->mn", a, b, dtype=np.float64)
        out.fill(np.nan)
        start = now()
        if not numpy:
            if rt is None:
                options = {}
                if seed or cache:
                    options.update(cache_directory=directory, calibrate=seed, cache_only=cache, tune_kernels=True)
                elif mode == "tune":
                    options.update(calibrate=True, tune_kernels=True)
                rt = axon.Runtime(**options)
            vendor = mode if mode in ("onemkl", "openblas") else None
            plan = rt.prepare_matmul(a, b, out=out, expected_calls=CALLS, provider=vendor)
            begin = now()
            plan.execute()
            once = now()
            for _ in range(CALLS - 1):
                plan.execute()
        else:
            begin = start
            matmul(a, b, out=out)
            once = now()
            for _ in range(CALLS - 1):
                matmul(a, b, out=out)
        done = now()
        info = dict(provider="numpy", kernel=env["blas"][0]["architecture"])
        released = 0
        if not numpy:
            diag = json.loads(plan.diagnostics())
            info = {k: diag[k] for k in ("provider", "kernel", "kernel_cache", "cache", "reason")}
            check((plan.provider, plan.kernel) == (info["provider"], info["kernel"]), "dispatch mismatch")
            info["plan_cache"] = rt.last_selection["cache"]
            for v in ("openblas", "onemkl"):
                cand = diag["candidates"][v]
                info[v] = {k: cand.get(k) for k in ("prepare_ns", "fingerprint_ns", "binary_bytes", "reason")}
            before_del = now()
            del plan
            released = now() - before_del
            if phase == 1 or seed:
                before_del = now()
                del rt
                released += now() - before_del
        np.testing.assert_array_equal(out, ref)
        stages.append(dict(prepare_ns=begin-start, first_call_ns=once-begin, rest_ns=done-once,
                           release_ns=released, total_ns=done-start+released, selection=info, verified=True))
    return dict(bits=bits, mode=mode, env=env, boot=get_boot_token(), stages=stages)


def collect(args):
    os.sched_setaffinity(0, {args.cpu})
    import axon
    root = Path(axon.__file__).resolve().parent
    files = [Path(axon.__file__).resolve(), *root.glob("_axon*.py"),
             *(root / f"libaxon_{name}.so" for name in ("math", "onemkl", "openblas"))]
    check(args.rounds >= 2 and args.rounds % 2 == 0, "use an even number of rounds")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    report = dict(calls=CALLS, rounds=args.rounds, haswell=args.haswell, binaries=hashes,
                  script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), seeds=[], trials=[])
    with TemporaryDirectory() as work:
        # Use a scratch copy without optional provider modules ONLY to collect
        # the standalone built-in calibration. All timed readers have all providers.
        lib = Path(work) / "builtin"
        lib.mkdir()
        for f in files:
            if f.name not in ("libaxon_openblas.so", "libaxon_onemkl.so"):
                shutil.copy2(f, lib)
        def run(bits, mode):
            env = dict(os.environ, **dict.fromkeys(THREAD_KEYS, "1"))
            for name in ("AXON_PYTHON_PROFILE", "OPENBLAS_CORETYPE"):
                env.pop(name, None)
            if mode == "seed_builtin":
                for name in ("LD_LIBRARY_PATH", "PYTHONPATH"):
                    env[name] = str(lib) + os.pathsep + env.get(name, "")
            if mode == "numpy_haswell":
                env["OPENBLAS_CORETYPE"] = "HASWELL"
            cache = Path(work) / (str(bits) + "-" + mode.split("_")[-1])
            if mode.startswith("seed_"):
                cache.mkdir(mode=0o700)
            cmd = [sys.executable, "-B", __file__, "--worker", str(bits), mode, str(cache)]
            return json.loads(subprocess.check_output(cmd, env=env))
        for bits in PRECISIONS:
            for case in ("seed_builtin", "seed_all"):
                report["seeds"].append(run(bits, case))
        for r, bits, mode in schedule(args.rounds, args.haswell):
            item = run(bits, mode)
            item["round"] = r
            report["trials"].append(item)
            print(r, bits, mode, item["stages"][0]["selection"]["kernel"],
                  item["stages"][0]["total_ns"], file=sys.stderr, flush=True)
    report["fingerprint"] = fingerprint(report)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu", type=int)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--haswell", action="store_true", help="extra NumPy control on an AVX2-capable CPU")
    ap.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        bits, mode, directory = args.worker
        result = trial(int(bits), mode, directory)
    else:
        if args.cpu not in os.sched_getaffinity(0):
            ap.error("choose one allowed CPU with --cpu")
        result = collect(args)
    print(json.dumps(result, allow_nan=False))
