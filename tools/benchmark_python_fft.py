#!/usr/bin/env python3
"""Time prepared AXON CPU FFTs and NumPy with reusable arrays when available."""
import argparse
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import platform
import random
from statistics import median
import sys
from time import perf_counter_ns
from timeit import Timer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from _axon_environment import get_boot_token, get_environment
sys.path.pop(0)

if __package__:
    from .benchmark_python import fingerprint
else:
    from benchmark_python import fingerprint

SCHEMA = "axon.python-fft.v1"
OPS = ("fft", "ifft", "rfft", "irfft")
PROVIDERS = ("axon", "auto", "onemkl")


def error_limit(n, precision, peak):
    # Scale by transform depth and reference magnitude, including for bins near zero.
    epsilon = 2.0 ** (-23 if precision == 32 else -52)
    return 8 * epsilon * n.bit_length() * max(1.0, peak)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_fft(doc):
    """Check completeness, numerical error and the reported per-call medians."""
    require(isinstance(doc, dict) and doc.get("schema") == SCHEMA and doc.get("verified") is True
            and doc.get("status") == "complete", "unexpected or incomplete FFT measurement")
    try:
        require(doc["fingerprint"] == fingerprint(doc), "FFT report fingerprint mismatch")
        for key in ("python", "numpy", "arch", "math_build_id"):
            require(isinstance(doc[key], str) and doc[key], f"missing {key}")
        conditions = doc["conditions"]
        require(all(doc[key] == conditions[key] for key in ("numpy", "arch", "math_build_id", "allowed_cpus"))
                and len(conditions["extension_sha256"]) == len(doc["benchmark_sha256"]) == 64
                and conditions["layout"] == "C"
                and type(doc["quick"]) is bool, "FFT environment mismatch")
        token = doc["boot_token"]
        require(token is None or isinstance(token, str) and len(token) == 64
                and all(c in "0123456789abcdef" for c in token), "invalid FFT boot token")
        require(doc["blas_threads_requested"] == 1, "unexpected thread setting")
        require(type(doc["seed"]) is int and doc["seed"] >= 0, "invalid seed")
        require(doc["requested_provider"] in PROVIDERS, "unknown FFT provider")
        rounds, iterations = doc["rounds"], doc["iterations"]
        require(all(type(x) is int and x > 0 for x in (rounds, iterations)), "invalid FFT timing counts")
        for key in ("ops", "lengths", "precisions", "allowed_cpus"):
            v = doc[key]
            require(type(v) is list and v and len(set(v)) == len(v), f"invalid {key}")
        require(all(type(i) is int and i >= 0 for i in doc["allowed_cpus"]), "invalid CPU")
        require(all(type(n) is int and n > 0 and not n & (n - 1) for n in doc["lengths"]), "invalid length")
        require(all(type(p) is int and p in (32, 64) for p in doc["precisions"]), "invalid precision")
        require(set(doc["ops"]) <= set(OPS), "unknown transform")
        pending = set(product(doc["ops"], doc["precisions"], doc["lengths"]))
        require(type(doc["results"]) is list, "missing FFT results")
        for row in doc["results"]:
            op, precision, n = row["op"], row["precision"], row["n"]
            require((op, precision, n) in pending, "duplicate or unexpected FFT measurement")
            pending.remove((op, precision, n))
            require(row["provider"] in ("axon", "onemkl") and
                    doc["requested_provider"] in ("auto", row["provider"]), "wrong provider")
            require(isinstance(row["kernel"], str) and row["kernel"] and
                    type(row["numpy_out"]) is bool, "missing kernel or NumPy output mode")
            require(type(row["prepare_ns"]) is int and row["prepare_ns"] > 0, "invalid preparation time")
            peak, error = row["reference_peak"], row["max_abs_error"]
            require(all(type(x) in (float, int) and math.isfinite(x) and x >= 0 for x in (peak, error))
                    and error <= error_limit(n, precision, peak), "FFT output error exceeds tolerance")
            for method in ("numpy", "prepared"):
                values = row["samples_ns"][method]
                require(type(values) is list and len(values) == rounds and
                        all(type(v) is int and v > 0 for v in values), "invalid FFT timing samples")
                require(row["median_ns"][method] == median(values) / iterations, "incorrect FFT median")
        require(not pending, "missing FFT cases")
    except (TypeError, KeyError, AttributeError, OverflowError) as exc:
        raise ValueError("malformed FFT measurement") from exc
    return True


def measure_case(args, np, axon, rng, shuffle, op, precision, n):
    real = np.float32 if precision == 32 else np.float64
    complex_type = np.complex64 if precision == 32 else np.complex128
    size = n // 2 + 1 if op == "irfft" else n
    x = rng.standard_normal(size).astype(real)
    if op != "rfft":
        x = (x + 1j * rng.standard_normal(size)).astype(complex_type)
    original = x.copy()
    out = np.empty(n // 2 + 1 if op == "rfft" else n, real if op == "irfft" else complex_type)
    fn = getattr(np.fft, op)
    expected = fn(x.astype(np.float64 if op == "rfft" else np.complex128), n=n)
    peak = float(np.max(np.abs(expected)))
    # NumPy 2.0 added the out= keyword. Earlier versions allocate per call.
    numpy_out = np.lib.NumpyVersion(np.__version__) >= "2.0.0"
    start = perf_counter_ns()
    plan = axon.prepare_fft(x, out=out, n=n, op=op, provider=args.provider)
    setup = perf_counter_ns() - start
    prepared = Timer("native()", globals={"native": plan.execute})
    numpy_timer = Timer("fn(x, n=n, out=out)" if numpy_out else "fn(x, n=n)",
                        globals=dict(fn=fn, x=x, n=n, out=out))
    timers = {"prepared": prepared, "numpy": numpy_timer}
    samples = {key: [] for key in timers}
    errors = []
    order = list(timers)
    for r in range(args.rounds + 1):
        shuffle.shuffle(order)
        for key in order:
            out.fill(np.nan)
            elapsed = timers[key].timeit(args.iterations if r else 3)
            if r:
                samples[key].append(round(elapsed * 1e9))
            actual = out if key == "prepared" or numpy_out else fn(x, n=n)
            np.testing.assert_array_equal(x, original, err_msg="FFT modified its input")
            error = float(np.max(np.abs(actual - expected)))
            require(error <= error_limit(n, precision, peak), f"{key} {op} failed (max error {error})")
            if key == "prepared":
                errors.append(error)
    return dict(op=op, precision=precision, n=n, provider=plan.provider, kernel=plan.kernel,
                prepare_ns=setup, numpy_out=numpy_out, reference_peak=peak, max_abs_error=max(errors),
                samples_ns=samples, median_ns={k: median(v) / args.iterations for k, v in samples.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--lengths", type=int, nargs="+")
    parser.add_argument("--precision", type=int, nargs="+", choices=(32, 64), default=[32, 64])
    parser.add_argument("--ops", choices=OPS, nargs="+", default=list(OPS))
    parser.add_argument("--provider", choices=PROVIDERS, default="axon")
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    if args.rounds is None:
        args.rounds = 3 if args.quick else 7
    if args.iterations is None:
        args.iterations = 30 if args.quick else 100
    if args.lengths is None:
        args.lengths = [256, 1024] if args.quick else [64, 256, 1024, 4096, 16384]
    if args.rounds < 1 or args.iterations < 1 or args.seed < 0:
        parser.error("positive rounds and iterations and a nonnegative seed are required")
    if any(n < 1 or n & (n - 1) for n in args.lengths):
        parser.error("FFT lengths must be positive powers of two")
    if any(len(set(v)) != len(v) for v in (args.precision, args.ops, args.lengths)):
        parser.error("do not repeat test conditions")
    if args.cpu is not None:
        if args.cpu not in os.sched_getaffinity(0):
            parser.error("CPU is outside the allowed mask")
        os.sched_setaffinity(0, {args.cpu})
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    try:
        import numpy as np
        import axon
    except ImportError as exc:
        parser.error(str(exc))
    if not hasattr(axon, "prepare_fft"):
        parser.error("set PYTHONPATH to the built axon extension directory")
    rng, shuffle = np.random.default_rng(args.seed), random.Random(args.seed)
    doc = dict(schema=SCHEMA, status="complete", python=platform.python_version(),
               verified=True, quick=args.quick, boot_token=get_boot_token(),
               benchmark_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               numpy=np.__version__, arch=platform.machine(), allowed_cpus=sorted(os.sched_getaffinity(0)),
               blas_threads_requested=1, math_build_id=axon.math_build_id, seed=args.seed,
               rounds=args.rounds, iterations=args.iterations, lengths=args.lengths, precisions=args.precision,
               ops=args.ops, requested_provider=args.provider)
    try:
        doc["results"] = [measure_case(args, np, axon, rng, shuffle, *case)
                          for case in product(args.ops, args.precision, args.lengths)]
        doc["conditions"] = get_environment(axon, np)
        doc["fingerprint"] = fingerprint(doc)
        validate_fft(doc)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(doc, indent=2, allow_nan=False))
        return
    if args.quick:
        print("Quick functional check only")
    print("Operation FP     N  Provider Kernel           Setup (us)  AXON (us)  NumPy (us) NumPy out")
    for row in doc["results"]:
        times = row["median_ns"]
        print(f"{row['op']:<8} {row['precision']} {row['n']:6}  {row['provider']:<8} "
              f"{row['kernel']:<16} {row['prepare_ns']/1000:10.2f} {times['prepared']/1000:10.3f} "
              f"{times['numpy']/1000:11.3f} {row['numpy_out']}")


if __name__ == "__main__":
    main()
