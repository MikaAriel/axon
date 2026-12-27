#!/usr/bin/env python3
"""Measure a CPU frame (copy, GEMV, RFFT, magnitude and peak) in one process."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
from time import perf_counter_ns as now

PATHS = ("numpy", "separate", "graph")
TONES = (3, 5, 7, 9)
SCHEMA = "axon.signal-frame.v1"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(doc):
    fields = {k: v for k, v in doc.items() if k != "digest"}
    return hashlib.sha256(json.dumps(fields, sort_keys=True, allow_nan=False).encode()).hexdigest()


def schedule(rounds, seed):
    rng = random.Random(seed)
    for r in range(rounds):
        if r % 2 == 0:
            order = rng.sample(PATHS, len(PATHS))
        for name in (order if r % 2 == 0 else reversed(order)):
            yield r, name


def options(size, precision, rounds, samples):
    require(type(size) is int and 32 <= size <= 16384 and not (size & (size-1)), "invalid FFT size")
    require(type(precision) is int and precision in (32, 64), "invalid precision")
    require(type(rounds) is int and 2 <= rounds <= 100 and rounds % 2 == 0, "use 2..100 even rounds")
    require(type(samples) is int and 4 <= samples <= 10000 and samples % 4 == 0, "use a multiple of four samples")


def summary(doc):
    report = {}
    for name in PATHS:
        elapsed = sorted(t for row in doc["runs"] if row["path"] == name for t in row["ns"])
        report[name] = {"p" + str(q): elapsed[(len(elapsed)*q-1)//100] for q in (50, 95, 99, 100)}
    return report


def validate(doc):
    require(doc["schema"] == SCHEMA and digest(doc) == doc["digest"], "invalid signal record")
    n, bits, rounds, samples = (doc[k] for k in ("size", "precision", "rounds", "samples"))
    options(n, bits, rounds, samples)
    require(doc["pool_growths"] == 0 and doc["pool_blocks"] == 4, "pool usage changed")
    require(type(doc["pool_setup_ns"]) is int and doc["pool_setup_ns"] >= 0 and
            doc["input_bytes"] == 3 * n * (bits // 8), "invalid shared buffer accounting")
    require(set(doc["first_frame_ns"]) == set(PATHS) and all(type(x) is int and x > 0
            for x in doc["first_frame_ns"].values()), "invalid first frame")
    require(set(doc["setup_ns"]) == set(PATHS) and all(type(x) is int and x >= 0
            for x in doc["setup_ns"].values()), "invalid preparation")
    require(len(doc["runs"]) == rounds * len(PATHS), "incomplete sweep")
    for row, (r, name) in zip(doc["runs"], schedule(rounds, doc["seed"])):
        require((row["round"], row["path"]) == (r, name), "unexpected order")
        require(len(row["ns"]) == samples and all(type(t) is int and t > 0 for t in row["ns"]),
                "invalid times")
        require(row["peaks"] == list(TONES) * (samples // 4), "peak mismatch")
        require(0 <= row["max_abs_error"] <= n * tolerance(n, bits), "absolute error")
        require(0 <= row["max_relative_l2"] <= tolerance(n, bits), "spectrum mismatch")
    require(summary(doc) == doc["summary_ns"], "summary mismatch")


def tolerance(n, bits):
    return 16 * n.bit_length() * 2.0**(-23 if bits == 32 else -52)


def measure(args):
    n, bits = args.size, args.precision
    options(n, bits, args.rounds, args.samples)
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    import numpy as np
    import axon

    require(int(np.__version__.split(".")[0]) >= 2, "NumPy >= 2 required for FFT out=")
    real, comp = (np.float32, np.complex64) if bits == 32 else (np.float64, np.complex128)
    rng = np.random.default_rng(args.seed)
    weights = np.array([1, -0.5, 0.25], dtype=real)
    frames = []
    for tone in TONES:
        frame = rng.normal(0, 0.01, size=(n, 3)).astype(real)
        frame[:, 0] += np.sin(np.arange(n) * (2*math.pi*tone/n)).astype(real)
        ref = np.fft.rfft(frame.astype(np.float64) @ weights.astype(np.float64))
        frames.append((frame, ref, float(np.linalg.norm(ref))))
    t0 = now()
    pool = axon.BufferPool(block_bytes=3*n*np.dtype(real).itemsize, slots=4)
    x = pool.empty((n, 3), dtype=real)
    work = pool.empty(n, dtype=real)
    spectrum = pool.empty(n//2+1, dtype=comp)
    magnitude = pool.empty(n//2+1, dtype=real)
    for array in (x, work, spectrum, magnitude):
        array.fill(0)
    pool_ns = now() - t0
    t0 = now()
    mat = axon.prepare_matmul(x, weights, out=work)
    fft = axon.prepare_fft(work, spectrum, op="rfft")
    plans_ns = now() - t0
    t0 = now()
    graph = axon.graph([mat, fft])
    graph_ns = now() - t0
    doc = dict(schema=SCHEMA, size=n, precision=bits, rounds=args.rounds, samples=args.samples,
               seed=args.seed, python=platform.python_version(), numpy=np.__version__,
               arch=platform.machine(), cpus=sorted(os.sched_getaffinity(0)),
               math_build=axon.math_build_id, runtime_build=axon.runtime_build_id,
               benchmark_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               kernels=[mat.kernel, fft.kernel], pool_setup_ns=pool_ns, runs=[],
               first_frame_ns={}, input_bytes=x.nbytes,
               setup_ns=dict(numpy=0, separate=plans_ns, graph=plans_ns+graph_ns))

    def numpy_path():
        np.matmul(x, weights, out=work)
        np.fft.rfft(work, out=spectrum)

    def separate():
        mat.execute()
        fft.execute()

    paths = dict(numpy=numpy_path, separate=separate, graph=graph.execute)
    for r, name in schedule(args.rounds, args.seed):
        execute = paths[name]
        times, peaks, worst, max_abs = [], [], 0., 0.
        for i in range(-4, args.samples):
            frame, ref, scale = frames[i % 4]
            start = now()
            np.copyto(x, frame)
            execute()
            np.abs(spectrum, out=magnitude)
            peak = int(np.argmax(magnitude))
            elapsed = now() - start
            delta = spectrum - ref
            error = float(np.linalg.norm(delta)) / scale
            absolute = float(np.max(np.abs(delta)))
            require(peak == TONES[i % 4] and 0 <= error <= tolerance(n, bits)
                    and 0 <= absolute <= n * tolerance(n, bits), "incorrect frame")
            if r == 0 and i == -4:
                doc["first_frame_ns"][name] = elapsed
            if i >= 0:
                worst = max(worst, error)
                max_abs = max(max_abs, absolute)
                times.append(elapsed)
                peaks.append(peak)
        doc["runs"].append(dict(round=r, path=name, ns=times, peaks=peaks,
                                max_relative_l2=worst, max_abs_error=max_abs))
    stats = pool.stats()
    doc.update(summary_ns=summary(doc), pool_growths=stats["growths"], pool_blocks=stats["in_use_blocks"])
    doc["digest"] = digest(doc)
    validate(doc)
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--precision", type=int, default=32)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--seed", type=int, default=924)
    p.add_argument("--check", type=Path)
    args = p.parse_args()
    if args.check:
        doc = json.loads(args.check.read_text())
        validate(doc)
        print(json.dumps(doc["summary_ns"]))
    else:
        print(json.dumps(measure(args), allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, TypeError, KeyError, OSError, ImportError, RuntimeError) as exc:
        sys.exit(f"benchmark_signal: {exc}")
