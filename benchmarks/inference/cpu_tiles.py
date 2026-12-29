#!/usr/bin/env python3
"""Compare native CPU inference on one synthetic residual network.

From the repository root, with NumPy and the inference tools built, run

    PYTHONPATH=python python3 -B benchmarks/inference/cpu_tiles.py build
    PYTHONPATH=python python3 -B benchmarks/inference/cpu_tiles.py build --threads 2

The positional directory contains axon_infer and axon_infer_session. The
default 515 rows leave a three-row tail after four 128-row tiles. Each
variant runs in a fresh process with the same FP32 weights and input. Even
rounds reverse the order. --warmup and --repeats apply to each direct run.
The default path can use SIMD. --threads 2 adds a parallel variant and
allows Session to evaluate two threads. The separate Session smoke uses two
warmups and eight samples. Its validation is not a tail-latency guarantee.

JSON reports native preparation and request times in ns, arena bytes and
process peak RSS in KiB. Linux VmHWM can include the launcher's high-water
mark. The benchmark checks each saved output and its complete FP64 sum.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", BLIS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
import numpy as np
from axon_packed import Graph, Op


SEED = 471
WIDTH = 48
HIDDEN = 64
TILE = 128
TIMES = ("p50_ns", "p95_ns", "p99_ns", "p999_ns", "max_ns")


def fixture(folder, rows):
    rng = np.random.default_rng(SEED)
    graph = Graph((rows, WIDTH))
    x = rng.standard_normal(graph.input.shape, dtype=np.float32)

    def linear(v, a, size):
        w = rng.uniform(-0.15, 0.15, (size, v.shape[1])).astype("<f4")
        bias = rng.uniform(-0.1, 0.1, size).astype("<f4")
        y = graph.emit(Op.BATCH_MATMUL_T, v, graph.weight(w))
        y = graph.emit(Op.ADD_BIAS, y, graph.weight(bias))
        # Accumulate the reference products in double, rounding at FP32
        # graph boundaries. The final normalization uses population variance.
        dot = (a.astype(np.float64) @ w.astype(np.float64).T).astype(np.float32)
        return y, dot + bias

    first, ref = linear(graph.input, x, HIDDEN)
    second, ref = linear(graph.emit(Op.RELU, first), np.maximum(ref, 0), WIDTH)
    residual = graph.emit(Op.ADD, graph.input, second)
    model = folder / "model.axir"
    graph.save(model, graph.emit(Op.LAYER_NORM, residual))
    x.tofile(folder / "input.f32")
    ref = (x + ref).astype(np.float64)
    ref -= ref.mean(axis=1, keepdims=True)
    ref /= np.sqrt(np.mean(ref * ref, axis=1, keepdims=True) + 1e-5)
    artifact = model.read_bytes()
    digest = hashlib.sha256(artifact[64:]).hexdigest()
    if digest != artifact[32:64].hex():
        raise ValueError("invalid synthetic artifact digest")
    return ref.astype(np.float32), digest


def timings(row):
    values = [row[k] for k in TIMES]
    if any(type(t) is not int or t <= 0 for t in values) or values != sorted(values):
        raise ValueError("invalid native latency distribution")
    return dict(zip(TIMES, values))


def run(binary, folder, label, args, reference, digest, *, session=False):
    output = folder / (label + ".f32")
    cmd = [binary, "model.axir", "input.f32", output, *args]
    proc = subprocess.run(cmd, cwd=folder, capture_output=True, timeout=120)
    if proc.returncode:
        raise RuntimeError(f"{label} failed with exit code {proc.returncode}")
    row = json.loads(proc.stdout)
    info = row["explain"] if session else None
    engine = info["engine"] if session else row["diagnostics"]
    if (engine["device"] != -1 or engine["payload_sha256"] != digest or engine["contract"]["failed"]
            or min(row["prepare_ns"], row["rss_kib"]) <= 0):
        raise ValueError(f"{label} invalid device, model or measurements")
    if output.stat().st_size != reference.nbytes:
        raise ValueError(f"{label} output extent mismatch")
    actual = np.fromfile(output, "<f4").reshape(reference.shape)
    if (not np.isfinite(actual).all() or not np.allclose(actual, reference, rtol=1e-4, atol=1e-5)
            or not math.isclose(actual.sum(dtype=np.float64), row["checksum"], abs_tol=1e-6)):
        raise ValueError(f"{label} incorrect output or checksum")

    # Whitelist numerical fields and the selected route. Keep machine
    # details, environment, cache bindings and native logs out of the result.
    result = dict(prepare_ns=row["prepare_ns"], peak_rss_kib=row["rss_kib"],
                  cpu_tile_rows=engine["cpu_tile_rows"], cpu_threads=engine["cpu_threads"],
                  arena_bytes=engine["arena_bytes"], checksum=row["checksum"],
                  max_abs_error=float(np.abs(actual - reference).max()))
    if session:
        validation = info["validation"]
        if (row["synthetic"] or row["async"] or row["request_ns"] <= 0
                or info["machine"]["cuda"] or validation["n"] != 8):
            raise ValueError("unexpected Session path or sample count")
        result.update(selected=info["selected"], request_ns=row["request_ns"],
                      validation=dict(samples=8, warmup=2, **timings(validation)))
    else:
        if row["first_ns"] <= 0:
            raise ValueError(f"{label} invalid first request time")
        result.update(first_ns=row["first_ns"], **timings(row))
    return result


def benchmark(args):
    variants = [("default", []), ("fused", ["--fuse-cpu"]),
                ("tiled", [f"--cpu-tile-rows={TILE}", "--fuse-cpu"])]
    if args.threads == 2:
        variants.append(("parallel", [f"--cpu-tile-rows={TILE}", "--cpu-threads=2", "--fuse-cpu"]))
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        reference, digest = fixture(folder, args.rows)
        measurements = []
        for index in range(args.rounds):
            order = reversed(variants) if index % 2 else variants
            for position, (name, flags) in enumerate(order, 1):
                options = [str(args.warmup), str(args.repeats), "-1", *flags]
                record = run(args.bin_dir / "axon_infer", folder, f"{index+1}-{name}",
                             options, reference, digest)
                tile = TILE if name in ("tiled", "parallel") else 0
                threads = 2 if name == "parallel" else 1
                if record["cpu_tile_rows"] != tile or record["cpu_threads"] != threads:
                    raise ValueError(f"{name} execution settings do not match the request")
                measurements.append(dict(round=index+1, order=position, variant=name, **record))
        session = run(args.bin_dir / "axon_infer_session", folder, "session",
                      ["--device", "cpu", "--cpu-threads", str(args.threads),
                       "--samples", "8", "--warmup", "2"], reference, digest, session=True)
        if not 1 <= session["cpu_threads"] <= args.threads:
            raise ValueError("Session exceeded thread budget")
    return dict(schema="axon.inference.cpu_tiles.v1", seed=SEED, dtype="float32",
                rows=args.rows, width=WIDTH, hidden=HIDDEN, tile_rows=TILE, threads=args.threads,
                warmup=args.warmup, repeats=args.repeats, rounds=args.rounds,
                payload_sha256=digest, measurements=measurements, session=session)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bin_dir", type=Path)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=1)
    parser.add_argument("--rows", type=int, default=515)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    args.bin_dir = args.bin_dir.resolve()
    if not TILE * args.threads <= args.rows <= 2**28 // HIDDEN:
        parser.error("need at least one full tile per thread and a supported FP32 extent")
    if args.rounds <= 0 or not 0 <= args.warmup <= 10**6 or not 1 <= args.repeats <= 10**6:
        parser.error("expected positive rounds and repeats, warmup and repeats limited to 1000000")
    print(json.dumps(benchmark(args), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
