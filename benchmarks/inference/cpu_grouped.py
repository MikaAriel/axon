#!/usr/bin/env python3
"""Compare grouped CPU matrix products with a changing right operand.

    PYTHONPATH=python python3 -B benchmarks/inference/cpu_grouped.py build
    PYTHONPATH=python python3 -B benchmarks/inference/cpu_grouped.py build \
        --warmup 1 --repeats 3 --rounds 1

The directory must contain axon_infer and axon_infer_session. One synthetic
FP32 input supplies Q, K and V by column slices. Each group computes
softmax(Q @ K.T) @ V with no mask or scale. K is an input-derived operand,
not a constant weight. The input is identical across calls and processes.
Each direct run measures preparation, the first call and warm calls through
full output consumption. Even rounds reverse the process order. A separate
Session smoke reports its chosen route and one request after validation.

All times are ns. Linux peak RSS in KiB can include the launcher's high-water
mark. For fewer than 1,000 samples p99.9 equals the observed maximum. Use
short runs for correctness only. Requesting fusion does not establish that
the processor or shape supports the optimized kernel. On a supported build,
--require-direct checks that the fused run avoids the transpose workspace.
The default accepts a reported zero count on other CPUs.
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


SEED = 5731
TIMES = ("p50_ns", "p95_ns", "p99_ns", "p999_ns", "max_ns")


def fixture(folder, groups, tokens, width):
    graph = Graph((groups * tokens, 3 * width))
    q, k, v = (graph.emit(Op.SLICE_COLS, graph.input, batches=width, scale=i * width)
               for i in range(3))
    logits = graph.emit(Op.BATCH_MATMUL_T, q, k, batches=groups)
    probabilities = graph.emit(Op.SOFTMAX, logits)
    output = graph.emit(Op.BATCH_MATMUL, probabilities, v, batches=groups)
    model = folder / "model.axir"
    graph.save(model, output)
    data = model.read_bytes()
    digest = hashlib.sha256(data[64:]).hexdigest()
    if digest != data[32:64].hex():
        raise ValueError("synthetic model payload mismatch")

    rng = np.random.default_rng(SEED)
    x = rng.uniform(-0.5, 0.5, graph.input.shape).astype("<f4")
    x.tofile(folder / "input.f32")
    # Independent grouped reference with double accumulation and FP32
    # rounding at each graph boundary.
    q, k, v = np.split(x.astype(np.float64).reshape(groups, tokens, 3 * width), 3, axis=-1)
    scores = np.einsum("gid,gjd->gij", q, k).astype(np.float32).astype(np.float64)
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    prob = (exp / exp.sum(axis=-1, keepdims=True)).astype(np.float32)
    ref = np.einsum("gij,gjd->gid", prob, v).astype("<f4").reshape(output.shape)
    return ref, digest, hashlib.sha256(x).hexdigest()


def timings(row):
    values = [row[key] for key in TIMES]
    if any(type(t) is not int or t <= 0 for t in values) or values != sorted(values):
        raise ValueError("invalid native latency distribution")
    return dict(zip(TIMES, values))


def run(binary, folder, label, options, expected, digest, *, session=False):
    output = folder / (label + ".f32")
    cmd = [binary, "model.axir", "input.f32", output, *options]
    proc = subprocess.run(cmd, cwd=folder, capture_output=True, timeout=120)
    if proc.returncode:
        raise RuntimeError(f"{label} failed with exit code {proc.returncode}")
    row = json.loads(proc.stdout)
    info = row["explain"] if session else None
    engine = info["engine"] if session else row["diagnostics"]
    backend = engine["backend"]
    if (engine["device"] != -1 or engine["cpu_threads"] != 1 or engine["cpu_tile_rows"]
            or backend["kind"] != "cpu" or engine["payload_sha256"] != digest
            or engine["contract"]["failed"] or min(row["prepare_ns"], row["rss_kib"]) <= 0):
        raise ValueError(f"{label} invalid CPU route, model or measurements")
    if output.stat().st_size != expected.nbytes:
        raise ValueError(f"{label} invalid output extent")
    result = np.fromfile(output, "<f4").reshape(expected.shape)
    if (not np.isfinite(result).all() or not np.allclose(result, expected, rtol=1e-4, atol=1e-5)
            or not math.isclose(result.sum(dtype=np.float64), row["checksum"], abs_tol=1e-6)):
        raise ValueError(f"{label} output or checksum mismatch")

    # Only publish the selected route and numerical results. Do not copy
    # native diagnostics, which include host and profile identifiers.
    direct = backend.get("direct_grouped")
    if type(direct) is not int or direct not in (0, 1):
        raise ValueError(f"{label} invalid direct grouped kernel count")
    record = dict(direct_grouped=direct, prepare_ns=row["prepare_ns"], peak_rss_kib=row["rss_kib"],
                  arena_bytes=engine["arena_bytes"], parity_probes=engine["parity_probes"],
                  checksum=row["checksum"], max_abs_error=float(np.abs(result - expected).max()))
    if session:
        validation = info["validation"]
        if (row["synthetic"] or row["async"] or row["request_ns"] <= 0
                or info["machine"]["cuda"] or validation["n"] != 8):
            raise ValueError("unexpected Session route or validation window")
        record.update(selected=info["selected"], request_ns=row["request_ns"],
                      validation=dict(samples=8, warmup=2, **timings(validation)))
    else:
        fused = "--fuse-cpu" in options
        if not fused and direct:
            raise ValueError("default run unexpectedly used a direct grouped kernel")
        if row["first_ns"] <= 0 or engine["parity_probes"] != (2 if fused else 0):
            raise ValueError(f"{label} missing first call or unexpected probe count")
        record.update(first_ns=row["first_ns"], **timings(row))
    return record


def benchmark(args):
    variants = [("default", []), ("fused", ["--fuse-cpu"])]
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        expected, digest, input_digest = fixture(folder, args.groups, args.tokens, args.width)
        measurements = []
        for index in range(args.rounds):
            order = reversed(variants) if index % 2 else variants
            for position, (name, flags) in enumerate(order, 1):
                record = run(args.bin_dir / "axon_infer", folder, f"{index+1}-{name}",
                             [str(args.warmup), str(args.repeats), "-1", *flags], expected, digest)
                measurements.append(dict(round=index+1, order=position, variant=name, **record))
            pair = {r["variant"]: r for r in measurements[-2:]}
            fused = pair["fused"]
            saved = pair["default"]["arena_bytes"] - fused["arena_bytes"]
            fused["arena_saved_bytes"] = saved
            if args.require_direct and (not fused["direct_grouped"] or saved != args.tokens * args.width * 4):
                raise ValueError("direct grouped kernel or single-panel scratch saving missing")
        session = run(args.bin_dir / "axon_infer_session", folder, "session",
                      ["--device", "cpu", "--samples", "8", "--warmup", "2"],
                      expected, digest, session=True)
    return dict(schema="axon.inference.cpu_grouped.v1", dtype="float32", seed=SEED,
                groups=args.groups, tokens=args.tokens, width=args.width,
                warmup=args.warmup, repeats=args.repeats, rounds=args.rounds,
                payload_sha256=digest, input_sha256=input_digest, measurements=measurements,
                session=session)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bin_dir", type=Path)
    parser.add_argument("--require-direct", action="store_true")
    parser.add_argument("--groups", type=int, default=6)
    parser.add_argument("--tokens", type=int, default=29)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    args.bin_dir = args.bin_dir.resolve()
    if min(args.groups, args.tokens, args.width) < 1:
        parser.error("group, token and width dimensions must be positive")
    if args.rounds <= 0 or not 0 <= args.warmup <= 10**6 or not 1 <= args.repeats <= 10**6:
        parser.error("expected positive rounds and repeats, warmup and repeats limited to 1000000")
    print(json.dumps(benchmark(args), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
