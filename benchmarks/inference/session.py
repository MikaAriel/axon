#!/usr/bin/env python3
"""Measure CPU Session calibration and one real request per synthetic GEMM variant."""

import argparse
from contextlib import chdir
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", TORCHINDUCTOR_COMPILE_THREADS="1")
import compare
import numpy as np

SHAPE = (8, 64)
WARMUP = 32
DEADLINE_US = 100_000
TIMES = ("p50_ns", "p95_ns", "p99_ns", "p999_ns", "max_ns")


def measure(binary, samples, mode, mixed, ref):
    strict = mode == "strict"
    load = "mixed" if mixed else "solo"
    output = Path(f"{mode}-{load}.out")
    trace = output.with_suffix(".trace")
    cmd = [binary, "model.axir", "input0", output, "--shape", "8x64", "--samples", str(samples),
           "--warmup", str(WARMUP), "--mode", mode, "--trace", trace]
    if strict:
        cmd += ["--deadline-us", str(DEADLINE_US), "--concurrency", "2", "--async"]
    if mixed:
        cmd += ["--background", "--contention", load]
    proc = subprocess.run(cmd, capture_output=True, env=dict(os.environ, PYTHONPATH="", PYTHONHOME=""),
                          timeout=60)
    if proc.returncode:
        raise ValueError(f"{mode}/{load} rejected or failed (exit {proc.returncode})")
    row = json.loads(proc.stdout)
    info = row["explain"]
    engine, counters = info["engine"], info["trace"]
    event = json.loads(trace.read_bytes())
    if (info["schema"] != "axon.inference.session.v1" or info["mode"] != mode
            or info["cache"] != "disabled" or info["machine"]["cuda"] or info["hard_rt"]
            or info["selected"] not in (("cpu-q1", "cpu-q2") if strict else ("cpu",))
            or info["queued"] != strict or row["async"] != strict or row["synthetic"]
            or engine["device"] != -1 or engine["contract"]["background"] != mixed
            or counters["recorded"] != 1 or counters["dropped"] or counters["delivery_misses"]
            or event["kind"] != 5 or event["failed"] or event["device"] != -1):
        raise ValueError(f"{mode}/{load} unexpected execution path or trace")

    # Only publish known numerical fields. Machine and profile bindings stay private.
    fields = ("n", "elapsed_ns", "setup_ns", "misses", "background_completed", *TIMES)
    v = {k: int(info["validation"][k]) for k in fields}
    times = [v[k] for k in TIMES]
    if (v["n"] != samples or min(v["elapsed_ns"], row["prepare_ns"], row["request_ns"], row["rss_kib"]) <= 0
            or times != sorted(times) or times[0] <= 0 or (v["background_completed"] > 0) != mixed):
        raise ValueError(f"{mode}/{load} incomplete measurement")
    if strict and (not info["target_met"] or info["deadline_ns"] != DEADLINE_US * 1000
                   or v["misses"] or v["max_ns"] >= info["deadline_ns"]
                   or info["admission_ns"] <= 0 or row["deadline_miss"] or row["worker_late"]):
        raise ValueError(f"{mode}/{load} deadline or admission failure")
    if samples < 1000:
        del v["p999_ns"]
    got = np.fromfile(output, np.float32)
    if (got.shape != ref.shape or not np.isfinite(got).all()
            or not np.allclose(got, ref, atol=compare.ATOL, rtol=compare.RTOL)
            or not math.isclose(got.sum(dtype=np.float64), row["checksum"], abs_tol=1e-6)):
        raise ValueError(f"{mode}/{load} incorrect output")
    return dict(mode=mode, load=load, selected=info["selected"], target_met=info["target_met"],
                admission_ns=info["admission_ns"], prepare_ns=row["prepare_ns"],
                request_ns=row["request_ns"], peak_rss_kib=row["rss_kib"], validation=v,
                background_per_second=round(v["background_completed"] * 1e9 / v["elapsed_ns"], 1),
                records_per_second=round(samples * 1e9 / v["elapsed_ns"], 1),
                checksum=row["checksum"], max_abs_error=float(np.abs(got - ref).max()))


def benchmark(binary, samples):
    import torch
    torch.set_num_threads(1)
    with torch.no_grad():
        compare.fixture(SHAPE, "gemm")
        x = torch.from_numpy(np.fromfile("input0", np.float32).reshape(SHAPE))
        compare.build("axon", "cpu", x, "gemm")
    ref = np.fromfile("reference0", np.float32).reshape(SHAPE).ravel()
    settings = dict(device="cpu", workload="gemm", shape=SHAPE, dtype="float32", seed=compare.SEED,
                    samples=samples, warmup=WARMUP, strict_deadline_us=DEADLINE_US,
                    strict_concurrency=2, strict_async=True, period_us=0, cache=False,
                    math_threads=1, atol=compare.ATOL, rtol=compare.RTOL)
    return dict(model_sha256=compare.digest(Path("model.axir")), binary_sha256=compare.digest(binary),
                settings=settings, runs=[measure(binary, samples, mode, mixed, ref)
                                         for mixed in (False, True)
                                         for mode in ("latency", "throughput", "strict")])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--binary", type=Path, default=Path("build/axon_infer_session"))
    cli.add_argument("--samples", type=int, default=2000, help="2..4096 per window, p99.9 from 1000")
    args = cli.parse_args()
    if not 2 <= args.samples <= 4096:
        cli.error("samples must be in 2..4096")
    binary = args.binary.resolve(strict=True)
    sdk = binary.parent.parent / "share" / "axon"
    sys.path.insert(0, str(sdk if (sdk / "axon_export.py").exists() else compare.SCRIPT.parents[2] / "python"))
    try:
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            print(json.dumps(benchmark(binary, args.samples), indent=2, allow_nan=False))
    except (ValueError, subprocess.TimeoutExpired) as err:
        sys.exit("Session benchmark timed out" if isinstance(err, subprocess.TimeoutExpired) else str(err))
