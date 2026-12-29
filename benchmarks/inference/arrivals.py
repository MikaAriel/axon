#!/usr/bin/env python3
"""Qualify fixed CPU arrivals and bursts on one synthetic FP32 GEMM.

Each case runs a fresh native process. The final burst can be partial.
Unqualified windows remain in the report. Their latency quantiles cover
delivered requests only. An unqualified session produces no output file.
"""

import argparse
import hashlib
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
PERIOD_US, BACKGROUND_US, MIN_BACKGROUND = 2000, 1000, 500
WARMUP, REPEATS, CONCURRENCY = 8, 2, 2
FAILURES = ("busy", "denied", "skipped", "expired", "uncertain", "errors")
LAGS = ("worker_late", "producer_late", "max_producer_lag_ns")
TIMES = ("p50_ns", "p95_ns", "p99_ns", "p999_ns", "max_ns")


class InvalidRun(Exception):
    """A fixed message that is safe to include in the public report."""


def check(ok, message):
    if not ok:
        raise InvalidRun(message)


def rate(count, horizon):
    return count * 1e9 / horizon


def counters(c, offered, horizon):
    fields = ("offered", "submitted", "delivered", "on_time", "late", "within_window", *FAILURES, *LAGS)
    check(all(type(c[k]) is int and c[k] >= 0 for k in fields), "invalid count")
    check(c["offered"] == offered == c["delivered"] + sum(c[k] for k in FAILURES)
          and c["on_time"] + c["late"] == c["delivered"]
          and c["within_window"] <= c["delivered"]
          and c["delivered"] + c["uncertain"] <= c["submitted"] <= offered - c["busy"] - c["denied"] - c["skipped"]
          and c["worker_late"] <= c["submitted"] - c["on_time"] and c["producer_late"] <= offered
          and bool(c["producer_late"]) == bool(c["max_producer_lag_ns"]),
          "unbalanced counts")
    for field, count in (("offered", offered), ("delivered", c["within_window"])):
        check(math.isclose(c[field + "_per_second"], rate(count, horizon), rel_tol=1e-5),
              "inconsistent rate")
    # The schedule fixes offered. Keep every nonzero loss and lag counter.
    return dict(submitted=c["submitted"], delivered=c["delivered"], on_time=c["on_time"],
                within_window=c["within_window"], delivered_per_second=round(rate(c["within_window"], horizon), 2),
                **{k: c[k] for k in ("late", *FAILURES, *LAGS) if c[k]})


def window(w, schedule, deadline_us):
    offered, horizon, background = schedule
    check(w["n"] == offered and w["horizon_ns"] == horizon and type(w["passed"]) is bool,
          "wrong schedule")
    fg, bg = w["foreground"], w["background"]
    row = counters(fg, offered, horizon)
    bulk = counters(bg, background, horizon)
    check(w["misses"] == offered - fg["on_time"], "missing requests")
    ns = [w[k] for k in TIMES]
    check(all(type(t) is int and t >= 0 for t in ns) and ns == sorted(ns)
          and (ns[0] > 0 if fg["delivered"] else ns[-1] == 0), "invalid latency")
    if w["passed"]:
        check(not w["misses"] and ns[-1] < deadline_us * 1000
              and (not background or rate(bg["within_window"], horizon) >= MIN_BACKGROUND),
              "passed with missed target")
    row.update(passed=w["passed"], misses=w["misses"])
    row.update({k: w[k] for k in TIMES if k != "p999_ns" or fg["delivered"] >= 1000})
    if background:
        row["background"] = bulk
    return row


def offsets_hash(offsets):
    return hashlib.sha256("".join(f"{t}\n" for t in offsets).encode("ascii")).hexdigest()


def inspect(row, rc, output, result, schedule, deadline_us, ref):
    info = row["explain"]
    passed = rc == 0
    check(row["qualified"] is info["qualified"] is passed and info["mode"] == "strict"
          and info["schema"] == "axon.inference.session.v1" and info["cache"] == "disabled"
          and info["machine"]["cuda"] is False and info["hard_rt"] is False
          and info["concurrency"] == CONCURRENCY and info["deadline_ns"] == deadline_us * 1000
          and info["period_ns"] == PERIOD_US * 1000, "unexpected session")
    check(info["burst"] == result["burst"] and info["repeats"] == REPEATS
          and info["schedule"] == "fixed-v1"
          and info["background_period_ns"] == (BACKGROUND_US * 1000 if schedule[2] else 0)
          and info["min_background_per_second"] == (MIN_BACKGROUND if schedule[2] else 0)
          and info["foreground_offsets_sha256"] == result["foreground_offsets_sha256"]
          and info["background_offsets_sha256"] == result["background_offsets_sha256"], "wrong offered trace")
    selected = info["selected"]
    result.update(qualified=passed, candidates={})
    for c in info["candidates"]:
        name = c["name"]
        check(name in ("cpu-q1", "cpu-q2") and name == f"cpu-q{c['slots']}"
              and name not in result["candidates"] and c["device"] == -1, "unexpected candidate")
        check(len(c["rounds"]) == 2 and len(c["checks"]) == REPEATS, "incomplete windows")
        detail = result["candidates"][name] = {
            phase: [window(w, schedule, deadline_us) for w in c[phase]]
            for phase in ("rounds", "checks")}
        confirmation = c.get("confirmation")
        if selected == name and confirmation is None:
            confirmation = info["validation"]
        if confirmation is not None:
            detail["confirmation"] = window(confirmation, schedule, deadline_us)
        if selected == name:
            check(len(c["checks"]) == REPEATS and confirmation is not None
                  and confirmation == info["validation"] and confirmation["passed"]
                  and all(w["passed"] for w in c["rounds"] + c["checks"]), "unverified selection")
    check(set(result["candidates"]) == {"cpu-q1", "cpu-q2"}, "missing candidate")
    if not passed:
        check(selected is None and info["validation"] is None and not output.exists(),
              "unexpected result after rejection")
        return
    check(result["burst"] <= CONCURRENCY and selected in result["candidates"]
          and row["async"] is row["queued"] is True and row["synthetic"] is False
          and info["engine"]["device"] == -1
          and info["engine"]["contract"]["background"] is bool(schedule[2]), "unexpected execution path")
    trace = info["trace"]
    check(trace["seen"] == trace["recorded"] == 1 and not trace["dropped"] and not trace["uncertain"]
          and not trace["refused"] and type(row["request_ns"]) is int and row["request_ns"] > 0
          and type(row["worker_late"]) is bool and type(row["deadline_miss"]) is bool,
          "incomplete request trace")
    got = np.fromfile(output, np.float32)
    check(output.stat().st_size == ref.nbytes and got.shape == ref.shape and np.isfinite(got).all()
          and np.allclose(got, ref, atol=compare.ATOL, rtol=compare.RTOL)
          and math.isclose(got.sum(dtype=np.float64), row["checksum"], abs_tol=1e-6), "parity failed")
    result.update(selected=selected, request_ns=row["request_ns"], worker_late=row["worker_late"],
                  deadline_miss=row["deadline_miss"], max_abs_error=float(np.abs(got - ref).max()))


def measure(binary, samples, deadline_us, burst, mixed, ref):
    horizon = ((samples + burst - 1) // burst) * PERIOD_US * 1000
    background = (horizon + BACKGROUND_US * 1000 - 1) // (BACKGROUND_US * 1000) if mixed else 0
    load = "mixed" if mixed else "solo"
    result = dict(load=load, burst=burst, horizon_ns=horizon, offered_per_second=rate(samples, horizon),
                  foreground_offsets_sha256=offsets_hash(i//burst * PERIOD_US * 1000 for i in range(samples)),
                  background_offsets_sha256=offsets_hash(i * BACKGROUND_US * 1000 for i in range(background)),
                  background_offered=background, background_offered_per_second=rate(background, horizon))
    output = Path(f"{load}-{burst}.f32")
    cmd = [binary, "model.axir", "input0", output, "--shape", "8x64", "--mode", "strict", "--async",
           "--concurrency", str(CONCURRENCY), "--period-us", str(PERIOD_US), "--deadline-us", str(deadline_us),
           "--samples", str(samples), "--warmup", str(WARMUP), "--repeats", str(REPEATS), "--burst", str(burst)]
    if mixed:
        cmd += ["--background", "--background-period-us", str(BACKGROUND_US),
                "--min-background-per-second", str(MIN_BACKGROUND)]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=120)
        result["exit"] = proc.returncode
        check(proc.returncode in (0, 2), "native request failed")
        inspect(json.loads(proc.stdout), proc.returncode, output, result,
                (samples, horizon, background), deadline_us, ref)
    except InvalidRun as error:
        result["error"] = str(error)
    except subprocess.TimeoutExpired:
        result["error"] = "timeout"
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        result["error"] = "invalid native result"
    return result


def benchmark(binary, samples, deadline_us):
    import torch
    torch.set_num_threads(1)
    with torch.no_grad():
        compare.fixture(SHAPE, "gemm")
        x = torch.from_numpy(np.fromfile("input0", np.float32).reshape(SHAPE))
        compare.build("axon", "cpu", x, "gemm")
    ref = np.fromfile("reference0", np.float32).reshape(SHAPE).ravel()
    settings = dict(workload="gemm", device="cpu", shape=SHAPE, dtype="float32", seed=compare.SEED,
                    samples=samples, warmup=WARMUP, repeats=REPEATS, concurrency=CONCURRENCY,
                    period_us=PERIOD_US, deadline_us=deadline_us, mode="strict",
                    background_period_us=BACKGROUND_US,
                    min_background_per_second=MIN_BACKGROUND, atol=compare.ATOL, rtol=compare.RTOL)
    runs = [measure(binary, samples, deadline_us, burst, mixed, ref)
            for burst in (1, 2, 3) for mixed in (False, True)]
    return dict(model_sha256=compare.digest(Path("model.axir")), binary_sha256=compare.digest(binary),
                settings=settings, runs=runs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--binary", type=Path, default=Path("build/axon_infer_session"))
    cli.add_argument("--samples", type=int, default=128)
    cli.add_argument("--deadline-us", type=int, default=1000)
    args = cli.parse_args()
    if not 3 <= args.samples <= 4096 or args.deadline_us <= 0:
        cli.error("expected 3..4096 samples and a positive deadline")
    binary = args.binary.resolve(strict=True)
    sdk = binary.parent.parent / "share" / "axon"
    sys.path.insert(0, str(sdk if (sdk / "axon_export.py").is_file() else compare.SCRIPT.parents[2] / "python"))
    with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
        report = benchmark(binary, args.samples, args.deadline_us)
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    sys.exit(int(any("error" in run for run in report["runs"])))
