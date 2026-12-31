"""Paired fresh-process TensorRT measurements on trusted benchmark plans only."""

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

from trt_pair_build import CASES, bindings, digest, idle, require, validate

ROUTES = ("direct", "axon", "segmented", "direct-resident", "axon-resident", "python")


def validate_plan(root, plans, case):
    fixture = validate(root, case)
    receipt = json.loads((plans / (case + ".json")).read_text())
    plan = plans / (case + ".plan")
    require(
        receipt["case"] == case
        and receipt["files"] == fixture["files"]
        and receipt["tf32"] is False
        and receipt["aux_streams"] == 0
        and receipt["plan_sha256"] == digest(plan)
        and receipt["plan_bytes"] == plan.stat().st_size,
        "plan or fixture mismatch",
    )
    return receipt


def python_control(args, case):
    """Uses TensorRT Python directly with persistent CUDA and pinned tensors."""
    validate_plan(args.root, args.plans, case)
    idle()
    import numpy as np
    import torch

    trt = bindings()
    batch, cols, outputs = CASES[case]
    bank = args.root / case
    x, y = (np.fromfile(bank / name, dtype="<f4").reshape(32, -1) for name in ("x.f32", "y.f32"))
    x, y = np.vstack((x, x)), np.vstack((y, y))
    begin = time.perf_counter_ns()
    log = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(log)
    engine = runtime.deserialize_cuda_engine((args.plans / (case + ".plan")).read_bytes())
    require(
        engine and engine.num_io_tensors == 2 and engine.num_aux_streams == 0, "invalid Python plan"
    )
    context = engine.create_execution_context()
    stream = torch.cuda.Stream()
    px = torch.empty((batch, cols), dtype=torch.float32, pin_memory=True)
    py = torch.empty((batch, outputs), dtype=torch.float32, pin_memory=True)
    dx, dy = (torch.empty_like(t, device="cuda") for t in (px, py))
    inputs, results = px.numpy(), py.numpy()
    for name, tensor, mode in [("x", dx, trt.TensorIOMode.INPUT), ("y", dy, trt.TensorIOMode.OUTPUT)]:
        require(
            engine.get_tensor_mode(name) == mode
            and engine.get_tensor_dtype(name) == trt.float32
            and tuple(engine.get_tensor_shape(name)) == tuple(tensor.shape)
            and engine.get_tensor_format(name) == trt.TensorFormat.LINEAR
            and tuple(context.get_tensor_strides(name)) == tuple(tensor.stride())
            and context.set_tensor_address(name, tensor.data_ptr()),
            "wrong Python binding",
        )
    stream.wait_stream(torch.cuda.current_stream())
    stream.synchronize()
    prepare = time.perf_counter_ns() - begin
    sizes, err = [], 0.0
    with torch.cuda.stream(stream):
        for i in range(1 + args.warmup + args.repeats):
            row = 0 if i == 2 else (i - 1) % 32 if i > 2 else i
            np.copyto(inputs, x[row : row + batch])
            start = time.perf_counter_ns()
            dx.copy_(px, non_blocking=True)
            require(context.execute_async_v3(stream.cuda_stream), "enqueue failed")
            py.copy_(dy, non_blocking=True)
            stream.synchronize()
            checksum = float(results.sum(dtype=np.float64))
            elapsed = time.perf_counter_ns() - start
            ref = y[row : row + batch]
            require(
                np.isfinite(results).all()
                and np.allclose(results, ref, rtol=1e-4, atol=2e-4 if outputs == 1000 else 2e-5),
                "logit mismatch",
            )
            if outputs == 1000:
                require(np.array_equal(ref.argmax(1), results.argmax(1)), "top-1 mismatch")
            err = max(err, float(np.abs(results - ref).max()))
            if not i:
                first = elapsed
            if i > args.warmup:
                sizes.append(elapsed)
    sizes.sort()
    q = {
        key: sizes[(p * args.repeats - 1) // 1000]
        for key, p in [
            ("p50_ns", 500),
            ("p95_ns", 950),
            ("p99_ns", 990),
            ("p999_ns", 999),
            ("max_ns", 1000),
        ]
    }
    rss = next(
        int(line.split()[1])
        for line in Path("/proc/self/status").read_text().splitlines()
        if line.startswith("VmHWM:")
    )
    print(
        json.dumps(
            dict(
                route="python",
                scope="pinned_to_fp64_sum",
                prepare_ns=prepare,
                first_ns=first,
                h2d_bytes=inputs.nbytes,
                d2h_bytes=results.nbytes,
                samples=args.repeats,
                verified_calls=1 + args.warmup + args.repeats,
                checksum=checksum,
                max_abs_error=err,
                process_peak_rss_kib=rss,
                **q,
            )
        )
    )


def check_report(report, route, case, warmup, repeats):
    hits = report["verified_calls"]
    resident = route.endswith("-resident")
    batch, cols, outputs = CASES[case]
    require(
        report["route"] == route
        and report["scope"] == ("resident_run_and_sync" if resident else "pinned_to_fp64_sum"),
        "bad timing boundary",
    )
    require(
        report["samples"] == repeats and hits == 1 + warmup + repeats and hits >= 33,
        "incomplete sample",
    )
    require(
        report["h2d_bytes"] == (0 if resident else batch * cols * 4)
        and report["d2h_bytes"] == (0 if resident else batch * outputs * 4),
        "copy size changed",
    )
    require(all(math.isfinite(report[k]) for k in ("checksum", "max_abs_error")), "nonfinite result")
    require(
        0
        < report["p50_ns"]
        <= report["p95_ns"]
        <= report["p99_ns"]
        <= report["p999_ns"]
        <= report["max_ns"],
        "invalid quantiles",
    )


def measured_child(cmd):
    # A long batch can occupy the GPU for many seconds after the initial idle probe.
    from metal import monitor

    with tempfile.TemporaryFile() as output:
        proc = subprocess.Popen(cmd, stdout=output)
        try:
            monitor(proc, time.monotonic() + 300)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, cmd)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        output.seek(0)
        return json.load(output)


def run(args, case):
    receipt = validate_plan(args.root, args.plans, case)
    records = []
    for pair in range(args.pairs):
        results = {}
        order = args.routes[::-1] if pair % 2 else args.routes
        for name in order:
            if name == "python":
                cmd = [
                    sys.executable,
                    "-B",
                    __file__,
                    args.root,
                    args.plans,
                    "--python-control",
                    "--cases",
                    case,
                    "--cuda-idle",
                ]
            else:
                idle()
                cmd = [
                    args.binary,
                    name,
                    args.plans / (case + ".plan"),
                    receipt["plan_sha256"],
                    args.root / case,
                    *map(str, CASES[case]),
                ]
            if name == "python":
                cmd.extend(["--warmup", str(args.warmup), "--repeats", str(args.repeats)])
            else:
                cmd.extend([str(args.warmup), str(args.repeats), "--cuda-idle"])
            results[name] = measured_child(cmd)
            check_report(results[name], name, case, args.warmup, args.repeats)
        sums = [r["checksum"] for r in results.values()]
        require(
            all(math.isclose(s, sums[0], rel_tol=1e-8, abs_tol=1e-6) for s in sums),
            "same-plan checksum mismatch",
        )
        records.append(results)
        print(
            json.dumps(
                dict(
                    type="pair",
                    case=case,
                    index=pair,
                    order=order,
                    receipt=receipt,
                    warmup=args.warmup,
                    repeats=args.repeats,
                    results=results,
                )
            ),
            flush=True,
        )
    comparisons = {}
    for control, target in [
        ("direct", "axon"),
        ("direct-resident", "axon-resident"),
        ("segmented", "axon"),
        ("python", "axon"),
    ]:
        if control in args.routes and target in args.routes:
            ratios = [r[control]["p50_ns"] / r[target]["p50_ns"] for r in records]
            comparisons[control + "_over_" + target] = dict(
                median_speedup=median(ratios),
                p50_wins=sum(v > 1 for v in ratios),
                p99_regressions=sum(r[control]["p99_ns"] < r[target]["p99_ns"] for r in records),
            )
    print(
        json.dumps(dict(type="summary", case=case, pairs=len(records), comparisons=comparisons)),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("plans", type=Path)
    p.add_argument("--binary", type=Path)
    p.add_argument("--cases", choices=sorted(CASES), nargs="+", default=list(CASES))
    p.add_argument("--routes", choices=ROUTES, nargs="+", default=["direct", "axon"])
    p.add_argument("--pairs", type=int, default=10)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--repeats", type=int, default=2000)
    p.add_argument("--python-control", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--cuda-idle", action="store_true", required=True)
    args = p.parse_args()
    if not args.binary:
        args.binary = args.root / "trt_pair"
    if (
        not 1 <= args.pairs <= 100
        or not 0 <= args.warmup <= 100000
        or not 1 <= args.repeats <= 1000000
        or args.repeats + args.warmup < 32
        or len(set(args.routes)) != len(args.routes)
    ):
        p.error("invalid pair, sample or route count")
    if args.python_control:
        require(len(args.cases) == 1, "one case per child")
        return python_control(args, args.cases[0])
    for case in args.cases:
        run(args, case)


if __name__ == "__main__":
    main()
