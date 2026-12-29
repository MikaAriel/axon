#!/usr/bin/env python3
"""Create a synthetic 8x64 GEMM or run 12 fixed-arrival cases once each.

Only fixture generation imports Torch. Keep the raw run directory private.
Use --split only with one explicitly authorized idle physical GPU.
"""

import argparse
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def unpack(path):
    require(path.is_file() and path.stat().st_size == 2048, "Expected 8x64 FP32 data")
    values = struct.unpack("<512f", path.read_bytes())
    require(all(map(math.isfinite, values)), "Nonfinite data")
    return values


def fixture(target):
    from contextlib import chdir
    from tempfile import TemporaryDirectory
    sys.dont_write_bytecode = True
    here = Path(__file__).resolve()
    sys.path[:0] = [str(here.parents[2] / "python"), str(here.parent)]
    import compare
    import torch

    target = target.absolute()
    torch.set_num_threads(1)
    with TemporaryDirectory(dir=target.parent) as tmp, chdir(tmp), torch.no_grad():
        compare.fixture((8, 64), "gemm")
        x = torch.tensor(unpack(Path("input0")), dtype=torch.float32).reshape(8, 64)
        compare.build("axon", "cpu", x, "gemm")
        target.mkdir(mode=0o700)
        for name in ("input0", "reference0", "model.axir"):
            Path(name).rename(target / name)


def validate(proc, output, ref, args):
    require(proc.returncode in (0, 2), "Native command failed")
    row = json.loads(proc.stdout)
    e = row["explain"]
    ok = proc.returncode == 0
    require(row["qualified"] is e["qualified"] is ok and e["schedule"] == "fixed-v1",
            "Invalid qualification")
    require(e["candidates"] and e["machine"]["cuda"] is args.split
            and (not args.split or e["machine"]["cuda_reason"] == ""), "Device unavailable")
    device = 0 if args.split else -1
    winner = None
    for c in e["candidates"]:
        require(c["device"] == device and (not args.split or
                (c["name"].startswith("cuda-green-") and c["requested_sms"] > 0)), "Unexpected route")
        windows = c["rounds"] + c["checks"]
        require(len(c["rounds"]) == len(c["checks"]) == 2 and
                all(w["n"] == args.samples for w in windows), "Incomplete measurement")
        if c["name"] == e["selected"]:
            winner = c
            require(c["confirmation"] == e["validation"] and e["validation"]["n"] == args.samples
                    and all(w["passed"] for w in windows + [e["validation"]]), "Unverified selection")
    if not ok:
        require(e["selected"] is e["validation"] is None and not os.path.lexists(output),
                "Unexpected result after rejection")
        return "unqualified"
    require(winner and e["engine"]["device"] == device, "Selected device mismatch")
    if args.split:
        gpu = e["engine"]["backend"]["context"]["cuda"]
        require(gpu["green"] is True and gpu["latency_sms"] >= winner["requested_sms"]
                and gpu["bulk_sms"] > 0 and gpu["latency_sms"] + gpu["bulk_sms"] == gpu["total_sms"],
                "Invalid SM partition")
    y = unpack(output)
    require(all(abs(a - b) <= 2e-5 + 1e-4 * abs(b) for a, b in zip(y, ref))
            and math.isclose(row["checksum"], sum(y), abs_tol=1e-6), "Output mismatch")
    return f"{winner['name']} p99_ns={e['validation']['p99_ns']} request_miss={row['deadline_miss']}"


def run(args):
    if args.split:
        require(re.fullmatch(r"GPU-[\da-fA-F]{8}(?:-[\da-fA-F]{4}){3}-[\da-fA-F]{12}",
                             os.environ.get("CUDA_VISIBLE_DEVICES", ""), re.ASCII), "One GPU UUID required")
    binary, base = args.binary.resolve(strict=True), args.directory.resolve(strict=True)
    unpack(base / "input0")
    ref = unpack(base / "reference0")
    args.out.mkdir(mode=0o700)
    for deadline, burst, load in product((1000, 10000), (1, 2, 3), ("solo", "mixed")):
        prefix = args.out.absolute() / f"{deadline}-{burst}-{load}"
        output = prefix.with_suffix(".f32")
        cmd = [binary, base / "model.axir", base / "input0", output, "--shape", "8x64", "--mode", "strict",
               "--async", "--concurrency", "2", "--period-us", "2000", "--deadline-us", str(deadline),
               "--samples", str(args.samples), "--warmup", "8", "--repeats", "2", "--burst", str(burst)]
        if load == "mixed":
            cmd += ["--background", "--background-period-us", "1000", "--min-background-per-second", "500"]
        if args.split:
            # The CLI checks NVML process lists, utilization, memory and UUID before CUDA use.
            cmd += ["--cuda-idle", "--device-bytes", "67108864", "--pinned-bytes", "16777216",
                    "--slot-bytes", "16777216", "--arena-bytes", "16777216", "--max-dma-bytes", "16384",
                    "--max-work", "32768", "--require-split"]
            time.sleep(1)
        proc = subprocess.run(cmd, capture_output=True)
        prefix.with_suffix(".err").write_bytes(proc.stderr)
        prefix.with_suffix(".json").write_bytes(proc.stdout)
        print(prefix.name, validate(proc, output, ref, args), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("fixture").add_argument("directory", type=Path)
    runner = commands.add_parser("run")
    runner.add_argument("directory", type=Path)
    runner.add_argument("--binary", type=Path, required=True)
    runner.add_argument("--out", type=Path, required=True)
    runner.add_argument("--split", action="store_true")
    runner.add_argument("--samples", type=int, choices=(16, 128), default=128)
    args = cli.parse_args()
    os.umask(0o077)
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if args.command == "fixture" or not args.split:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.command == "fixture":
        fixture(args.directory)
    else:
        run(args)
