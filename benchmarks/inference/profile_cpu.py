#!/usr/bin/env python3
"""Offline AXON adaptive profile check for one synthetic CPU MLP."""

import argparse
from contextlib import chdir
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns as clock

sys.dont_write_bytecode = True
SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(SCRIPT.parents[2] / "python"))
import axon_adaptive as policy
from axon_execution import digest, require
import compare
import numpy as np

SHAPE = (8, 64)
ROUTES = ("cpu", "prepared")  # unmodified CLI and checked --fuse-cpu candidate
ENV = dict(PATH=os.defpath, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def identity(binary, calls):
    # Bind the shared math implementation as well as the executable.
    libs = subprocess.check_output(["ldd", binary], env=ENV, stderr=subprocess.PIPE, text=True)
    paths = [Path(s) for s in libs.split() if s.startswith("/")]
    require(any(p.name == "libaxon_math.so" for p in paths), "missing AXON math identity")
    source = [SCRIPT, compare.SCRIPT, Path(policy.__file__), Path(policy.__file__).with_name("axon_execution.py")]
    return policy.workload_key(
        app="inference.cpu.fusion", graph=compare.digest(Path("model.axir")), dtype="f32",
        shape=SHAPE, workload=digest([ROUTES, ENV, "host-fp64-sum", "--fuse-cpu"]),
        device=compare.digest(Path("/proc/sys/kernel/random/boot_id")), driver=os.uname().release,
        topology=digest([os.uname().machine, sorted(os.sched_getaffinity(0)), os.getpriority(os.PRIO_PROCESS, 0)]),
        abi=digest([compare.digest(p) for p in [binary, *paths, *source]]), calls=calls)


def measure(binary, i, route, calls, payload):
    fused = route == "prepared"
    dest = Path(f"{route}{i}")
    cmd = [binary, "model.axir", f"input{i}", dest, "0", str(calls), "-1"]
    start = clock()
    raw = subprocess.check_output(cmd + (["--fuse-cpu"] if fused else []), env=ENV, stderr=subprocess.PIPE)
    elapsed = clock() - start
    row = json.loads(raw)
    info = row["diagnostics"]
    require(info["payload_sha256"] == payload and info["device"] == -1
            and info["backend"]["kind"] == "cpu" and info["candidate_selected"] is fused
            and info["backend"]["fused_pairs"] == (2 if fused else 0)
            and info["parity_probes"] == (2 if fused else 0), "unexpected native plan")
    ref, got = (np.fromfile(p, np.float32) for p in (f"reference{i}", dest))
    require(got.size == ref.size == math.prod(SHAPE) and np.isfinite(got).all()
            and np.allclose(got, ref, atol=compare.ATOL, rtol=compare.RTOL)
            and math.isclose(got.sum(dtype=np.float64), row["checksum"], abs_tol=1e-6), "output mismatch")
    require(0 < row["p50_ns"] <= row["p95_ns"] <= row["p99_ns"] and
            min(row["prepare_ns"], row["first_ns"]) > 0, "invalid timing")
    sample = policy.Candidate(route, row["prepare_ns"] + row["first_ns"], row["p50_ns"],
                              row["p99_ns"], calls, correct=True, ordered=True, available=True)
    return sample, elapsed, digest(row)


def profile(binary, calls, root):
    import torch
    torch.set_num_threads(1)
    with torch.no_grad():
        compare.fixture(SHAPE, "mlp")
        x = np.fromfile("input0", np.float32).reshape(SHAPE)
        compare.build("axon", "cpu", torch.from_numpy(x), "mlp")
    payload = hashlib.sha256(Path("model.axir").read_bytes()[64:]).hexdigest()
    key = identity(binary, calls)
    limits = dict(calls=calls, pinned_bytes=0, device_bytes=0)
    inputs = [compare.digest(Path(f"input{i}")) for i in range(2)]
    require(inputs[0] != inputs[1], "repeated fixture")
    pairs, totals, ids = [], [], []
    for i, order in enumerate((ROUTES, ROUTES[::-1])):
        data = {route: measure(binary, i, route, calls, payload) for route in order}
        pairs.append(tuple(data[r][0] for r in ROUTES))
        totals.append([data[r][1] for r in ROUTES])
        ids.append(digest([key, inputs[i], compare.digest(Path(f"reference{i}")), [data[r][2] for r in ROUTES]]))
    require(key == identity(binary, calls), "changed binding")
    eligible = all(policy.choose(a, [b], mode="tune", **limits) is b for a, b in pairs)
    base, alt = pairs[0]
    winner = policy.publish(root, key, base, [alt] if eligible and all(b < a for a, b in totals) else [],
                            train_id=ids[0], holdout_id=ids[1], holdout=pairs[1], mode="tune", **limits)
    # A previous generation must never turn a rejected current run into a win.
    route = policy.resolve(root, key, "cpu", allowed=ROUTES if winner else ("cpu",), mode="apply", **limits)
    require(route == (winner or "cpu"), "profile round trip failed")
    return dict(key=key, payload_sha256=payload, train_id=ids[0], holdout_id=ids[1],
                samples_per_arm=calls, process_ns=totals, published=int(bool(winner)), fused=int(route == "prepared"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--binary", type=Path, default=Path("build/axon_infer"))
    cli.add_argument("--calls", type=int, default=1000)
    cli.add_argument("--private-dir", type=Path)
    args = cli.parse_args()
    try:
        require(100 <= args.calls <= 1000000, "invalid count")
        binary = args.binary.resolve(strict=True)
        os.environ.update(ENV)
        with tempfile.TemporaryDirectory() as tmp:
            root = (args.private_dir or Path(tmp)).absolute()
            require(root.resolve(strict=True) == root and root.is_dir() and
                    root.stat().st_uid == os.geteuid() and not root.stat().st_mode & 0o077, "private root")
            with chdir(tmp):
                print(json.dumps(profile(binary, args.calls, root)))
    except Exception as exc:
        sys.exit(f"profile rejected ({type(exc).__name__})")
