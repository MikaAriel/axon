"""Offline approval of a measured, direct FP32 CPU session.

Run a trusted axon_infer_session executable afresh. Its two paired calibration
rounds reverse the order and change the input within one process. These are
window measurements, with a separate final validation of the selected engine.
Approval writes an optional receipt to a dedicated existing private directory.
Explicit --apply requires that receipt and a fresh win for a single request.
Neither mode changes the native shortlist or persists a native plan.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import axon_adaptive as policy
from axon_execution import digest, integer, require, valid_hash


# Use the same CPU route names as benchmarks/inference/profile_cpu.py.
ROUTES = {"cpu": "cpu", "cpu-fused": "prepared"}
ENV = dict(PATH=os.defpath, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def _unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate session field")
    return obj


def _model(path):
    with path.open("rb") as f:
        magic, version, dtype, w, n, size, expected = struct.unpack("<8sIIIIQ32s", f.read(64))
        require((magic, version, dtype) == (b"AXONIR1\0", 1, 32) and w <= 4096
                and 1 <= n <= 4096 and size <= 2**30, "invalid AXIR header")
        length = 64 + 12*(1+w+n) + 48*n + size
        require(os.fstat(f.fileno()).st_size == length, "invalid AXIR length")
        sha = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
        require(sha.digest() == expected, "AXIR payload digest mismatch")
        f.seek(64)
        rows, cols = struct.unpack("<II", f.read(8))
        f.seek(64 + 12*(w+n))
        m, k = struct.unpack("<II", f.read(8))
    return sha.hexdigest(), [rows, cols], 4*m*k


def _window(w, count):
    fields = ("p50_ns", "p95_ns", "p99_ns", "p999_ns", "max_ns", "elapsed_ns")
    times = [w[k] for k in fields]
    require(all(integer(t, 1) for t in times) and times == sorted(times)
            and integer(w["setup_ns"], 1) and integer(w["n"]) and w["n"] == count
            and integer(w["misses"]) and w["misses"] == 0
            and integer(w["background_completed"]) and w["background_completed"] == 0,
            "incomplete or inconsistent measurement window")


def _inspect(row, count, graph, shape, synthetic, expected_calls=128):
    info = row["explain"]
    binding = info["binding"]
    key = policy.workload_key(**binding)
    require(info["schema"] == "axon.inference.session.v1" and key == info["key"]
            and binding["app"] == "inference.session" and binding["version"] == 1
            and binding["graph"] == graph and binding["dtype"] == "f32"
            and binding["shape"] == shape and binding["calls"] == expected_calls
            and info["samples"] == count and info["expected_calls"] == expected_calls
            and info["input_binding"] == "example" and info["consumer"] == "host_fp64_sum"
            and info["evidence"] == "measured_survey" and info["total_measured"] is False,
            "session workload mismatch")
    require(row["synthetic"] is synthetic and row["async"] is False and row["queued"] is False
            and row["deadline_miss"] is False and type(row["checksum"]) in (int, float)
            and math.isfinite(row["checksum"]) and integer(row["request_ns"], 1)
            and info["machine"]["cuda"] is False and info["mode"] == "latency"
            and info["optimize"] is False
            and info["cache"] == "disabled" and info["target_met"] is True
            and info["queued"] is False and info["concurrency"] == 1 and info["slots"] == 0
            and info["latency_ns"] == info["deadline_ns"] == info["period_ns"] == 0,
            "expected a fresh direct CPU latency session")
    trace = info["trace"]
    require(all(integer(trace[k]) for k in ("seen", "recorded", "dropped", "refused", "uncertain",
                                            "delivery_misses"))
            and trace["seen"] == trace["recorded"] == 1 and
            trace["dropped"] == trace["refused"] == trace["uncertain"] == trace["delivery_misses"] == 0,
            "incomplete session delivery")
    _window(info["validation"], count)
    selected = info["selected"]
    engine = info["engine"]
    contract = engine["contract"]
    require(selected in ROUTES and engine["payload_sha256"] == graph and engine["device"] == -1
            and engine["candidate_selected"] is (selected == "cpu-fused")
            and contract["flags"] == contract["requested_latency_sms"] == contract["chunk_bytes"] == 0
            and engine["cpu_panel"] == engine["cpu_tile_rows"] == 0 and engine["cpu_threads"] == 1
            and contract["attention_algorithm"] == "standard"
            and all(contract[k] is False for k in ("failed", "background", "lanes", "replay", "single_wait")),
            "selected engine mismatch")
    if selected == "cpu-fused":
        backend = engine["backend"]
        require(engine["parity_probes"] == 2 and backend["kind"] == "cpu"
                and (integer(backend["fused_pairs"], 1) or integer(backend["tiled_linear"], 1)
                     or integer(backend.get("vector_linear", 0), 1)
                     or integer(backend.get("direct_grouped", 0), 1)
                     or integer(backend.get("reshape_views", 0), 1)),
                "missing checked fusion")
    candidates = info["candidates"]
    names = [c["name"] for c in candidates]
    require(names in (["cpu"], list(ROUTES)) and selected in names, "missing or unexpected CPU route")
    for c in candidates:
        require(c["slots"] == 0 and c["worker_cpu"] == c["device"] == -1
                and c.get("replay", False) is False and c.get("flags", 0) == 0
                and c["cpu_panel"] == c["cpu_tile_rows"] == 0 and c["single_wait"] is False
                and c["fused"] is (c["name"] == "cpu-fused") and len(c["rounds"]) == 2
                and c["reason"] == ("selected" if c["name"] == selected
                                    else "no consistent advantage over selected route"),
                "rejected or ineligible candidate")
        for w in c["rounds"]:
            _window(w, count)
    return key, selected, candidates


def profile(model, *, binary, profiles, input_path=None, samples=128, expected_calls=128, contention="solo",
            ttl_seconds=3600, apply=None, output=None):
    """Measure and optionally publish one exact adaptive profile. Never accept saved timings."""
    require(integer(samples, 100) and samples <= policy.MAX_EVENTS, "expected 100..4096 samples")
    require(integer(expected_calls, 1), "invalid expected calls")
    require(integer(ttl_seconds, 1) and ttl_seconds <= policy.MAX_TTL, "invalid profile TTL")
    require(type(contention) is str and contention.strip() and len(contention.encode()) <= 512,
            "invalid contention label")
    root = Path(profiles).absolute()
    # Check the same storage contract even when no alternative is available.
    os.close(policy._open_root(root))
    limits = dict(calls=expected_calls, pinned_bytes=0, device_bytes=0)
    if output is not None:
        require(apply is not None and input_path is not None, "--output requires --apply and --input")
        output = Path(output).absolute()
        require(not os.path.lexists(output), "expected a new output path")
    if apply is not None:
        require(valid_hash(apply), "invalid adaptive key")
        require(policy.resolve(root, apply, "cpu", allowed=("cpu", "prepared"), mode="apply",
                               **limits) == "prepared", "missing, expired or unapproved receipt")
    path = Path(model).resolve(strict=True)
    graph, shape, output_bytes = _model(path)
    cmd = [Path(binary).resolve(strict=True), path]
    # Place scratch data on the output filesystem for exclusive atomic delivery.
    with tempfile.TemporaryDirectory(dir=output.parent if output else None) as tmp:
        result = Path(tmp) / "result.f32"
        if input_path is not None:
            cmd.extend([Path(input_path).resolve(strict=True), result])
        cmd.extend(["--no-cpu-tiles", "--no-optimize", "--mode", "latency", "--samples", str(samples),
                    "--expected-calls", str(expected_calls), "--contention", contention])
        if apply is not None:
            cmd.extend(["--require-key", apply, "--require-route", "cpu-fused"])
        run = subprocess.run(cmd, env=ENV, cwd=tmp, capture_output=True, umask=0o077)
        if run.returncode:
            for message in ("required session key mismatch", "required session route mismatch"):
                if message.encode() in run.stderr:
                    raise ValueError(message)
            raise ValueError("native CPU session failed")
        row = json.loads(run.stdout, object_pairs_hook=_unique)
        key, selected, candidates = _inspect(row, samples, graph, shape, input_path is None, expected_calls)
        require(apply is None or apply == key, "required session key mismatch")
        if input_path is not None:
            require(result.stat().st_size == output_bytes, "output length mismatch")
            total = 0.0
            with result.open("rb") as f:
                for block in iter(lambda: f.read(1 << 16), b""):
                    for (value,) in struct.iter_unpack("<f", block):
                        total += value
            require(total == row["checksum"], "consumed output mismatch")
        report = _decide(root, key, selected, candidates, limits, ttl_seconds, apply is not None)
        if output is not None:
            os.link(result, output)
        return report


def _decide(root, key, selected, candidates, limits, ttl_seconds, applying):
    decisions, ids, pairs = [], [], []
    winner = None
    reason = "no_fusion_candidate"
    if len(candidates) == 2:
        for i in range(2):
            windows = [c["rounds"][i] for c in candidates]
            ids.append(digest([key, windows]))
            # Native direct measurements complete synchronously into disjoint
            # buffers. Every sample passed the engine's full reference check.
            base, alt = (policy.Candidate(ROUTES[c["name"]], w["setup_ns"], w["p50_ns"], w["p99_ns"],
                                          w["n"], correct=True, ordered=True, available=True)
                         for c, w in zip(candidates, windows))
            pairs.append((base, alt))
            decisions.append(policy.choose(base, [alt], mode="tune", **limits).route)
        require(ids[0] != ids[1], "duplicate measurement windows")
        if selected == "cpu":
            reason = "native_control"
        elif decisions != ["prepared", "prepared"]:
            reason = "adaptive_control"
        elif applying:
            winner = "prepared"
            reason = "revalidated"
        else:
            winner = policy.publish(root, key, pairs[0][0], [pairs[0][1]], train_id=ids[0],
                                    holdout_id=ids[1], holdout=pairs[1], ttl_s=ttl_seconds,
                                    mode="tune", **limits)
            require(winner == "prepared", "adaptive publication rejected")
            reason = "qualified"
    require(not applying or winner == "prepared", "fresh measurements did not requalify")
    # Recheck expiration after measurement. Never carry a receipt over a control outcome.
    route = policy.resolve(root, key, "cpu", allowed=("cpu", winner) if winner else ("cpu",),
                           mode="apply", **limits)
    require(route == (winner or "cpu"), "adaptive receipt failed to resolve")
    status = "applied" if applying else "approved" if winner else "control"
    return dict(key=key, selected=selected, samples=candidates[0]["rounds"][0]["n"],
                expected_calls=limits["calls"], decisions=decisions, window_ids=ids,
                status=status, reason=reason, published=status == "approved",
                resolved=route, activated=applying)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("--binary", required=True, type=Path)
    cli.add_argument("--profiles", required=True, type=Path)
    cli.add_argument("--input", dest="input_path", type=Path)
    cli.add_argument("--apply", metavar="KEY", help="require an approved key and fresh CPU fusion win")
    cli.add_argument("--output", type=Path, help="new packed FP32 file with --apply and --input")
    cli.add_argument("--samples", type=int, default=128)
    cli.add_argument("--expected-calls", type=int, default=128)
    cli.add_argument("--contention", default="solo")
    cli.add_argument("--ttl-seconds", type=int, default=3600)
    try:
        report = profile(**vars(cli.parse_args()))
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, OverflowError, struct.error) as exc:
        print(json.dumps(dict(status="rejected", reason=str(exc), key=None, decisions=[], activated=False)))
        sys.exit(1)
    print(json.dumps(report, sort_keys=True))
