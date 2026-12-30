"""Compare two frozen AXIR policies in fresh processes, from load through
the last consumed result. Synthetic FP32 inputs only. The optional receipt
records a total-cost comparison. It never selects a native serving plan.
"""
import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
from statistics import median
import struct
import subprocess
import sys
import time

import axon_adaptive as policy
from axon_execution import digest, integer, require, valid_hash
from axon_session_profile import _model, _unique, _window


# Leave a full utilization sampling interval between fresh processes.
# Both sides get the same pause outside T(N). NVML still decides eligibility.
CUDA_PROCESS_GAP_MS = 1250


def _survey(info, samples, gpu):
    measured = []
    for candidate in info["candidates"]:
        if candidate["reason"] not in ("selected", "no consistent advantage over selected route"):
            continue
        rounds = candidate["rounds"]
        if len(rounds) != 2 or any(w["n"] != samples or w["misses"] for w in rounds):
            continue
        for w in rounds:
            _window(w, samples)
        measured.append(candidate)
    require(any(c["device"] == -1 for c in measured), "no measured CPU competitor")
    if gpu:
        require(any(c["device"] == 0 for c in measured), "no measured CUDA competitor")
    _window(info["validation"], samples)
    return measured


def _inspect(row, *, route, graph, seed, calls, samples, threads, tile, gpu):
    times = [row[k] for k in ("p50_ns", "p95_ns", "p99_ns", "p999_ns", "max_ns")]
    require(row["schema"] == "axon.inference.total.v1" and row["consumer"] == "repeat_check_fp64_sum"
            and valid_hash(row["host"]) and row["graph"] == graph and row["route"] == route
            and row["seed"] == seed and row["calls"] == calls and math.isfinite(row["checksum"])
            and 0 <= row["max_abs_error"] < math.inf and all(integer(t, 1) for t in times)
            and times == sorted(times) and integer(row["setup_ns"], 1)
            and integer(row["total_ns"], 1) and integer(row["first_ns"], 1)
            and integer(row["warm_p50_ns"], 1) and integer(row["warm_p99_ns"], row["warm_p50_ns"])
            and max(row["warm_p99_ns"], row["first_ns"]) <= row["max_ns"]
            and integer(row["rss_kib"]) and integer(row["device_limit"]) and integer(row["pinned_limit"])
            and bool(row["device_limit"]) == bool(row["pinned_limit"]) == gpu, "invalid measured session")
    info = row.pop("report")
    if route == "session":
        trace = info["trace"]
        require(info["samples"] == samples and info["expected_calls"] == calls
                and info["key"] == policy.workload_key(**info["binding"])
                and info["binding"]["calls"] == calls and info["binding"]["graph"] == graph
                and info["cpu_thread_cap"] == threads and info["machine"]["cuda"] is gpu
                and info["cache"] == "disabled" and info["target_met"] is True
                and info["queued"] is False and info["mode"] == "latency"
                and info["evidence"] == "measured_survey" and info["selected"]
                and trace["seen"] == trace["recorded"] == calls
                and trace["dropped"] == trace["uncertain"] == trace["offer_misses"] == 0,
                "incomplete Session measurement")
        row.update(selected=info["selected"], session_key=info["key"])
        engine = info["engine"]
        measured = _survey(info, samples, gpu)
        row["measured_cpu"] = sorted(c["name"] for c in measured if c["device"] == -1)
        row["measured_cuda"] = sorted(c["name"] for c in measured if c["device"] == 0)
        require(any(c["reason"] == "selected" and c["name"] == row["selected"]
                    and c["device"] == engine["device"] and c["cpu_threads"] == engine["cpu_threads"]
                    and c["cpu_tile_rows"] == engine["cpu_tile_rows"] for c in measured),
                "selected plan mismatch")
    else:
        engine = info
        row.update(selected=route, session_key=None)
        require(engine["device"] == -1 and engine["candidate_selected"] is (route != "cpu")
                and engine["cpu_tile_rows"] == (tile if route == "cpu-tile" else 0)
                and engine["cpu_threads"] == (threads if route == "cpu-tile" else 1),
                "unexpected fixed plan")
    require(engine["payload_sha256"] == graph and engine["contract"]["failed"] is False
            and engine["device"] in ((-1, 0) if gpu else (-1,))
            and (not engine["candidate_selected"] or engine["parity_probes"] == 2),
            "unverified engine")
    row.update(device=engine["device"], arena_bytes=engine["arena_bytes"],
               prepare_arena_bytes=info["prepare_arena_bytes"], cpu_threads=engine["cpu_threads"],
               cpu_tile_rows=engine["cpu_tile_rows"])
    return row


def _run(row, key, session, budgets):
    # The CUDA search includes GPU preparation even when CPU ultimately wins.
    # Charge its configured ceilings, not an inferred peak device allocation.
    names = {"cpu": "cpu", "cpu-fused": "prepared", "cpu-tile": "inference_tile",
             "session": "inference_cuda_search" if budgets["device_bytes"] else "inference_session"}
    c = policy.Candidate(names[row["route"]], row["setup_ns"], row["p50_ns"], row["p99_ns"],
                         row["calls"], correct=True, available=True, ordered=True,
                         **(budgets if row["route"] == "session" else {}))
    return policy.TotalRun(c, row["total_ns"], row["first_ns"], key, session, "fresh",
                           warm_p50_ns=row["warm_p50_ns"])


def summarize(rows):
    """Per-process medians in the held-out pairs. Do not pool requests."""
    pairs = [(r["baseline"], r["candidate"]) for r in rows if r["phase"] == "holdout"]
    fields = ("setup_ns", "first_ns", "total_ns", "p50_ns", "p95_ns", "p99_ns", "p999_ns",
              "warm_p50_ns", "warm_p99_ns", "cpu_us")
    result = dict(pairs=len(pairs),
                  total_wins=sum(b["total_ns"] < a["total_ns"] for a, b in pairs),
                  p99_nonworse=sum(b["p99_ns"] <= a["p99_ns"] for a, b in pairs),
                  median_total_ratio=median(b["total_ns"]/a["total_ns"] for a, b in pairs))
    for name, group in zip(("baseline", "candidate"), zip(*pairs)):
        result[name] = dict(medians={k: median(r[k] for r in group) for k in fields},
                            max_ns=max(r["max_ns"] for r in group),
                            peak_rss_kib=max(r["rss_kib"] for r in group))
    return result


def compare(model, *, binary, calls=128, samples=8, baseline="cpu", candidate="session",
            cpu_threads=1, tile_rows=0, pairs=6, seed=471, contention="solo",
            cuda_idle=False, profiles=None):
    require(baseline in ("cpu", "cpu-fused") and candidate in ("cpu-fused", "cpu-tile", "session")
            and candidate != baseline, "select two distinct policies")
    require(integer(calls, 2) and calls <= 4096 and integer(samples, 2) and samples <= 4096
            and integer(pairs, 6) and pairs <= 32 and pairs % 2 == 0
            and integer(seed, 1) and seed + pairs <= 2**32-1, "invalid experiment size or seed")
    require(integer(cpu_threads, 1) and cpu_threads <= 16 and (candidate != "cpu-fused" or cpu_threads == 1)
            and integer(tile_rows) and (candidate == "cpu-tile") == (tile_rows > 0)
            and type(contention) is str and contention.strip() and len(contention.encode()) <= 512,
            "invalid tile, threads or contention label")
    require(type(cuda_idle) is bool and (not cuda_idle or candidate == "session"),
            "CUDA requires a Session comparison")
    if profiles is not None:
        os.close(policy._open_root(profiles))
    model = Path(model).resolve(strict=True)
    binary = Path(binary).resolve(strict=True)
    graph, shape, _ = _model(model)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if not cuda_idle:
        env["CUDA_VISIBLE_DEVICES"] = ""
    rows = []
    for index in range(1 + pairs):
        # One proposal pair, then balanced AB/BA with new inputs. Keep the
        # candidate fixed. Never sort by observed latency or retry losses.
        order = (baseline, candidate) if index % 2 == 0 else (candidate, baseline)
        runs = {}
        for route in order:
            cmd = [binary, model, "--route", route, "--calls", str(calls), "--seed", str(seed+index)]
            if route == "session":
                cmd += ["--samples", str(samples), "--cpu-threads", str(cpu_threads)]
                if cuda_idle:
                    cmd.append("--cuda-idle")
            elif route == "cpu-tile":
                cmd += ["--tile-rows", str(tile_rows), "--cpu-threads", str(cpu_threads)]
            if cuda_idle and (index or runs):
                time.sleep(CUDA_PROCESS_GAP_MS / 1000)
            result = subprocess.run(cmd, text=True, capture_output=True, env=env)
            require(result.returncode == 0, result.stderr.strip() or "native trial failed")
            runs[route] = _inspect(json.loads(result.stdout, object_pairs_hook=_unique), route=route,
                                   graph=graph, seed=seed+index, calls=calls, samples=samples,
                                   threads=cpu_threads, tile=tile_rows, gpu=cuda_idle and route == "session")
        rows.append(dict(phase="holdout" if index else "proposal", order=order,
                         baseline=runs[baseline], candidate=runs[candidate]))

    hosts = {r[k]["host"] for r in rows for k in ("baseline", "candidate")}
    keys = {r["candidate"]["session_key"] for r in rows}
    require(len(hosts) == len(keys) == 1, "host, binary or Session binding changed")
    plans = sorted({r["candidate"]["selected"] for r in rows})
    settings = dict(baseline=baseline, candidate=candidate, calls=calls, samples=samples,
                    cpu_threads=cpu_threads, tile_rows=tile_rows, holdout_pairs=pairs,
                    input="mt19937-fp32-pair-v1", seed=seed, consumer="repeat_check_fp64_sum",
                    cuda_idle=cuda_idle, contention=digest(contention), plans=plans,
                    session_key=keys.pop())
    if cuda_idle:
        settings["process_gap_ms"] = CUDA_PROCESS_GAP_MS
        for field in ("measured_cpu", "measured_cuda"):
            settings[field] = rows[0]["candidate"][field]
            require(all(r["candidate"][field] == settings[field] for r in rows),
                    "measured device candidates changed")
    host = hosts.pop()
    key = policy.workload_key(app="inference.total", graph=graph, shape=shape, dtype="f32",
                              calls=calls, workload=digest(settings), device=host,
                              driver=settings["session_key"] or "cpu", topology=host, abi=host)
    caps = {(r["candidate"]["device_limit"], r["candidate"]["pinned_limit"]) for r in rows}
    require(len(caps) == 1, "GPU memory ceilings changed")
    device, pinned = caps.pop()
    budgets = dict(device_bytes=device, pinned_bytes=pinned)
    limits = dict(state="fresh", calls=calls, **budgets)
    evidence = [tuple(_run(row[k], key, i+1, budgets) for k in ("baseline", "candidate"))
                for i, row in enumerate(rows)]
    train, test = evidence[:1], evidence[1:]
    assessment = policy.assess_total(train, test, key=key, mode="tune", **limits)
    decision = assessment
    if len(plans) != 1:
        decision = policy.TotalDecision(False, "route_drift")
    elif decision.accepted and any(r["candidate"]["warm_p99_ns"] > r["baseline"]["warm_p99_ns"]
                                  for r in rows[1:]):
        decision = policy.TotalDecision(False, "warm_p99", decision.break_even_calls)
    published = False
    if decision.accepted and profiles is not None:
        winner = policy.publish_total(profiles, key, train, test, mode="tune", **limits)
        base, alt = [r.candidate.route for r in train[0]]
        require(winner == alt and policy.resolve_total(profiles, key, base, allowed=(base, alt),
                mode="apply", **limits) == alt, "total receipt failed to resolve")
        published = True
    return dict(schema="axon.inference.comparison.v1", key=key, settings=settings, limits=limits,
                holdout=summarize(rows), assessment=asdict(assessment),
                decision=asdict(decision), published=published, activated=False, rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("--binary", required=True, type=Path)
    cli.add_argument("--calls", type=int, default=128)
    cli.add_argument("--samples", type=int, default=8)
    cli.add_argument("--baseline", choices=("cpu", "cpu-fused"), default="cpu")
    cli.add_argument("--candidate", choices=("cpu-fused", "cpu-tile", "session"), default="session")
    cli.add_argument("--cpu-threads", type=int, default=1)
    cli.add_argument("--tile-rows", type=int, default=0)
    cli.add_argument("--pairs", type=int, default=6, help="even holdout count, 6..32")
    cli.add_argument("--seed", type=int, default=471)
    cli.add_argument("--contention", default="solo")
    cli.add_argument("--cuda-idle", action="store_true", help="authorize a single idle GPU by full UUID")
    cli.add_argument("--profiles", type=Path, help="publish a passing receipt in this private directory")
    try:
        result = compare(**vars(cli.parse_args()))
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, OverflowError, struct.error) as exc:
        cli.exit(1, f"axon_session_total: {exc}\n")
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    sys.exit(0 if result["decision"]["accepted"] else 2)
