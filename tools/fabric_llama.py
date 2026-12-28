#!/usr/bin/env python3
"""Opt-in WAN benchmark for independent one-shot benchmark_llama.cpp requests.

Supply a private JSON worker manifest on stdin. No endpoint discovery, shell,
service management or retry. A runtime digest is a caller declaration.
"""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import os
import re
import selectors
from statistics import median
import subprocess
import sys
import time

from verify_llama_baseline import FIXED, LENGTHS, require, sequence, unique

NOW = time.perf_counter_ns
RESERVED = ("--trial", "--input-tokens", "--model-sha256")


def manifest(raw):
    require(len(raw) <= 65536, "manifest too large")
    cfg = json.loads(raw, object_pairs_hook=unique)
    require(type(cfg) is dict and cfg.keys() == {"workers"}, "invalid manifest")
    workers = cfg["workers"]
    require(type(workers) is list and len(workers) == 2, "two workers required")
    for w in workers:
        require(type(w) is dict and w.keys() == {"argv", "runtime_sha256", "model_sha256", "ftype"},
                "invalid worker")
        for key in ("model_sha256", "runtime_sha256"):
            require(re.fullmatch("[0-9a-f]{64}", w[key]) and w[key] == workers[0][key], key)
        require(type(w["ftype"]) is int and 0 <= w["ftype"] < 2**31 and
                w["ftype"] == workers[0]["ftype"], "quantization mismatch")
        args = w["argv"]
        require(type(args) is list and 1 <= len(args) <= 64 and all(
            type(a) is str and a and "\0" not in a and a not in RESERVED for a in args), "invalid argv")
    require(workers[0]["argv"] != workers[1]["argv"], "duplicate commands")
    return workers


def invoke(worker, length, trial, timeout):
    args = worker["argv"] + ["--model-sha256", worker["model_sha256"], "--input-tokens", str(length),
                            "--trial", str(trial)]
    end = time.monotonic() + timeout
    data = bytearray()
    with subprocess.Popen(args, shell=False, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as child, selectors.DefaultSelector() as poll:
        try:
            poll.register(child.stdout, selectors.EVENT_READ)
            while True:
                remaining = end - time.monotonic()
                require(remaining > 0 and poll.select(remaining), "timeout")
                chunk = os.read(child.stdout.fileno(), 4096)
                if not chunk:
                    break
                data.extend(chunk)
                require(len(data) <= 16384, "reply too large")
            require(child.wait(timeout=end - time.monotonic()) == 0, "worker failed")
        finally:
            if child.poll() is None:
                child.kill()
    return json.loads(data, object_pairs_hook=unique)


def validate(row, w, length, trial):
    fixed = dict(schema="llama-baseline-v1", trial=trial, model_sha256_declared=w["model_sha256"],
                 ftype=w["ftype"], ctx=256, batch=128, ubatch=128, sampler="greedy",
                 seed=0, seed_applied=False, warmups=0, input_tokens=length, output_tokens=16)
    require(type(row) is dict, "invalid capture")
    for key, value in fixed.items():
        require(type(row[key]) is type(value) and row[key] == value, key)
    require(re.fullmatch("[a-zA-Z0-9_-]{1,63}", row["architecture"]), "architecture")
    for k in ("parameters", "model_tensor_bytes", "layers", "threads", "prefill_ns", "ttft_ns",
              "decode_ns", "request_ns", "cold_e2e_ns", "setup_ns"):
        require(type(row[k]) is int and 0 < row[k] < 2**63, k)
    for k, n in (("input_ids", length), ("output_ids", 16)):
        require(type(row[k]) is list and len(row[k]) == n and
                all(type(x) is int and 0 <= x < 2**31 for x in row[k]), k)
    if w["model_sha256"] == FIXED["model_sha256_declared"]:
        ids = sequence()
        require(row["input_ids"] + row["output_ids"] == ids[:length + 16], "archived token mismatch")
        for key in ("architecture", "parameters", "layers", "model_tensor_bytes", "ftype"):
            require(row[key] == FIXED[key], key)
    intervals = row["token_interval_ns"]
    require(type(intervals) is list and len(intervals) == 16 and
            all(type(v) is int and 0 < v < 2**63 for v in intervals) and
            intervals[0] == row["ttft_ns"] and sum(intervals[1:]) == row["decode_ns"],
            "interval mismatch")
    for key in ("gpu_free_before_bytes", "gpu_free_ready_bytes", "gpu_free_after_bytes"):
        require(type(row[key]) is int and 0 <= row[key] < 2**63, "invalid GPU memory counter")
    require(row["prefill_ns"] <= row["ttft_ns"] and
            row["ttft_ns"] + row["decode_ns"] == row["request_ns"] and
            row["setup_ns"] + row["request_ns"] == row["cold_e2e_ns"], "timing mismatch")
    for k in ("gpu_layers_requested", "gpu_layers_reported"):
        require((k == "gpu_layers_reported" and row[k] is None) or
                (type(row[k]) is int and 0 <= row[k] <= 128), k)
    requested, reported = row["gpu_layers_requested"], row["gpu_layers_reported"]
    require((not requested and not reported) or (reported and reported <= requested), "offload mismatch")
    return {k: row[k] for k in ("architecture", "parameters", "layers", "model_tensor_bytes",
                                "threads", "gpu_layers_requested", "gpu_layers_reported")}


def benchmark(workers, count, timeout, report):
    start = NOW()
    report.update(status="probe_failed_no_retry", probes=[], inputs={}, outputs={})
    costs = [0, 0]
    first = workers[0]
    report.update(model_sha256_declared=first["model_sha256"],
                  runtime_sha256_declared=first["runtime_sha256"], ftype=first["ftype"],
                  sampler="greedy", seed=0, seed_applied=False, batch=128, ubatch=128,
                  ctx=256, output_tokens=16)
    for length in LENGTHS:
        for lane, w in enumerate(workers):
            begin = NOW()
            row = invoke(w, length, 1, timeout)
            identity = validate(row, w, length, 1)
            require(report.setdefault("adapter", identity) == identity, "worker mismatch")
            for field, source in (("inputs", "input_ids"), ("outputs", "output_ids")):
                require(report[field].setdefault(length, row[source]) == row[source], "token mismatch")
            elapsed = NOW() - begin
            costs[lane] += elapsed
            report["probes"].append(dict(worker=lane, input_tokens=length, wall_ns=elapsed))
    require(report["inputs"][32] == report["inputs"][128][:32], "prompt prefix")
    report["probe_ns"] = NOW() - start
    fastest = min(range(2), key=costs.__getitem__)
    report["single_worker"] = fastest

    def batch(lanes, trial):
        begin = NOW()

        def request(index, lane):
            length = LENGTHS[index % 2]
            sent = NOW()
            row = invoke(workers[lane], length, trial, timeout)
            require(validate(row, workers[lane], length, trial) == report["adapter"] and
                    row["input_ids"] == report["inputs"][length] and
                    row["output_ids"] == report["outputs"][length], "request mismatch")
            done = NOW()
            return dict(id=index, worker=lane, input_tokens=length, queue_ns=sent - begin,
                        service_ns=done - sent, latency_ns=done - begin, adapter_ttft_ns=row["ttft_ns"],
                        adapter_decode_ns=row["decode_ns"], adapter_cold_ns=row["cold_e2e_ns"],
                        inter_token_ns=row["token_interval_ns"][1:],
                        gpu_free_bytes=[row[f"gpu_free_{t}_bytes"] for t in ("before","ready","after")])

        # All requests arrive together. Dispatch another only when a worker
        # has returned a complete, validated response. Drain outstanding work on error.
        samples, pending = [], {}
        free = list(lanes)
        with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
            index = 0
            while len(samples) < count:
                while free and index < count:
                    lane = free.pop(0)
                    pending[pool.submit(request, index, lane)] = lane
                    index += 1
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    samples.append(future.result())
                    free.append(pending.pop(future))
        wall = NOW() - begin
        times = sorted(r["latency_ns"] for r in samples)
        intervals = sorted(v for r in samples for v in r["inter_token_ns"])
        return dict(inter_token_count=len(intervals),
                    inter_token_p99_ns=intervals[(99*len(intervals)-1)//100],
                    wall_ns=wall, output_tps=16 * count * 1e9 / wall,
                    latency_median_ns=median(times), latency_p99_ns=times[(99 * count - 1) // 100],
                    samples=sorted(samples, key=lambda r: r["id"]))

    report["status"] = "single_failed_no_retry"
    report["single"] = batch([fastest], 2)
    report["status"] = "pair_failed_no_retry"
    report["pair"] = batch([0, 1], 3)
    report["throughput_ratio"] = report["single"]["wall_ns"] / report["pair"]["wall_ns"]
    report["status"] = "matched"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trusted", action="store_true", required=True,
                        help="I authorize both supplied argv arrays and their transport")
    parser.add_argument("--requests", type=int, default=4, choices=range(2, 17, 2))
    parser.add_argument("--timeout", type=float, default=90)
    args = parser.parse_args()
    report = dict(schema="axon.fabric.llama.1", requests_per_arm=args.requests,
                  status="invalid_manifest", runtime_identity="caller_declared")
    try:
        require(0 < args.timeout <= 600, "timeout")
        workers = manifest(sys.stdin.buffer.read(65537))
        benchmark(workers, args.requests, args.timeout, report)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError,
            subprocess.SubprocessError):
        pass  # Never echo arguments, raw worker diagnostics or private paths.
    print(json.dumps(report, allow_nan=False))
    return int(report["status"] != "matched")


if __name__ == "__main__":
    sys.exit(main())
