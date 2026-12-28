"""Verify the archived Qwen3.5 GGUF baseline and write four CSV rows.

    python3 -B tools/verify_llama_baseline.py benchmarks/heterogeneous-20261228/llm

Each row summarizes three trials. Medians are taken independently. Request
rates include prefill and 16 generated tokens, decode rates use 15 intervals.
The model digest and offload count are declarations from the capture. Offline
checks cannot establish file contents, device identity or process independence.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys

TRIALS = (1, 2, 3)
LENGTHS = (32, 128)
# Loader diagnostics have a different layer count from llama_model_n_layer().
OFFLOAD = {99: 34, 24: 24}
FIXED = dict(schema="llama-baseline-v1", architecture="qwen35", ftype=15, layers=32,
             model_sha256_declared="dec52a44569a2a25341c4e4d3fee25846eed4f6f0b936278e3a3c900bb99d37c",
             parameters=9197093888, model_tensor_bytes=5669638144,
             threads=2, ctx=256, batch=128, ubatch=128, warmups=0,
             sampler="greedy", seed=0, seed_applied=False,
             output_tokens=16, piece_bytes=16, eog_count=0)
TIMES = """backend_ns load_ns context_ns setup_ns tokenization_ns prefill_ns ttft_ns
           cold_ttft_ns decode_ns request_ns cold_e2e_ns""".split()
MEMORY = "gpu_free_before_bytes gpu_free_ready_bytes gpu_free_after_bytes".split()
RATES = ("prefill", "decode", "request", "cold_e2e")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def sequence():
    # Recorded tokenization of "Continue this sequence of integers.\n".
    # The two cuts fall inside numbers. Include the next 16 IDs in the check.
    ids = [22791, 411, 8240, 314, 24959, 13, 198]
    for i in range(128):
        ids.append(220)  # space
        ids.extend(15 + int(digit) for digit in str(i))
    return ids


def check(row, trial, length, requested):
    expected = dict(FIXED, trial=trial, input_tokens=length, gpu_layers_requested=requested,
                    gpu_layers_reported=OFFLOAD[requested])
    fields = set(expected) | set(TIMES + MEMORY) | {stage + "_tps" for stage in RATES}
    vectors = ("input_ids", "output_ids", "eval_ns", "token_interval_ns")
    require(type(row) is dict and row.keys() == fields.union(vectors), "unexpected fields")
    for key, value in expected.items():
        require(type(row[key]) is type(value) and row[key] == value, "unexpected " + key)
    for key in TIMES + MEMORY:
        require(type(row[key]) is int and 0 < row[key] < 2**63, "invalid " + key)
    for key in vectors:
        values = row[key]
        require(type(values) is list and len(values) == (length if key == "input_ids" else 16)
                and all(type(n) is int and 0 < n < 2**63 for n in values), "invalid " + key)
    ids = sequence()
    require(row["input_ids"] == ids[:length], "prompt IDs differ")
    require(row["output_ids"] == ids[length:length + 16], "generated IDs differ")

    evaluation, intervals = row["eval_ns"], row["token_interval_ns"]
    require(all(e <= dt for e, dt in zip(evaluation, intervals)), "evaluation exceeds interval")
    require(row["tokenization_ns"] + evaluation[0] <= intervals[0], "first token timing")
    sums = dict(setup_ns=row["backend_ns"] + row["load_ns"] + row["context_ns"],
                prefill_ns=evaluation[0], ttft_ns=intervals[0], decode_ns=sum(intervals[1:]),
                request_ns=sum(intervals), cold_ttft_ns=row["setup_ns"] + intervals[0],
                cold_e2e_ns=row["setup_ns"] + sum(intervals))
    for key, value in sums.items():
        require(row[key] == value, "inconsistent " + key)
    for stage, tokens in zip(RATES, (length, 15, 16, 16)):
        rate = row[stage + "_tps"]
        # The collector prints 12 significant digits.
        require(type(rate) in (int, float) and math.isfinite(rate) and
                math.isclose(rate, tokens * 1e9 / sums[stage + "_ns"], rel_tol=5.1e-12),
                "inconsistent " + stage + "_tps")


def summarize(rows):
    keys = """architecture ftype model_sha256_declared layers gpu_layers_requested
              gpu_layers_reported threads ctx input_tokens output_tokens""".split()
    summary = {k: rows[0][k] for k in keys}
    summary["n"] = len(rows)
    for key in TIMES:
        summary[key + "_p50"] = median(row[key] for row in rows)
    for stage in RATES:
        key = stage + "_tps"
        rates = [row[key] for row in rows]
        summary[key + "_p50"] = median(rates)
        summary[key + "_min"] = min(rates)
        summary[key + "_max"] = max(rates)
    for point in ("ready", "after"):
        summary[f"gpu_free_drop_{point}_bytes_p50"] = median(
            r["gpu_free_before_bytes"] - r[f"gpu_free_{point}_bytes"] for r in rows)
    return summary


def verify(directory):
    names = {f"llm-{t}-{n}-{g}.json" for t in TRIALS for n in LENGTHS for g in OFFLOAD}
    require({p.name for p in directory.glob("*.json")} == names, "missing or unexpected captures")
    results, seen = [], set()
    for length in LENGTHS:
        for requested in OFFLOAD:
            group = []
            for trial in TRIALS:
                path = directory / f"llm-{trial}-{length}-{requested}.json"
                try:
                    with path.open("rb") as f:
                        data = f.read(16385)
                    require(len(data) <= 16384, "oversized capture")
                    row = json.loads(data.decode("utf-8"), object_pairs_hook=unique)
                    check(row, trial, length, requested)
                    times = tuple(row["eval_ns"] + row["token_interval_ns"])
                    require(times not in seen, "duplicate timing samples")
                    seen.add(times)
                    group.append(row)
                except (ValueError, OverflowError, RecursionError, OSError) as exc:
                    raise ValueError(f"{path.name}: {exc}") from exc
            results.append(summarize(group))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    try:
        rows = verify(parser.parse_args().directory)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
