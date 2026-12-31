"""Recompute the public follow-up tables from independent process records."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
from statistics import median

import metal_compare
import metal_verify
import train_input_verify

ROOT = Path(__file__).resolve().parent / "optimized-results"
GPU = {"pro": "NVIDIA RTX PRO 4000 Blackwell", "a4000": "NVIDIA RTX A4000"}
CASES = {
    "binding": ("mlp-8-64", 1, ("ort", "bridge", "native-python"), "native-python"),
    "blocked": ("attention-32-64", 1, ("ort", "axon", "blocked"), "blocked"),
}
for batch in (32, 128):
    for prefix, threads in (("panels", 1), ("parallel", 4)):
        CASES[f"{prefix}{batch}"] = (
            f"mnist-{batch}", threads, ("ort", "fused", "panel16", "panel32"), "panel32"
        )
for key in GPU:
    CASES[f"{key}-mlp"] = (
        "mlp-8-64", 1, ("graph", "replay", "single-replay", "mlp-replay", "lt-replay"), "single-replay"
    )
    CASES[f"{key}-attention"] = (
        "attention-32-64", 1, ("graph", "axon", "dense", "dense-replay"), "dense-replay"
    )


def require(ok):
    if not ok:
        raise ValueError("inconsistent follow-up evidence")


# Retain the first experiment's fixture names so a different input or model
# cannot masquerade as a follow-up. Comparisons only use *new* paired rounds.
KERNELS = {
    "blocked": ("eager", "ort", "blocked", "vectorized"),
    "binding": ("eager", "ort", "bridge", "native-python", "fixed-python"),
}
for name in CASES:
    if name.startswith(("panels", "parallel")):
        KERNELS[name] = ("eager", "ort", "panel32", "panel64")
    elif name.endswith("-attention"):
        KERNELS[name] = ("eager", "graph", "dense", "dense-replay", "warp", "warp-replay")


def inference_tables(records, cases, previous=None):
    require(set(records) == cases.keys())
    routes, pairs = [], []
    hashes = {}
    for name, (fixture, threads, modes, target) in cases.items():
        rows = records[name]
        summary = metal_verify.summarize(rows, 10)
        gpu = GPU.get(name.split("-")[0])
        require(summary["fixture"] == fixture and summary["thread_budget"] == threads)
        require(tuple(summary["medians"]) == modes and rows[0].get("gpu_model") == gpu)
        require(rows[0]["samples"] == 2000 and rows[0]["audit_order"] is False)
        identity = rows[0]["input_sha256"], rows[0]["model_sha256"]
        require(hashes.setdefault(fixture, identity) == identity)
        if previous is not None:
            prior = previous[name][0]
            require(identity == (prior["input_sha256"], prior["model_sha256"]))
            require(prior.get("gpu_model") == gpu and prior["threads"] == threads)
        for mode, s in summary["medians"].items():
            trials = [r for r in rows if r["mode"] == mode]
            routes.append(dict(
                test=name, fixture=fixture, device=gpu or "CPU", threads=threads, mode=mode,
                prepare_ms=median(t["prepare_ns"] for t in trials) / 1e6,
                launch_to_first_ms=s["elapsed_ms"][1], launch_to_1024_ms=s["elapsed_ms"][1024],
                p50_us=s["warm_us"]["p50"], p95_us=s["warm_us"]["p95"], p99_us=s["warm_us"]["p99"],
                max_us=s["observed_max_us"], calls_per_second=s["throughput"], peak_rss_mib=s["rss_mib"],
                sampled_vram_mib=max(t["vram_sampled_bytes"] for t in trials) / 2**20 if gpu else "",
                max_abs=max(t["max_abs"] for t in trials),
            ))
        comparisons = [(mode, target) for mode in modes if mode != target]
        if previous is not None and gpu:
            comparisons.extend([("dense", "warp"), ("graph", "dense-replay")])
        for mode, candidate in comparisons:
            contrast = metal_compare.compare(rows, mode, candidate)
            for q in ("p50", "p99"):
                v = contrast[q]
                pairs.append(dict(test=name, base=mode, target=candidate, metric=q,
                                  base_us=v["base_us"], target_us=v["target_us"], ratio=v["speedup"],
                                  low95=v["ci95"][0], high95=v["ci95"][1], wins=v["wins"],
                                  losses=v["losses"], ties=v["ties"]))
    return dict(inference=routes, pairs=pairs)


def tables(data):
    require(set(data) == {"inference", "training", "trt"})
    inference = inference_tables(data["inference"], CASES)
    training, transfers = [], []
    require(set(data["training"]) == set(data["trt"]) == GPU.keys())
    for key, device in GPU.items():
        reports = data["training"][key]
        require(len(reports) == 2)
        for phase, report in zip(("initial", "confirmation"), reports, strict=True):
            require(report["device"] == device and report["arguments"]["additional_routes"] is True)
            require(report["arguments"]["workers"] == 0)
            for row in train_input_verify.verify(report):
                base = "resident" if row["route"] in ("resident", "axon-resident") else "torch_cpu"
                runs = [{r["route"]: r for r in pair["runs"]} for pair in report["paired"]
                        if pair["batch"] == row["batch"]]
                rates = [r[row["route"]]["samples_per_s"] / r[base]["samples_per_s"] for r in runs]
                training.append(dict(phase=phase, **row, comparison_base=base,
                                     route_over_base=median(rates), route_wins=sum(v > 1 for v in rates),
                                     prepare_ms=median(r[row["route"]]["pipeline_prepare_ms"] for r in runs)))
        cases = data["trt"][key]
        require(set(cases) == {"mlp", "resnet18-b1", "resnet18-b32"})
        for case, payload in (("mlp", 1536), ("resnet18-b1", 606112), ("resnet18-b32", 19395584)):
            r = cases[case]
            slot = r["slot"]
            require(r["pairs"] == 128 and r["warmup"] == 8 and math.isfinite(r["checksum"]))
            require(slot["kind"] == "tensorrt" and slot["failed"] is False and slot["slots"] == 1)
            require(re.fullmatch("[0-9a-f]{64}", slot["plan_sha256"]))
            require(payload == slot["input_bytes"] + slot["output_bytes"])
            for mode, count in (("staged", 3), ("resident", 1)):
                require(r[mode + "_payload_bytes"] == payload * count)
                times = [r[f"{mode}_{q}_ns"] for q in ("p50", "p95", "p99", "max")]
                require(all(metal_verify.positive(t) for t in times) and times == sorted(times))
                transfers.append(dict(device=device, case=case, mode=mode, pairs=r["pairs"],
                                      payload_bytes=payload * count, p50_us=times[0]/1000,
                                      p95_us=times[1]/1000, p99_us=times[2]/1000, max_us=times[3]/1000))
    return dict(**inference, training=training, tensorrt=transfers)


def arrival_rows(records):
    """Account for every scheduled arrival, including windows without a single result."""
    require([r["deadline_ns"] for r in records] == [500000, 1000])
    candidates = {"cpu-q1", "cpu-q2", "cpu-attention-blocked-q2", "cpu-attention-vectorized-q2"}
    rows = []
    for record in records:
        require(record["mode"] == "strict" and record["concurrency"] == 2)
        require(record["input_binding"] == "canary_pair" and record["consumer"] == "host_fp64_sum")
        require(record["period_ns"] == 1000000 and record["samples"] == 128)
        selected = record["selected"]
        require(record["qualified"] is (selected is not None))
        require(selected is None or selected in candidates)
        require(len(record["candidates"]) == 4 and {c["name"] for c in record["candidates"]} == candidates)
        for c in record["candidates"]:
            require(len(c["rounds"]) == len(c["checks"]) == 2)
            require((c["confirmation"] is not None) == (c["name"] == selected))
            windows = [("survey", c["rounds"]), ("check", c["checks"])]
            if c["name"] == selected:
                windows.append(("confirmation", [c["confirmation"]]))
            for phase, measurements in windows:
                for i, window in enumerate(measurements):
                    f = window["foreground"]
                    require(window["n"] == f["offered"] == 128 and window["background"]["offered"] == 0)
                    require(sum(window["canary_submitted"]) == f["submitted"])
                    require(f["submitted"] + f["busy"] + f["denied"] + f["skipped"] == f["offered"])
                    require(f["delivered"] == f["on_time"] + f["late"])
                    require(f["delivered"] + f["uncertain"] + f["errors"] + f["expired"] == f["submitted"])
                    require(f["on_time"] + window["misses"] == f["offered"])
                    require(window["passed"] is (window["misses"] == 0))
                    if c["name"] == selected and phase != "survey":
                        require(window["passed"])
                    rows.append(dict(deadline_ns=record["deadline_ns"], route=c["name"],
                                     selected=c["name"] == selected, phase=phase, window=i+1,
                                     **f, misses=window["misses"], passed=window["passed"],
                                     **{q: window[q] if f["delivered"] else ""
                                        for q in ("p50_ns", "p95_ns", "p99_ns", "p999_ns", "max_ns")}))
    return rows


def read_archive(root):
    blob = (root / "measurements.json.gz").read_bytes()
    require(hashlib.sha256(blob).hexdigest() == (root / "measurements.sha256").read_text().strip())
    return json.loads(gzip.decompress(blob), object_pairs_hook=metal_compare.unique_fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="write to a new directory instead of comparing checked-in CSVs")
    parser.add_argument("--kernels", action="store_true", help="verify the second set of paired kernels")
    args = parser.parse_args()
    data = read_archive(ROOT)
    root = ROOT
    if args.kernels:
        root = ROOT.with_name("kernel-results")
        cases = {name: (*CASES[name][:2], modes, modes[-1]) for name, modes in KERNELS.items()}
        followup = read_archive(root)
        reports = inference_tables(followup["inference"], cases, previous=data["inference"])
        reports["arrivals"] = arrival_rows(followup["arrivals"])
    else:
        reports = tables(data)
    if args.out:
        args.out.mkdir()
    for key, rows in reports.items():
        text = io.StringIO()
        writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.8g}" if isinstance(v, float) else v for k, v in row.items()})
        content = text.getvalue().encode()
        filename = key + ".csv"
        if args.out:
            (args.out / filename).write_bytes(content)
        else:
            require(content == (root / filename).read_bytes())
        print(filename, len(rows))


if __name__ == "__main__":
    main()
