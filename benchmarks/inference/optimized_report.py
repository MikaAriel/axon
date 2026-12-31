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


def tables(data):
    require(set(data) == {"inference", "training", "trt"} and set(data["inference"]) == CASES.keys())
    routes, pairs, training, transfers = [], [], [], []
    hashes = {}
    for name, (fixture, threads, modes, target) in CASES.items():
        rows = data["inference"][name]
        summary = metal_verify.summarize(rows, 10)
        gpu = GPU.get(name.split("-")[0])
        require(summary["fixture"] == fixture and summary["thread_budget"] == threads)
        require(tuple(summary["medians"]) == modes and rows[0].get("gpu_model") == gpu)
        require(rows[0]["samples"] == 2000 and rows[0]["audit_order"] is False)
        identity = rows[0]["input_sha256"], rows[0]["model_sha256"]
        require(hashes.setdefault(fixture, identity) == identity)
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
        for mode in modes:
            if mode == target:
                continue
            contrast = metal_compare.compare(rows, mode, target)
            for q in ("p50", "p99"):
                v = contrast[q]
                pairs.append(dict(test=name, base=mode, target=target, metric=q,
                                  base_us=v["base_us"], target_us=v["target_us"], ratio=v["speedup"],
                                  low95=v["ci95"][0], high95=v["ci95"][1], wins=v["wins"],
                                  losses=v["losses"], ties=v["ties"]))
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
    return dict(inference=routes, pairs=pairs, training=training, tensorrt=transfers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="write to a new directory instead of comparing checked-in CSVs")
    args = parser.parse_args()
    blob = (ROOT / "measurements.json.gz").read_bytes()
    require(hashlib.sha256(blob).hexdigest() == (ROOT / "measurements.sha256").read_text().strip())
    data = json.loads(gzip.decompress(blob), object_pairs_hook=metal_compare.unique_fields)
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
            require(content == (ROOT / filename).read_bytes())
        print(filename, len(rows))


if __name__ == "__main__":
    main()
