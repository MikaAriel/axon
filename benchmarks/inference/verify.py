"""Check the bundled synthetic reports, then print their latency table."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "cpu"
HARNESS = hashlib.sha256((ROOT / "compare.py").read_bytes()).hexdigest()


def check(ok, key):
    if not ok:
        raise ValueError(f"invalid inference report: {key}")


def read(name):
    report = json.loads((DATA / f"{name}.json").read_text())
    check(report["schema"] == "axon.inference.v1" and report["harness_sha256"] == HARNESS, name)
    check(report["workload"] == ("mlp" if name == "fused" else name)
          and report["device"] == "cpu" and report["threads"] == 1 and not report["sample_vram"]
          and report["shape"] == [8, 64] and report["seed"] == 1976
          and report["repeats"] == 1000 and report["warmup"] == 50
          and len(set(report["input_sha256"])) == 2, name)
    rows = report["results"]
    expected = {"axon"} if name == "fused" else {"axon", "compile", "aoti", "eager", "ort", "tensorrt"}
    check(rows.keys() == expected, name)
    for backend, row in rows.items():
        if backend == "tensorrt":
            check(row == dict(status="skipped", reason="requires CUDA"), backend)
            continue
        check(row["status"] == "ok" and 0 < row["p50_ns"] <= row["p95_ns"] <= row["p99_ns"]
              and row["cold_ns"] == row["prepare_ns"] + row["first_ns"]
              and min(row["prepare_ns"], row["first_ns"], row["rss_kib"]) > 0
              and math.isfinite(row["checksum"]) and len(row["max_abs_errors"]) == 2
              and all(0 <= error <= 2e-5 for error in row["max_abs_errors"]), (name, backend))
    axon = rows["axon"]
    d = axon["diagnostics"]
    check(d["device"] == -1 and axon["options"] == (["--fuse-cpu"] if name == "fused" else []), name)
    if name == "fused":
        check(d["parity_probes"] == 2 and d["candidate_selected"]
              and d["backend"]["fused_pairs"] == d["backend"]["tiled_linear"] == 2, name)
    return report


def main():
    runs = {name: read(name) for name in ("mlp", "fused", "gemm", "attention")}
    check(len({r["results"]["axon"]["binary_sha256"] for r in runs.values()}) == 1, "executable")
    for field in ("input_sha256", "weights_sha256"):
        check(runs["mlp"][field] == runs["fused"][field], field)
    for field in ("artifact_sha256", "checksum"):
        check(runs["mlp"]["results"]["axon"][field] == runs["fused"]["results"]["axon"][field], field)
    print("| Graph | Backend | Prepare ms | First ms | p50 µs | p95 µs | p99 µs | Peak KiB |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, report in runs.items():
        for backend, r in report["results"].items():
            if r["status"] == "ok":
                print(f"| {name} | {backend} | {r['prepare_ns']/1e6:.3f} | {r['first_ns']/1e6:.3f} "
                      f"| {r['p50_ns']/1e3:.3f} | {r['p95_ns']/1e3:.3f} "
                      f"| {r['p99_ns']/1e3:.3f} | {r['rss_kib']} |")


if __name__ == "__main__":
    main()
