"""Offline replay of the 5 GPU, 4 shape, 2 memory mode cuBLAS comparison."""
import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "tools"))
import benchmark_cuda_reference as ref


DEVICES = {
    "v100": ("Tesla V100-SXM2-16GB", 11),
    "gb10": ("NVIDIA GB10", 19),
    "a4000-0": ("NVIDIA RTX A4000", 3),
    "blackwell": ("NVIDIA RTX PRO 4000 Blackwell", 2),
    "a4000-2": ("NVIDIA RTX A4000", 4),
}
SIZES = (128, 256, 512, 1024)


def replay():
    hashes = {}
    for line in (ROOT / "JSON_SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        ref.require(name not in hashes, "duplicate source")
        hashes[name] = checksum
    expected = {f"{label}-{n}.json" for label in DEVICES for n in SIZES}
    ref.require(set(hashes) == expected and
                {p.name for p in (ROOT / "raw").iterdir()} == {k + ".gz" for k in expected},
                "incomplete capture")
    for label, (gpu, cpu) in DEVICES.items():
        runs = set()
        for n in SIZES:
            name = f"{label}-{n}.json"
            raw = gzip.decompress((ROOT / "raw" / (name + ".gz")).read_bytes())
            ref.require(sha256(raw).hexdigest() == hashes[name], "modified original " + name)
            d = json.loads(raw)
            ref.validate(d)
            ref.require(d["benchmark_sha256"] == ref.sha(Path(ref.__file__)) and
                        d["adapter_sha256"] == ref.sha(ref.SOURCE), "reference source changed")
            ref.require(d["shape"] == [n]*3 and d["gpu"]["name"] == gpu and
                        d["conditions"]["allowed_cpus"] == [cpu] and d["gpu"]["latency_polls"] == 0 and
                        d["pairs"] == 500 and d["seed"] == 924 and d["quick"] is False, "wrong conditions")
            runs.add((d["boot_token"], d["runtime_c_sha256"], d["cublas_version"],
                      d["conditions"]["extension_sha256"], d["conditions"]["hardware_key"]))
            for mode in ref.MODES:
                r = d["results"][mode]
                times = r["times"]
                pairs = [(times[2*i + order.index("A")], times[2*i + order.index("B")])
                         for i, order in enumerate(d["order"])]
                row = dict(board=label, gpu=gpu, cublas_version=d["cublas_version"], n=n, mode=mode,
                           pairs=len(pairs), verified_calls=r["verified_calls"],
                           axon_faster=sum(a < b for a, b in pairs), ties=sum(a == b for a, b in pairs),
                           paired_axon_over_cublas=median(a/b for a, b in pairs),
                           paired_delta_ns=median(a-b for a, b in pairs))
                for path in ref.PATHS:
                    for stat in ("p50", "p95", "p99", "max"):
                        row[path[:-3] + "_" + stat + "_ns"] = r[path][stat]
                yield row
        ref.require(len(runs) == 1, "mixed builds or boots within a GPU")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", action="store_true", help="emit reconstructed CSV on stdout")
    args = parser.parse_args()
    rows = list(replay())
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    table = buf.getvalue().encode()
    if args.csv:
        sys.stdout.buffer.write(table)
    else:
        ref.require((ROOT / "summary.csv").read_bytes() == table, "summary changed")
        ratios = [row["paired_axon_over_cublas"] for row in rows]
        print(f"{len(rows)} conditions, {sum(r['pairs'] for r in rows)} pairs, "
              f"{sum(r['verified_calls'] for r in rows)} verified calls, "
              f"median ratio {median(ratios):.6f}, {sum(r < 1 for r in ratios)} below parity")


if __name__ == "__main__":
    main()
