"""Rebuild the prepared-transform and frame table from the paired raw capture."""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]/"tools"))
import benchmark_fft_competition as bench


def main():
    for line in (ROOT/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        bench.require(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, "changed input " + name)
    identities = set()
    for record, table in (("raw.json.gz", "summary.csv"), ("prior.json.gz", "prior.csv")):
        doc = json.loads(gzip.decompress((ROOT/record).read_bytes()))
        for name, build in doc["builds"].items():
            identities.add((name, build["binary"]["math"], build["binary"]["extension"],
                            build["native"]["binary"]["fftw"], build["python"][0]["boot_token"]))
        verify_table(doc, table)
    bench.require(len(identities) == 2, "captures from different binaries or boots")


def verify_table(doc, table):
    bench.require(doc["fftw"] and doc["frames"] and "baseline" in doc["builds"], "incomplete capture")
    rows = bench.summarize(doc)
    bench.require(len(rows) == 62, "missing conditions")
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    bench.require((ROOT/table).read_bytes() == out.getvalue().encode(), "changed summary")
    for name, record in doc["builds"].items():
        bench.require(record["native"]["binary"]["source"] == bench.digest(bench.NATIVE),
                      "native comparison code changed")
        print(f"{name}: {len(record['python'])} Python sweeps, {len(record['frames'])} signals, "
              f"{len(record['native']['samples'])} FFTW pairs verified")
    print(f"Verified all 62 comparison rows in {table}")


if __name__ == "__main__":
    main()
