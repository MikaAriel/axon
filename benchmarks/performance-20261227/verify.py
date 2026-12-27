"""Replay the recorded measurements on a machine with Python and NumPy, without hardware access."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
AXON = HERE.parents[1]
sys.path[:0] = [str(AXON / "tools"), str(AXON / "python")]
import batch_regression
import benchmark_cuda_reference
import benchmark_python_total
import benchmark_sensor
import benchmark_signal
import device_profile


def check(condition, label):
    if not condition:
        raise ValueError(label)


def load(path):
    return json.loads((HERE / path).read_bytes())


def table(name, header, rows):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header.split())
    writer.writerows(rows)
    text = buf.getvalue()
    path = HERE / name
    if sys.argv[1:] == ["--write-tables"]:
        path.write_text(text)
    check(path.read_text() == text, name)


def replay_board():
    rows, periodic = [], []
    records = HERE.parent / "devices/raspberry-pi-zero-w"
    for stamp, n in (("082817", 16), ("082823", 32), ("082831", 64)):
        doc = json.loads((records / f"20261227T{stamp}Z.json").read_bytes())
        check(doc["settings"]["side"] == n and doc["settings"]["raw"]
              and doc["target"] == "raspberry-pi-zero-w" and device_profile.check(doc) == 7800,
              "final Pi record")
    for board in ("pi", "rt"):
        directory = HERE / board
        for path in sorted(directory.glob("*.json")):
            doc = load(path)
            if "samples" in doc and "period_ns" in doc:
                counts = device_profile.check_periodic(doc)
                periodic.append([board, path.stem, doc["dispatch"], doc["size"], doc["iterations"],
                                 *[counts[key] for key in ("skipped_releases", "expired_before_submission",
                                    "expired_before_dispatch", "completed_late", "deadline_misses",
                                    "max_consecutive_misses", "on_time_verified")], doc["cpp_allocations"]])
            elif doc.get("schema") == device_profile.SCHEMA:
                device_profile.check(doc)
                for item in doc["aggregate"]:
                    keys = ("mode", "depth", "queue")
                    runs = [r for r in doc["runs"] if all(r[k] == item[k] for k in keys)]
                    rows.append([path.stem, *[item[k] for k in keys], item["requests"],
                                 *[item["observed_ns"][k] for k in ("p50", "p99", "p100")],
                                 sum(r["over_1ms"] for r in runs), max(r["peak_managed_bytes"] for r in runs),
                                 median(r["prepare_ns"] for r in runs), runs[0]["kernel"]])
            elif path.name == "sensor.json":
                benchmark_sensor.validate(doc)
            elif path.name.startswith("frame-"):
                benchmark_signal.validate(doc)
            elif path.name.startswith("signal-"):
                # The first sweep predates first-frame and absolute-error recording.
                check(doc["digest"] == benchmark_signal.digest(doc)
                      and doc["summary_ns"] == benchmark_signal.summary(doc), path.name)
                for row in doc["runs"]:
                    check(row["peaks"] == list(benchmark_signal.TONES)*25 and
                          row["max_relative_l2"] <= benchmark_signal.tolerance(1024, doc["precision"]),
                          path.name)
            else:
                raise ValueError(path.name)
        for path in directory.glob("batch*.csv"):
            batch_regression.parse(path.read_text(), 0 if board == "pi" else 2, 9)
    table("device.csv", "run mode depth queue requests p50_ns p99_ns max_ns over_1ms peak_managed_bytes "
          "median_prepare_ns kernel", rows)
    table("periodic.csv", "board run dispatch size slots skipped before_submission before_dispatch late "
          "missed max_consecutive on_time cpp_allocations", periodic)


def replay_gemv():
    summary = []
    for target in ("gb10", "kvm"):
        with (HERE / f"gemv-{target}.csv").open() as f:
            raw = iter(csv.DictReader(f))
            for m in (32, 1024):
                for k in (2, 3, 4, 31, 32, 33):
                    times = {"A": [], "B": []}
                    paths = set()
                    for i in range(40):
                        for position, v in enumerate(("AB", "BA")[i % 2]):
                            row = next(raw)
                            check([int(row[key]) for key in ("rows", "k", "pair", "position", "calls")]
                                  == [m, k, i, position, 256] and row["version"] == v
                                  and int(row["elapsed_ns"]) > 0, "GEMV schedule")
                            times[v].append(int(row["elapsed_ns"]) / 256)
                            paths.add(row["kernel"])
                    check(len(paths) == 1, "kernel mismatch")
                    a, b = times["A"], times["B"]
                    summary.append([target, m, k, paths.pop(), median(a), median(b),
                                    round(median(x/y for x, y in zip(a, b)), 6)])
            check(next(raw, None) is None, "unexpected GEMV row")
    table("gemv.csv", "target m k path median_a_ns median_b_ns median_paired_a_over_b", summary)


def replay_external():
    fft = subprocess.check_output([sys.executable, "-B", str(HERE / "fft/summarize.py")])
    check(fft == (HERE / "fft/summary.csv").read_bytes(), "RFFT comparison")
    # Verifiers which regenerate their own tables run on disposable copies.
    with tempfile.TemporaryDirectory() as tmp:
        for sub, script, files in [
                ("xeon", "verify.py", ["counter-summary.csv", "order-summary.csv", "wide-summary.csv"]),
                ("stride", "analyze.py", ["packed.csv", "summary.csv", "processes.csv"])]:
            copy = shutil.copytree(HERE / sub, Path(tmp) / "data" / sub)
            subprocess.run([sys.executable, "-B", str(copy / script)], check=True,
                           env={**os.environ, "PYTHONPATH": str(AXON / "tools")})
            for name in files:
                check((copy/name).read_bytes() == (HERE/sub/name).read_bytes(), name)


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--write-tables"]):
        raise SystemExit("usage: verify.py [--write-tables]")
    if len(sys.argv) == 1:
        for line in (HERE / "SHA256SUMS").read_text().splitlines():
            digest, relative = line.split("  ", 1)
            check(hashlib.sha256((HERE / relative).read_bytes()).hexdigest() == digest, relative)
    replay_board()
    replay_gemv()
    check(list(batch_regression.compare([load("kvm-batch.json")])) == load("kvm-batch-summary.json"),
          "paired batch summary")
    benchmark_cuda_reference.validate(load("cuda-reference.json"))
    for name, count in (("held", 88), ("replan", 112)):
        check(benchmark_python_total.validate_total(load(f"tuning/{name}-latest.json")) == count, name)
    replay_external()
    print("Verified recorded measurements and tables")
