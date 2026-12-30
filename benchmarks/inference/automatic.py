"""Compare a scheduled replay with a qualified warm start in fresh CPU processes."""
import argparse
import csv
import os
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import compare

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OMP_NUM_THREADS="1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=6)
    args = parser.parse_args()
    if not 1 <= args.pairs <= 100:
        parser.error("use 1..100 pairs")
    import numpy as np
    import torch
    from axon_export import export

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        torch.manual_seed(compare.SEED)
        model = compare.model(64, "gemm")
        x = torch.randn(8, 64)
        reference = model(x).numpy()
        export(torch.export.export(model, (x,)), root / "model.axir")
        x.numpy().tofile(root / "input.f32")
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["pair", "order", "profiling", "cache", "evidence", "route", "prepare_ns",
                         "request_ns", "process_ns", "rss_kib", "qualified_arrivals", "deadline_miss"])
        common = ["--device", "cpu", "--mode", "strict", "--samples", "4", "--period-us", "10000",
                  "--deadline-us", "50000", "--profiles", tmp]
        key = chosen = None
        for pair in range(args.pairs + 1):
            # Make one receipt first. Then alternate full standard survey and
            # automatic startup. The standard survey can update only its hint.
            modes = ["standard", "auto"] if pair else ["qualify"]
            if pair and pair % 2 == 0:
                modes.reverse()
            for order, mode in enumerate(modes):
                out = root / f"output-{pair}-{order}.f32"
                cmd = [args.binary.resolve(), "model.axir", "input.f32", out, "--profiling", mode, *common]
                start = time.monotonic_ns()
                proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=30)
                elapsed = time.monotonic_ns() - start
                if proc.returncode:
                    raise RuntimeError(f"{mode} failed in pair {pair}: {proc.stderr} {proc.stdout}")
                row = json.loads(proc.stdout)
                info = row["explain"]
                if not pair:
                    key, chosen = info["key"], info["selected"]
                if info["key"] != key or not row["qualified"] or row["deadline_miss"]:
                    raise ValueError("qualification, timing or key mismatch")
                if mode == "auto" and (info["selected"] != chosen or info["evidence"] != "cached_qualification"
                                       or any(c["checks"] for c in info["candidates"])):
                    raise ValueError("wrong route or unexpected replay")
                if mode != "auto" and info["evidence"] != "fixed_arrivals":
                    raise ValueError("missing scheduled validation")
                np.testing.assert_allclose(np.fromfile(out, np.float32).reshape(reference.shape), reference,
                                           rtol=compare.RTOL, atol=compare.ATOL, equal_nan=False)
                writer.writerow([pair, order, mode, info["cache"], info["evidence"], info["selected"],
                                 row["prepare_ns"], row["request_ns"], elapsed, row["rss_kib"],
                                 info["qualification_arrivals"], int(row["deadline_miss"])])


if __name__ == "__main__":
    main()
