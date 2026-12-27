"""Check the fixed-size row-stride experiment. Python standard library only."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
SYSTEMS = {"e5": (11, ["avx2_fma"]), "xeon": (3, ["avx2_fma", "avx512_8_fma"]), "spark": (19, ["neon"])}
ROUNDS = 36


def require(ok, text):
    if not ok:
        raise ValueError(text)


def read(host, trial, cpu, kernels):
    path = ROOT / "raw" / f"{host}-{trial}.csv"
    cells, order = {}, set()
    with path.open() as stream:
        for row in csv.DictReader(stream):
            kernel = row.pop("kernel")
            x = {key: int(v) for key, v in row.items()}
            index = (x["bits"], kernel, x["round"])
            key = (*index, x["ldb"], x["copy"])
            slot = (*index, x["position"])
            require(x["verified"] == 1 and x["calls"] == 16 and x["cpu"] == cpu and x["total_ns"] > 0
                    and x["b_offset_bytes"] == (0, 64, 448)[x["round"] % 3] and 0 <= x["position"] < 8
                    and slot not in order and key not in cells, f"inconsistent record {path.name}: {key}")
            cells[key] = x["total_ns"] / x["calls"]
            order.add(slot)
    require(len(cells) == len(kernels) * 2 * 8 * ROUNDS, f"incomplete run {path.name}")
    return cells


def summary():
    for host, (cpu, kernels) in SYSTEMS.items():
        runs = [read(host, trial, cpu, kernels) for trial in (1, 2)]
        for kernel in kernels:
            for bits in (32, 64):
                layouts = [(n, 0) for n in (128, 129, 136, 144, 160, 192, 256)] + [(128 + 512 // bits, 1)]
                for stride, copy in layouts:
                    pairs = [(r[bits, kernel, i, 128, 0], r[bits, kernel, i, stride, copy])
                             for r in runs for i in range(ROUNDS)]
                    savings = [100*(1 - variant/base) for base, variant in pairs]
                    yield dict(system=host, bits=bits, kernel=kernel, ldb=stride, copy=copy, pairs=len(pairs),
                               baseline_ns=median(a for a, _ in pairs), variant_ns=median(b for _, b in pairs),
                               wins=sum(b < a for a, b in pairs), paired_saving_pct=round(median(savings), 3),
                               first_pct=round(median(savings[:ROUNDS]), 3),
                               second_pct=round(median(savings[ROUNDS:]), 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = list(summary())
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    digest = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  raw/{p.name}\n"
                     for p in sorted((ROOT / "raw").iterdir()))
    for name, content in [("summary.csv", stream.getvalue()), ("raw.sha256", digest)]:
        if args.write:
            (ROOT / name).write_bytes(content.encode())
        require((ROOT / name).read_bytes() == content.encode(), f"{name} mismatch")
    print(f"{len(rows)} cases, {sum(r['pairs'] for r in rows)} timing blocks, all checked")


if __name__ == "__main__":
    main()
