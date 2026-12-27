"""Recompute setup medians per process and execution medians per paired group."""
import csv
import math
from pathlib import Path
from statistics import median
import sys

path = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).with_name("paired.csv")
with path.open() as stream:
    rows = list(csv.DictReader(stream))
if len(rows) != 240 or any(len({r[k] for r in rows}) != 1 for k in ("cpu", "axon_kernel", "fftw_version")):
    raise ValueError("unexpected coverage or mixed environment")
print("n,axon_setup_us,fftw_setup_us,axon_call_ns,fftw_call_ns,paired_axon_over_fftw,max_abs")
for n in (256, 1024, 4096):
    group = [r for r in rows if int(r["n"]) == n]
    calls = 262144 // n
    for i, r in enumerate(group):
        run, pair = divmod(i, 20)
        if (int(r["run"]), int(r["pair"]), int(r["calls"]), r["first"]) != (
                run, pair, calls, ("axon", "fftw")[(run+pair)%2]):
            raise ValueError("order mismatch")
        for lib in ("axon", "fftw"):
            field = lib + "_setup_ns"
            if int(r[field]) <= 0 or r[field] != group[run*20][field] or int(r[lib + "_ns"]) <= 0:
                raise ValueError("timing mismatch")
            if not 0 <= float(r[lib + "_max_abs"]) <= 24*2**-23*math.sqrt(n):
                raise ValueError("error bound")
    if len(group) != 80:
        raise ValueError("missing pairs")
    setup = [median(int(r[k + "_setup_ns"]) for r in group[::20])/1000 for k in ("axon", "fftw")]
    costs = [median(int(r[k + "_ns"]) for r in group)/calls for k in ("axon", "fftw")]
    ratio = median(int(r["axon_ns"])/int(r["fftw_ns"]) for r in group)
    worst = max(float(r[k + "_max_abs"]) for r in group for k in ("axon", "fftw"))
    print(n, *setup, *map(lambda v: round(v, 2), costs), round(ratio, 4), worst, sep=",")
