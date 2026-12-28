"""Replay CPU provider CSVs and validate the two strided C API sweeps offline.

All durations are in ns. Focus medians compare two cold processes per path.
Stride ratios are medians of the six paired AUTO/baseline block ratios per
shape. A comparison between builds in the Python grid is not a within-process
kernel comparison. The accompanying NumPy controls expose session variation.
"""
import csv
import itertools
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _providers(directory, temp):
    script = Path(__file__).resolve().parents[2] / "tools" / "benchmark_cpu_provider.py"
    builds, references, results = {}, {}, {}
    environment = None
    for role, tag in itertools.product(("base", "final"), ("grid", "grid64", "focus", "dual")):
        path = directory / f"{role}-{tag}.json"
        output = temp / path.with_suffix(".csv").name
        subprocess.run([sys.executable, "-B", str(script), "--verify", str(path), "--csv", str(output)],
                       stdout=subprocess.DEVNULL, check=True)
        _check(output.read_bytes() == path.with_suffix(".csv").read_bytes(), f"CSV mismatch: {path.name}")
        doc = json.loads(path.read_bytes())
        grid = tag.startswith("grid")
        bits = 64 if tag == "grid64" else 32
        dual = tag == "dual"
        _check(doc["config"] == dict(kind="grid" if grid else "focus", profile="off" if grid else "auto",
                                     calls=8 if grid else 32, bits=bits, blas=dual, seed=560,
                                     deadline_ns=50_000_000), f"wrong experiment: {path.name}")

        env = doc["environment"]
        sources = env.pop("sources")
        if environment is None:
            environment = env
        _check(env == environment, "CPU, affinity, scheduling, threads or versions differ")
        _check(builds.setdefault((role, dual), sources) == sources, "mixed binaries for one build")
        _check(all((library in sources) == dual for library in ("libaxon_openblas.so", "libaxon_onemkl.so")),
               "wrong provider build")
        for group in doc["groups"]:
            key = (bits, *group["case"])
            reference = group["records"]["axon"]["reference"]
            _check(references.setdefault(key, reference) == reference, f"different reference for {key}")
        with output.open(newline="") as stream:
            results[role, tag] = list(csv.DictReader(stream))
    for dual in (False, True):
        _check(builds["base", dual]["libaxon_math.so"] != builds["final", dual]["libaxon_math.so"],
               "identical math binaries for base and final")
    return results


def _grid(before, after):
    # The collector checks every shape, nesting order, offset and provider.
    pairs = []
    for old, new in zip(before, after, strict=True):
        identity = ("m", "k", "n", "offset_bytes", "requested")
        _check(all(old[k] == new[k] for k in identity), "unpaired grid")
        if old["requested"] == "axon":
            pairs.append((old, new))
    controls = [(old, new) for old, new in zip(before, after) if old["requested"] == "numpy"]

    def ratio(pair):
        return float(pair[1]["p50_ns"]) / float(pair[0]["p50_ns"])

    def summarize(indices):
        values = [ratio(pairs[i]) for i in indices]
        regressions = [i for i in indices if ratio(pairs[i]) > 1]
        return dict(conditions=len(indices), faster=sum(v < 1 for v in values), slower=len(regressions),
                    median_p50_ratio=median(values) if values else None,
                    faster_total_vs_numpy=sum(int(pairs[i][1]["total_ns"]) < int(controls[i][1]["total_ns"])
                                              for i in indices),
                    median_numpy_ratio_on_slower=median(ratio(controls[i]) for i in regressions)
                    if regressions else None)

    changed = [i for i, (a, b) in enumerate(pairs) if a["kernel"] != b["kernel"]]
    rows = sorted({int(a["m"]) for a, _ in pairs})
    summary = dict(all=summarize(range(len(pairs))), changed_kernel=summarize(changed),
                   by_rows={m: summarize([i for i, (a, _) in enumerate(pairs) if int(a["m"]) == m])
                            for m in rows})
    if changed:
        i = max(changed, key=lambda j: ratio(pairs[j]))
        row = pairs[i][1]
        summary["worst_changed"] = dict(shape=[int(row[k]) for k in ("m", "k", "n")],
                                        offset_bytes=int(row["offset_bytes"]),
                                        axon_p50_ns=[float(t["p50_ns"]) for t in pairs[i]],
                                        numpy_p50_ns=[float(t["p50_ns"]) for t in controls[i]])
    return summary


def _focus(rows):
    # Sort by actual setup + all 32 calls, not an estimated steady-state time.
    summary = {}
    for m in (4096, 94240, 1148550):
        cases = [x for x in rows if int(x["m"]) == m]
        ranked = []
        for name in sorted({r["requested"] for r in cases}):
            pair = [r for r in cases if r["requested"] == name]
            _check([r["reverse"] for r in pair] == ["0", "1"], "unpaired focus")
            ranked.append(dict(requested=name, selected=[r["selected"] for r in pair],
                               kernel=[r["kernel"] for r in pair],
                               calls=sum(int(r["calls"]) for r in pair),
                               misses=sum(int(r["misses"]) for r in pair),
                               max_ns=max(int(r["max_ns"]) for r in pair),
                               **{k: median(float(r[k]) for r in pair)
                                  for k in ("setup_ns", "p50_ns", "total_ns")}))
        summary[m] = sorted(ranked, key=lambda r: r["total_ns"])
    return summary


def _stride(path):
    axes = itertools.product((6, 7, 8, 9, 10, 11, 12, 17, 31, 64, 256, 4096, 94240, 1148550),
                             (7, 8, 15, 16, 31, 32, 33, 63, 64), range(2, 8), (0, 1))
    ratios, large = {}, []
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        _check(next(reader, None) == "m,k,n,pad,round,first,repeats,baseline_ns,auto_ns".split(","),
               "stride columns")
        for m, k, n, pad in axes:
            if m > 4096 and (k, n) != (32, 7):
                continue
            reps = max(1, 10000 // (m*k))
            times = []
            for i in range(1, 7):
                row = list(map(int, next(reader, [])))
                _check(len(row) == 9 and row[:7] == [m, k, n, pad, i, i % 2, reps]
                       and min(row[7:]) > 0, f"stride coverage or timing: {path.name}")
                times.append(row[7:])
            ratios[m, k, n, pad] = median(y/x for x, y in times)
            if m > 4096:
                large.append(dict(m=m, pad=pad, baseline_ns=median(x for x, _ in times),
                                  auto_ns=median(y for _, y in times)))
        _check(next(reader, None) is None, "extra stride record")
    return ratios, dict(faster=sum(r < 1 for r in ratios.values()),
                        worst_ratio=max(ratios.values()), median_ratio=median(ratios.values()), large=large)


def verify(root: Path) -> dict:
    """Check recorded identities, recompute summaries and return JSON-friendly tables."""
    with TemporaryDirectory() as temp:
        results = _providers(root / "narrow", Path(temp))
    first, a = _stride(root / "stride1.csv")
    second, b = _stride(root / "stride2.csv")
    return dict(provider_conditions=sum(map(len, results.values())),
                provider_verified=sum(int(r["verified"]) for rows in results.values() for r in rows),
                grid={tag: _grid(results["base", tag], results["final", tag]) for tag in ("grid", "grid64")},
                focus={f"{role}-{tag}": _focus(rows) for (role, tag), rows in results.items()
                       if tag in ("focus", "dual")},
                stride=dict(conditions=len(first), rounds_per_condition=6, sessions=[a, b],
                            faster_both=sum(first[k] < 1 and second[k] < 1 for k in first)))


if __name__ == "__main__":
    print(json.dumps(verify(Path(__file__).resolve().parent), indent=2))
