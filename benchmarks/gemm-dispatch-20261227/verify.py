"""Validate the saved trial schedules, identities and timings and regenerate the tables."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
SOURCES = {"verify.py", "loops.py", "measure.py", "repeat.cpp", "inspect_isa.py"}


def check(value, detail):
    if not value:
        raise ValueError(detail)


def digest(name):
    return sha256((ROOT / name).read_bytes()).hexdigest()


def read(name):
    SOURCES.add(name)
    d = json.loads((ROOT / name).read_bytes())
    if name != "isa.json":
        unsigned = {k: v for k, v in d.items() if k != "fingerprint"}
        encoded = json.dumps(unsigned, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        check(sha256(encoded).hexdigest() == d["fingerprint"], name)
    return d


def valid_stage(stage):
    parts = [stage[k] for k in ("prepare_ns", "first_call_ns", "rest_ns", "release_ns")]
    check(stage["verified"] is True and all(type(t) is int and t >= 0 for t in parts)
          and parts[1] and parts[2] and sum(parts) == stage["total_ns"], "timing or verification")


def verify_groups(host, doc, env):
    modes = {"numpy", "tune", "auto", "openblas", "onemkl", "disk_builtin", "disk_all"}
    if host == "xeon":
        modes.add("numpy_haswell")
    check(doc["rounds"] == 10 and doc["calls"] == 1000 and doc["haswell"] == (host == "xeon")
          and doc["script"] == digest("measure.py")
          and env["extension_sha256"] in doc["binaries"].values(), "wrong runner or build")
    check(env["allowed_cpus"] == ([3] if host == "xeon" else [11])
          and env["blas"][0]["architecture"] == ("SkylakeX" if host == "xeon" else "Haswell")
          and env["blas"][0]["num_threads"] == 1, "wrong environment")
    boot = doc["seeds"][0]["boot"]
    seeds = {}
    groups = defaultdict(list)
    order = defaultdict(list)
    for r in doc["seeds"] + doc["trials"]:
        bits, mode = r["bits"], r["mode"]
        observed = r["env"]
        if mode == "numpy_haswell":
            observed = dict(observed, blas=[dict(observed["blas"][0], architecture="SkylakeX")])
            check(r["env"]["blas"][0]["architecture"] == "Haswell", "wrong control")
        check(observed == env and r["boot"] == boot and boot, "environment drift")
        for stage in r["stages"]:
            valid_stage(stage)
        sel = r["stages"][0]["selection"]
        if mode.startswith("seed_"):
            check(len(r["stages"]) == 1 and sel["kernel_cache"] == "written", "missing calibration")
            if mode == "seed_builtin":
                check(sel["reason"] == "no_compatible_vendor", "unexpected vendor")
            else:
                check(sel["cache"] == "written", "missing vendor samples")
            seeds[bits, mode[5:]] = sel
            continue
        check(mode in modes and len(r["stages"]) == 2, "missing stage")
        if mode == "auto":
            check(sel["kernel"] == "avx2_fma", "unexpected default")
        if mode.startswith("disk_"):
            kind = mode[5:]
            seed = seeds[bits, kind]
            check(sel["kernel_cache"] == "hit" and sel["cache"] == ("hit" if kind == "all" else "disabled")
                  and sel["kernel"] == seed["kernel"] and sel["provider"] == seed["provider"], "cache replay")
        order[r["round"]].append((bits, mode))
        for phase, stage in enumerate(r["stages"]):
            groups[bits, phase, mode].append(stage)
    check(len(doc["seeds"]) == len(seeds) == 4 and set(order) == set(range(10)), "sweep incomplete")
    wanted = sorted((bits, name) for bits in (32, 64) for name in modes)
    for i in range(0, 10, 2):
        check(sorted(order[i]) == wanted and order[i][::-1] == order[i+1], "unbalanced sweep")
    for (bits, phase, mode), rows in sorted(groups.items()):
        numpy = groups[bits, phase, "numpy"]
        total = median(r["total_ns"] for r in rows)
        base = median(r["total_ns"] for r in numpy)
        winners = Counter(r["selection"]["kernel"] for r in rows)
        yield dict(host=host, bits=bits, group=("first", "second")[phase], path=mode,
                   total_ns=total, setup_ns=median(r["prepare_ns"] for r in rows),
                   mkl_fingerprint_ns=median(r["selection"].get("onemkl", {}).get("fingerprint_ns", 0)
                                             for r in rows) if not phase else None,
                   savings_pct=round(100*(1-total/base), 3),
                   wins=sum(a["total_ns"] < b["total_ns"] for a, b in zip(rows, numpy, strict=True)),
                   rounds=len(rows), kernels=" ".join(f"{k}={n}" for k, n in sorted(winners.items())))


def verify_loops(host, d, doc):
    check(d["rounds"] == 20 and d["calls"] == 256 and d["boot"] == doc["seeds"][0]["boot"]
          and d["env"] == doc["seeds"][0]["env"]
          and d["binaries"]["libaxon_math.so"] == doc["binaries"]["libaxon_math.so"]
          and all(d["binaries"][k] == digest(k) for k in ("loops.py", "repeat.cpp")), "inner loop identity")
    names = {"numpy", "plan", "avx2_fma"}
    if host == "xeon":
        names.update(f"avx512_{n}_fma" for n in (4, 6, 8))
        isa = read("isa.json")
        check(isa["math_sha256"] == d["binaries"]["libaxon_math.so"] and len(isa["examples"]) == 8
              and all(("ymm" if k.startswith("avx2") else "zmm") in v for k, v in isa["examples"].items()),
              "instruction sample")
    groups, order = defaultdict(list), defaultdict(list)
    for r in d["trials"]:
        check(r["verified"] is True and r["ns"] > 0, "invalid loop")
        groups[r["bits"], r["path"]].append(r["ns"])
        order[r["bits"], r["round"]].append(r["path"])
    check(len(order) == 40, "missing loop round")
    for bits in (32, 64):
        for i in range(0, 20, 2):
            check(sorted(order[bits, i]) == sorted(names) and order[bits, i][::-1] == order[bits, i+1],
                  "unbalanced loop")
    for (bits, path), times in sorted(groups.items()):
        yield dict(host=host, bits=bits, path=path, median_ns=round(median(times)/256, 3),
                   wins=sum(x < y for x, y in zip(times, groups[bits, "numpy"], strict=True)), rounds=len(times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()

    def emit(name, text):
        if args.write:
            (ROOT / name).write_bytes(text.encode())
        check((ROOT / name).read_bytes() == text.encode(), name)

    costs, loops = [], []
    for host in ("xeon", "e5"):
        doc = read(host + ".json")
        costs.extend(verify_groups(host, doc, doc["seeds"][0]["env"]))
        loops.extend(verify_loops(host, read(host + "-loops.json"), doc))
    for name, rows in (("groups.csv", costs), ("loops.csv", loops)):
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        emit(name, output.getvalue())
        SOURCES.add(name)
    emit("SHA256SUMS", "".join(f"{digest(p)}  {p}\n" for p in sorted(SOURCES)))
    print(f'Checked {sum(r["rounds"] for r in costs)} timed groups and {sum(r["rounds"] for r in loops)} inner loops.')


if __name__ == "__main__":
    main()
