"""Replay the fixed CPU3 study from a source checkout. No AXON import or hardware access."""
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import median
import sys

import frames_verify
import narrow_verify

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parents[1]
sys.path.insert(0, str(SRC / "tools"))
import paired_cpu_calls as paired
from verify_cpu_boundary import check, require, unique, THREADS

SCRIPT = sha256(paired.COLLECTOR.read_bytes()).hexdigest()
SESSIONS = {"s1": (300, 6), "s2": (512, 6), "s3": (888, 12)}


def table(rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def environment(row, build):
    require(row["script"] == SCRIPT and row["affinity"] == [24] and row["scheduler"] == 5
            and (row["python"], row["numpy"]) == ("3.12.3", "2.5.1") and row["threads"] == THREADS
            and (row["extension"], row["runtime"]) == (build["extension"], build["runtime"]),
            "call collector, versions, CPU or installation changed")


def diagnostics(builds):
    probes, counters = [], []
    for role, build in builds.items():
        doc = read(ROOT / f"probe-{role}.json")
        environment(doc, build)
        groups = defaultdict(list)
        for row in doc["probes"]:
            key = row["bits"], row["fixed"], row["state"]
            require(row["descriptor"] == ("hit" if row["state"] == "hit" else "miss")
                    and row["trial"] == len(groups[key]) and row["bits"] in (32, 64)
                    and type(row["fixed"]) is bool and row["state"] in ("fresh", "miss", "hit")
                    and all(type(v) is int and v >= 0 for v in row["ns"].values()), "bad probe")
            groups[key].append(row["ns"])
        require(len(groups) == 12, "missing probe group")
        for (bits, fixed, state), block in groups.items():
            require(len(block) == 20, "missing probe samples")
            fields = set().union(*block)
            require({"native_bind", "graph", "prepare", "slot_initialization", "descriptor", "slots"}
                    <= fields, "missing attribution")
            probes.append(dict(role=role, bits=bits, constant_input=fixed, state=state,
                               **{f: median(t.get(f, 0) for t in block) for f in sorted(fields)}))
        seen = set()
        for line in (ROOT / "calls" / f"{role}-counters.jsonl").read_bytes().splitlines():
            row = json.loads(line, object_pairs_hook=unique)
            environment(row, build)
            setup, usage = row.pop("setup"), row.pop("counters")
            _, case, bits, mode, count, fresh = check(row, role, SCRIPT, direct_base=True)
            key = case, bits, mode, setup["state"]
            require(key not in seen and count == 1000 and not fresh and case in paired.CASES
                    and key[-1] in ("fresh", "miss", "hit") and set(usage) ==
                    {"ru_minflt", "ru_majflt", "ru_nvcsw", "ru_nivcsw", "ru_utime", "ru_stime"}
                    and all(x >= 0 for x in usage.values()), "bad counter data")
            seen.add(key)
            counters.append(dict(role=role, case=case, bits=bits, mode=mode, state=key[-1], **usage))
        require(len(seen) == 48, "incomplete counters")
    # Empty cells denote uninstrumented or unused stages.
    keys = sorted(set().union(*probes))
    return table([{k: r.get(k, "") for k in keys} for r in probes]), table(counters)


def calls(builds):
    # Distributions pool individual calls. Total ratios pair whole runs at the same seed.
    groups = defaultdict(list)
    for session, (seed, pairs) in SESSIONS.items():
        path = ROOT / "calls" / f"{session}.json.gz"
        doc = json.loads(gzip.decompress(path.read_bytes()), object_pairs_hook=unique)
        require(doc["seed"] == seed and len(doc["pairs"]) == pairs and doc["lifecycle"], "session")
        require(table(list(paired.summarize(doc, SCRIPT))) == path.with_suffix(".csv").read_bytes(),
                "paired summary mismatch")
        for trial in doc["pairs"]:
            for role, data in trial.items():
                for row in data:
                    role_key = "base" if role == "base" else "final"
                    environment(row, builds[role_key])
                    key = row["case"], row["bits"], row["setup"]["state"], row["calls"], row["mode"]
                    groups[key, role_key].append(row)
    results = []
    for (key, role), runs in sorted(groups.items()):
        case, bits, state, count, mode = key
        times = sorted(t for r in runs for t in r["ns"])
        def total(r):
            return r["setup_ns"] + sum(r["ns"])
        def ratio(others):
            return round(median(total(a)/total(b) for a, b in zip(runs, others, strict=True)), 6)
        deadline = 10000 if case == "small" else 500000
        results.append(dict(case=case, bits=bits, state=state, calls=count, mode=mode, role=role,
                            runs=len(runs), samples=len(times), deadline_ns=deadline,
                            misses=sum(t > deadline for t in times),
                            **{f"p{label}_ns": times[(q*len(times)-1)//1000]
                               for label, q in ((50, 500), (95, 950), (99, 990), (999, 999))},
                            max_ns=times[-1], setup_ns=median(r["setup_ns"] for r in runs),
                            **{k: median(r["setup"][k] for r in runs)
                               for k in ("runtime_init_ns", "prepare_ns", "binding_ns")},
                            total_ns=median(map(total, runs)), vs_base=ratio(groups[key, "base"]),
                            vs_numpy=ratio(groups[(*key[:-1], "numpy"), role])))
    return table(results)


def interim(builds):
    """Only the small FP32 N=1000 fresh control is retained for the intermediate revision."""
    doc = json.loads(gzip.decompress((ROOT / "interim-small.json.gz").read_bytes()), object_pairs_hook=unique)
    require(doc["wheels"]["base"] == builds["base"] and len(doc["pairs"]) == 24
            and doc["source"] == "d6c8bf1a97b1465a04771cd07356a71afeaf87aa", "wrong interim build")
    by_mode = defaultdict(list)
    seeds = [start+i for start, size in SESSIONS.values() for i in range(size)]
    for i, trial in enumerate(doc["pairs"]):
        require(tuple(trial) == paired.ROLES[::1 if i%2 == 0 else -1], "interim order")
        for role, rows in trial.items():
            require(len(rows) == 4 and {r["mode"] for r in rows} == set(paired.boundary.MODES), "interim modes")
            for row in rows:
                environment(row, doc["wheels"]["base" if role == "base" else "final"])
                require(row.pop("setup")["state"] == "fresh" and row["seed"] == seeds[i], "interim setup")
                _, case, bits, mode, calls, fresh = check(row, role, SCRIPT, direct_base=True)
                require((case, bits, calls, fresh) == ("small", 32, 1000, False), "interim condition")
                by_mode[role, mode].append(row)
    def total(r):
        return r["setup_ns"] + sum(r["ns"])
    results = []
    for mode in paired.boundary.MODES:
        base, candidate = (by_mode[k, mode] for k in paired.ROLES)
        results.append(dict(mode=mode, base_p50_ns=sorted(t for r in base for t in r["ns"])[11999],
                            interim_p50_ns=sorted(t for r in candidate for t in r["ns"])[11999],
                            total_ratio=round(median(total(c)/total(b) for b, c in zip(base, candidate)), 6)))
    return table(results)


def address_control(builds):
    rows = defaultdict(list)
    raw = gzip.decompress((ROOT / "address.jsonl.gz").read_bytes()).splitlines()
    for line in raw:
        row = json.loads(line, object_pairs_hook=unique)
        role = row.pop("role")
        environment(row, builds[role])
        offsets = row.pop("page_offsets")
        require(offsets[0] in (0, 16) and [offsets[0]]*3 == offsets == row["alignment"]
                and row.pop("setup")["state"] == "fresh", "page offset or state changed")
        _, case, bits, mode, calls, fresh = check(row, role, SCRIPT, direct_base=True)
        require(case == "square" and not fresh and calls == 1000, "address control")
        rows[(offsets[0], bits, mode), role].append(row)
    require(len(rows) == 32, "incomplete address trials")
    result = []
    for (offset, bits, mode), role in sorted(rows):
        data = rows[(offset, bits, mode), role]
        require([r["seed"] for r in data] == list(range(700, 706)), "address seeds")
        def totals(name):
            return [sum(r["ns"])+r["setup_ns"] for r in rows[(offset, bits, mode), name]]
        times = sorted(t for r in data for t in r["ns"])
        result.append(dict(offset=offset, bits=bits, mode=mode, role=role, samples=len(times),
                           p50_ns=times[2999], p95_ns=times[5699], p99_ns=times[5939],
                           p999_ns=times[5993], max_ns=times[-1], misses=sum(t>500000 for t in times),
                           total_ns=median(totals(role)),
                           vs_base=round(median(a/b for a,b in zip(totals(role), totals("base"))), 6)))
    return table(result)


def summaries():
    builds = read(ROOT / "tests.json")["wheels"]
    require(builds["final"]["runtime"] == sha256((SRC / "python/_axon_runtime.py").read_bytes()).hexdigest(),
            "runtime source changed")
    stages, counters = diagnostics(builds)
    frames = frames_verify.verify(ROOT)
    for row in frames:
        role = row["role"]
        tag = "focus" if row["build"] == "wheel" else "dual"
        src = read(ROOT / "narrow" / f"{role}-{tag}.json")["environment"]["sources"]
        require((row["extension"], row["math"]) ==
                (src["axon.cpython-312-x86_64-linux-gnu.so"], src["libaxon_math.so"]), "binary mismatch")
        if tag == "focus":
            require((row["extension"], row["math"]) ==
                    (builds[role]["extension"], builds[role]["math"]), "wrong installed wheel")
        row["binding"] = json.dumps(row["binding"], sort_keys=True, separators=(",", ":"))
    narrow = narrow_verify.verify(ROOT)
    return {"address.csv": address_control(builds), "interim.csv": interim(builds), "calls.csv": calls(builds), "stages.csv": stages, "resources.csv": counters,
            "frames.csv": table(frames), "narrow.json": (json.dumps(narrow, indent=2) + "\n").encode()}


def main():
    paths = sorted((p for p in ROOT.rglob("*") if p.is_file() and p.name != "SHA256SUMS"
                   and "__pycache__" not in p.parts), key=str)
    hashes = "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n" for p in paths)
    require(hashes == (ROOT / "SHA256SUMS").read_text(), "artifact set or SHA-256 changed")
    for name, content in summaries().items():
        require(content == (ROOT / name).read_bytes(), "changed summary " + name)
    print(f"Verified {len(paths)} files, paired calls, stages, resource counters, frames and narrow products.")


if __name__ == "__main__":
    main()
