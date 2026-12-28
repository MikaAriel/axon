#!/usr/bin/env python3
"""Rebuild all public tables from the saved installed-wheel executions."""
import argparse
import csv
import gzip
import io
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/"tools"), str(ROOT/"python")]
import benchmark_adaptive_execution as driver
import axon_adaptive as policy
from axon_execution import require, valid_hash

DEADLINES = dict(sensor=50_000, small=50_000, square=1_000_000,
                 frame=100_000_000, large=500_000_000)


def rank(values, p=50):
    return sorted(values)[(p*len(values)-1)//100]


def table(rows):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def summarize(directory):
    path = directory/"python"
    info = json.loads((path/"environment.json").read_text())
    require(driver.sha(driver.WORKER) == info["worker"] and
            driver.sha(Path(driver.__file__)) == info["launcher"], "benchmark sources changed")
    versions, by_arm, sessions = {}, {}, []
    for session in driver.SESSIONS:
        file = path/f"session-{session}.json.gz"
        require(driver.sha(file) == info["sha256"][file.name], "session digest")
        processes = json.loads(gzip.decompress(file.read_bytes()))
        for p, (version, jobs) in zip(processes, driver.schedule(session), strict=True):
            require(p["version"] == version and p["session"] == session and p["process_ns"] > 0
                    and valid_hash(p["extension"]) and valid_hash(p["wheel"]), "process")
            identity = [p[k] for k in ("python", "numpy", "extension", "wheel")]
            require(versions.setdefault(version, identity) == identity, "changed environment")
            order = [(s, b, n, a, m) for s, b, n, arms, m in jobs for a in arms]
            for r, (case, bits, n, arm, state) in zip(p["rows"], order, strict=True):
                require((r["case"], r["bits"], r["n"], r["arm"], r["state"]) ==
                        (case, bits, n, arm, state), "pairing")
                raw = r["ns"]
                require(len(raw) == n and all(type(t) is int and t > 0 for t in raw) and
                        p["process_ns"] > r["total_ns"] >= r["setup_ns"]+sum(raw)
                        and r["correct"] is True and r["dropped"] == 0, "time, output or loss")
                stride = int(arm[1:]) if arm.startswith("s") else 0
                require(r["seen"] == (n if stride else 0) and r["sampled"] ==
                        (1+(n-1)//stride if stride else 0), "window")
                if arm in ("index", "legacy"):
                    require(r["method"] == ("direct" if n == 1 else "prepared"),
                            "unreviewed route")
                row = {k: v for k, v in r.items() if k not in ("ns", "correct")}
                row.update(session=session, version=version, first_ns=raw[0], p50_ns=rank(raw),
                           p99_ns=rank(raw, 99), max_ns=max(raw), deadline_ns=DEADLINES[case],
                           misses=sum(t > DEADLINES[case] for t in raw),
                           warm_ns=rank(raw[1:]) if n > 1 else 0,
                           process_ns=p["process_ns"] if len(order) == 1 else "")
                sessions.append(row)
                key = case, bits, n, state, version, arm
                by_arm.setdefault(key, []).append(row)
    require(versions["current"][:2] == versions["previous"][:2] and
            versions["current"][2] != versions["previous"][2], "wheel pairing")
    return by_arm, versions, sessions


def comparisons(groups):
    for key, trials in sorted(groups.items()):
        case, bits, n, state, version, arm = key
        require([r["session"] for r in trials] == list(driver.SESSIONS), "coverage")
        refs = [(version, "fixed")]
        if version == "current":
            refs.append(("previous", arm))
            if arm == "index":
                refs.append((version, "legacy"))
            if arm in ("fixed", "expr", "index", "tile", "native"):
                refs.append((version, "numpy"))
        for ref in refs:
            other = (*key[:4], *ref)
            if other not in groups or other == key:
                continue
            base, alt = groups[other][2:], trials[2:]
            row = dict(case=case, bits=bits, n=n, state=state, baseline="/".join(ref),
                       candidate="/".join(key[4:]), pairs=len(alt),
                       wins=sum(y["total_ns"] < x["total_ns"] for x, y in zip(base, alt)),
                       base_misses=sum(x["misses"] for x in base),
                       alt_misses=sum(y["misses"] for y in alt))
            for k in ("setup_ns", "bind_ns", "total_ns", "p50_ns", "p99_ns", "max_ns"):
                a, b = [x[k] for x in base], [y[k] for y in alt]
                ratios = [y/x for x, y in zip(a, b)]
                row.update({k+"_base":median(a), k+"_alt":median(b),
                            k+"_paired":round(median(ratios), 6), k+"_low":round(min(ratios), 6),
                            k+"_high":round(max(ratios), 6), k+"_delta":median(y-x for x,y in zip(a,b))})
            yield row


def screen(groups):
    # Only a diagnostic. A forced method omits real positive-policy loading.
    # The group label is not a publishable workload key.
    for key, rows in sorted(groups.items()):
        case, bits, n, state, version, arm = key
        if version != "current" or arm != "direct":
            continue
        label = policy.digest(["offline", key])
        def run(r, route):
            c = policy.Candidate(route, r["setup_ns"], r["p50_ns"], r["p99_ns"], n,
                                 correct=True, ordered=True, available=True, misses=r["misses"])
            return policy.TotalRun(c, r["total_ns"], r["first_ns"], label, r["session"],
                                   state, warm_p50_ns=r["warm_ns"])
        pairs = [(run(a, "cpu" if n > 1 else "direct"), run(b, "direct"))
                 for a, b in zip(groups[(*key[:5], "fixed")], rows)]
        d = policy.assess_total(pairs[:2], pairs[2:], key=label, state=state, calls=n,
                                mode="tune", pinned_bytes=0, device_bytes=0)
        yield dict(case=case, bits=bits, n=n, state=state, proposal="direct", status=d.reason,
                   estimate=d.break_even_calls, published=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--binary", type=Path)
    args = parser.parse_args()
    dest = args.root
    subprocess.run([sys.executable, "-B", ROOT/"tools/benchmark_graph_lifetime.py",
                    dest/"graph", "--verify"], check=True)
    startup = subprocess.check_output([sys.executable, "-B", ROOT/"tests/adaptive_total_test.py",
            "--replay", ROOT/"benchmarks/adaptive-20261228",
            *(["--binary", args.binary] if args.binary else [])],
            env=dict(os.environ, PYTHONPATH=str(ROOT/"python")))
    provenance = json.loads((dest/"provenance.json").read_text())
    for name in ("diagnostic.csv", "verification.json"):
        require(driver.sha(dest/name) == provenance[name], "diagnostic digest")
    with (dest/"diagnostic.csv").open() as source:
        rows = list(csv.DictReader(source))
    expected = {(str(s), a, p) for s in range(1, 7) for p in ("first", "rebind", "again")
                for a in ("off", "legacy", "empty", "unrelated", "matched")}
    require(len(rows) == 90 and {(r["session"], r["arm"], r["phase"]) for r in rows}
            == expected, "startup stages")
    for r in rows:
        require(r["method"] == ("direct" if r["arm"] == "matched" else "prepared")
                and int(r["native"]) > 0 and int(r["prepare"]) >= int(r["native"])
                and (r["phase"] == "first" or r["arm"] == "legacy"
                     or int(r["read"]) == int(r["open_root"]) == 0), "startup contract")
    groups, versions, sessions = summarize(dest)
    for version, identity in versions.items():
        require(identity[-1] == provenance[version]["wheel_sha256"], "wheel identity")
    screens = list(screen(groups))
    output = {"sessions.csv":table(sessions), "pairs.csv":table(list(comparisons(groups))),
              "proposals.csv":table(screens), "startup.csv":startup,
              "wheels.json":(json.dumps(versions, indent=2, sort_keys=True)+"\n").encode()}
    for name, data in output.items():
        if args.write:
            (dest/name).write_bytes(data)
        else:
            require((dest/name).read_bytes() == data, name)
    print(len(sessions), "rows,", sum(r["n"] for r in sessions), "calls,",
          sum(r["status"] == "qualified" for r in screens), "diagnostic proposals,", "0 published")


if __name__ == "__main__":
    main()
