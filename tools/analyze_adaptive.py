#!/usr/bin/env python3
"""Replay RowPlan application experiments. Decisions use sessions 1 and 2 only."""
import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"python"))
import axon_adaptive as policy
from axon_execution import digest, require

DEVICES = ("cpu", "a4000", "blackwell", "gb10")
CASES = {"small": [512, 16, 1], "large": [2048, 32, 128], "mixed": [2048, 64, 8]}
N = 512
BLOCK = 16
DEADLINE = 1000000


def rank(v, pct=50):
    return sorted(v)[(len(v)*pct+99)//100-1]


def read(root, tag, number):
    path = root/"workloads"/f"workload-{tag}-{number}.jsonl"
    require(path.stat().st_size <= 512*1024, "oversize capture")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    require([r["case"] for r in rows] == list(CASES), "workload set")
    routes = ["cpu", "cpu1"] if tag == "cpu" else ["dma", "pinned"] + (
        ["mapped"] if tag == "gb10" else ["gdr"]) + ["split", "cpu"]
    routes += ["observe"] + (["apply"] if number > 2 else [])
    for r in rows:
        shape = CASES[r["case"]]
        ops = 2 if r["case"] == "mixed" else 1
        require(r["correct"] is True and r["session"] == number and r["shape"] == shape
                and r["deadline_ns"] == DEADLINE and r["block"] == BLOCK, "mismatched application")
        require([a["route"] for a in r["arms"]] == routes, "invalid candidate set")
        order = r["order"]
        k = len(routes)
        require(len(order) == N//BLOCK*k and all(sorted(order[i:i+k]) == list(range(k))
                for i in range(0, len(order), k)), "unpaired blocks")
        seq = list(range(number, ops*N+1, 31))
        require(r["sample_every"] == 31 and r["seen"] == N*ops and r["dropped"] == 0
                and len(seq) == r["sampled"] == r["recorded"] == len(r["samples"]), "sampling mismatch")
        for i, e in zip(seq, r["samples"]):
            require(e["sequence"] == i and e["failed"] is False and e["op"] == (i-1)%ops+1
                    and e["output"]["version"] == (i-1)//ops+1 and e["begin_ns"] <= e["end_ns"]
                    and e["deadline_ns"] == DEADLINE and e["queue_ns"] == 0, "invalid sampled event")
        report = policy.analyze(r["graph"], seen=4*ops, dropped=0)
        require(sum(kind == "RAW" for _, _, _, kind in report["dependencies"]) == 4*(ops-1),
                "missing dependency")
        r["fingerprint"] = report["graph"]
        for a in r["arms"]:
            require(len(a["ns"]) == N and all(type(i) is int and 0 < i < 10**11 for i in a["ns"]),
                    "invalid elapsed time")
            route = a["route"]
            if route in ("observe", "apply"):
                continue
            m, inner, n = shape
            gpu_rows = 0 if route.startswith("cpu") else (m-m//16 if route == "split" else m)
            x = inner*n*4 if gpu_rows else 0
            y = gpu_rows*n*4
            mapped = route == "mapped"
            require(a["weight_upload"] == inner*gpu_rows*4 and
                    a["h2d"] == (0 if mapped else x) and a["d2h"] == (0 if mapped else y)
                    and a["mapped"] == (x+y if mapped else 0) and a["gdr"] == (x if route == "gdr" else 0)
                    and a["local"] == (x+y if route == "dma" else 0) and
                    a["fences"] == bool(gpu_rows) and 0 <= a["pinned"] <= a["host"] <= 256<<20 and
                    0 <= a["device"] <= 256<<20 and a["first"] > 0 and a["setup"] > 0,
                    "boundary or storage accounting")
    return rows


def candidate(row):
    # An application with engines already constructed. First invocation is a
    # setup charge. Measured wall times already include compute, wait and copies.
    ns = row["ns"]
    return policy.Candidate(row["route"], row["setup"]+row["first"], rank(ns), rank(ns, 99), len(ns),
                            correct=True, ordered=True, available=True, pinned_bytes=row["pinned"],
                            device_bytes=row["device"], bar_bytes=65536 if row["route"] == "gdr" else 0,
                            misses=sum(t > DEADLINE for t in ns))


def decide(store, info, first, second):
    require(first["fingerprint"] == second["fingerprint"], "unstable graph")
    hw = info["hardware"]
    g = info["gpu"]
    key = policy.workload_key(app="row-example.v1", graph=first["fingerprint"], dtype="f32",
                              shape=first["shape"], workload=first["case"], calls=N,
                              device=g["device_token"] if g else hw["hardware_key"],
                              driver=g["driver"] if g else "cpu", abi=digest(hw),
                              topology=digest(g["topology"] if g else hw))
    cap = min(65536, (g["bar1_free"] or 0)) if g else 0
    limits = dict(calls=N, device_bytes=256<<20, pinned_bytes=128<<20, bar_bytes=cap,
                  deadline_ns=DEADLINE)
    base, *options = [candidate(a) for a in first["arms"][:-1]]
    validation = {a["route"]: candidate(a) for a in second["arms"][:-1]}
    win = policy.choose(base, options, mode="tune", **limits)
    saved = policy.publish(store, key, base, options, train_id=digest(first), holdout_id=digest(second),
                           holdout=(validation[base.route], validation[win.route]), mode="tune", **limits)
    used = policy.resolve(store, key, base.route, allowed=list(validation), mode="apply", **limits)
    require(used == (saved or base.route), "persistence failure")
    return base.route, win.route, used, key


def profiles(root, store, tag):
    info = json.loads((root/"device"/f"device-{tag}.json").read_text())
    return [decide(store, info, a, b) for a, b in zip(read(root, tag, 1), read(root, tag, 2))]


def export(rows):
    out = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)


def replay(rows, tag, decisions):
    for series, (baseline, win, applied, _) in zip(zip(*rows[:2]), decisions):
        for i, r in enumerate(series):
            options = {a["route"]: a for a in r["arms"][:-1]}
            if i:
                options = {k:options[k] for k in (baseline, win)}
            print(len(options), list(options).index(applied if i else win),
                  65536 if tag in ("blackwell", "a4000") else 0)
            for name, a in options.items():
                c = candidate(a)
                print(name, *r["shape"], c.setup_ns, c.p50_ns, c.p99_ns, c.n, c.misses,
                      a["host"], c.device_bytes, c.pinned_bytes, c.bar_bytes)


def time_stats(ns):
    return dict(n=len(ns), p50=rank(ns), p99=rank(ns, 99), maximum=max(ns),
                misses=sum(x > DEADLINE for x in ns))


def warm(rows, tag, decisions):
    for series, (baseline, win, applied, _) in zip(zip(*rows), decisions):
        require(len({r["fingerprint"] for r in series}) == 1, "graph changed")
        for r in series:
            if r["session"] > 2:
                require(r["arms"][-1]["selected"] == applied, "replay changed")
        for group, data in (("train", series[:1]), ("validation", series[1:2]), ("blind", series[2:])):
            for same in zip(*(r["arms"] for r in data)):
                label = same[0]["route"]
                route = {"apply": applied, "observe": baseline}.get(label, label)
                plans = [next(a for a in r["arms"] if a["route"] == route) for r in data]
                fields = ("host", "pinned", "device", "weight_upload", "h2d", "d2h", "mapped",
                          "gdr", "local", "fences")
                require(all(len({a[k] for a in plans}) == 1 for k in fields), "plan drift")
                yield dict(device=tag, case=series[0]["case"], group=group, arm=label, route=route,
                           proposed=win, approved=applied, **time_stats(sum((a["ns"] for a in same), [])),
                           **{("device_bytes" if k == "device" else k):plans[0][k] for k in fields}, **{k:rank([a[k] for a in plans])
                           for k in ("setup", "first", "cpu_ns", "gpu_interval", "overlap_lower")})


def fresh(root, tag, decisions):
    # Six fresh process triplets for each input, all six permutations once.
    batches = {case:[] for case in CASES}
    for session in range(1, 7):
        path = root/"fresh"/f"fresh-{tag}-{session}.jsonl"
        require(path.stat().st_size < 128*1024, "oversize fresh run")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        require(len(rows) == 9, "fresh workload set")
        for case, (base, _, applied, _) in zip(CASES, decisions):
            triplet = {r["mode"]:r for r in rows if r["case"] == case}
            require(set(triplet) == {"baseline", "observe", "apply"} and
                    len({r["checksum"] for r in triplet.values()}) == 1, "incomplete pair or output drift")
            for name, r in triplet.items():
                seen = (N+1)*(2 if case == "mixed" else 1) if name == "observe" else 0
                require(r["correct"] is True and r["session"] == session and len(r["ns"]) == N
                        and all(type(t) is int and 0 < t < 10**11 for t in r["ns"])
                        and all(type(r[k]) is int and r[k] > 0 for k in ("init", "setup", "first"))
                        and r["route"] == (applied if name == "apply" else base)
                        and r["dropped"] == 0 and r["seen"] == seen and
                        r["recorded"] == len(range(session, seen+1, 31)), "fresh activation")
                r["startup"] = r["init"]+r["setup"]+r["start_ns"]+r["first"]
                r["total"] = r["startup"]+sum(r["ns"])+r["finish_ns"]
                r.update(time_stats(r["ns"]))
            batches[case].append(triplet)
    for case, runs in batches.items():
        require(len({tuple(r) for r in runs}) == 6, "unbalanced process order")
        for arm in ("baseline", "observe", "apply"):
            values = [r[arm] for r in runs]
            row = dict(device=tag, case=case, arm=arm, route=values[0]["route"],
                       **time_stats(sum((r["ns"] for r in values), [])),
                       **{k:rank([r[k] for r in values]) for k in
                          ("init", "setup", "start_ns", "first", "finish_ns", "startup", "total")},
                       **{k:sum(r[k] for r in values) for k in ("seen", "recorded", "dropped")})
            for k in ("p50", "p99", "total"):
                ratios = sorted(r[arm][k]/r["baseline"][k] for r in runs)
                # Distribution-free two-sided interval for the population median of
                # independent paired session ratios, coverage 1-2*(1/2)^6 = 96.875%.
                for suffix, value in (("lo", ratios[0]), ("ratio", (ratios[2]+ratios[3])/2),
                                      ("hi", ratios[5])):
                    row[k+"_"+suffix] = f"{value:.6f}"
            yield row


def summarize(root, decisions, mode):
    result = []
    for tag, selected in decisions.items():
        rows = [read(root, tag, s) for s in range(1, 6)]
        if mode == "replay":
            replay(rows, tag, selected)
        elif mode == "fresh":
            result.extend(fresh(root, tag, selected))
        else:
            result.extend(warm(rows, tag, selected))
    if result:
        export(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--decisions", action="store_true")
    parser.add_argument("--table", choices=("warm", "fresh", "replay"), default="warm")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        decisions = {tag:profiles(args.root, tmp, tag) for tag in DEVICES}
        if args.decisions:
            print(json.dumps(decisions, indent=2))
            return
        summarize(args.root, decisions, args.table)


if __name__ == "__main__":
    main()
