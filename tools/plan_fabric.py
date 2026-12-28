#!/usr/bin/env python3
"""Replay captures offline. Never turns archived link measurements into live authority."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys

from fabric_profiler import valid
from verify_fabric_runs import NODES, SHAPES, product, rank, require, score, unique


def read(root, name):
    with gzip.open(root / (name + ".json.gz")) as stream:
        raw = stream.read((1 << 20) + 1)
    require(len(raw) <= 1 << 20, "oversize capture")
    return json.loads(raw, object_pairs_hook=unique)


def captures(root, case):
    for session in (1, 2, 3):
        data = read(root, f"product/{case}-{session}")
        plans, samples = product(data, case, session, False)
        yield data["endpoints"], plans, samples


def quantiles(values):
    return rank(values, 50), rank(values, 99)


def cost(run, arm):
    endpoints, profiles, samples = run
    target, gpu = arm
    nodes = NODES if target == "both" else (target,)
    startup = load = prepare = 0
    for node in nodes:
        p = profiles[node, gpu + 2 * (target == "both")]
        startup += endpoints[NODES.index(node)]["startup_ns"]
        load += p["load"]["wall_ns"]
        prepare += p["setup"]["setup_ns"]
    t = [s["wall_ns"] for s in samples if (s["target"], s["gpu"]) == arm]
    return (startup, load, prepare), t


def held(root):
    # Fix the routing class on session 1. Each later session independently
    # calibrates the device kernel using only its own training input.
    for case, shape in enumerate(SHAPES):
        train, *test = captures(root, case)
        def objective(arm):
            p50, p99 = quantiles(cost(train, arm)[1])
            return 4*p50 + p99
        for kind, devices in (("cpu", (0,)), ("gpu", (1,)), ("either", (0, 1))):
            base = min(((a, g) for a in NODES for g in devices), key=objective)
            split = min((("both", g) for g in devices), key=objective)
            def measure(arm):
                runs = [cost(r, arm) for r in test]
                times = [v for _, vs in runs for v in vs]
                p50, p99 = quantiles(times)
                return dict(n=len(times), p50_ns=p50, p99_ns=p99, serial_per_s=1e9*len(times)/sum(times),
                            setup_sum_ns=sum(sum(c) for c, _ in runs),
                            estimated_total_ns=sum(sum(c)+sum(v) for c,v in runs))
            x, y = measure(base), measure(split)
            gain = y["serial_per_s"]/x["serial_per_s"]
            ratio = y["p50_ns"]/x["p50_ns"]
            gate = ("worse_tail" if y["p99_ns"] > x["p99_ns"] else
                    "meets_threshold" if gain >= 1.6 or ratio <= .8 else "missed_goal")
            yield dict(shape="x".join(map(str,shape)), kind=kind, home=base[0], home_gpu=base[1],
                       split_gpu=split[1], **{"single_"+k:v for k,v in x.items()},
                       **{"split_"+k:v for k,v in y.items()}, throughput_ratio=gain,
                       latency_ratio=ratio, gate=gate)


def topology(root):
    links = [read(root, f"link/{n}-1") for n in NODES]
    now = max(l["time_ns"] for l in links)
    for link in links:
        require(valid(link, now, link["after"]["path"], 1), "incompatible capture")
    # Approximate two serial legs. Subtract the small ping once from each
    # four-MiB service observation before charging round trips separately.
    service = []
    for link in links:
        rows = {(r["direction"],r["size"]):r for r in link["summary"] if r["window"]==1}
        ping = rows["ping",0]
        for p in ("p50_ns", "p99_ns"):
            body = max(rows[d,4194304][p] for d in ("upload","download")) - ping[p]
            require(body > 0, "payload cost unresolved")
            service.append(body)
    fast = service[0]+service[2]
    slow = max(fast,service[1]+service[3])
    return links, now, [4194304*1e9/ns for ns in (fast,slow)]


def replay(root, binary):
    # A *model* of a job originating on Spark, unlike the actual externally
    # coordinated 50:50 product samples. Do not reuse those as matching plans.
    links, now, bw = topology(root)
    ttl = min(l["expires_ns"] for l in links) - now
    ping = [next(r for r in l["summary"] if r["direction"]=="ping") for l in links]
    for case,(m,k,n) in enumerate(SHAPES):
        endpoints, profiles, samples = next(captures(root, case))
        merge = quantiles([s["merge_ns"] for s in samples if s["target"]=="both"])
        lines = []
        for i, node in enumerate(NODES):
            for gpu in (0,1):
                p = profiles[node,gpu]
                arm = min(p["calibration"],key=score)
                remote = node=="xeon"
                kind = ("remote_" if remote else "local_")+("gpu" if gpu else "cpu")
                setup = endpoints[i]["engine_ns"] + p["load"]["publish_ns"] + arm["setup_ns"]
                if remote:
                    setup += sum(l["setup_ns"] for l in links)
                # Charge separate reply and ACK turns. This upper-cost model also
                # charges both turns in remote staging. No measured holdout here.
                net = ([sum(r[a] for r in ping) for a in ("queue_p50_ns","queue_p99_ns")] +
                       [2*sum(r[a] for r in ping) for a in ("p50_ns","p99_ns")] +
                       bw + [4*k,4*n,4*k*n]) if remote else [0]*9
                dev = 1+i*2+gpu
                fields = [kind,1,1,0 if gpu else int(arm["name"][-1]),setup,setup,
                          *(q/m for q in quantiles(arm["train"])),*net,i+1,now,ttl,dev,1,1,dev,1,1]
                lines.append(" ".join(map(str,fields)))
        for repeats in (1,24,1000):
            def execute(at):
                text = f"{m} {repeats} 2 {merge[0]} {merge[1]} 4 {case+1} 1 {at}\n"+"\n".join(lines)+"\n"
                return json.loads(subprocess.check_output([binary,"--plan"],input=text,text=True,timeout=10))
            d = execute(now)
            require(d["selected"]==d["baseline"] and d["reason"]=="missing_holdout"
                    and set(d["exclusions"])=={"none"}, "unsafe promotion")
            a,b = d["baseline"], d["candidate"]
            yield dict(shape=f"{m}x{k}x{n}", repeats=repeats, local=a["parts"][0]["kind"],
                       candidate="|".join(f'{r["kind"]}:{r["rows"]}' for r in b["parts"]),
                       baseline50_ns=round(a["amortized50_ns"]),baseline99_ns=round(a["amortized99_ns"]),
                       candidate50_ns=round(b["amortized50_ns"]),candidate99_ns=round(b["amortized99_ns"]),
                       break_even_calls=d["break_even_calls"],reason=d["reason"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--planner", type=Path, help="path to built axon_fabric_planner_test")
    args=parser.parse_args()
    rows=list(replay(args.root, args.planner.resolve()) if args.planner else held(args.root))
    writer=csv.DictWriter(sys.stdout, fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k:format(v,".9g") if type(v) is float else v for k,v in row.items()})
