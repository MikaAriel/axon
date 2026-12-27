#!/usr/bin/env python3
"""Paired fixed-B host batches. Time through CPU work and host-visible output.

Run under taskset with one BLAS thread. --worker-cpu pins only the native
batch worker. A single run is diagnostic and cannot install a GPU rule.
"""
import argparse
from contextlib import contextmanager
import json
import os
import secrets
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
from statistics import median
from time import perf_counter_ns as clock

from benchmark_gpu_policy import policy

SCHEMA = "axon.cuda-async.v1"
MODES = ("sync", "lazy", "staged", "pinned", "events")
GROWTH = (1, 64, 8, 65)
BUDGET, PIN = 128 << 20, 64 << 20
check = policy.check


def sequence(block):
    start = block % len(MODES)
    seq = MODES[start:] + MODES[:start]
    return seq if block % 2 == 0 else seq[::-1]


def key(n, batch, mode, calls):
    return policy.batch_key(n, n, n, batch=batch, slots=2, mode=mode, weight="fixed",
                            ownership="numpy", visibility="execute" if mode == "sync" else "wait",
                            layout="contiguous", calls=calls, budget=BUDGET, pinned_budget=PIN)


def faults():
    r = getrusage(RUSAGE_SELF)
    return r.ru_minflt, r.ru_majflt


def tasks():
    return {int(p.name) for p in Path("/proc/self/task").iterdir()}


@contextmanager
def worker(cpu):
    # Only the calling thread changes its mask, and only during worker creation.
    original = os.sched_getaffinity(0)
    try:
        if cpu is not None:
            os.sched_setaffinity(0, {cpu})
        yield
    finally:
        if cpu is not None:
            os.sched_setaffinity(0, original)


def place(tid):
    affinity = sorted(os.sched_getaffinity(tid))
    topo = Path(f"/sys/devices/system/cpu/cpu{affinity[0]}/topology")
    return dict(allowed=affinity, core=int((topo/"core_id").read_text()),
                socket=int((topo/"physical_package_id").read_text()))


def prepare(rt, b, count, mode, cpu):
    start = clock()
    plan = rt.prepare_gemm_pipeline(len(b), b, budget_bytes=BUDGET, pinned_budget_bytes=PIN)
    if mode not in ("lazy", "sync"):
        with worker(cpu):
            plan.reserve_async(count, _transfer=mode)
    return plan, clock()-start


def measure(plan, a, out, gold, mode, work, steps):
    import numpy as np
    buf, delta = work
    buf.fill(0)
    out.fill(np.nan)
    minor, major = faults()
    start = clock()
    if mode == "sync":
        plan.execute(a, out)
    else:
        ticket = plan.submit(a, out)
    submitted = clock()
    for _ in range(steps):
        np.add(buf, delta, out=buf)
    cpu_end = clock()
    if mode != "sync":
        ticket.wait()
    end = clock()
    lo, hi = faults()
    check(np.array_equal(out, gold) and np.array_equal(buf, delta*steps))
    return dict(mode=mode, steps=steps, submit_ns=submitted-start, work_ns=cpu_end-submitted,
                wait_ns=end-cpu_end, total_ns=end-start, minor=lo-minor, major=hi-major,
                diagnostics=json.loads(plan.diagnostics()))


def inputs(n, batch, rng):
    import numpy as np
    a = rng.integers(-3, 4, (batch, n, n), dtype=np.int8).astype("f")
    b = rng.integers(-3, 4, (n, n), dtype=np.int8).astype("f")
    # Exact for these inputs, including on tensor-core devices.
    return a, b, np.empty_like(a), a @ b


def growth(rt, n, rng, work):
    a, b, out, gold = inputs(n, max(GROWTH), rng)
    rows = []
    for mode in ("lazy", "events"):
        plan, setup = prepare(rt, b, 1, mode, None)
        for count in GROWTH:
            t = clock()
            if mode == "events":
                plan.reserve_async(count)
            reserve = clock()-t
            r = measure(plan, a[:count], out[:count], gold[:count], mode, work, 0)
            rows.append({**r, "batch": count, "reserve_wall_ns": reserve, "setup_ns": setup})
        del plan
    return rows


def collect_case(rt, n, batch, blocks, factors, cpu, rng, work, fixed_steps):
    import numpy as np
    a, b, out, gold = inputs(n, batch, rng)
    plans, setup, first, workers, rows = {}, {}, {}, {}, []
    for mode in MODES:
        before = tasks()
        plan, setup[mode] = prepare(rt, b, batch, mode, cpu)
        plans[mode] = plan
        # Lazy creation inherits the caller CPU. Do not move the caller for
        # the first measured request. Apply the test placement after it.
        first[mode] = measure(plan, a, out, gold, mode, work, 0)
        if mode != "sync":
            tid, = tasks() - before
            if cpu is not None and mode == "lazy":
                os.sched_setaffinity(tid, {cpu})
            workers[mode] = tid
        del plan
    target = median(measure(plans["sync"], a, out, gold, "sync", work, 0)["total_ns"]
                    for _ in range(5))
    buf, delta = work
    begin = clock()
    for _ in range(100):
        np.add(buf, delta, out=buf)
    unit = max(1, (clock()-begin)/100)
    steps = [max(1, round(target*f/unit)) if f else 0 for f in factors]
    if fixed_steps is not None:
        check(len(factors) == 1 and 0 < fixed_steps < 100000 and factors[0] > 0)
        steps = [fixed_steps]
    placement = {name: place(tid) for name, tid in workers.items()}
    for block in range(blocks):
        a[:, 0, 0] = (np.arange(batch) + block) % 37
        gold[:, 0, :] = a[:, 0, :] @ b
        for pos, count in enumerate(steps):
            for mode in sequence(block+pos):
                result = measure(plans[mode], a, out, gold, mode, work, count)
                rows.append(dict(block=block, factor=factors[pos], **result))
    check(placement == {name: place(tid) for name, tid in workers.items()})
    release = {}
    for mode in MODES:
        t = clock()
        del plans[mode]
        release[mode] = clock()-t
    return dict(n=n, batch=batch, setup=setup, first=first, release=release, target=target,
                steps=steps, workers=placement, rows=rows,
                keys={m: key(n, batch, m, blocks*len(factors)+1) for m in MODES})


def verify_row(row, mode, n, batch, steps, capacity, allocations):
    check(row["mode"] == mode and row["steps"] == steps)
    names = ("submit_ns", "wait_ns", "work_ns")
    check(all(type(row[k]) is int and row[k] >= 0 for k in names + ("minor", "major")))
    check(row["submit_ns"] and row["total_ns"] == sum(row[k] for k in names))
    d = row["diagnostics"]
    size = 4*n*n
    check(d["slots"] == 2 and d["peak_bytes"] == (4 << 20) + 10*size)
    check(d["async_bytes"] == 2*size*capacity and d["allocations"] == allocations and
          d["reserved_budget_bytes"] == d["peak_bytes"] + d["async_bytes"] <= BUDGET)
    check(d["pinned_slot_bytes"] == 4*size and d["pinned_startup_bytes"] == 5*size and
          d["async_pinned_bytes"] == (d["async_bytes"] if mode in ("pinned", "events") else 0))
    if mode == "sync":
        check(d["transfer"] == "unreserved")
        return
    direct = mode in ("pinned", "events")
    check(d["transfer"] == (mode if direct else "staged") and
          d["fallback"] == "none" and d["pending"] is False)
    check(d["host_copy_bytes"] == (2 if direct else 4)*size*batch and
          d["h2d_bytes"] == d["d2h_bytes"] == size*batch)
    check(d["host_waits"] == (min(2, batch) if mode == "events" else batch) and
          d["reuse_stream_waits"] == (max(0, batch-2) if mode == "events" else 0))
    check(all(type(d[k]) is int and d[k] >= 0 for k in
              ("worker_start_ns", "allocation_ns", "first_touch_ns", "queue_ns", "worker_ns",
               "snapshot_ns", "slot_wait_ns", "enqueue_ns", "gil_reacquire_ns", "publish_ns")))


def limits(shapes, batches, factors, blocks):
    for group, allowed in ((shapes, (128, 256)), (batches, (1, 8, 64)), (factors, (0, .5, 1, 2))):
        check(group and set(group) <= set(allowed) and len(set(group)) == len(group))
    check(policy.positive(blocks) and blocks <= 20000)


def verify(doc):
    check(doc["schema"] == SCHEMA and doc == policy.seal(doc))
    ns, batches, factors, blocks = [doc[k] for k in ("shapes", "batches", "factors", "blocks")]
    limits(ns, batches, factors, blocks)
    check(list(doc["growth"]) == list(map(str, ns)))
    for n in ns:
        data = doc["growth"][str(n)]
        check(len(data) == 8)
        for i, row in enumerate(data):
            batch = GROWTH[i%4]
            check(row["batch"] == batch)
            verify_row(row, "lazy" if i < 4 else "events", n, batch, 0,
                       max(GROWTH[:i%4+1]), (1, 2, 2, 3)[i%4])
    check([(c["n"], c["batch"]) for c in doc["cases"]] == [(n, b) for n in ns for b in batches])
    summary = []
    for case in doc["cases"]:
        n, batch, rows = case["n"], case["batch"], case["rows"]
        check(len(rows) == blocks*len(factors)*len(MODES) and len(case["steps"]) == len(factors))
        check(set(case["workers"]) == set(MODES[1:]))
        for w in case["workers"].values():
            check(w["allowed"] == (doc["caller"]["allowed"] if doc["worker_cpu"] is None
                                   else [doc["worker_cpu"]]))
        for m in MODES:
            check(case["keys"][m] == key(n, batch, m, blocks*len(factors)+1))
            check(all(policy.positive(case[k][m]) for k in ("setup", "release")))
            verify_row(case["first"][m], m, n, batch, 0, batch if m != "sync" else 0, int(m != "sync"))
        for pos, f in enumerate(factors):
            steps = case["steps"][pos]
            check(policy.positive(steps) if f else steps == 0)
            times = {m: [] for m in MODES}
            for i in range(blocks):
                start = (i*len(factors)+pos)*len(MODES)
                for j, m in enumerate(sequence(i+pos)):
                    r = rows[start+j]
                    check(r["block"] == i and r["factor"] == f)
                    verify_row(r, m, n, batch, steps, batch if m != "sync" else 0, int(m != "sync"))
                    times[m].append(r["total_ns"])
            summary.append(dict(n=n, batch=batch, factor=f, median_ns={m: median(t) for m,t in times.items()},
                                wins_vs_sync={m: sum(x < y for x,y in zip(t,times["sync"]))
                                              for m,t in times.items()}))
    return dict(diagnostic_only=True, checked_requests=sum(len(c["rows"])+len(MODES)
                for c in doc["cases"])+8*len(ns), cases=summary)


def read_record(path):
    import gzip
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def review(records, deadline_ns=None):
    """Review repeated warm-plan runs for ONE workload. Never change execution semantics."""
    check(len(records) >= 4 and (deadline_ns is None or policy.positive(deadline_ns)))
    common = ("shapes", "batches", "factors", "identity", "host", "libraries", "boot", "caller", "worker_cpu")
    base = records[0]
    check(len(base["cases"]) == len(base["factors"]) == 1)
    seen, seeds = set(), set()
    audits = []
    for i, doc in enumerate(records):
        check(all(doc[k] == base[k] for k in common))
        check(policy.valid_digest(doc["process"]) and doc["process"] not in seen and doc["seed"] not in seeds)
        seen.add(doc["process"])
        seeds.add(doc["seed"])
        c = doc["cases"][0]
        check(all(c[k] == base["cases"][0][k] for k in ("steps", "workers")))
        check(doc["blocks"] >= (10000 if i == len(records)-1 else 12))
        row, = verify(doc)["cases"]
        t = row["median_ns"]
        audits.append(dict(blocks=doc["blocks"], wins=row["wins_vs_sync"]["events"],
                           sync_ns=t["sync"], events_ns=t["events"],
                           speed_ok=6*row["wins_vs_sync"]["events"] >= 5*doc["blocks"] and
                           10*t["events"] <= 9*t["sync"]))
    stats = {}
    for mode in MODES:
        times = sorted(r["total_ns"] for r in c["rows"] if r["mode"] == mode)
        stats[mode] = dict(p50=median(times), p99=times[(99*len(times)-1)//100], maximum=times[-1],
                           late=None if not deadline_ns else sum(t >= deadline_ns for t in times))
    tail_ok = 100*stats["events"]["p99"] <= 105*stats["sync"]["p99"]
    deadline_ok = None if deadline_ns is None else stats["events"]["late"] <= stats["sync"]["late"]
    return dict(diagnostic_only=True, scope="reused_plan", replications=audits[:-1], tail=audits[-1],
                time_ns=stats, p99_ok=tail_ok, deadline_ns=deadline_ns, deadline_ok=deadline_ok,
                timing_ok=tail_ok and all(d["speed_ok"] for d in audits) and deadline_ok is not False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=12)
    parser.add_argument("--shapes", type=int, nargs="+", default=[128, 256])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8, 64])
    parser.add_argument("--factors", type=float, nargs="+", default=[0, .5, 1, 2])
    parser.add_argument("--worker-cpu", type=int)
    parser.add_argument("--cpu-steps", type=int, help="fix CPU iterations for one nonzero work factor")
    parser.add_argument("--seed", type=int, default=834)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", type=Path)
    mode.add_argument("--review", nargs="+", type=Path, help="3+ replications, then a separate 10000+ request trial")
    parser.add_argument("--deadline-ns", type=int, help="optional per-batch deadline for a review")
    args = parser.parse_args()
    if args.review:
        print(json.dumps(review([read_record(path) for path in args.review], args.deadline_ns)))
        return
    if args.deadline_ns is not None:
        parser.error("--deadline-ns requires --review")
    if args.verify:
        print(json.dumps(verify(read_record(args.verify))))
        return
    limits(args.shapes, args.batches, args.factors, args.blocks)
    import axon
    import numpy as np
    rt = axon.Runtime(profile="off")
    rng = np.random.default_rng(args.seed)
    work = np.zeros(16384, dtype="f"), rng.integers(-3, 4, 16384).astype("f")
    transitions = {str(n): growth(rt, n, rng, work) for n in args.shapes}
    cases = [collect_case(rt, n, b, args.blocks, args.factors, args.worker_cpu, rng, work, args.cpu_steps)
             for n in args.shapes for b in args.batches]
    doc = policy.seal(dict(schema=SCHEMA, blocks=args.blocks, shapes=args.shapes, batches=args.batches,
                           seed=args.seed, process=secrets.token_hex(32), factors=args.factors, identity=policy.identity(rt.cuda),
                           libraries=policy.libraries(), boot=policy.boot(), host=policy.host_conditions(),
                           caller=place(0), worker_cpu=args.worker_cpu, growth=transitions, cases=cases))
    verify(doc)
    print(json.dumps(doc, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
