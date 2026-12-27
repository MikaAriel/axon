#!/usr/bin/env python3
"""Export only the relative NVTX and CUDA intervals of a two-slot AXON batch trace."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from statistics import median

RANGES = ("axon_pipeline_enqueue", "axon_pipeline_drain", "axon_pipeline_snapshot",
          "axon_wait_and_publish", "axon_batch_submit", "axon_verify")
HOST = "cuEventSynchronize"
STREAM = "cuStreamWaitEvent"


def check(ok):
    if not ok:
        raise ValueError("incomplete or inconsistent batch trace")


def extract(db, receipt):
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    rows = list(db.execute("SELECT text,start,end FROM NVTX_EVENTS WHERE text LIKE 'axon_%' ORDER BY start"))
    intervals = [(s,e) for name,s,e in rows if name in ("axon_execute", "axon_warmup")]
    check(intervals)
    t0, last = intervals[0][0], intervals[-1][1]
    ranges = [[name,s-t0,e-t0] for name,s,e in rows if name in RANGES]
    api = []
    for table in ("CUPTI_ACTIVITY_KIND_DRIVER", "CUPTI_ACTIVITY_KIND_RUNTIME"):
        if table in tables:
            api += [[name,s-t0,e-t0] for name,s,e in db.execute(f"""
                SELECT t.value, a.start, a.end FROM NVTX_EVENTS r
                JOIN {table} a ON a.globalTid=r.globalTid AND a.start>=r.start AND a.end<=r.end
                JOIN StringIds t ON a.nameId=t.id
                WHERE r.text IN ('axon_pipeline_enqueue','axon_pipeline_drain')
                AND t.value IN ('cuEventSynchronize','cuStreamWaitEvent') ORDER BY a.start""")]
    transfers = [["H2D" if kind == 1 else "D2H", s-t0, e-t0, size]
                 for kind,s,e,size in db.execute("""SELECT copyKind,start,end,bytes
                     FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>=? AND end<=?
                     AND copyKind IN (1,2) ORDER BY start""", (t0,last))]
    kernels = [[s-t0, e-t0] for s,e in db.execute("""SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL
                  WHERE start>=? AND end<=? ORDER BY start""", (t0,last))]
    return dict(receipt={k: receipt[k] for k in ("variant", "bits", "shape", "batch", "calls", "warmup",
                "plan", "verified_results", "verified_warmup_results", "verified", "status")},
                ranges=ranges, waits=api, transfers=transfers, kernels=kernels)


def summarize(d):
    r = d["receipt"]
    batch = r["batch"]
    count = r["calls"] + r["warmup"]
    plan = r["plan"]
    mode = r["variant"]
    check(mode in ("staged", "pinned", "events") and mode == plan["transfer"] and
          r["status"] == "ok" and r["verified"] and plan["slots"] == 2 and r["bits"] == 32)
    check(r["verified_results"] == batch*r["calls"] and r["verified_warmup_results"] == batch*r["warmup"])
    durations = {}
    for label in RANGES:
        times = [e-s for name,s,e in d["ranges"] if name == label]
        check(len(times) == count and min(times) > 0)
        durations[label] = median(times)
    nhost = sum(name == HOST for name,s,e in d["waits"])
    nstream = sum(name == STREAM for name,s,e in d["waits"])
    check(nhost == (min(batch, 2) if mode == "events" else batch)*count == count*plan["host_waits"])
    check(nstream == count*(batch+plan["reuse_stream_waits"]) and nstream+nhost == 2*batch*count)
    m,k,n = r["shape"]
    for label, size in (("H2D", m*k*4), ("D2H", m*n*4)):
        copies = [b for name,s,e,b in d["transfers"] if name == label]
        check(len(copies) == batch*count and set(copies) == {size})
    # Each direction and all GEMMs are serialized within their stream.
    check(len(d["kernels"]) >= count*batch)
    overlap = sum(max(0, min(end, e)-max(start, s)) for start,end in d["kernels"]
                  for name,s,e,_ in d["transfers"] if name == "H2D")
    return dict(transfer=mode, batches=count, host_waits=nhost, stream_waits=nstream,
                h2d_kernel_overlap_ns=overlap, range_p50_ns=durations)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sqlite", type=Path)
    cli.add_argument("log", type=Path)
    args = cli.parse_args()
    with closing(sqlite3.connect(args.sqlite.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        report = next(json.loads(line) for line in args.log.read_text().splitlines()
                      if line.startswith('{"operation": "batch"'))
        trace = extract(db, report)
    summarize(trace)
    print(json.dumps(trace, separators=(",", ":")))
