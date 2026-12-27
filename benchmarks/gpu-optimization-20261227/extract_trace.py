"""Extract relative GPU times inside one NVTX execution range from an Nsight Systems SQLite export."""
import argparse
import json
from pathlib import Path
import sqlite3
from statistics import median


def extract(database):
    connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        (start, end), = connection.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='axon_execute'")
        records = connection.execute("""
            SELECT n.value,k.start-?,k.end-k.start,k.registersPerThread,k.staticSharedMemory,k.dynamicSharedMemory
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds n ON k.shortName=n.id
            WHERE k.start>=? AND k.end<=? ORDER BY k.start""", (start, start, end))
        return dict(range_ns=end-start, kernels=[dict(name=name, start_ns=when, duration_ns=ns,
                    registers=reg, static_shared=static, dynamic_shared=dynamic)
                    for name, when, ns, reg, static, dynamic in records])
    finally:
        connection.close()


def verify(trace):
    rows = trace["kernels"]
    names = [r["name"] for r in rows]
    if (len(rows) != 48 or names[:3] not in (["rows32", "partial32", "finish32"],
                                             ["stats32", "weighted32", "finish32"])
            or names != names[:3]*16):
        raise ValueError("unexpected kernel sequence")
    prev = 0
    for row in rows:
        if row["start_ns"] < prev or row["duration_ns"] <= 0:
            raise ValueError("invalid range")
        prev = row["start_ns"] + row["duration_ns"]
    if prev > trace["range_ns"]:
        raise ValueError("kernel outside execution range")
    return dict(kernel_sum_median_ns=median(sum(r["duration_ns"] for r in rows[i:i+3])
                                            for i in range(0, 48, 3)),
                host_mean_ns=trace["range_ns"]/16,
                registers={r["name"]: r["registers"] for r in rows})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.verify:
        print(json.dumps(verify(json.loads(args.path.read_text()))))
    else:
        data = extract(args.path)
        verify(data)
        print(json.dumps(data))
