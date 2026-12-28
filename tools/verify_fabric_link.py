"""Check the six archived fabric_profiler.py link captures and print pooled CSV.

    python3 -B tools/verify_fabric_link.py benchmarks/fabric-20261228/link

TTL is checked at the recorded measurement time. A historical pass does not
authorize reuse today. Path labels come from the endpoint inventories.
Latency and queue percentiles are nearest ranks over the original requests.
Window 4 is four sequential acknowledgements, each timed from its own start.
ack_gbps counts useful bits divided by the sum of complete burst durations
in ns, counting each burst's last queue + last wall exactly once. The two
gbps_at_* columns divide one payload by the indicated wall latency. Setup,
idle time between bursts and protocol bytes are excluded. No network access.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path
import random
import sys
import zlib

DEVICES = {"spark": "aarch64", "xeon": "x86_64"}
SESSIONS = (1, 2, 3)
SIZES = (4, 4096, 65536, 262144, 1048576, 4194304)
PATHS = ("direct", "derp", "peer_relay")
FIELDS = set("seq direction size window position wall_ns queue_ns submit_ns remote_service_ns".split())
PROFILE = set("schema session revision time_ns expires_ns before after setup_ns samples summary".split())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON field")
    return obj


def integer(x):
    return type(x) is int and 0 <= x < 2**63


def rank(values, percent):
    return sorted(values)[(len(values) * percent + 99) // 100 - 1]


def schedule(session):
    # Reconstruct the full randomized protocol independently of saved summaries.
    bursts = [("ping", 0, 1)] * 48
    for direction in ("upload", "download"):
        for size in SIZES:
            repetitions = 48 if size <= 65536 else 12 if size == 262144 else 4
            bursts.extend([(direction, size, 1)] * repetitions)
        bursts.extend([(direction, 65536, 4)] * 6)
    random.Random(session * 79).shuffle(bursts)
    return [(d, n, w, position) for d, n, w in bursts for position in range(w)]


def group_summary(key, group):
    direction, size, window = key
    latency = [r["wall_ns"] for r in group]
    queue = [r["queue_ns"] for r in group]
    p50, p99 = rank(latency, 50), rank(latency, 99)
    return dict(direction=direction, size=size, window=window, n=len(group),
                p50_ns=p50, p99_ns=p99, max_ns=max(latency), queue_p50_ns=rank(queue, 50),
                queue_p99_ns=rank(queue, 99), payload_Bps=size * 10**9 // p50,
                tail_Bps=size * 10**9 // p99)


def check(profile, device, session):
    require(type(profile) is dict and profile.keys() == PROFILE, "unexpected profile fields")
    require(profile["schema"] == "axon.fabric.link.1", "wrong schema")
    for name in ("session", "revision", "time_ns", "expires_ns", "setup_ns"):
        require(integer(profile[name]) and profile[name] > 0, "invalid " + name)
    require(profile["session"] == session and profile["revision"] == 1, "wrong session or revision")
    ttl = profile["expires_ns"] - profile["time_ns"]
    require(0 < ttl <= 3600 * 10**9 and ttl % 10**9 == 0, "invalid TTL at measurement")
    before, after = profile["before"], profile["after"]
    require(type(before) is dict and type(after) is dict, "invalid endpoint inventory")
    path = before["path"]
    require(path in PATHS and path == after["path"], "unknown or changed path")
    require(before["arch"] == after["arch"] == DEVICES[device], "wrong device architecture")
    for field in ("nics", "rdma_ports"):
        require(type(before[field]) is list and before[field] == after[field], "changed " + field)

    samples, order = profile["samples"], schedule(session)
    require(type(samples) is list and len(samples) == len(order), "incomplete sample set")
    groups = {}
    previous_end = 0
    # The first three request numbers belong to unrecorded warm-up pings.
    for seq, (row, expected) in enumerate(zip(samples, order), 4):
        require(type(row) is dict and row.keys() == FIELDS, f"sample {seq} fields")
        require(all(integer(row[k]) for k in FIELDS if k != "direction"), f"sample {seq} integer")
        key = row["direction"], row["size"], row["window"]
        require(row["seq"] == seq and (*key, row["position"]) == expected,
                f"sample {seq} sequence, case or window position")
        wall, queue = row["wall_ns"], row["queue_ns"]
        # The remote service interval may overlap the submit interval.
        require(0 < row["submit_ns"] <= wall and 0 < row["remote_service_ns"] <= wall,
                f"sample {seq} impossible timing")
        require(not row["position"] or queue >= previous_end, f"sample {seq} precedes prior ACK")
        previous_end = queue + wall
        groups.setdefault(key, []).append(row)
    summary = profile["summary"]
    require(type(summary) is list and all(type(r) is dict and
            all(integer(v) for k, v in r.items() if k != "direction") for r in summary),
            "invalid summary fields")
    require(summary == [group_summary(k, groups[k]) for k in sorted(groups)], "summary mismatch")
    return path, groups


def read_session(file, device, session):
    try:
        with gzip.open(file, "rb") as source:
            raw = source.read((1 << 20) + 1)
        require(len(raw) <= 1 << 20, "oversized profile")
        profile = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
        path, groups = check(profile, device, session)
        return profile, path, groups
    except (OSError, EOFError, zlib.error, ValueError, KeyError, TypeError, RecursionError) as exc:
        raise ValueError(f"{file.name}: {exc}") from exc


def verify(directory):
    expected = {f"{device}-{session}.json.gz" for device in DEVICES for session in SESSIONS}
    actual = {file.name for file in directory.glob("*.json.gz")}
    require(actual == expected, "missing or unexpected captures: " + ", ".join(sorted(actual ^ expected)))
    seen, pooled = set(), {}
    for device in DEVICES:
        previous, inventory = 0, None
        for session in SESSIONS:
            file = directory / f"{device}-{session}.json.gz"
            profile, path, groups = read_session(file, device, session)
            require(previous < profile["time_ns"], f"{file.name}: repeated or reversed session time")
            previous = profile["time_ns"]
            signature = tuple(sorted(r["wall_ns"] for r in profile["samples"]))
            require(signature not in seen, f"{file.name}: duplicated timing set")
            seen.add(signature)
            topology = (path, profile["before"]["nics"], profile["before"]["rdma_ports"])
            require(inventory is None or inventory == topology, f"{file.name}: mixed paths or interfaces")
            inventory = topology
            for key, rows in groups.items():
                pooled.setdefault((device, path, *key), []).extend(rows)

    results = []
    for key, group in sorted(pooled.items()):
        device, path, direction, size, window = key
        summary = group_summary((direction, size, window), group)
        duration = sum(r["queue_ns"] + r["wall_ns"] for r in group if r["position"] == window - 1)
        results.append(dict(device=device, path=path, sessions=len(SESSIONS),
                            **{k: v for k, v in summary.items() if not k.endswith("_Bps")},
                            queue_max_ns=max(r["queue_ns"] for r in group), burst_total_ns=duration,
                            ack_gbps=format(size * 8 * len(group) / duration, ".9g"),
                            gbps_at_p50=format(size * 8 / summary["p50_ns"], ".9g"),
                            gbps_at_p99=format(size * 8 / summary["p99_ns"], ".9g")))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        rows = verify(args.directory)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    output = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    output.writeheader()
    output.writerows(rows)


if __name__ == "__main__":
    main()
