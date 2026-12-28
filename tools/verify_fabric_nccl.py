"""Verify three local two-GPU exchange captures offline and emit pooled CSV.

    python3 -B tools/verify_fabric_nccl.py benchmarks/fabric-20261228/nccl

Each direction moves 'bytes'. Payload counts both directions. payload_gbps
divides the total useful bits by summed timed nanoseconds, excluding setup.
Latency and matched arm/pinned time ratios use nearest ranks over 144 calls.
Setup and init are medians across processes. total_48_ns is the median of
each session's setup (including common setup) plus 48 timed calls. The four
warmup pairs and input preparation/output verification are outside that sum.

Only the collector sees the actual buffers. Verification here checks logical
byte counts, not contents, physical bus traffic, device identities or NCCL's
chosen route. Peer capability reports do not establish peer transport use.
No arbitrary text fields, private paths, or gzip comments are accepted.
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import sys
import zlib

SESSIONS = (1, 2, 3)
SIZES = (4096, 262144, 4194304)
ARMS = ("nccl", "pinned")
SAMPLES, WARMUP = 48, 4
VERSIONS = ("nccl_version", "runtime_version", "driver_version")
PEER = ("peer_capable_01", "peer_capable_10")
TRAFFIC = ("payload_bytes", "verified_bytes", "h2d_bytes", "d2h_bytes", "pinned_bytes")
NUMERIC = ("session", "seed", "bytes", "sample", "order", "warmup", "samples", "elapsed_ns",
           "init_ns", "common_setup_ns", "setup_ns", *TRAFFIC, *VERSIONS, *PEER)
FIELDS = {"arm", *NUMERIC}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(pairs):
    row = dict(pairs)
    require(len(row) == len(pairs), "duplicate JSON key")
    return row


def unpack(file):
    # Check gzip metadata too. gzip.open normally drops names and comments.
    # A bounded single-member decoder checks the CRC and rejects trailing data.
    limit = 1 << 20
    with file.open("rb") as src:
        raw = src.read(limit + 1)
    require(10 <= len(raw) <= limit, "invalid compressed size")
    flags = raw[3]
    require(not (flags & (4 | 16)), "unexpected gzip extra data or comment")
    if flags & 8:
        require(raw[10:].startswith(file.stem.encode("ascii") + b"\0"), "unexpected gzip filename")
    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
    text = decoder.decompress(raw, limit + 1)
    require(len(text) <= limit and decoder.eof and not decoder.unused_data,
            "oversized, incomplete or concatenated stream")
    return text.decode("ascii").splitlines()


def check(row, session):
    require(type(row) is dict and row.keys() == FIELDS, "unexpected or missing fields")
    for key in NUMERIC:
        require(type(row[key]) is int and 0 <= row[key] < 2**63, "invalid " + key)
    size, arm = row["bytes"], row["arm"]
    require(size in SIZES and arm in ARMS, "invalid size or arm")
    require(row["session"] == session and row["seed"] == 0x41A0369 + 1237 * session,
            "session or seed mismatch")
    require(row["samples"] == SAMPLES and row["warmup"] == WARMUP, "wrong call counts")
    require(row["elapsed_ns"] and row["init_ns"] and 0 < row["common_setup_ns"] < row["setup_ns"],
            "invalid timings")
    require(all(0 < row[key] < 10**7 for key in VERSIONS) and row["nccl_version"] >= 2700,
            "invalid software version")
    require(all(row[key] in (0, 1) for key in PEER), "invalid peer capability")
    staging = 2 * size if arm == "pinned" else 0
    require(tuple(row[k] for k in TRAFFIC) == (2 * size, 2 * size, staging, staging, staging),
            "inconsistent payload, verification or staging bytes")


def read_session(file, session):
    number = 0
    groups, setup, common = {}, {}, {}
    metadata = None
    try:
        lines = unpack(file)
        require(len(lines) == len(SIZES) * SAMPLES * len(ARMS), "incorrect row count")
        for number, line in enumerate(lines, 1):
            row = json.loads(line, object_pairs_hook=unique)
            check(row, session)
            current = tuple(row[k] for k in (*VERSIONS, *PEER, "init_ns"))
            require(metadata is None or current == metadata, "inconsistent session metadata")
            metadata = current
            size, arm = row["bytes"], row["arm"]
            index = (number - 1) % (SAMPLES * len(ARMS))
            sample, order = divmod(index, len(ARMS))
            require((row["sample"], row["order"]) == (sample, order), "wrong sample or pair position")
            if index == 0:
                require(size not in groups, "duplicate size block")
                block = size
                groups[size] = {a: [] for a in ARMS}
            require(size == block, "mixed size block")
            require(common.setdefault(size, row["common_setup_ns"]) == row["common_setup_ns"],
                    "shared setup changed")
            require(setup.setdefault((size, arm), row["setup_ns"]) == row["setup_ns"],
                    "arm setup changed")
            calls = groups[size][arm]
            require(len(calls) == sample, "duplicate or missing arm in a pair")
            calls.append(row)
        for group in groups.values():
            for calls in group.values():
                require(sum(r["order"] for r in calls) == SAMPLES // 2, "unbalanced pair order")
        return groups
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError, zlib.error):
        # Do not echo raw content, private filenames or absolute paths.
        raise ValueError(f"{file.name}:{number}: unreadable or malformed capture") from None
    except ValueError as exc:
        raise ValueError(f"{file.name}:{number}: {exc}") from None


def rank(values, percentile):
    return sorted(values)[(len(values) * percentile - 1) // 100]


def summarize(sessions, size, arm):
    groups = [s[size][arm] for s in sessions]
    elapsed = [r["elapsed_ns"] for group in groups for r in group]
    baseline = [r["elapsed_ns"] for s in sessions for r in s[size]["pinned"]]
    paired = [t / base for t, base in zip(elapsed, baseline)]
    totals = [group[0]["setup_ns"] + sum(r["elapsed_ns"] for r in group) for group in groups]
    fields = {key: groups[0][0][key] for key in (*TRAFFIC, *VERSIONS, *PEER)}
    return dict(bytes=size, arm=arm, sessions=len(sessions), n=len(elapsed),
                p50_ns=rank(elapsed, 50), p95_ns=rank(elapsed, 95),
                p99_ns=rank(elapsed, 99), max_ns=max(elapsed), wall_total_ns=sum(elapsed),
                payload_gbps=format(2 * size * 8 * len(elapsed) / sum(elapsed), ".9g"),
                init_ns=median(g[0]["init_ns"] for g in groups),
                common_setup_ns=median(g[0]["common_setup_ns"] for g in groups),
                setup_ns=median(g[0]["setup_ns"] for g in groups), total_48_ns=median(totals),
                paired_ratio_to_pinned_p50=format(rank(paired, 50), ".9g"),
                paired_wins_vs_pinned=sum(t < b for t, b in zip(elapsed, baseline)),
                **fields)


def verify(directory):
    expected = {f"nccl-{s}.jsonl.gz" for s in SESSIONS}
    require({p.name for p in directory.glob("*.jsonl.gz")} == expected,
            "expected only nccl-{1,2,3}.jsonl.gz captures")
    sessions, signatures = [], set()
    versions = None
    for s in SESSIONS:
        data = read_session(directory / f"nccl-{s}.jsonl.gz", s)
        current = tuple(data[SIZES[0]][ARMS[0]][0][k] for k in (*VERSIONS, *PEER))
        require(versions is None or current == versions, "mixed versions or peer capabilities")
        versions = current
        signature = tuple(sorted(r["elapsed_ns"] for size in SIZES for a in ARMS for r in data[size][a]))
        require(signature not in signatures, "duplicated session timings")
        signatures.add(signature)
        sessions.append(data)
    return [summarize(sessions, size, arm) for size in SIZES for arm in ARMS]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        rows = verify(args.directory)
    except ValueError as exc:
        parser.error(str(exc))
    except OSError:
        parser.error("capture directory unavailable")
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
