#!/usr/bin/env python3
"""Collect whole vs tiled host exchange timings. Only reviewed rules may be installed."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import secrets
from statistics import median
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter_ns, thread_time_ns

# The offline verifier also works directly in a source checkout without CUDA or NumPy.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import _axon_transfer as policy
from _axon_transfer import require, digest, seal, positive, valid_digest
from _axon_gpu import boot

OBSERVATION = "axon.host-transfer.observation"
REVIEW = "axon.host-transfer.review"


def tool_id():
    return digest([sha256(Path(__file__).read_bytes()).hexdigest(), policy.source_id()])


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, doc):
    with Path(path).open("x", encoding="ascii") as f:
        json.dump(doc, f, separators=(",", ":"), allow_nan=False)


def same_fingerprint(doc):
    require(doc["fingerprint"] == seal(doc)["fingerprint"], "fingerprint mismatch")


def verify_block(block, k, route, tile):
    n = k["calls"]
    require(type(block["verified"]) is int and block["verified"] == n and
            block["route"] == route and block["tile_bytes"] == tile and
            block["upload_bytes"] == k["upload"]*n and block["download_bytes"] == k["download"]*n
            and block["exchanges"] == n and block["replays"] == (n-1 if k["mode"] == "replay" else 0)
            and positive(block["setup_ns"]) and positive(block["thread_ns"])
            and positive(block["pinned_bytes"]), "unexpected exchange path or missing output check")
    times = block["ns"]
    require(isinstance(times, list) and len(times) == n and all(map(positive, times)),
            "incomplete transfer timings")
    return dict(total=block["setup_ns"]+sum(times), p99=sorted(times)[(99*n-1)//100],
                cpu=block["thread_ns"], pinned=block["pinned_bytes"])


def score(doc):
    """Calculate the gates again from the independent per-call times, including bind cost."""
    same_fingerprint(doc)
    k, route, tile = doc["key"], doc["route"], doc["tile_bytes"]
    policy.check_candidate(k, route, tile)
    require(doc["schema"] == OBSERVATION and doc["revision"] == policy.REVISION
            and doc["tools"] == tool_id() and valid_digest(doc["boot"]), "wrong source or schema")
    env = doc["environment"]
    require(env["gpu"]["device_key"].isdigit() and env["host"]["cpus"] and env["topology"]
            and valid_digest(env["extension"]) and env["source"] == policy.source_id(), "incomplete identity")
    trials = doc["trials"]
    require(len(trials) == 2 and trials[0]["seed"] != trials[1]["seed"]
            and all(positive(t["seed"]) for t in trials), "two distinct input seeds required")
    deadline = doc["deadline_us"]
    require(deadline is None or positive(deadline), "invalid reporting deadline")
    reports = []
    for trial in trials:
        rows = trial["pairs"]
        n = len(rows)
        require(n == len(trials[0]["pairs"]) and 2 <= n <= 64 and n % 2 == 0
                and sorted(r["first"] for r in rows) == ["base"]*(n//2)+["trial"]*(n//2),
                "unbalanced measurement order")
        base = [verify_block(r["base"], k, "whole", 0) for r in rows]
        test = [verify_block(r["trial"], k, route, tile) for r in rows]
        wins = sum(t["total"] < b["total"] for b, t in zip(base, test))

        def ratio(field):
            return median(r[field] for r in test)/median(r[field] for r in base)

        def overruns(which):
            return sum(ns > deadline*1000 for row in rows for ns in row[which]["ns"]) if deadline else None

        gates = dict(samples=k["calls"] >= 1000 and n >= 6, wins=6*wins >= 5*n,
                     total=ratio("total") <= .90, p99=ratio("p99") <= 1.05,
                     deadline=not deadline or overruns("trial") <= overruns("base"))
        reports.append(dict(wins=wins, pairs=n, total_ratio=ratio("total"), p99_ratio=ratio("p99"),
                            thread_ratio=ratio("cpu"), pinned_ratio=ratio("pinned"),
                            base_overruns=overruns("base"), trial_overruns=overruns("trial"),
                            rejected=[reason for reason, passed in gates.items() if not passed]))
    return dict(passed=all(not r["rejected"] for r in reports), reports=reports)


def operands(rt, shape, bits, rng):
    import numpy as np
    m, k, h, n = shape
    require(all(map(positive, shape)) and k*h <= 1_000_000, "reference requires exact integer sums")
    dtype = np.dtype("f" if bits == 32 else "d")

    def matrix(rows, cols):
        return rng.integers(-2, 3, size=(rows, cols), dtype=np.int8).astype(dtype)

    x, a, b = matrix(m, k), matrix(k, h), matrix(h, n)
    # Integer bounds make either association exact. Refresh one row on each timed invocation.
    weight = a @ b
    return [x, rt.cuda.upload(a), rt.cuda.upload(b)], x @ weight, weight[0]


def measure(rt, args, ref, step, k, route, tile):
    import numpy as np
    private = k["output"] == "private"
    output = None if private else np.empty_like(ref)
    before = json.loads(rt.cuda.diagnostics())["pinned_reserved_bytes"]
    start = perf_counter_ns()
    slot, = rt.prepare_cuda_slots(args, mode=k["mode"], expected_calls=k["calls"],
                                  stage_host=True, transfer=route, tile_bytes=tile or None)
    setup = perf_counter_ns()-start
    pinned = json.loads(rt.cuda.diagnostics())["pinned_reserved_bytes"]-before
    x = args[0]
    elapsed = []
    cpu = 0
    for i in range(k["calls"]):
        sign = 1 if i % 2 == 0 else -1
        x[0, 0] += sign
        ref[0] += sign*step
        t = thread_time_ns()
        start = perf_counter_ns()
        value = slot.execute(x, out=output)
        elapsed.append(perf_counter_ns()-start)
        cpu += thread_time_ns()-t
        if (not private and value is not output) or not np.array_equal(value, ref):
            raise ValueError("invalid host result")
        del value
    if k["calls"] % 2:
        x[0, 0] -= 1
        ref[0] -= step
    info = json.loads(slot.diagnostics())
    return dict(setup_ns=setup, ns=elapsed, thread_ns=cpu, verified=len(elapsed),
                pinned_bytes=pinned, route=info.get("transfer", "whole"),
                tile_bytes=info.get("tile_bytes", 0), upload_bytes=info["upload_bytes"],
                download_bytes=info["download_bytes"], exchanges=info["host_exchanges"],
                replays=info["replay_calls"])


def collect(rt, cfg, pairs, *, automatic=False):
    import numpy as np
    mode, calls, route, tile = cfg["mode"], cfg["calls"], cfg["route"], cfg["tile_bytes"]
    require(2 <= pairs <= 64 and pairs % 2 == 0 and positive(calls), "pairs must be even in 2..64")
    env = policy.environment(rt)
    rows = []
    for _ in range(2):
        seed = secrets.randbits(62)+1
        rng = np.random.default_rng(seed)
        order = ["base", "trial"]*(pairs//2)
        random.Random(seed).shuffle(order)
        trial = dict(seed=seed, pairs=[])
        for first in order:
            args, ref, step = operands(rt, cfg["shape"], cfg["bits"], rng)
            k = policy.key(rt, args, mode=mode, slots=1, expected_calls=calls,
                           output="private" if route == "tile_private" else "caller")
            policy.check_candidate(k, route, tile)
            pair = dict(first=first)
            for name in (("base", "trial") if first == "base" else ("trial", "base")):
                if name == "base":
                    choice, size = "whole", 0
                else:
                    choice, size = ("auto", 0) if automatic else (route, tile)
                pair[name] = measure(rt, args, ref, step, k, choice, size)
                verify_block(pair[name], k, "whole" if name == "base" else route,
                             0 if name == "base" else tile)
            trial["pairs"].append(pair)
        rows.append(trial)
    require(env == policy.environment(rt), "environment changed during measurement")
    return seal(dict(schema=OBSERVATION, revision=policy.REVISION, environment=env, boot=boot(),
                     key=k, route=route, tile_bytes=tile, tools=tool_id(), trials=rows,
                     automatic=automatic, deadline_us=cfg["deadline_us"]))


def reviewed(records):
    require(3 <= len(records) <= 64, "review requires three to 64 boot records")
    first = records[0]
    boots, seeds = set(), set()
    for record in records:
        require(not record["automatic"] and record["route"] == "tile_in" and score(record)["passed"],
                "diagnostic or rejected observation")
        require(all(digest(record[k]) == digest(first[k]) for k in
                    ("environment", "key", "route", "tile_bytes", "deadline_us")),
                "observation conditions changed")
        require(record["boot"] not in boots, "independent boots required")
        boots.add(record["boot"])
        for t in record["trials"]:
            require(t["seed"] not in seeds, "reused input seed")
            seeds.add(t["seed"])
    return seeds


def table_for(records, audit_id):
    first = records[0]
    env = digest(first["environment"])
    rule = {k: first[k] for k in ("key", "route", "tile_bytes", "tools")}
    boots = [r["boot"] for r in records]
    sources = [r["fingerprint"] for r in records]
    proof = dict(environment=env, decision=digest([rule["key"], rule["route"], rule["tile_bytes"]]),
                 boots=boots, records=sources+[audit_id], tools=rule["tools"])
    rule.update(boots=boots, observations=sources, audit=audit_id, binding=digest(proof), proof=proof)
    return seal(dict(schema=policy.INSTALL, revision=policy.REVISION, environment=env, rules=[rule]))


def verify(review):
    same_fingerprint(review)
    require(review["schema"] == REVIEW, "expected a reviewed transfer record")
    records, audit = review["observations"], review["audit"]
    seeds = reviewed(records)
    first, confirmed = records[0], review["confirmation"]
    require(positive(confirmed["seed"]) and confirmed["seed"] not in seeds)
    seeds.add(confirmed["seed"])
    k = first["key"]
    verify_block(confirmed["block"], k, first["route"], first["tile_bytes"])
    verify_block(review["miss"], {**k, "calls": k["calls"]-1}, "whole", 0)
    require(audit["automatic"] is True and score(audit)["passed"]
            and all(t["seed"] not in seeds for t in audit["trials"])
            and all(digest(audit[k]) == digest(records[0][k]) for k in
                    ("environment", "key", "route", "tile_bytes", "deadline_us")),
            "audit failed or used mismatched conditions")
    table = table_for(records, audit["fingerprint"])
    policy.validate(table)
    require(review["execution"] == table["fingerprint"], "wrong reviewed rule")
    return table


@contextmanager
def preview(name, table):
    """Expose one candidate table only to this benchmark process, never to other users."""
    old = os.environ.get("AXON_TRANSFER_PROFILE_DIR")
    with TemporaryDirectory() as tmp:
        write(Path(tmp) / (name + ".json"), table)
        try:
            os.environ["AXON_TRANSFER_PROFILE_DIR"] = tmp
            yield
        finally:
            if old is None:
                os.environ.pop("AXON_TRANSFER_PROFILE_DIR", None)
            else:
                os.environ["AXON_TRANSFER_PROFILE_DIR"] = old


def review(rt, records):
    import numpy as np
    seeds = reviewed(records)
    row = records[0]
    k = row["key"]
    require(digest(policy.environment(rt)) == digest(row["environment"]),
            "replay environment differs from collection")
    cfg = {**k, "route": row["route"], "tile_bytes": row["tile_bytes"],
           "deadline_us": row["deadline_us"]}
    # Confirm the common decision with a new input before exposing it in a temporary directory.
    seed = secrets.randbits(62)+1
    require(seed not in seeds)
    args, ref, step = operands(rt, k["shape"], k["bits"], np.random.default_rng(seed))
    confirmed = measure(rt, args, ref, step, k, row["route"], row["tile_bytes"])
    verify_block(confirmed, k, row["route"], row["tile_bytes"])
    confirmation = dict(seed=seed, block=confirmed)
    preview_table = table_for(records, digest(confirmation))
    with preview(row["environment"]["gpu"]["device_key"], preview_table):
        # An unregistered call count must preserve the whole-transfer baseline.
        unmatched = {**k, "calls": k["calls"]-1}
        miss = measure(rt, args, ref, step, unmatched, "auto", 0)
        verify_block(miss, unmatched, "whole", 0)
        audit = collect(rt, cfg, 6, automatic=True)
    doc = seal(dict(schema=REVIEW, observations=records, confirmation=confirmation, miss=miss,
                    audit=audit, execution=table_for(records, audit["fingerprint"])["fingerprint"]))
    verify(doc)
    return doc


def publish(root, name, table, *, replace=False):
    """Publish an entire device table atomically and retain the old version by content ID."""
    import fcntl
    require(name.isascii() and name.isdigit(), "invalid device key")
    policy.validate(table)
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    require(root.stat().st_uid == os.geteuid() and not root.stat().st_mode & 0o022,
            "expected private installation directory")
    target = root / (name + ".json")
    previous = None
    with (root / (name + ".lock")).open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if target.exists():
            require(replace, "installed table exists, use --replace")
            old = json.loads(policy.read(target))
            policy.validate(old)
            previous = old["fingerprint"]
            archive = root / "history" / name / (previous + ".json")
            archive.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if not archive.exists():
                write(archive, old)
            require(read(archive) == old, "previous installation archive changed")
        with NamedTemporaryFile(mode="w", dir=root, delete=False) as f:
            temp = Path(f.name)
            try:
                json.dump(table, f, separators=(",", ":"), allow_nan=False)
                f.flush()
                require(f.tell() <= policy.MAX_BYTES, "table too large")
                os.fsync(f.fileno())
                os.replace(temp, target)
            finally:
                temp.unlink(missing_ok=True)
    return dict(path=str(target), version=table["fingerprint"], previous=previous)


def install(reviews, directory, replace):
    require(reviews)
    tables = [verify(doc) for doc in reviews]
    require(all(t["environment"] == tables[0]["environment"] for t in tables),
            "cannot combine rules from different environments")
    combined = seal({**tables[0], "rules": [r for t in tables for r in t["rules"]]})
    name = reviews[0]["audit"]["environment"]["gpu"]["device_key"]
    return publish(directory, name, combined, replace=replace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    c = sub.add_parser("collect", help="measure two seeds, using fresh host inputs for each pair")
    c.add_argument("output", type=Path)
    c.add_argument("--rows", type=int, default=65536)
    c.add_argument("--columns", type=int, default=7)
    c.add_argument("--hidden", type=int, default=32)
    c.add_argument("--width", type=int, help="output columns, defaults to input columns")
    c.add_argument("--bits", choices=(32, 64), type=int, default=32)
    c.add_argument("--mode", choices=("chained", "replay"), default="chained")
    c.add_argument("--route", choices=("tile_in", "tile_private"), default="tile_in")
    c.add_argument("--tile-bytes", type=int, default=262144)
    c.add_argument("--calls", type=int, default=1000)
    c.add_argument("--pairs", type=int, default=6)
    c.add_argument("--deadline-us", type=int, help="reporting threshold only")
    c.add_argument("--policy", choices=("auto", "throughput"), default="auto")
    v = sub.add_parser("verify", help="recompute gates offline from raw timings")
    v.add_argument("source")
    r = sub.add_parser("review", help="confirm, replay and audit a matching rule on its GPU")
    r.add_argument("output", type=Path)
    r.add_argument("records", nargs="+")
    for command in (c, r):
        command.add_argument("--device", type=int, default=0)
    i = sub.add_parser("install", help="install one or more verified rules together")
    i.add_argument("reviews", nargs="+")
    i.add_argument("--replace", action="store_true")
    back = sub.add_parser("rollback", help="restore an archived device table")
    back.add_argument("device_key")
    back.add_argument("version")
    for command in (i, back):
        command.add_argument("--directory", type=Path, default=policy.directory())
    a = parser.parse_args()
    if a.action == "verify":
        doc = read(a.source)
        if doc["schema"] == OBSERVATION:
            return score(doc)
        return dict(verified=verify(doc)["fingerprint"])
    if a.action == "install":
        return install([read(path) for path in a.reviews], a.directory, a.replace)
    if a.action == "rollback":
        require(a.device_key.isascii() and a.device_key.isdigit() and valid_digest(a.version))
        table = read(a.directory / "history" / a.device_key / (a.version + ".json"))
        require(table["fingerprint"] == a.version)
        return publish(a.directory, a.device_key, table, replace=True)
    require(not a.output.exists(), "output exists")
    import axon
    if a.action == "review":
        records = [read(path) for path in a.records]
        reviewed(records)
        rt = axon.Runtime(cuda_ordinal=a.device, policy=records[0]["key"]["policy"])
        doc = review(rt, records)
        report = score(doc["audit"])
    else:
        rt = axon.Runtime(cuda_ordinal=a.device, policy=a.policy)
        cfg = {**vars(a), "shape": [a.rows, a.columns, a.hidden,
                                    a.columns if a.width is None else a.width]}
        doc = collect(rt, cfg, a.pairs)
        report = score(doc)
    write(a.output, doc)
    return dict(report, output=str(a.output), fingerprint=doc["fingerprint"])


if __name__ == "__main__":
    try:
        print(json.dumps(main(), indent=2))
    except (ValueError, TypeError, OSError, KeyError, IndexError, OverflowError) as exc:
        raise SystemExit(f"transfer measurement rejected: {exc}") from exc
