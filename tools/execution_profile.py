#!/usr/bin/env python3
"""Pack six graph benchmark blocks, replay checks and export an optional schedule."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from axon_execution import (MODES, SCHEMA as POLICY, assess, check_key, check_policy, digest,
                            fingerprint, integer, require, valid_hash)
sys.path.pop(0)

SCHEMA = "axon.execution-profile.v1"
STAMP = "%Y%m%dT%H%M%SZ"


def _score(row, key, mode):
    active = ("runtime_ns", "allocation_ns", "plan_ns", "cpu_ns", "pinned_bytes", "device_bytes",
              "h2d_bytes", "d2h_bytes", "captures", "chained_calls", "replay_calls", "staged_calls")
    require(set(row) == {*active, "samples_ns", "verified"} and all(integer(row[k]) for k in active)
            and all(row[k] > 0 for k in ("runtime_ns", "allocation_ns", "plan_ns", "cpu_ns",
                                          "pinned_bytes", "device_bytes")),
            "incomplete execution record")
    calls = key["calls"]
    times = row["samples_ns"]
    require(row["verified"] is True and isinstance(times, list) and len(times) == calls
            and all(integer(v, 1) for v in times), "unverified samples or mismatched call count")
    require(row["h2d_bytes"] == calls * key["k"] * key["n"] * (key["bits"] // 8)
            and row["d2h_bytes"] == calls * key["m"] * key["n"] * (key["bits"] // 8),
            "host transfer mismatch")
    actual = tuple(row[k] for k in ("staged_calls", "chained_calls", "replay_calls", "captures"))
    counts = {"python": (0, 0, 0, 0), "staged": (calls, 0, 0, 0),
              "chained": (0, calls, 0, 0), "replay": (0, 1, calls - 1, 1)}
    executed = actual == counts[mode]
    if mode == "replay":
        if calls == 1 or key["addresses"] != "fixed":
            require(not executed, "invalid replay schedule")
        require(executed or actual == counts["chained"], "unexpected graph execution counts")
    else:
        require(executed, "unexpected execution mode")
    # Include cold setup and first completion exactly once. Do not add
    # transfers to the measured wall times as those already include them.
    return dict(total_ns=sum(times) + row["runtime_ns"] + row["allocation_ns"] + row["plan_ns"],
                p99_ns=sorted(times)[(99 * calls - 1) // 100], misses=sum(v > 1_000_000 for v in times),
                cpu_ns=row["cpu_ns"], pinned_bytes=row["pinned_bytes"], device_bytes=row["device_bytes"],
                executed=executed)


def _block(block):
    require(set(block) == {"schema", "block", "order", "processes", "boot_token", "key", "instrument_sha256",
                           "fingerprint", "results"} and block["schema"] == "axon.execution-block.v1"
            and block["fingerprint"] == fingerprint(block), "invalid execution block")
    require(integer(block["block"]) and block["block"] < 6 and set(block["results"]) == set(MODES)
            and all(valid_hash(block[k]) for k in ("boot_token", "instrument_sha256"))
            and isinstance(block["order"], list) and sorted(block["order"]) == sorted(MODES)
            and isinstance(block["processes"], list) and len(block["processes"]) == len(MODES)
            and all(valid_hash(v) for v in block["processes"]),
            "missing measurement identity")
    check_key(block["key"])


def check(doc):
    require(set(doc) == {"schema", "created_utc", "target", "blocks", "fingerprint"}
            and doc["schema"] == SCHEMA and doc["fingerprint"] == fingerprint(doc),
            "invalid execution profile")
    require(re.fullmatch("[a-z0-9][a-z0-9-]{0,79}", doc["target"]), "invalid target")
    require(datetime.strptime(doc["created_utc"], STAMP).strftime(STAMP) == doc["created_utc"],
            "invalid UTC timestamp")
    blocks = doc["blocks"]
    require(len(blocks) == 6, "expected six independent blocks")
    scores = {mode: [] for mode in MODES}
    for idx, block in enumerate(blocks):
        _block(block)
        require(block["block"] == idx and all(block[k] == blocks[0][k] for k in
                ("boot_token", "instrument_sha256", "key")), "mixed conditions or duplicate blocks")
        for mode in MODES:
            scores[mode].append(_score(block["results"][mode], block["key"], mode))
    ids = [pid for b in blocks for pid in b["processes"]]
    require(len(set(ids)) == len(ids), "each mode in each block needs a fresh process")
    winner, reasons = assess(scores)
    return dict(boot_token=blocks[0]["boot_token"], processes=ids, fingerprint=doc["fingerprint"],
                scores=scores, winner=winner, reasons=reasons)


def pack(blocks, target):
    doc = dict(schema=SCHEMA, target=target, created_utc=datetime.now(timezone.utc).strftime(STAMP),
               blocks=sorted(blocks, key=lambda b: b["block"]))
    doc["fingerprint"] = fingerprint(doc)
    check(doc)
    return doc


def review(docs, *, local=False, confirmation=None):
    require(len(docs) == 1 and confirmation is None if local else len(docs) >= 3 and confirmation is not None,
            "provide one local run, or three boots with a separate --confirm run")
    sources = list(docs) if local else [*docs, confirmation]
    runs = [check(doc) for doc in sources]
    first = sources[0]["blocks"][0]
    for doc in sources:
        b = doc["blocks"][0]
        require(doc["target"] == sources[0]["target"] and b["key"] == first["key"]
                and b["instrument_sha256"] == first["instrument_sha256"], "different run conditions")
    agreed = len({r["winner"] for r in runs}) == 1 and first["key"]["calls"] >= 1000
    result = dict(schema=POLICY, target=sources[0]["target"], scope="local" if local else "reviewed",
                  key=first["key"], instrument_sha256=first["instrument_sha256"], runs=runs,
                  winner=runs[0]["winner"] if agreed else None)
    result["fingerprint"] = fingerprint(result)
    check_policy(result)
    return result


def load(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False, sort_keys=True, separators=(",", ":"))
        stream.write("\n")
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    pack_cmd = commands.add_parser("pack")
    pack_cmd.add_argument("files", nargs=6, type=Path)
    pack_cmd.add_argument("--target", required=True)
    pack_cmd.add_argument("--root", type=Path, default=ROOT / "benchmarks/execution")
    commands.add_parser("check").add_argument("file", type=Path)
    for action in ("review", "verify"):
        cmd = commands.add_parser(action)
        cmd.add_argument("files", type=Path, nargs="+")
        cmd.add_argument("--local", action="store_true")
        cmd.add_argument("--confirm", type=Path)
        cmd.add_argument("--policy", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.action == "pack":
            doc = pack([load(p) for p in args.files], args.target)
            write(args.root / doc["target"] / (doc["created_utc"] + ".json"), doc)
        elif args.action == "check":
            doc = load(args.file)
            check(doc)
            print("verified", doc["fingerprint"])
        else:
            policy = review([load(p) for p in args.files], local=args.local,
                            confirmation=load(args.confirm) if args.confirm else None)
            if args.action == "review":
                write(args.policy, policy)
            else:
                require(digest(policy) == digest(load(args.policy)), "policy differs from source measurements")
                print("verified", policy["fingerprint"])
    except (ValueError, TypeError, AttributeError, KeyError, IndexError, OSError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
