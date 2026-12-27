"""Opt-in graph scheduling from complete, paired offline measurements.

The caller supplies an independently collected key and a reviewed policy.
No file discovery, hardware probing, telemetry or runtime changes on import.
"""
from __future__ import annotations

import hashlib
import json
import re
from statistics import median

SCHEMA = "axon.execution-policy.v1"
MODES = ("python", "staged", "chained", "replay")
LIMITS = ("cpu_ns", "pinned_bytes", "device_bytes")


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def fingerprint(doc):
    return digest({k: v for k, v in doc.items() if k != "fingerprint"})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(v, minimum=0):
    return type(v) is int and minimum <= v < 2**63


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def check_key(key):
    """Check public fields. Device UUIDs, paths and source inputs stay local."""
    digests = ("hardware_key", "gpu_token", "runtime_sha256", "math_sha256",
               "bindings_sha256", "environment_sha256", "layout_sha256")
    labels = ("arch", "kernel_release", "gpu", "driver")
    shape = ("m", "k", "n", "depth")
    require(isinstance(key, dict) and set(key) == set(digests + labels + shape + (
        "allowed_cpus", "bits", "calls", "polls", "path", "addresses", "io")), "incomplete key")
    require(all(valid_hash(key[k]) for k in digests), "incomplete measurement identity")
    require(all(isinstance(key[k], str) and re.fullmatch(r"[A-Za-z0-9_.() +:-]{1,160}", key[k])
                and key[k].strip() for k in labels), "invalid device label")
    cpus = key["allowed_cpus"]
    require(isinstance(cpus, list) and cpus and all(integer(c) for c in cpus)
            and cpus == sorted(set(cpus)), "invalid CPU affinity")
    require(all(integer(key[k], 1) for k in shape + ("calls",)) and integer(key["bits"])
            and key["bits"] in (32, 64) and integer(key["polls"]) and key["polls"] <= 256,
            "invalid graph dimensions or call settings")
    require(key["addresses"] in ("fixed", "rotating") and key["io"] == "pinned_HH"
            and key["path"] in ("direct", "explicit_dd"), "unsupported I/O path")


def assess(scores):
    """Compare the schedule to Python and check replay against cheaper eligible schedules."""
    require(set(scores) == set(MODES), "measurement modes differ")
    for rows in scores.values():
        require(len(rows) == 6, "expected six paired blocks")
        for r in rows:
            require(set(r) == {"total_ns", "p99_ns", "misses", "executed", *LIMITS}
                    and type(r["executed"]) is bool and all(integer(r[k], 1) for k in LIMITS)
                    and integer(r["misses"])
                    and integer(r["total_ns"], 1) and integer(r["p99_ns"], 1)
                    and r["p99_ns"] <= r["total_ns"], "invalid paired score")
    require(all(r["executed"] for r in scores["python"]), "unverified Python baseline")

    def compare(mode, baseline):
        rows, base = scores[mode], scores[baseline]
        if not all(r["executed"] for r in rows):
            return "not_executed"
        if sum(r["total_ns"] < b["total_ns"] for r, b in zip(rows, base)) < 5:
            return "too_few_wins"
        def twice_mid(group, name):
            return sum(sorted(r[name] for r in group)[2:4])
        if 100 * twice_mid(rows, "total_ns") > 90 * twice_mid(base, "total_ns"):
            return "insufficient_savings"
        if 100 * twice_mid(rows, "p99_ns") > 105 * twice_mid(base, "p99_ns"):
            return "p99_regression"
        if sum(r["misses"] for r in rows) > sum(r["misses"] for r in base):
            return "more_misses"
        return "qualified"

    result = {mode: compare(mode, "python") for mode in MODES[1:]}
    def cost(mode):
        return median(r["total_ns"] for r in scores[mode])
    best = min((m for m in ("staged", "chained") if result[m] == "qualified"),
               key=cost, default=None)
    if best and result["replay"] == "qualified":
        result["replay"] = compare("replay", best)
    return ("replay" if result["replay"] == "qualified" else best), result


def check_policy(policy):
    require(policy["schema"] == SCHEMA and policy["fingerprint"] == fingerprint(policy),
            "invalid execution policy fingerprint")
    require(re.fullmatch("[a-z0-9][a-z0-9-]{0,79}", policy["target"]), "invalid target")
    check_key(policy["key"])
    local = policy["scope"] == "local"
    runs = policy["runs"]
    # The last reviewed run is the confirmation. It may repeat a boot,
    # but must have its own measurement file and fresh process identities for each trial.
    require(len(runs) == 1 if local else policy["scope"] == "reviewed" and len(runs) >= 4,
            "expected one local run, or three boots plus confirmation")
    require(valid_hash(policy["instrument_sha256"]), "missing instrument identity")
    ids, processes = set(), set()
    choices = []
    for run in runs:
        require(valid_hash(run["fingerprint"]) and valid_hash(run["boot_token"])
                and isinstance(run["processes"], list) and len(run["processes"]) == 6 * len(MODES)
                and all(valid_hash(v) for v in run["processes"]),
                "missing source identity")
        ids.add(run["fingerprint"])
        processes.update(run["processes"])
        choice, reasons = assess(run["scores"])
        require(all(r["misses"] <= policy["key"]["calls"] for rows in run["scores"].values() for r in rows),
                "invalid deadline count")
        require(run["reasons"] == reasons and run["winner"] == choice, "score mismatch")
        choices.append(choice)
    require(len(ids) == len(runs) and len(processes) == 6 * len(MODES) * len(runs), "duplicate evidence")
    require(local or len({r["boot_token"] for r in runs[:-1]}) >= 3, "three independent boots required")
    winner = choices[0] if len(set(choices)) == 1 and policy["key"]["calls"] >= 1000 else None
    require(winner != "replay" or policy["key"]["addresses"] == "fixed", "replay needs fixed addresses")
    require(policy["winner"] == winner, "policy winner differs from evidence")
    return winner


def select(key, policy, *, mode="off", boot_token=None, cpu_ns=None, pinned_bytes=None, device_bytes=None):
    """Return a proposal. Only an applied decision can change a newly prepared graph."""
    require(mode in ("off", "shadow", "apply"), "expected off, shadow or apply")
    def decision(reason, proposal=None):
        return dict(reason=reason, proposal=proposal, applied=reason == "qualified" and mode == "apply")

    if mode == "off":
        return decision("disabled")
    limits = dict(cpu_ns=cpu_ns, pinned_bytes=pinned_bytes, device_bytes=device_bytes)
    require(all(v is None or integer(v) for v in limits.values()), "invalid budget")
    try:
        choice = check_policy(policy)
        check_key(key)
        if digest(key) != digest(policy["key"]):
            return decision("key_mismatch")
        if policy["scope"] == "local" and policy["runs"][0]["boot_token"] != boot_token:
            return decision("boot_mismatch")
        if choice is None:
            return decision("insufficient_samples" if key["calls"] < 1000 else "no_consistent_winner")
        for name, limit in limits.items():
            if limit is not None and any(r[name] > limit for run in policy["runs"]
                                         for r in run["scores"][choice]):
                return decision("budget_" + name)
        return decision("qualified", choice)
    except (KeyError, AttributeError, TypeError, ValueError, OverflowError, RecursionError):
        return decision("invalid_policy")
