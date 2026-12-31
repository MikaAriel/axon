"""Compare two warm routes in a complete metal.py run, pairing by process round."""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from statistics import median

import metal_verify as core


def paired(pairs, metric):
    ratios = [a["warm_ns"][metric] / b["warm_ns"][metric] for a, b in pairs]
    wins = sum(r > 1 for r in ratios)
    losses = sum(r < 1 for r in ratios)
    interval = None
    if len(ratios) >= 10:
        # Resample whole rounds. Using the same indices preserves pairing across metrics too.
        rng = random.Random(8711)
        boot = sorted(median(rng.choices(ratios, k=len(ratios))) for _ in range(10000))
        interval = [boot[249], boot[9749]]
    return dict(
        base_us=median(a["warm_ns"][metric] for a, _ in pairs) / 1000,
        target_us=median(b["warm_ns"][metric] for _, b in pairs) / 1000,
        speedup=median(ratios),
        ci95=interval,
        wins=wins,
        losses=losses,
        ties=len(ratios) - wins - losses,
    )


def compare(rows, base, target, rounds=10):
    # Verify the entire interleaved run before selecting the requested pair.
    try:
        summary = core.summarize(rows, rounds)
        if base == target or not {base, target} <= summary["medians"].keys():
            raise ValueError("expected two distinct recorded modes")
        first = rows[0]
        selections = Counter()
        policy = None
        for row in rows:
            core.check(type(row["audit_order"]) is bool)
            if row["device"] == "cuda":
                core.check(row["gpu_model"] and core.positive(row["vram_sampled_bytes"]))
            if "aoti" in summary["medians"]:
                core.check(
                    row["aoti_sha256"] == first["aoti_sha256"]
                    and re.fullmatch("[0-9a-f]{64}", row["aoti_sha256"])
                    and core.positive(row["aoti_build_ns"])
                    and row["aoti_build_ns"] == first["aoti_build_ns"]
                )
            if row["mode"] == "fixed-python":
                engine = row["engine"]
                core.check(row["device"] == "cpu" and row["threads"] == 1)
                core.check(type(engine["device"]) is int and engine["device"] == -1)
                core.check(engine["candidate_selected"] is True)
                core.check(type(engine["parity_probes"]) is int and engine["parity_probes"] == 2)
            if row["mode"] == "native-python":
                session = row["session"]
                identity = tuple(session[k] for k in ("key", "cache", "evidence"))
                core.check(all(isinstance(v, str) and v for v in (*identity, session["selected"])))
                core.check(policy is None or policy == identity)
                policy = identity
                selections[session["selected"]] += 1
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("missing or malformed measurement evidence") from exc

    def trials(name):
        return (r for r in rows if r["mode"] == name)

    pairs = list(zip(trials(base), trials(target), strict=True))
    return dict(
        fixture=first["fixture"],
        model_sha256=first["model_sha256"],
        input_sha256=first["input_sha256"],
        device=first["device"],
        gpu_model=first.get("gpu_model"),
        threads=first["threads"],
        samples=first["samples"],
        audit_order=first["audit_order"],
        rounds=rounds,
        base=base,
        target=target,
        native_python_selections=selections,
        p50=paired(pairs, "p50"),
        p99=paired(pairs, "p99"),
    )


def unique_fields(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate JSON field")
    return obj


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--base", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--rounds", type=int, default=10)
    args = p.parse_args()
    try:
        with args.file.open() as src:
            rows = [json.loads(line, object_pairs_hook=unique_fields) for line in src]
        print(json.dumps(compare(rows, args.base, args.target, args.rounds), allow_nan=False))
    except (ValueError, OSError) as exc:
        p.error(str(exc))
