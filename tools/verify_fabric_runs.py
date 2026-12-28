"""Verify archived benchmark_fabric.py captures offline and emit CSV.

    python3 -B tools/verify_fabric_runs.py DIR [--reference]
    python3 -B tools/verify_fabric_runs.py DIR --calibration [--reference]
    python3 -B tools/verify_fabric_runs.py DIR --staged

Products pool 24 matched trials per session. The selected arms are listed in
session order. Latencies are nearest ranks. Throughput is completed operations
divided by summed wall time including ACK and merge, excluding preparation.
Compute, reply and ACK use the longest individual part in each operation.
Concurrent intervals can overlap. GDR bytes are a subset of H2D. An lt label
records the requested arm and cannot identify a vendor algorithm.

Calibration reports each shard's training winner and its separate local holdout.
The default checks cross-record checksum consistency. --reference additionally
regenerates weights and held response checksums with NumPy. The collector alone
sees actual reply bytes. Stage mode always regenerates the deterministic payload.
Staged Gbit/s counts one delivered payload across both stdio legs including
validation, with setup excluded. All byte counts are logical payloads.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path
import random
import sys
import zlib

SESSIONS = (1, 2, 3)
NODES = ("xeon", "spark")
SHAPES = ((65536, 16, 1), (2048, 1024, 64))
SIZES = (4096, 65536, 262144, 4194304)
TRAFFIC = ("h2d", "d2h", "local", "gdr", "mapped")
PLAN = "name setup_ns kernel upload physical device"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def fields(obj, names, other=""):
    require(type(obj) is dict and obj.keys() == set(names.split()), "invalid fields for " + names)
    for key in obj.keys() - set(other.split()):
        require(type(obj[key]) is int and 0 <= obj[key] < 2**64, "invalid " + key)


def times(values, count):
    require(type(values) is list and len(values) == count and
            all(type(x) is int and 0 < x < 2**63 for x in values), "invalid timing series")


def rank(values, p):
    return sorted(values)[(len(values) * p + 99) // 100 - 1]


def latencies(values, prefix=""):
    return {prefix + name + "_ns": value for name, value in
            (("p50", rank(values, 50)), ("p99", rank(values, 99)), ("max", max(values)))}


def rate(count, elapsed):
    return format(count * 1e9 / elapsed, ".9g")


def wall_summary(group):
    wall = [r["wall_ns"] for r in group]
    return dict(sessions=len(SESSIONS), n=len(wall), **latencies(wall), wall_total_ns=sum(wall),
                serial_per_s=rate(len(wall), sum(wall)))


def checksum(data):
    value = 14695981039346656037
    for byte in data:
        value = ((value ^ byte) * 1099511628211) & 0xffffffffffffffff
    return value


def reference_checksums(shape, seed):
    try:
        import numpy as np
    except ImportError as exc:
        raise ValueError("--reference requires NumPy") from exc
    m, k, n = shape
    rng = np.random.default_rng(seed)
    weights = rng.integers(-3, 4, (m, k), dtype=np.int16).astype("<f4")
    inputs = [rng.integers(-2, 3, (k, n), dtype=np.int16).astype("<f4") for _ in range(4)]
    # Training uses input 0 and the local holdout uses input 1. Only the two
    # alternating end-to-end holdout inputs have recorded result checksums.
    values = [weights] + [(weights.astype("f8") @ x.astype("f8")).astype("<f4") for x in inputs[2:]]
    return {(index, first, rows): checksum(a[first:first+rows].tobytes())
            for index, a in enumerate(values)
            for first, rows in ((0, m), (0, m//2), (m//2, m//2))}


def endpoints(data, session, staged):
    contents = "trials" if staged else "shape seed profiles samples verified"
    fields(data, "schema session transport endpoints " + contents,
           "schema transport endpoints " + contents)
    schema = "axon.fabric.stage.1" if staged else "axon.fabric.product.1"
    require(data["schema"] == schema and data["session"] == session and
            data["transport"] == "trusted_stdio_two_legs", "wrong session, transport or schema")
    peers = data["endpoints"]
    require(type(peers) is list and len(peers) == 2, "expected two endpoints")
    for peer in peers:
        fields(peer, "gpu mapped engine_ns startup_ns rss_kib")
        require(peer["gpu"] == 1 and peer["mapped"] in (0, 1) and peer["rss_kib"] and
                0 < peer["engine_ns"] <= peer["startup_ns"], "invalid endpoint")


def stage(data, session):
    endpoints(data, session, True)
    trials = data["trials"]
    require(type(trials) is list and len(trials) == 4 * (3 * 40 + 12), "incomplete staged capture")
    rng = random.Random(873 + session)
    seq = 0
    for size in SIZES:
        devices = [0, 1]
        rng.shuffle(devices)
        seed = rng.randrange(10000)
        expected = checksum((seed + 17*i + i//127) & 255 for i in range(size))
        for device in devices:
            setup = trials[seq]["setup_ns"]
            for i in range(12 if size == 4194304 else 40):
                sources = list(NODES)
                rng.shuffle(sources)
                for order, source in enumerate(sources):
                    r = trials[seq]
                    seq += 1
                    fields(r, "seq source device size setup_ns wall_ns first_leg_ns read_ns store_ns "
                           "version d2h h2d validation_d2h checksum order", "source setup_ns")
                    times(r["setup_ns"], 2)
                    require((r["seq"], r["source"], r["order"], r["device"], r["size"]) ==
                            (seq, source, order, device, size), f"staged order at {seq}")
                    require(r["setup_ns"] == setup and r["version"] == i+2 and
                            r["checksum"] == expected, f"staged identity at {seq}")
                    require(r["d2h"] == r["h2d"] == r["validation_d2h"] == device * size,
                            f"staged bytes at {seq}")
                    require(0 < r["read_ns"] <= r["first_leg_ns"] and
                            0 < r["store_ns"] <= r["wall_ns"] - r["first_leg_ns"],
                            f"staged timing at {seq}")
    return trials


def score(candidate):
    samples = candidate["train"]
    return 0.8 * rank(samples, 50) + 0.2 * rank(samples, 99) + candidate["setup_ns"] / 1000


def check_plan(arm, rows, k, n, gpu, train):
    fields(arm, PLAN + (" train" if train else ""), "name kernel train")
    require(arm["setup_ns"] > 0 and type(arm["kernel"]) is str and arm["kernel"] and
            (arm["kernel"] == "none") == bool(gpu), "invalid plan or kernel")
    if train:
        times(arm["train"], 24)
    name = arm["name"]
    w, x, y = rows*k*4, k*n*4, rows*n*4
    # A CPU lane duplicates X and has a disjoint slice of W and Y. The GDR
    # input allocation includes alignment slack and one full GPU page.
    copies = 1 if gpu else int(name[-1])
    device = 0
    if gpu:
        device = w + (4 << 20)
        if name != "mapped":
            device += y + (131071 if name == "gdr" else x)
    require(arm["upload"] == gpu*w and arm["device"] == device and
            arm["physical"] == w + copies*x + y + device, "wrong plan payload")


def check_profiles(data, rng, checksums):
    m, k, n = data["shape"]
    records = data["profiles"]
    require(type(records) is list and len(records) == 8, "incomplete profiles")
    selected, loads = {}, {}
    for index, profile in enumerate(records):
        fields(profile, "node gpu slot rows first load calibration unavailable chosen setup local_hold",
               "node load calibration unavailable chosen setup local_hold")
        half, peer, gpu = index // 4, index // 2 % 2, index % 2
        node, slot, rows = NODES[peer], half*2 + gpu, m//(1+half)
        first = peer * rows * half
        require((profile["node"], profile["slot"], profile["gpu"], profile["first"], profile["rows"])
                == (node, slot, gpu, first, rows), "wrong shard or slot")
        load = profile["load"]
        fields(load, "wall_ns publish_ns weight_bytes version checksum")
        require(0 < load["publish_ns"] <= load["wall_ns"] and load["version"] == 1 and
                load["weight_bytes"] == rows*k*4 and loads.setdefault((half, node), load) == load,
                "inconsistent load")
        require(checksums.setdefault((0, first, rows), load["checksum"]) == load["checksum"],
                "weight checksum mismatch")
        if gpu:
            arms = ["dma"] + (["mapped"] if data["endpoints"][peer]["mapped"] else [])
            arms.append("lt" if n > 1 else "gdr")
        else:
            arms = ["cpu1", "cpu2", "cpu4"] + ([] if peer else ["blas1", "blas2", "blas4"])
        rng.shuffle(arms)
        unavailable, measured = profile["unavailable"], profile["calibration"]
        require(type(unavailable) is list and type(measured) is list and measured and
                unavailable == [a for a in arms if a in unavailable and a in ("mapped", "gdr")] and
                [a["name"] for a in measured] == [a for a in arms if a not in unavailable],
                "missing, duplicate or reordered calibration arms")
        for arm in measured:
            check_plan(arm, rows, k, n, gpu, True)
        best = min(measured, key=score)
        setup = profile["setup"]
        require(best["name"] == profile["chosen"] == setup["name"], "winner differs from training argmin")
        check_plan(setup, rows, k, n, gpu, False)
        require(all(setup[f] == best[f] for f in ("kernel", "upload", "physical", "device")),
                "reprepared plan changed")
        times(profile["local_hold"], 48)
        selected[node, slot] = profile
    return selected


def product(data, case, session, reference):
    endpoints(data, session, False)
    shape, seed = SHAPES[case], 1700 + session*31 + case
    m, k, n = shape
    require(data["verified"] is True and type(data["seed"]) is int and data["seed"] == seed and
            data["shape"] == list(shape) and all(type(x) is int for x in data["shape"]),
            "wrong shape, seed or verification flag")
    rng = random.Random(873 + session)
    checksums = reference_checksums(shape, seed) if reference else {}
    profiles = check_profiles(data, rng, checksums)
    samples = data["samples"]
    require(type(samples) is list and len(samples) == 24*6, "incomplete matched samples")
    sequence = dict.fromkeys(NODES, 1)  # each worker accepted one warmup request
    for i in range(24):
        arms = [(target, gpu) for gpu in (0, 1) for target in (*NODES, "both")]
        rng.shuffle(arms)
        for order, (target, gpu) in enumerate(arms):
            row = samples[6*i + order]
            fields(row, "sample order target gpu slot wall_ns merge_ns parts", "target parts")
            slot = gpu + 2*(target == "both")
            require((row["sample"], row["order"], row["target"], row["gpu"], row["slot"]) ==
                    (i, order, target, gpu, slot), "wrong matched sample, target or slot")
            peers = NODES if target == "both" else (target,)
            require(type(row["parts"]) is list and len(row["parts"]) == len(peers), "missing part")
            for node, part in zip(peers, row["parts"]):
                fields(part, "compute_ns response_bytes h2d d2h local gdr mapped checksum id "
                       "request_bytes reply_ns ack_ns")
                sequence[node] += 1
                require(part["id"] == sequence[node], "unexpected request ID")
                require(0 < part["compute_ns"] <= part["reply_ns"] and part["ack_ns"] > 0 and
                        0 < row["merge_ns"] <= row["wall_ns"] - part["reply_ns"] - part["ack_ns"],
                        "impossible product timing")
                profile = profiles[node, slot]
                name = profile["chosen"]
                x, y = k*n*4, profile["rows"]*n*4
                dma = gpu and name != "mapped"
                expected = (x*dma, y*dma, (x+y)*gpu, x*(name == "gdr"), (x+y)*(name == "mapped"))
                require(part["request_bytes"] == x and part["response_bytes"] == y and
                        tuple(part[t] for t in TRAFFIC) == expected, "wrong part transfer")
                key = (1 + i%2, profile["first"], profile["rows"])
                require(checksums.setdefault(key, part["checksum"]) == part["checksum"],
                        "held response checksum mismatch")
    return profiles, samples


def calibration_row(shape, session, profile):
    best = min(profile["calibration"], key=score)
    local = profile["local_hold"]
    setup = profile["setup"]
    return dict(shape=shape, session=session, node=profile["node"], gpu=profile["gpu"],
                first=profile["first"], rows=profile["rows"], chosen=best["name"],
                unavailable="|".join(profile["unavailable"]),
                candidate_scores_ns="|".join(f"{a['name']}={score(a):.3f}" for a in profile["calibration"]),
                train_n=len(best["train"]), **latencies(best["train"], "train_"),
                train_setup_ns=best["setup_ns"], train_score_ns=format(score(best), ".3f"),
                holdout_n=len(local), **latencies(local, "holdout_"),
                holdout_per_s=rate(len(local), sum(local)), setup_ns=setup["setup_ns"],
                upload_bytes=setup["upload"], physical_bytes=setup["physical"],
                device_bytes=setup["device"], weight_bytes=profile["load"]["weight_bytes"],
                load_ns=profile["load"]["wall_ns"], publish_ns=profile["load"]["publish_ns"])


def product_row(key, group, arms):
    shape, target, gpu = key
    parts = [p for r in group for p in r["parts"]]
    def longest(field):
        return [max(p[field] for p in r["parts"]) for r in group]
    return dict(shape=shape, target=target, gpu=gpu, **wall_summary(group),
                xeon_arms="|".join(arms["xeon"]), spark_arms="|".join(arms["spark"]),
                **latencies(longest("compute_ns"), "compute_"),
                **latencies([r["merge_ns"] for r in group], "merge_"),
                reply_p50_ns=rank(longest("reply_ns"), 50), ack_p50_ns=rank(longest("ack_ns"), 50),
                request_bytes_per_call=sum(p["request_bytes"] for p in group[0]["parts"]),
                response_bytes_per_call=sum(p["response_bytes"] for p in group[0]["parts"]),
                **{t + "_total_bytes": sum(p[t] for p in parts) for t in TRAFFIC})


def stage_row(key, group):
    size, source, device = key
    stats = wall_summary(group)
    return dict(size=size, source=source, destination=NODES[1-NODES.index(source)],
                path="device_via_host" if device else "host", **stats,
                delivered_gbps=format(size * 8 * len(group) / stats["wall_total_ns"], ".9g"),
                **latencies([r["first_leg_ns"] for r in group], "first_leg_"),
                **latencies([r["wall_ns"] - r["first_leg_ns"] for r in group], "second_leg_"),
                read_p50_ns=rank([r["read_ns"] for r in group], 50),
                store_p50_ns=rank([r["store_ns"] for r in group], 50),
                two_leg_bytes_per_call=2*size, d2h_per_call=device*size,
                h2d_per_call=device*size, validation_d2h_per_call=device*size)


def verify(directory, staged=False, calibration=False, reference=False):
    folder = directory / ("staged" if staged else "product")
    captures = [(case, session, f"{'stage' if staged else case}-{session}.json.gz")
                for case in range(1 if staged else len(SHAPES)) for session in SESSIONS]
    expected = {name for _, _, name in captures}
    actual = {p.name for p in folder.glob("*.json.gz")}
    require(expected == actual, "missing or unexpected capture: " + ", ".join(sorted(expected ^ actual)))
    seen, groups, choices, calibration_rows = set(), {}, {}, []
    for case, session, name in captures:
        try:
            with gzip.open(folder / name, "rb") as source:
                raw = source.read((1 << 20) + 1)
            require(len(raw) <= 1 << 20, "oversized capture")
            data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
            if staged:
                samples = stage(data, session)
                for r in samples:
                    groups.setdefault((r["size"], r["source"], r["device"]), []).append(r)
            else:
                profiles, samples = product(data, case, session, reference)
                shape = "x".join(map(str, SHAPES[case]))
                for profile in profiles.values():
                    calibration_rows.append(calibration_row(shape, session, profile))
                for r in samples:
                    key = (shape, r["target"], r["gpu"])
                    groups.setdefault(key, []).append(r)
                    if r["sample"] == 0:
                        arms = choices.setdefault(key, {node: [] for node in NODES})
                        for node in NODES:
                            if r["target"] in (node, "both"):
                                arms[node].append(profiles[node, r["slot"]]["chosen"])
            signature = tuple(sorted(r["wall_ns"] for r in samples))
            require(signature not in seen, "duplicate wall timing set")
            seen.add(signature)
        except (OSError, EOFError, zlib.error, ValueError, KeyError, TypeError, IndexError, RecursionError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
    if staged:
        return [stage_row(k, groups[k]) for k in sorted(groups)]
    if calibration:
        return calibration_rows
    return [product_row(k, rows, choices[k]) for k, rows in groups.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--staged", action="store_true", help="verify staged capture sessions")
    mode.add_argument("--calibration", action="store_true", help="show local training and holdout")
    parser.add_argument("--reference", action="store_true", help="regenerate product checksums with NumPy")
    args = parser.parse_args()
    if args.staged and args.reference:
        parser.error("--staged already checks the reference payload")
    try:
        rows = verify(args.directory, args.staged, args.calibration, args.reference)
    except ValueError as exc:
        parser.error(str(exc))
    output = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    output.writeheader()
    output.writerows(rows)


if __name__ == "__main__":
    main()
