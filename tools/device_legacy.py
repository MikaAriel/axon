"""Reconstruct the historical Pi Zero W report. Never load a legacy policy as settings."""

import csv
import hashlib
import io
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import median

# This importer is intentionally specific to the two original archives. Check
# their exact identities before opening nested ZIPs or interpreting any logs.
_SOURCES = {
    "results": "7fa2297f23ed2fbf5872a6b59d4860895292b617e17388091af73fee24eb35a0",
    "profiles": "64eeb33b4b3151a974df34258c0454adec9ae717ea7d0f009442ceafad94161d",
}


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _source(directory, pattern, role):
    files = list(Path(directory).glob(pattern))
    _require(len(files) == 1 and files[0].is_file(), f"expected one {role} archive")
    try:
        with files[0].open("rb") as file:
            data = file.read(1 << 20)
    except OSError as error:
        raise ValueError(f"cannot read {role} archive") from error
    _require(_digest(data) == _SOURCES[role], f"unexpected {role} archive digest")
    return zipfile.ZipFile(io.BytesIO(data))


def _rows(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"))))


def _checksum(data):
    result = 14695981039346656037
    for byte in data:
        result = ((result ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return result


def _caches(first, profiles):
    names = [name for name in first.namelist() if name.endswith(".profile")]
    primary = {name for name in profiles.namelist() if name.endswith(".profile")}
    _require(len(names) == 89 and len(primary) == 14 and primary.issubset(names), "cache coverage")
    comparisons = hits = numeric = thread_profiles = 0
    for name in names:
        raw = first.read(name)
        lines = raw.splitlines(keepends=True)
        _require(lines[0].startswith(b"AXON/6 ") and
                 name.endswith(f"/axon-{_checksum(lines[0])}.profile") and
                 int(lines[-1]) == _checksum(b"".join(lines[:-1])), "cache identity or checksum")
        comparisons += int(lines[3].split()[5]) == 20
        case = Path(name).parent.name
        if name in primary:
            _require(raw == profiles.read(name), "profile copy differs")
            thread_profiles += b"--thread" in profiles.read(f"profile/args/{case}.args").split()
            log = f"profile/logs/{case}-calibrate.txt"
            for run in range(1, 4):
                text = first.read(f"profile/logs/{case}-replay{run}.txt").decode()
                _require("cache=hit " in text and "calibration_incomplete=0" in text, "replay miss")
                hits += 1
                for line in text.splitlines():
                    if line.startswith("numeric="):
                        item = json.loads(line[8:])
                        _require(item["kernel_comparison"] == "single_kernel" and
                                 item["kernel_cache"] == "disabled", "unexpected numeric comparison")
                        numeric += 1
        else:
            log = f"profile/extra/{case}.txt"
        text = first.read(log).decode()
        _require("arch=arm model=ARMv6" in text and "physical_bytes=447434752 " in text and
                 "allowed_cpus=0 worker_ceiling=1 " in text, "hardware mismatch")
        _require("cache=written " in text and "request_slots=0" in text and
                 "calibration_incomplete=0" in text and re.search(r"fixed_pool_bytes=[1-9]", text),
                 "incomplete pool calibration")
    return dict(primary=len(primary), thread_profiles=thread_profiles,
                repeats=len(names) - len(primary), replay_hits=hits,
                numeric_single_kernel=numeric, request_comparisons=comparisons, request_pools=0)


def _p99(values):
    return sorted(values)[(99 * len(values) - 1) // 100]


def _trials(second):
    trials = defaultdict(list)
    requests = 0
    for run in _rows(second, "logs/e2e-runs.csv"):
        mode = run["case"]
        bits, n, depth, index = (int(run[k]) for k in ("bits", "n", "depth", "round"))
        key = mode, bits, n, depth
        _require(run["exit"] == "0" and index == len(trials[key]) + 1, "failed or missing trial")
        name = f"logs/e2e-{index}-{mode}-{bits}-{n}-{depth}.csv"
        rows = _rows(second, name)
        _require(len(rows) == 120 * depth, "wrong sample count")
        # Each CSV repeats batch_ns on every response in the same batch.
        batches = [int(row["batch_ns"]) for row in rows[::depth]]
        times = []
        for i, row in enumerate(rows):
            ns = int(row["elapsed_ns"])
            _require((row["mode"], int(row["bits"]), int(row["n"]), int(row["depth"])) == key and
                     int(row["sample"]) == i + 1 and 0 < ns <= int(row["batch_ns"]) == batches[i // depth],
                     "request accounting mismatch")
            times.append(ns)
        if mode == "local_pool":
            stats = dict(re.findall(r"(\w+)=(\d+)", second.read(name + ".err").decode()))
            _require(int(stats["pool_hits"]) == 124 * depth and stats["reserved_payload"] == "524288" and
                     stats["managed_failures"] == stats["pool_growths"] == stats["pool_misses"] == "0",
                     "unexpected frame pool usage")
        duration = sum(batches)
        trials[key].append(dict(p99=_p99(times), rate=len(times) * 1e9 / duration,
                                elapsed=times, duration=duration))
        requests += len(times)
    _require(len(trials) == 48 and all(len(runs) == 3 for runs in trials.values()), "trial coverage")
    return trials, requests


def _candidates(trials, policy):
    out = []
    for shape in policy["measured_candidates"]:
        bits, n = shape["precision_bits"], shape["n"]
        local = {(mode, depth): runs for (mode, b, size, depth), runs in trials.items()
                 if mode.startswith("local_") and (b, size) == (bits, n)}
        _require(len(local) == 6 and shape["m"] == shape["k"] == n, "wrong local shape")
        combined = {}
        for tag, runs in local.items():
            times = [v for run in runs for v in run["elapsed"]]
            combined[tag] = dict(p99=_p99(times), rate=len(times) * 1e9 / sum(r["duration"] for r in runs))
        for metric, field, choose in (("p99", "minimum_observed_median_run_p99", min),
                                      ("rate", "maximum_observed_median_run_throughput", max)):
            prior = shape[field]
            tag = prior["mode"], prior["depth"]
            winner = choose(local, key=lambda t: median(run[metric] for run in local[t]))
            _require(tag == winner and round(median(r["p99"] for r in local[tag]) / 1e6, 3) == prior["p99_ms"]
                     and round(median(r["rate"] for r in local[tag]), 1) == prior["rate"], "policy mismatch")
            wins = sum(choose(local, key=lambda t: local[t][i][metric]) == tag for i in range(3))
            aggregate = choose(local, key=lambda t: combined[t][metric])
            out.append(dict(bits=bits, side=n, criterion=metric, mode=tag[0], depth=tag[1], wins=wins,
                            median_run_p99_ms=prior["p99_ms"], median_run_requests_s=prior["rate"],
                            combined_p99_ns=combined[tag]["p99"], combined_requests_s=round(combined[tag]["rate"], 1),
                            same_winner_combined=aggregate == tag))
    return out


def import_pi(directory):
    """Verify both input archives and extract an allowlisted historical summary."""
    with _source(directory, "AXON-ALL-*.zip", "results") as archive, \
            _source(directory, "AXON-PROFILES-*.zip", "profiles") as profiles:
        source = dict(_SOURCES)
        raw = {("stage2" if "STAGE2" in n else "stage1"): archive.read(n)
               for n in archive.namelist() if n.endswith(".zip")}
        source.update({name: _digest(data) for name, data in raw.items()})
        with zipfile.ZipFile(io.BytesIO(raw["stage1"])) as first, \
                zipfile.ZipFile(io.BytesIO(raw["stage2"])) as second:
            policy = second.read("stage2-profile-policy.json")
            _require(policy == profiles.read("stage2-profile-policy.json"), "policy copies differ")
            source["policy"] = _digest(policy)
            cache = _caches(first, profiles)
            trials, requests = _trials(second)
            candidates = _candidates(trials, json.loads(policy))
            numeric = _rows(second, "logs/numeric.csv")
            providers = _rows(second, "logs/provider.csv")
            _require(all(row["path"] == "baseline" for row in numeric + providers), "unknown numeric path")
            _require(all(row["provider"] == "axon" and float(row["max_abs_error"]) <= float(row["tolerance"])
                         for row in providers), "numeric result mismatch")
    summary = dict(requests=requests, conditions=len(trials), runs=sum(map(len, trials.values())),
                   numeric_calls=len(numeric), provider_runs=len(providers),
                   candidates=len(candidates), won_all_rounds=sum(c["wins"] == 3 for c in candidates),
                   changed_with_aggregation=sum(not c["same_winner_combined"] for c in candidates))
    return dict(schema="axon.device-history.v1", target="raspberry-pi-zero-w", status="historical",
                source_sha256=source, hardware=dict(machine="armv6l", cpus=1, physical_bytes=447434752),
                scope="CPU-only baseline. Latency covers submission to receipt with ordered batch waits.",
                limitations=["provider_origin_unverified", "cache_sizes_unknown", "prior_build", "rt_unverified"],
                summary=summary, calibration=cache, observed_candidates=candidates)


def check_pi(doc):
    """Verify the immutable, public projection offline, without the original ZIPs."""
    data = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    _require(_digest(data) == "1362958bb4aa112180ec3b99e464c551616bbf93e99ca2adb08cf168465c39a8",
             "historical record differs from verified Pi archive summary")
