#!/usr/bin/env python3
"""Validate local Session captures and emit only the public fixed-arrival fields."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import struct

from arrivals import check, offsets_hash, window
from verify_arrival_matrix import CASES, HEADER, TIMES, unique, verify


def read_case(root, case, payload, reference):
    device, deadline, burst, load = case
    prefix = root / f"{deadline}-{burst}-{load}"
    raw = json.loads(prefix.with_suffix(".json").read_bytes(), object_pairs_hook=unique)
    e = raw["explain"]
    split = device != "cpu"
    n, period = HEADER["samples"], HEADER["period_us"] * 1000
    horizon = ((n - 1) // burst + 1) * period
    bg_period = HEADER["background_period_us"] * 1000 if load == "mixed" else 0
    background = horizon // bg_period if bg_period else 0
    check(e["machine"]["cuda"] is split and e["qualified"] is raw["qualified"]
          and e["mode"] == "strict" and not e["hard_rt"] and not e["wcet_proven"]
          and e["concurrency"] == HEADER["concurrency"] and e["cache"] == "disabled"
          and e["period_ns"] == period and e["deadline_ns"] == deadline * 1000
          and e["background_period_ns"] == bg_period and e["repeats"] == 2
          and e["min_background_per_second"] == (HEADER["min_background_per_second"] if background else 0)
          and e["schedule"] == "fixed-v1" and e["burst"] == burst, "wrong workload")
    check(e["foreground_offsets_sha256"] == offsets_hash(i // burst * period for i in range(n))
          and e["background_offsets_sha256"] == offsets_hash(i * bg_period for i in range(background)),
          "wrong trace")
    windows = {}
    row = dict(device=device, deadline_us=deadline, burst=burst, load=load, qualified=e["qualified"],
               selected=e["selected"], windows=windows, confirmation=None)
    for c in e["candidates"]:
        check(c["device"] == (0 if split else -1) and c["name"] not in windows and not c["replay"]
              and len(c["rounds"]) == len(c["checks"]) == 2, "unexpected candidate")
        trials = windows[c["name"]] = []
        for w in c["rounds"] + c["checks"] + ([c["confirmation"]] if c["confirmation"] else []):
            window(w, (n, horizon, background), deadline)
            trials.append([w["misses"], w["background"]["within_window"], w["passed"]])
        if c["name"] == e["selected"]:
            check(c["confirmation"] == e["validation"], "serving window mismatch")
    output = prefix.with_suffix(".f32")
    v = e["validation"]
    if not e["qualified"]:
        check(v is None and not output.exists(), "unexpected delivery")
        return row
    y = struct.unpack("<512f", output.read_bytes())
    check(all(math.isfinite(a) and abs(a-b) <= 2e-5 + 1e-4*abs(b) for a, b in zip(y, reference))
          and math.isclose(sum(y), raw["checksum"], abs_tol=1e-6), "output mismatch")
    engine = e["engine"]
    check(raw["async"] and raw["queued"] and not raw["synthetic"]
          and engine["payload_sha256"] == payload and engine["device"] == (0 if split else -1)
          and engine["contract"]["background"] is bool(background), "wrong serving engine")
    r = row["confirmation"] = {k: v[k] for k in TIMES}
    r.update({k: raw[k] for k in ("rss_kib", "prepare_ns", "request_ns", "deadline_miss", "worker_late")})
    r.update(background_within_window=v["background"]["within_window"],
             max_abs_error=max(abs(a-b) for a, b in zip(y, reference)),
             sms=None, chunk_bytes=0, chunks_per_wait=1, device_peak_bytes=0, pinned_peak_bytes=0)
    if split:
        backend = engine["backend"]
        context = backend["context"]
        gpu = context["cuda"]
        check(backend["kind"] == "cuda_lanes" and bool(backend["bulk_plan"]) is bool(background)
              and engine["parity_probes"] >= 2 and gpu["green"] and not gpu["poisoned"]
              and not gpu["deadline_guarantee"] and gpu["total_sms"] == e["machine"]["sms"]
              and f"sm{gpu['major']}{gpu['minor']}" == device, "unverified CUDA path")
        r["sms"] = [gpu[k] for k in ("requested_latency_sms", "latency_sms", "bulk_sms", "total_sms")]
        r.update({k: gpu[k] for k in ("chunk_bytes", "chunks_per_wait")})
        r.update({k: context[k] for k in ("device_peak_bytes", "pinned_peak_bytes")})
    return row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("fixture", "cpu", "sm86", "sm120"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    model = (args.fixture / "model.axir").read_bytes()
    check(sha256(model).hexdigest() == HEADER["model_sha256"], "model changed")
    x = (args.fixture / "input0").read_bytes()
    ref = (args.fixture / "reference0").read_bytes()
    check(sha256(x).hexdigest() == HEADER["input_sha256"] and
          sha256(ref).hexdigest() == HEADER["reference_sha256"], "fixture changed")
    reference = struct.unpack("<512f", ref)
    payload = sha256(model[64:]).hexdigest()
    report = dict(HEADER, runs=[read_case(getattr(args, c[0]), c, payload, reference) for c in sorted(CASES)])
    verify(report)
    print(json.dumps(HEADER)[:-1] + ', "runs": [')
    print(",\n".join(json.dumps(r, allow_nan=False, separators=(",", ":")) for r in report["runs"]))
    print("]}")


if __name__ == "__main__":
    main()
