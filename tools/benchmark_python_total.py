#!/usr/bin/env python3
"""Compare the total cost of two equal groups of Python matmul calls per process."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

from benchmark_python import (THREAD_KEYS, fingerprint, get_boot_token, get_environment,
                              inputs, provider_identity)

SCHEMA = "axon.python-total.v1"
VENDORS = ("openblas", "onemkl")
PACKING = {"pack_always": "always", "pack_snapshot": "snapshot"}
RUNTIMES = ("auto", "calibrated", "tuned", *PACKING)
PHASES = ("first", "reused")
COMPONENTS = ("setup_ns", "first_call_ns", "remaining_ns", "teardown_ns")
HELPERS = ("benchmark_python", "_axon_environment", "_axon_policy")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def valid_digest(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def paths(args):
    names = ["numpy", "direct", "bound", "prepared", "auto"]
    if args.batch > 1:
        names.insert(1, "numpy_flat")
    if args.calibrate:
        names.append("calibrated")
    if args.tune_kernels:
        names.append("tuned")
    if args.packing:
        names.extend(PACKING)
    return names + args.providers


def check_options(args):
    require(all(type(v) is int and v > 0 for v in (args.rows, args.k, args.cols, args.batch)),
            "matrix dimensions and batch must be positive")
    require(args.precision in (32, 64) and type(args.vector) is bool and
            (not args.vector or args.cols == 1), "--vector requires --cols 1")
    require(type(args.packing) is bool and (not args.packing or args.cols > 1),
            "--packing requires a shared 2-D right matrix with --cols greater than 1")
    require(args.batch * args.rows * (args.k + args.cols) + args.k * args.cols <= 16_777_216
            and args.k <= 1_000_000, "shape exceeds the allocation or exact FP32 reference limit")
    require(type(args.rounds) is int and 1 <= args.rounds <= 20 and
            type(args.seed) is int and 0 <= args.seed < 2**64, "invalid rounds or seed")
    require(1 <= len(args.counts) <= 16 and args.counts == sorted(set(args.counts)) and
            all(type(n) is int and 1 <= n <= 65536 for n in args.counts),
            "use 1 to 16 distinct increasing call counts between 1 and 65536")
    require(type(args.tune_kernels) is bool, "invalid kernel tuning switch")
    require(type(getattr(args, "same_plan", False)) is bool, "invalid plan reuse switch")
    require(type(args.calibrate) is bool and len(args.providers) == len(set(args.providers))
            and set(args.providers) <= set(VENDORS), "invalid or duplicate providers")


def schedule(args):
    # Each path gets a fresh interpreter. Reverse within each pair of rounds
    # to balance who runs first even when the board heats up during a sweep.
    rng = random.Random(args.seed)
    for round_id in range(1, args.rounds + 1):
        if round_id % 2:
            orders = {n: rng.sample(paths(args), len(paths(args))) for n in args.counts}
        for n in rng.sample(args.counts, len(args.counts)):
            for name in orders[n] if round_id % 2 else reversed(orders[n]):
                yield round_id, n, name


def trial(args):
    import numpy as np
    import axon

    imported = perf_counter_ns()
    conditions = get_environment(axon, np)
    helpers = {key: sha256_file(sys.modules[key].__file__) for key in HELPERS}
    a, b, out, reference = inputs(np, args)
    if args.batch == 1:
        a, out, reference = a[0], out[0], reference[0]
    if args.vector:
        b, out, reference = b[:, 0], out[..., 0], reference[..., 0]
    layout = {key: dict(shape=list(array.shape), strides=list(array.strides),
                        mod64=array.ctypes.data % 64) for key, array in
              (("a", a), ("b", b), ("out", out))}
    row = dict(conditions=conditions, boot_token=get_boot_token(), layout=layout,
               helpers_sha256=helpers, runtime_create_ns=0, runtime_destroy_ns=0)
    name, n = args.path, args.calls
    expected = n * (2 if args.same_plan else 1)
    row["startup_ns"] = imported - args.launch_ns
    packing = PACKING.get(name)
    unbound = name in ("numpy", "numpy_flat", "direct")
    function = axon.matmul if name == "direct" else np.matmul
    method = "direct" if name == "bound" else "prepared"
    provider = name if name in VENDORS else "axon"
    runtime = None
    # Keep NumPy testing imports, input allocation and output first touch outside timing.
    np.testing.assert_array_equal(reference, reference)
    for phase in PHASES:
        held = args.same_plan and phase == "reused"
        release = not args.same_plan or phase == "reused"
        out.fill(np.nan)
        if not held:
            lhs, dest = a, out
        setup = teardown = verify = inspection = 0
        if name in RUNTIMES and runtime is None:
            t0 = perf_counter_ns()
            if name == "tuned":
                runtime = axon.Runtime(calibrate=True, tune_kernels=True)
            elif name == "calibrated":
                runtime = axon.Runtime(calibrate=True)
            else:
                runtime = axon.Runtime()
            row["runtime_create_ns"] = setup = perf_counter_ns() - t0
            row["profile_status"] = runtime.profile_status
        if not held and name == "numpy_flat":
            t0 = perf_counter_ns()
            lhs = a.reshape(-1, args.k)
            dest = out.reshape(-1) if args.vector else out.reshape(-1, args.cols)
            setup = perf_counter_ns() - t0
        elif not held and not unbound:
            if packing:
                t0 = perf_counter_ns()
                plan = runtime.prepare_matmul(a, b, out=out, expected_calls=expected, pack_b=packing)
            elif runtime is not None:
                t0 = perf_counter_ns()
                plan = runtime.prepare_matmul(a, b, out=out, expected_calls=expected)
            else:
                t0 = perf_counter_ns()
                plan = axon.prepare_matmul(a, b, out=out, provider=provider,
                                           method=method, expected_calls=expected)
            setup += perf_counter_ns() - t0

        # Match the loop scaffolding. No Python callback on top of the native call.
        if unbound:
            t0 = perf_counter_ns()
            function(lhs, b, out=dest)
            t1 = perf_counter_ns()
            if n > 1:
                for _ in range(n - 1):
                    function(lhs, b, out=dest)
                t2 = perf_counter_ns()
        else:
            t0 = perf_counter_ns()
            plan.execute()
            t1 = perf_counter_ns()
            if n > 1:
                for _ in range(n - 1):
                    plan.execute()
                t2 = perf_counter_ns()

        if phase == "first":
            row["first_result_ns"] = t1 - args.launch_ns
        if unbound:
            selection = dict(provider="axon" if name == "direct" else "numpy", method="unbound")
            if release and name == "numpy_flat":
                t3 = perf_counter_ns()
                del lhs, dest
                teardown = perf_counter_ns() - t3
        elif held:
            selection = dict(row["first"]["selection"])
            if runtime is not None:
                selection.update(cache="held", reason="same_plan", prepare_ns=0)
        else:
            selection = dict(provider=plan.provider, method=plan.method, kernel=plan.kernel)
            # Diagnostics may contain paths. Only publish opaque binary identities
            # and selected public fields, never the raw diagnostics payload.
            if plan.provider != "axon":
                before = perf_counter_ns()
                selection["identity"] = provider_identity(plan)
                inspection = perf_counter_ns() - before
            if runtime is not None:
                last = runtime.last_selection
                require(all(last[k] == selection[k] for k in ("method", "provider", "kernel")),
                        "runtime selection and actual plan disagree")
                selection.update({key: last[key] for key in ("cache", "reason", "prepare_ns")})
                verify = last.get("provider_verify_ns", 0)
            if name == "tuned" and selection["reason"] == "calibration":
                info = json.loads(plan.diagnostics())
                require(info["provider"] == plan.provider and info["kernel"] == plan.kernel,
                        "tuned plan and diagnostics disagree")
                selection["avx512_candidates"] = info["avx512_candidates"]
                selection["kernel_trials"] = {k: v["reason"] for k, v in info.get("kernel_trials", {}).items()}
            if packing:
                info = json.loads(plan.diagnostics())
                require(info["provider"] == plan.provider and info["kernel"] == plan.kernel,
                        "packed plan and diagnostics disagree")
                selection.update({key: info[key] for key in ("pack_b", "panel_width", "panel_depth",
                                                             "workspace_bytes", "packed_bytes")})
        if not unbound and release:
            # Inspect before the final plan releases an optional vendor library.
            if phase == "reused" and plan.provider != "axon":
                row["active_blas"] = get_environment(axon, np)["blas"]
            t3 = perf_counter_ns()
            del plan
            teardown = perf_counter_ns() - t3
        np.testing.assert_array_equal(out, reference, err_msg=f"{name} {phase}")
        timing = dict(setup_ns=setup, first_call_ns=t1 - t0, remaining_ns=t2 - t1 if n > 1 else 0,
                      teardown_ns=teardown)
        row[phase] = dict(**timing, total_ns=sum(timing.values()), selection=selection, verified=True,
                          provider_verify_ns=verify, provider_inspection_ns=inspection)
    if runtime is not None:
        t0 = perf_counter_ns()
        del runtime
        row["runtime_destroy_ns"] = perf_counter_ns() - t0
    row["lifecycle_ns"] = sum(row[p]["total_ns"] for p in PHASES) + row["runtime_destroy_ns"]
    if "active_blas" not in row:
        row["active_blas"] = get_environment(axon, np)["blas"]
    return row


def summarize(rows, args):
    """Use per-round ratios so unrelated samples cannot be paired by a sort."""
    index = {(r["calls"], r["path"], r["round"]): r for r in rows}
    summary = []
    bases = ["numpy", "direct"]
    if args.batch > 1:
        bases.append("numpy_flat")
    if args.packing:
        bases.append("prepared")
    for n in args.counts:
        for name in paths(args):
            group = [index[n, name, j] for j in range(1, args.rounds + 1)]
            item = dict(calls=n, path=name, lifecycle_ns=median(r["lifecycle_ns"] for r in group))
            if hasattr(args, "same_plan"):
                item.update({key: median(r[key] for r in group)
                             for key in ("startup_ns", "first_result_ns")})
                for base in bases:
                    item["lifecycle_vs_" + base] = median(
                        r["lifecycle_ns"] / index[n, base, r["round"]]["lifecycle_ns"] for r in group)
            for phase in PHASES:
                stats = {key: median(r[phase][key] for r in group) for key in (*COMPONENTS, "total_ns")}
                for base in bases:
                    stats["vs_" + base] = median(
                        r[phase]["total_ns"] / index[n, base, r["round"]][phase]["total_ns"]
                        for r in group)
                item[phase] = stats
            summary.append(item)
    return summary


def collect(args):
    rows = []
    doc = dict(schema=SCHEMA, status="complete", options=vars(args), trials=rows,
               benchmark_sha256=sha256_file(__file__),
               blas_threads_requested=1)
    for round_id, calls, name in schedule(args):
        payload = dict(vars(args), calls=calls, path=name, launch_ns=perf_counter_ns())
        child = subprocess.run([sys.executable, "-B", __file__, "--trial"],
                               input=json.dumps(payload), text=True, stdout=subprocess.PIPE,
                               timeout=90)
        require(child.returncode == 0, f"{name} failed in round {round_id} with {calls} calls")
        row = json.loads(child.stdout)
        for key in ("conditions", "boot_token", "layout", "helpers_sha256"):
            value = row.pop(key)
            require(doc.setdefault(key, value) == value, f"{key} changed during sweep")
        rows.append(dict(row, round=round_id, calls=calls, path=name))
    doc["summary"] = summarize(rows, args)
    doc["fingerprint"] = fingerprint(doc)
    validate_total(doc)
    return doc


def check_phase(name, data, calls, args, held=False):
    require(data["verified"] is True and
            all(type(data[k]) is int and data[k] >= 0 for k in COMPONENTS)
            and data["first_call_ns"] > 0 and (data["remaining_ns"] == 0) == (calls == 1)
            and data["total_ns"] == sum(data[k] for k in COMPONENTS), "invalid timing or output")
    s = data["selection"]
    if hasattr(args, "same_plan"):
        verify = data["provider_verify_ns"]
        inspection = data["provider_inspection_ns"]
        require(type(verify) is int and 0 <= verify <= s.get("prepare_ns", 0)
                and (not verify or s["reason"] in ("profile_cold", "profile_warm"))
                and type(inspection) is int and inspection >= 0
                and (not inspection or (not held and s["provider"] in VENDORS)),
                "invalid provider verification or inspection cost")
    if name in ("direct", "numpy", "numpy_flat"):
        require(s == dict(provider="axon" if name == "direct" else "numpy", method="unbound"),
                "invalid unbound selection")
        if name != "numpy_flat":
            require(data["setup_ns"] == data["teardown_ns"] == 0, "unexpected unbound setup")
        return
    require(s["method"] in ("prepared", "direct") and s["kernel"]
            and s["provider"] in ("axon", *VENDORS), "invalid CPU selection")
    if name in RUNTIMES:
        states = ("disabled",) if name in PACKING or s["method"] == "direct" else ("hit", "miss")
        require(s["cache"] in (("held",) if held else states) and s["reason"]
                and type(s["prepare_ns"]) is int and 0 <= s["prepare_ns"] <= data["setup_ns"],
                "invalid runtime diagnostics")
        if name == "tuned" and s["reason"] == "calibration":
            trials = s["kernel_trials"]
            status = s["avx512_candidates"]
            require(status in ("available", "not_requested", "not_built", "unsupported", "ineligible")
                    and isinstance(trials, dict) and all(isinstance(v, str) and v for v in trials.values())
                    and (status == "available") == ("avx512_4_fma" in trials),
                    "invalid kernel trial diagnostics")
        if name in PACKING:
            width, depth = s["panel_width"], s["panel_depth"]
            snapshot = PACKING[name] == "snapshot"
            required = args.k * (args.cols if snapshot else width) * (args.precision // 8)
            require(s["provider"] == "axon" and s["method"] == "prepared" and
                    s["kernel"] == ("packed_b_snapshot" if snapshot else "packed_b")
                    and s["reason"] == ("same_plan" if held else name) and s["pack_b"] == PACKING[name]
                    and type(width) is int and 0 < width <= args.cols
                    and type(depth) is int and 0 < depth <= args.k
                    and s["workspace_bytes"] >= s["packed_bytes"] == required,
                    "invalid packed B diagnostics")
    else:
        require(s["method"] == ("direct" if name == "bound" else "prepared") and
                s["provider"] == (name if name in VENDORS else "axon"), "explicit selection ignored")
    if s["provider"] != "axon":
        identity = s["identity"]
        require(s["method"] == "prepared" and identity["provider"] == s["provider"] and
                all(valid_digest(identity[k]) for k in ("path_sha256", "library_sha256")),
                "vendor identity missing")


def validate_total(doc):
    try:
        require(doc["schema"] == SCHEMA and doc["status"] == "complete" and
                doc["fingerprint"] == fingerprint(doc), "invalid or incomplete record")
        args = argparse.Namespace(**doc["options"])
        args.packing = getattr(args, "packing", False)  # Also accept earlier non-packing records.
        args.tune_kernels = getattr(args, "tune_kernels", False)
        check_options(args)
        prefix = [args.batch] if args.batch > 1 else []
        suffix = [] if args.vector else [args.cols]
        for name, shape in (("a", prefix + [args.rows, args.k]), ("b", [args.k] + suffix),
                            ("out", prefix + [args.rows] + suffix)):
            stride, strides = args.precision // 8, []
            for size in reversed(shape):
                strides.insert(0, stride)
                stride *= size
            require(doc["layout"][name] == dict(shape=shape, strides=strides, mod64=0),
                    "unexpected array layout")
        env = doc["conditions"]
        require(valid_digest(doc["benchmark_sha256"]) and valid_digest(env["extension_sha256"]) and
                all(valid_digest(doc["helpers_sha256"][k]) for k in HELPERS) and
                (doc["boot_token"] is None or valid_digest(doc["boot_token"])) and
                env["math_build_id"] and env["runtime_build_id"] and env["numpy"] and
                type(env["blas_inspected"]) is bool and
                env["allowed_cpus"] and (args.cpu is None or env["allowed_cpus"] == [args.cpu])
                and doc["blas_threads_requested"] == 1, "missing or inconsistent conditions")
        rows = doc["trials"]
        for row, key in zip(rows, schedule(args), strict=True):
            require((row["round"], row["calls"], row["path"]) == key, "invalid pairing or order")
            name = row["path"]
            same = getattr(args, "same_plan", False)
            for phase in PHASES:
                check_phase(name, row[phase], row["calls"], args, same and phase == "reused")
            first, reused = row["first"], row["reused"]
            if hasattr(args, "same_plan"):
                require(type(row["startup_ns"]) is int and row["startup_ns"] > 0
                        and type(row["first_result_ns"]) is int and row["first_result_ns"] >=
                        row["startup_ns"] + first["setup_ns"] + first["first_call_ns"],
                        "invalid process startup or first result timing")
            if same:
                expected = dict(first["selection"])
                if name in RUNTIMES:
                    expected.update(cache="held", reason="same_plan", prepare_ns=0)
                require(first["teardown_ns"] == reused["setup_ns"] == 0
                        and reused["selection"] == expected, "same-plan lifetime mismatch")
            create, destroy = row["runtime_create_ns"], row["runtime_destroy_ns"]
            if name in RUNTIMES:
                require(row["profile_status"] and row["first"]["selection"]["cache"] != "hit",
                        "invalid first runtime request")
            require(0 <= create <= row["first"]["setup_ns"] and destroy >= 0 and
                    (name in RUNTIMES or create == destroy == 0) and
                    row["lifecycle_ns"] == sum(row[p]["total_ns"] for p in PHASES) + destroy,
                    "invalid runtime accounting")
            require(all(b["num_threads"] == 1 for b in env["blas"] + row["active_blas"]),
                    "observed BLAS thread count differs from requested count")
        require(doc["summary"] == summarize(rows, args), "incorrect summary")
        return len(rows)
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError("malformed total-cost benchmark") from exc


def tuning_costs(doc, calls, *, tune_kernels=False):
    """Estimate incremental cold costs only at an observed call count and layout."""
    validate_total(doc)
    options = doc["options"]
    path = "tuned" if tune_kernels else "calibrated"
    require(type(calls) is int and calls in options["counts"] and calls > 1
            and options["rounds"] >= 3 and not options["quick"] and doc["boot_token"]
            and options.get("tune_kernels" if tune_kernels else "calibrate"),
            "need a non-quick calibration with three rounds, boot identity and an observed count > 1")
    held = options.get("same_plan", False)
    expected = calls * (2 if held else 1)
    rows = {(r["round"], r["path"]): r for r in doc["trials"] if r["calls"] == calls}
    baseline, candidate, fixed = [], [], []
    for repeat in range(1, options["rounds"] + 1):
        a, b = rows[repeat, "auto"], rows[repeat, path]
        require(a["first"]["selection"]["reason"] == "unmeasured"
                and b["first"]["selection"]["reason"] == "calibration",
                "need untuned and calibrated cold calls without a profile override")
        # Use the first binding only. With --same-plan it owns both groups.
        # Round against initiating a speculative search. Include the first call's
        # excess and release, without adding the measured setup twice.
        def components(row, round_up):
            first = row["first"]
            elapsed = first["total_ns"] + row["runtime_destroy_ns"]
            repeated = first["remaining_ns"]
            if held:
                elapsed += row["reused"]["total_ns"]
                repeated += row["reused"]["first_call_ns"] + row["reused"]["remaining_ns"]
            steady = (repeated + (expected - 2 if round_up else 0)) // (expected - 1)
            return steady, elapsed - expected * steady
        base, base_fixed = components(a, False)
        tuned, tuned_fixed = components(b, True)
        baseline.append(base)
        candidate.append(tuned)
        fixed.append(max(0, tuned_fixed - base_fixed))
    estimates = dict(baseline_ns=int(median(baseline)), candidate_ns=int(median(candidate)),
                     fixed_ns=int(median(fixed)))
    require(min(estimates["baseline_ns"], estimates["candidate_ns"]) > 0, "unmeasurable call time")
    scope = dict(benchmark_fingerprint=doc["fingerprint"], policy_sha256=doc["helpers_sha256"]["_axon_policy"],
                 boot_token=doc["boot_token"], conditions=doc["conditions"], layout=doc["layout"],
                 precision=options["precision"], calls=expected, tune_kernels=tune_kernels)
    result = dict(costs=estimates, scope=scope)
    result["fingerprint"] = fingerprint(result)
    return result


def main():
    for key in THREAD_KEYS:
        os.environ[key] = "1"
    if sys.argv[1:] == ["--trial"]:
        args = argparse.Namespace(**json.load(sys.stdin))
        check_options(args)
        require(args.path in paths(args) and args.calls in args.counts, "invalid trial")
        try:
            print(json.dumps(trial(args), allow_nan=False))
        except (ImportError, ValueError, RuntimeError, OSError) as exc:
            sys.exit(f"{args.path} trial failed: {exc}")
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--cols", type=int, default=1)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--vector", action="store_true", help="pass a rank-one right operand")
    parser.add_argument("--precision", type=int, choices=(32, 64), default=32)
    parser.add_argument("--counts", type=int, nargs="+")
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--providers", nargs="+", choices=VENDORS, default=[])
    parser.add_argument("--calibrate", action="store_true", help="also time Runtime(calibrate=True)")
    parser.add_argument("--tune-kernels", action="store_true",
                        help="also time Runtime(calibrate=True, tune_kernels=True)")
    parser.add_argument("--packing", action="store_true", help="also time live and snapshot B packing")
    parser.add_argument("--same-plan", action="store_true",
                        help="bind once for two groups and release after the second")
    parser.add_argument("--tuning-costs", type=Path, metavar="FILE",
                        help="export a local cost estimate at one --counts value from a validated sweep")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--check", type=Path, metavar="FILE")
    args = parser.parse_args()
    try:
        if args.tuning_costs:
            require(not args.check and args.counts and len(args.counts) == 1, "choose exactly one --counts value")
            estimate = tuning_costs(json.loads(args.tuning_costs.read_text()), args.counts[0],
                                    tune_kernels=args.tune_kernels)
            print(json.dumps(estimate, allow_nan=False))
            return
        if args.check:
            print(f"validated {validate_total(json.loads(args.check.read_text()))} trials")
            return
        emit_json = args.json
        del args.check, args.json, args.tuning_costs
        if args.rounds is None:
            args.rounds = 1 if args.quick else 5
        if args.counts is None:
            args.counts = [1, 24 if args.calibrate or args.tune_kernels else 8] if args.quick else [1, 4, 16, 64, 256]
        check_options(args)
        if args.cpu is not None:
            require(args.cpu in os.sched_getaffinity(0), "CPU is outside current affinity")
            os.sched_setaffinity(0, {args.cpu})
        doc = collect(args)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    if emit_json:
        print(json.dumps(doc, allow_nan=False))
        return
    print(f"FP{args.precision} batch={args.batch} M={args.rows} K={args.k} N={args.cols} "
          f"rounds={args.rounds} same_plan={args.same_plan}   median ns per group, ratios below 1 are faster than NumPy")
    print("calls path            first     /np     reused     /np    lifecycle     /np")
    for item in doc["summary"]:
        print(f"{item['calls']:5} {item['path']:13} {item['first']['total_ns']:9.0f} "
              f"{item['first']['vs_numpy']:7.2f} {item['reused']['total_ns']:10.0f} "
              f"{item['reused']['vs_numpy']:7.2f} {item['lifecycle_ns']:12.0f} "
              f"{item['lifecycle_vs_numpy']:7.2f}")


if __name__ == "__main__":
    main()
