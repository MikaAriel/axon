#!/usr/bin/env python3
"""Compare resident GPU plans, validate their outputs and replay exact measured policy gates."""
import argparse
from contextlib import ExitStack
import gzip
from itertools import chain
import json
import random
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns as clock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import _axon_gpu as policy

SHAPES = [("masked_pool", 8, 2945, 32), ("masked_pool", 8, 1024, 64),
          ("masked_pool", 32, 512, 32), ("transpose", 128, 128, 128),
          ("transpose", 1024, 1024, 1024), ("transpose", 1001, 2051, 1001),
          ("gemm", 128, 128, 128), ("gemm", 256, 256, 256), ("gemm", 512, 512, 512),
          ("gemm", 1024, 1024, 1024), ("gemv", 1024, 1024, 1)]


def inputs(op, bits, m, k, n, rng):
    import numpy as np
    dtype = np.float32 if bits == 32 else np.float64
    def matrix(rows, cols):
        return rng.integers(-3, 4, size=(rows, cols), dtype=np.int8).astype(dtype)
    a = matrix(m, k)
    if op == "transpose":
        return [a], a.T
    if op == "masked_pool":
        mask = (rng.random(a.shape) > .2).astype(dtype)
        mask[0] = 0
        mask[1] = 0
        mask[1, -1] = 1
        values = matrix(m * k, n)
        values[mask.ravel() == 0] = np.nan
        a[mask == 0] = np.nan
        weights = np.exp(np.where(mask, a, -np.inf).astype("d"))
        weights /= np.where(mask.any(axis=1), weights.sum(axis=1), 1)[:, None]
        ref = np.einsum("ij,ijk->ik", weights, np.nan_to_num(values).reshape(m, k, n))
        return [a, mask, values], ref
    b = matrix(k, n)
    return [a, b], a @ b


def prepare(ctx, op, args, dest, flag):
    if op in ("gemm", "gemv"):
        return ctx.prepare_matmul(*args, out=dest, _flags=flag)
    return ctx._prepare_row(op, *args, out=dest, _flags=flag)


def summarize(setup, elapsed, times):
    ordered = sorted(times)
    return dict(total_ns=elapsed, prepare_ns=setup, p50_ns=ordered[(len(times)-1)//2],
                p99_ns=ordered[(99*len(times)-1)//100], over_ms=sum(t > 1_000_000 for t in times))


def check_output(op, bits, plan, expected):
    import numpy as np
    value = plan.out.to_host()
    if op == "masked_pool":
        tol = 2e-5 if bits == 32 else 2e-12
        np.testing.assert_allclose(value, expected, rtol=tol, atol=tol, equal_nan=False)
    else:
        np.testing.assert_array_equal(value, expected)


def public_plan(rt, op, args, dest, calls):
    method = (rt.prepare_matmul if op in ("gemm", "gemv") else
              rt.prepare_transpose if op == "transpose" else rt.prepare_masked_pool)
    return method(*args, out=dest, expected_calls=calls)


def tune_case(ctx, key, extended=False, *, seed=99491):
    """Independent probe inputs. Freeze the choice before the first paired trial."""
    import numpy as np
    op, bits, m, k, n, _ = key
    x, ref = inputs(op, bits, m, k, n, np.random.default_rng(seed))
    args = [ctx.upload(a) for a in x]
    out = ctx.empty(ref.shape, x[0].dtype)
    if op == "gemm":
        from benchmark_gpu_lt import tune
        choices = (0, 1, 2, 4, 5) if extended else (0, 1, 2)
        return tune(ctx, args, out, ref, budgets=choices)
    start = clock()
    records = []
    for flag, kernel in policy.POOL_KERNELS.items():
        plan = prepare(ctx, op, args, out, flag)
        meta = json.loads(plan.diagnostics())
        if meta["operator_kernels"][0] != kernel:
            del plan
            continue
        plan.execute()
        check_output(op, bits, plan, ref)
        records.append(dict(flags=flag, kernel=kernel, scratch=meta["pool_scratch_bytes"], times_ns=[]))
        del plan
    if not records:
        return dict(flags=0, candidates=[], tune_ns=clock() - start)
    for order in (records, reversed(records), records):
        for rec in order:
            plan = prepare(ctx, op, args, out, rec["flags"])
            out.copy_from(np.full(ref.shape, np.nan, dtype=x[0].dtype))
            plan.execute()
            times = []
            for _ in range(8):
                before = clock()
                plan.execute()
                times.append(clock() - before)
            rec["times_ns"].append(times)
            check_output(op, bits, plan, ref)
            del plan
    for rec in records:
        rec["median_ns"] = round(median(median(t) for t in rec["times_ns"]))
    return dict(flags=min(records, key=lambda r: r["median_ns"])["flags"],
                candidates=records, tune_ns=clock() - start)


def measure(ctx, key, seed, pairs, raw, runtime=None, *, flag=None, baseline=None):
    import numpy as np
    op, bits, m, k, n, calls = key
    rng = np.random.default_rng(seed)
    arrays, ref = inputs(op, bits, m, k, n, rng)
    args = [ctx.upload(x) for x in arrays]
    out = ctx.empty(ref.shape, arrays[0].dtype)
    if flag is None:
        flag = policy.FLAGS[op]
    if baseline is not None:
        original = [baseline.cuda.upload(x) for x in arrays]
        original_dest = baseline.cuda.empty(ref.shape, arrays[0].dtype)
    def bind(t):
        if not t and baseline is not None:
            return public_plan(baseline, op, original, original_dest, calls)
        if t and runtime is not None:
            plan = public_plan(runtime, op, args, out, calls)
            if runtime.last_selection["reason"] != "gpu_profile":
                raise ValueError(f"profile did not select the candidate for {key}")
            return plan
        return prepare(ctx, op, args, out, flag if t else 0)
    # Both paths are warm. Per-call times include submission and completion.
    for t in (0, 1):
        plan = bind(t)
        plan.execute()
        check_output(op, bits, plan, ref)
        del plan
    order = [0, 1] * (pairs // 2)
    random.Random(seed).shuffle(order)
    result = dict(key=key, pairs=[], verified=True, algorithm=-1, flags=flag, order=order)
    if op == "gemm":
        result["lt_version"] = policy.lt_version()
    candidates = set()
    workspaces = set()
    for i in range(pairs):
        if i:
            arrays, ref = inputs(op, bits, m, k, n, rng)
            if baseline is not None:
                for d, x in zip(original, arrays):
                    d.copy_from(x)
            for d, x in zip(args, arrays):
                d.copy_from(x)
        pair = [None, None]
        for t in (order[i], 1 - order[i]):
            target = original_dest if baseline is not None and not t else out
            target.copy_from(np.full(ref.shape, np.nan, dtype=arrays[0].dtype))
            prev = json.loads(ctx.diagnostics())["cuda"]["l2_windows"]
            times = [0] * calls
            if t and runtime is not None:
                runtime.clear_cache()  # Charge one policy read per new plan.
            start = clock()
            plan = bind(t)
            setup = clock() - start
            run = plan.execute
            for j in range(calls):
                before = clock()
                run()
                times[j] = clock() - before
            total = clock() - start
            check_output(op, bits, plan, ref)
            meta = json.loads(plan.diagnostics())
            if t:
                if op == "gemm":
                    choice = meta["gemm"]
                    candidates.add((choice["backend"], choice["algorithm"]))
                    workspaces.add((choice["workspace_bytes"], policy.lt_signature(choice)))
                    result["algorithm_info"] = choice
                elif op == "gemv":
                    count = json.loads(ctx.diagnostics())["cuda"]["l2_windows"] - prev
                    candidates.add(("l2_window" if count == calls else "unsupported", -1))
                else:
                    candidates.add((meta["operator_kernels"][0], -1))
                    result["scratch_bytes"] = meta["pool_scratch_bytes"]
            pair[t] = summarize(setup, total, times)
            if raw:
                raw.write(json.dumps([seed, key, i, t, setup, total, times], separators=(",", ":")) + "\n")
            del run, plan
        result["pairs"].append(pair)
    stable = len(candidates) == 1 and len(workspaces) <= 1
    result["kernel"], result["algorithm"] = next(iter(candidates)) if stable else ("unstable", -1)
    return result


def confirm(path, device, raw, *, seed=53813):
    """Retest the selected cases in a new process, including public policy loading."""
    import axon
    doc = json.loads(path.read_bytes())
    winners = policy.inspect(doc, explicit=True)
    trials = doc["runs"][0]["trials"]
    policy.check(doc["scope"] == "local" and len(trials) == 2)
    if not winners:
        raise ValueError("no eligible kernels to confirm")
    rt = axon.Runtime(gpu_profile=path, cuda_ordinal=device)
    ctx = rt.cuda
    policy.check(policy.load(path, ctx, True) == (winners, "local"))
    with gzip.open(raw, "xt", encoding="utf8") as stream:
        baseline = axon.Runtime(profile="off", cuda_ordinal=device)
        cases = [measure(ctx, list(key), seed, 6, stream, runtime=rt, baseline=baseline,
                         flag=policy.flags_for(key[0], decision)) for key, decision in winners.items()]
    trials.append(dict(seed=seed, cases=cases, source=doc["fingerprint"], mode="public_reload",
                       libraries=policy.libraries()))
    result = policy.seal(doc)
    policy.inspect(result, explicit=True)
    return result


def collect(args, *, keys=None, tune_seed=99491, seeds=(1729, 14021)):
    import axon
    ctx = axon.Runtime(profile="off", cuda_ordinal=args.device).cuda
    raw = gzip.open(args.raw, "xt", encoding="utf8") if args.raw else None
    try:
        if keys is None:
            keys = [(op, bits, m, k, n, args.samples) for bits in (32, 64) for op, m, k, n in SHAPES]
        choices = {}
        signatures = {}
        if args.tune:
            with args.tune.open("x", encoding="utf8") as file:
                for key in keys:
                    if key[0] not in ("gemm", "masked_pool"):
                        continue
                    result = tune_case(ctx, key, args.extended, seed=tune_seed)
                    choices[key] = result["flags"] or policy.FLAGS[key[0]]
                    if key[0] == "gemm" and result["flags"]:
                        signatures[key] = policy.lt_signature(result["choice"])
                    print(json.dumps(dict(key=key, seed=tune_seed, result=result)), file=file, flush=True)
        trials = []
        for seed in seeds:
            cases = [measure(ctx, list(key), seed, args.pairs, raw, flag=choices.get(key)) for key in keys]
            for case in cases:
                expected = signatures.get(tuple(case["key"]))
                if expected and expected != policy.lt_signature(case["algorithm_info"]):
                    case["kernel"], case["algorithm"] = "changed_since_tuning", -1
            trials.append(dict(seed=seed, cases=cases, libraries=policy.libraries()))
        doc = policy.seal(dict(schema=policy.SCHEMA, identity=policy.identity(ctx), scope="local",
                               runs=[dict(boot=policy.boot(), trials=trials)]))
        policy.inspect(doc, explicit=True)
        return doc
    finally:
        if raw:
            raw.close()


def review(paths):
    docs = [json.loads(p.read_bytes()) for p in paths]
    for doc in docs:
        policy.inspect(doc, explicit=True)
        if doc["identity"] != docs[0]["identity"] or doc["scope"] != "local":
            raise ValueError("review requires matching local observations")
    result = policy.seal(dict(schema=policy.SCHEMA, scope="reviewed", identity=docs[0]["identity"],
                              runs=[d["runs"][0] for d in docs]))
    policy.inspect(result, explicit=False)
    return result


def verify(doc, raw):
    """Rebuild every timing statistic and check AB/BA order without a GPU."""
    winners = policy.inspect(doc, explicit=True)
    policy.check(doc["scope"] == "local")
    groups, calls = verify_timings(doc["runs"][0]["trials"], raw)
    return dict(groups=groups, calls=calls, selected=len(winners))


def verify_timings(trials, raw):
    groups = calls = 0
    with ExitStack() as stack:
        stream = chain.from_iterable([stack.enter_context(gzip.open(p, "rt", encoding="utf8")) for p in raw])
        for trial in trials:
            for case in trial["cases"]:
                key = case["key"]
                order = case.get("order", [0, 1] * (len(case["pairs"]) // 2))
                policy.check(sorted(order) == [0] * (len(order)//2) + [1] * (len(order)//2)
                             and len(order) == len(case["pairs"]))
                for i, pair in enumerate(case["pairs"]):
                    for t in (order[i], 1 - order[i]):
                        record = json.loads(next(stream, ""))
                        policy.check(record[:4] == [trial["seed"], key, i, t])
                        setup, total, times = record[4:]
                        policy.check(len(times) == key[-1] and all(map(policy.positive, times)))
                        policy.check(policy.positive(setup) and policy.positive(total)
                                     and setup + sum(times) <= total)
                        policy.check(summarize(setup, total, times) == pair[t])
                        groups += 1
                        calls += len(times)
        policy.check(next(stream, None) is None)
    return groups, calls


def export_verified(doc, raw):
    """Export only a confirmed local record or independently confirmed boot records."""
    out = policy.compile_policy(doc)
    policy.check(len(raw) == len(doc["runs"]) * 2)
    for i, run in enumerate(doc["runs"]):
        single = policy.seal(dict(schema=policy.SCHEMA, scope="local", identity=doc["identity"], runs=[run]))
        verify(single, raw[2*i:2*i+2])
    policy.check(policy.unpack_policy(out, explicit=True) == policy.inspect(doc, explicit=True))
    return out


def audit(path, source, device, raw, *, seed=380901):
    """Measure a frozen execution file via both public APIs on held-out inputs."""
    import axon
    original = json.loads(source.read_bytes())
    execution = json.loads(path.read_bytes())
    policy.check(policy.compile_policy(original) == execution)
    winners = policy.unpack_policy(execution, explicit=True)
    baseline = axon.Runtime(profile="off", cuda_ordinal=device)
    rt = axon.Runtime(gpu_profile=path, cuda_ordinal=device)
    policy.check(policy.load(path, rt.cuda, True) == (winners, execution["scope"]))
    policy.check(all(seed != t["seed"] for run in original["runs"] for t in run["trials"]))
    with gzip.open(raw, "xt", encoding="utf8") as stream:
        cases = [measure(rt.cuda, list(key), seed, 6, stream, runtime=rt, baseline=baseline,
                         flag=policy.flags_for(key[0], decision)) for key, decision in winners.items()]
    return policy.seal(dict(schema="axon.cuda-audit.v1", execution=execution["fingerprint"],
                            seed=seed, cases=cases))


def verify_audit(path, result, raw, *, expected=None, seed=380901):
    engine = json.loads(path.read_bytes())
    policy.check(expected is None or engine == expected)
    rules = policy.unpack_policy(engine, explicit=True)
    doc = json.loads(result.read_bytes())
    policy.check(doc["schema"] == "axon.cuda-audit.v1" and doc["seed"] == seed
                 and doc["execution"] == engine["fingerprint"]
                 and doc["fingerprint"] == policy.seal(doc)["fingerprint"])
    policy.check([tuple(c["key"]) for c in doc["cases"]] == list(rules))
    for case in doc["cases"]:
        key = tuple(case["key"])
        policy.check(case["flags"] == policy.flags_for(key[0], rules[key]))
        if key[0] == "gemm":
            d = rules[key]
            info = case["algorithm_info"]
            policy.check((case["algorithm"], info["workspace_bytes"], case["lt_version"]) == d[:3])
            policy.check(len(d) == 3 or policy.lt_signature(info) == d[4])
    groups, calls = verify_timings([doc], [raw])
    return dict(groups=groups, calls=calls, tested=len(rules),
                passed=sum(policy.eligible(c) for c in doc["cases"]))


def install(source, execution, timings, result, raw, directory):
    """This legacy signature lacks the independent boot, replay and audit evidence."""
    raise ValueError("use tools/authorize_gpu_policy.py install with a verified review directory")


def replay(path, device, source=None, *, seed=721003):
    """Check the public Python API on new inputs, including an unmatched reuse count."""
    import axon
    import numpy as np
    rt = axon.Runtime(gpu_profile=path, cuda_ordinal=device)
    ctx = rt.cuda
    doc = json.loads(path.read_bytes())
    if source:
        full = json.loads(source.read_bytes())
        policy.check(policy.compile_policy(full) == doc)
        doc = full
    winners = policy.inspect(doc, explicit=True)
    loaded, status = policy.load(path, ctx, True)
    if status != doc["scope"] or loaded != winners:
        raise ValueError(f"cannot replay profile on this device and boot ({status})")
    policy.check(all(seed != t["seed"] for run in doc["runs"] for t in run["trials"]))
    rng = np.random.default_rng(seed)
    checked = []
    for case in doc["runs"][0]["trials"][0]["cases"]:
        key = tuple(case["key"])
        op, bits, m, k, n, calls = key
        arrays, ref = inputs(op, bits, m, k, n, rng)
        args = [ctx.upload(x) for x in arrays]
        dest = ctx.empty(ref.shape, arrays[0].dtype)
        for count in (calls, 999):
            selected = count == calls and key in winners
            dest.copy_from(np.full(ref.shape, np.nan, dtype=arrays[0].dtype))
            before = json.loads(ctx.diagnostics())["cuda"]["l2_windows"]
            plan = public_plan(rt, op, args, dest, count)
            plan.execute()
            check_output(op, bits, plan, ref)
            meta = json.loads(plan.diagnostics())
            if op == "gemv":
                active = json.loads(ctx.diagnostics())["cuda"]["l2_windows"] == before + 1
            elif op == "gemm":
                active = meta["gemm"]["backend"] == policy.KERNELS[op]
                if selected:
                    policy.check((meta["gemm"]["algorithm"], meta["gemm"]["workspace_bytes"]) == winners[key][:2])
            else:
                active = meta["operator_kernels"][0] in (*policy.POOL_KERNELS.values(), "transpose_tiled")
                if selected:
                    policy.check(meta["operator_kernels"][0] == policy.kernel_name(op, policy.flags_for(op, winners[key])))
            if active != selected or (rt.last_selection["reason"] == "gpu_profile") != selected:
                raise ValueError(f"incorrect selection for {key} at {count} calls")
            checked.append(dict(key=key, expected_calls=count, reason=rt.last_selection["reason"]))
            del plan
    return dict(fingerprint=doc["fingerprint"], seed=seed, selected=len(winners), checked=checked,
                execution=json.loads(path.read_bytes())["fingerprint"])


def report(doc):
    winners = policy.inspect(doc, explicit=True)
    print("seed,op,bits,rows,cols,width,calls,kernel,base_ms,candidate_ms,ratio,p99_ratio,wins,passed,selected,"
          "rejected_by,base_over_ms,candidate_over_ms")
    for run in doc["runs"]:
        for trial in run["trials"]:
            for case in trial["cases"]:
                base, test = zip(*case["pairs"])
                def mid(side, field):
                    return median(row[field] for row in side)
                b, t = [mid(side, "total_ns") for side in (base, test)]
                tail = mid(test, "p99_ns")/mid(base, "p99_ns")
                wins = sum(x["total_ns"] < y["total_ns"] for x, y in zip(test, base))
                print(trial["seed"], *case["key"], case["kernel"], round(b/1e6, 4), round(t/1e6, 4),
                      round(t/b, 5), round(tail, 5), wins, int(policy.eligible(case)),
                      int(tuple(case["key"]) in winners), "|".join(policy.reject_reasons(case)),
                      sum(x["over_ms"] for x in base), sum(x["over_ms"] for x in test), sep=",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    bench = modes.add_parser("measure")
    bench.add_argument("--pairs", type=int, choices=range(6, 31, 2), default=6)
    bench.add_argument("--samples", type=int, choices=(1, 10, 100, 1000), default=1000)
    bench.add_argument("--device", type=int, default=0)
    bench.add_argument("--raw", type=Path)
    bench.add_argument("--tune", type=Path, help="save offline Lt and pool probe records as JSON Lines")
    bench.add_argument("--extended", action="store_true", help="include 16 and 32 MiB Lt probe budgets")
    modes.add_parser("report").add_argument("path", type=Path)
    modes.add_parser("review").add_argument("paths", nargs="+", type=Path)
    raw = modes.add_parser("verify")
    raw.add_argument("path", type=Path)
    raw.add_argument("raw", nargs="+", type=Path)
    validation = modes.add_parser("confirm")
    validation.add_argument("path", type=Path)
    validation.add_argument("--device", type=int, default=0)
    validation.add_argument("--raw", type=Path, required=True)
    live = modes.add_parser("replay")
    live.add_argument("path", type=Path)
    live.add_argument("--device", type=int, default=0)
    live.add_argument("--source", type=Path, help="full policy when replaying a compact file")
    export = modes.add_parser("export")
    export.add_argument("path", type=Path)
    export.add_argument("raw", nargs="+", type=Path, help="screen and confirmation timings per boot in review order")
    export.add_argument("--check", type=Path, help="verify an existing exported file")
    test = modes.add_parser("audit")
    test.add_argument("path", type=Path)
    test.add_argument("source", type=Path)
    test.add_argument("--device", type=int, default=0)
    test.add_argument("--raw", type=Path, required=True)
    validate = modes.add_parser("verify-audit")
    validate.add_argument("path", type=Path)
    validate.add_argument("result", type=Path)
    validate.add_argument("raw", type=Path)
    deploy = modes.add_parser("install", help="retired, see tools/authorize_gpu_policy.py install")
    deploy.add_argument("source", type=Path)
    deploy.add_argument("execution", type=Path)
    deploy.add_argument("result", type=Path)
    deploy.add_argument("audit_raw", type=Path)
    deploy.add_argument("raw", type=Path, nargs="+", help="screen and confirmation files in review order")
    deploy.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "report":
        report(json.loads(args.path.read_bytes()))
    elif args.mode == "verify":
        print(json.dumps(verify(json.loads(args.path.read_bytes()), args.raw)))
    elif args.mode == "confirm":
        print(json.dumps(confirm(args.path, args.device, args.raw), indent=2))
    elif args.mode == "replay":
        print(json.dumps(replay(args.path, args.device, args.source), indent=2))
    elif args.mode == "export":
        execution = export_verified(json.loads(args.path.read_bytes()), args.raw)
        if args.check:
            policy.check(json.loads(args.check.read_bytes()) == execution)
            print(json.dumps(dict(verified=True, selected=len(execution["rules"]))))
        else:
            print(json.dumps(execution, separators=(",", ":")))
    elif args.mode == "audit":
        print(json.dumps(audit(args.path, args.source, args.device, args.raw), indent=2))
    elif args.mode == "verify-audit":
        print(json.dumps(verify_audit(args.path, args.result, args.raw)))
    elif args.mode == "install":
        parser.error("use tools/authorize_gpu_policy.py install with a verified review directory")
    else:
        print(json.dumps(collect(args) if args.mode == "measure" else review(args.paths), indent=2))
