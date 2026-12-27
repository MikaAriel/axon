#!/usr/bin/env python3
"""Collect per-boot CUDA observations and publish only a fully revalidated deployment.

Each measurement phase runs in a fresh process. Verification and publication are
offline operations. Keep the observations and installation directory trusted.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import secrets
from shutil import copytree
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import benchmark_gpu_policy as bench
from benchmark_gpu_policy import policy

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "axon.cuda-admission.v1"
PROCESS = secrets.token_hex(32)
PROTOCOL = dict(pairs=6, calls=1000, unmatched=999, layout="packed_resident",
                precision="strict", revision=policy.REVIEW_REVISION,
                checks="every_pair", seeds="per_attempt", tune="default")
OUTPUTS = {"screen": ("screen.json", "screen.gz", "tune.jsonl"),
           "confirm": ("confirm.json", "confirm.gz", "execution.json"),
           "replay": ("replay.json",), "audit": ("audit.json", "audit.gz")}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    with path.open("x", encoding="ascii") as f:
        print(json.dumps(obj, separators=(",", ":"), allow_nan=False), file=f)


def file_id(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024*1024), b""):
            sha.update(part)
    return sha.hexdigest()


def tools():
    names = ("tools/authorize_gpu_policy.py", "tools/benchmark_gpu_policy.py",
             "tools/benchmark_gpu_lt.py", "python/_axon_gpu.py",
             "python/_axon_resident.py", "python/_axon_policy.py")
    return policy.digest({n: file_id(ROOT / n) for n in names})


def observe(device):
    import axon
    ctx = axon.Runtime(profile="off", cuda_ordinal=device).cuda
    return dict(boot=policy.boot(), identity=policy.identity(ctx), libraries=policy.libraries(),
                host=policy.host_conditions(), tools=tools())


def plan(context, keys, reviews=()):
    names = ("replay", "audit") if reviews else ("tune", "first", "second", "confirm", "replay", "audit")
    seeds = {name: secrets.randbits(62) + 1 for name in names}
    return policy.seal(dict(schema=SCHEMA, context=context, protocol=PROTOCOL, keys=keys,
                            seeds=seeds, reviews=list(reviews)))


def validate_plan(doc):
    require(doc["schema"] == SCHEMA and doc["fingerprint"] == policy.seal(doc)["fingerprint"]
            and doc["protocol"] == PROTOCOL, "manifest changed")
    context = doc["context"]
    require(context["tools"] == tools(), "tool sources changed")
    require(policy.valid_digest(context["boot"]) and context["host"]["cpus"]
            and set(policy.FIELDS) <= context["identity"].keys()
            and context["identity"]["runtime"] and context["identity"]["math"]
            and policy.valid_digest(context["identity"]["driver"])
            and len(context["libraries"]["cublas"]) == 3
            and policy.positive(context["libraries"]["cublaslt"]), "incomplete device evidence")
    seeds = doc["seeds"]
    expected = {"replay", "audit"}
    if doc["reviews"]:
        require(3 <= len(doc["reviews"]) <= 64 and all(map(policy.valid_digest, doc["reviews"])),
                "three independent boots required")
    else:
        expected.update(("tune", "first", "second", "confirm"))
    require(set(seeds) == expected and all(map(policy.positive, seeds.values()))
            and len(set(seeds.values())) == len(seeds), "missing or reused input seed")
    candidates = [[op, bits, m, k, n, 1000] for bits in (32, 64) for op, m, k, n in bench.SHAPES]
    require(doc["keys"] and [k for k in candidates if k in doc["keys"]] == doc["keys"],
            "invalid shape protocol")


def previous(root, phase, manifest):
    predecessor = {"confirm": "screen", "audit": "replay"}
    if not manifest["reviews"]:
        predecessor["replay"] = "confirm"
    if phase in predecessor:
        return read(root / (predecessor[phase] + ".receipt"))["fingerprint"]
    if manifest["reviews"]:
        return policy.digest([manifest["fingerprint"], file_id(root / "confirm.json"),
                              file_id(root / "execution.json")])
    return manifest["fingerprint"]


def record(root, phase, manifest, process):
    return policy.seal(dict(phase=phase, process=process, previous=previous(root, phase, manifest),
                            manifest=manifest["fingerprint"], observed=policy.digest(manifest["context"]),
                            outputs={p: file_id(root / p) for p in OUTPUTS[phase]}))


def execute_phase(root, device, phase):
    context = observe(device)
    if phase == "environment":
        write(root / "environment.json", context)
        return
    doc = read(root / "manifest.json")
    validate_plan(doc)
    require(doc["context"] == context == read(root / "environment.json"),
            "boot, environment or device mismatch")
    seeds = doc["seeds"]
    source, execution = root / "confirm.json", root / "execution.json"
    if phase == "screen":
        args = SimpleNamespace(device=device, raw=root / "screen.gz", tune=root / "tune.jsonl",
                               pairs=PROTOCOL["pairs"], extended=False)
        result = bench.collect(args, keys=list(map(tuple, doc["keys"])), tune_seed=seeds["tune"],
                               seeds=(seeds["first"], seeds["second"]))
        write(root / "screen.json", result)
    elif phase == "confirm":
        result = bench.confirm(root / "screen.json", device, root / "confirm.gz", seed=seeds["confirm"])
        write(source, result)
        write(execution, bench.export_verified(result, [root / "screen.gz", root / "confirm.gz"]))
    elif phase == "replay":
        write(root / "replay.json", bench.replay(execution, device, source, seed=seeds["replay"]))
    elif phase == "audit":
        write(root / "audit.json", bench.audit(execution, source, device, root / "audit.gz",
                                              seed=seeds["audit"]))
    require(context == observe(device), "environment changed during measurement")
    write(root / (phase + ".receipt"), record(root, phase, doc, PROCESS))


def launch(root, device, phase):
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "_phase", str(root),
                    "--device", str(device), phase], check=True, stdout=sys.stderr)


def validate_trials(trial, keys, seed):
    require(trial["seed"] == seed and [case["key"] for case in trial["cases"]] == keys,
            "unexpected input seed or coverage")
    order = [0, 1] * (PROTOCOL["pairs"] // 2)
    random.Random(seed).shuffle(order)
    require(all(case["order"] == order and len(case["pairs"]) == len(order)
                for case in trial["cases"]), "unexpected pair order")


def verify_tuning(root, manifest, trials):
    entries = list(map(json.loads, (root / "tune.jsonl").read_text().splitlines()))
    keys = [k for k in manifest["keys"] if k[0] in ("gemm", "masked_pool")]
    require([r["key"] for r in entries] == keys, "incomplete tuning evidence")
    for key, entry in zip(keys, entries):
        info = entry["result"]
        require(entry["seed"] == manifest["seeds"]["tune"] and policy.positive(info["tune_ns"]),
                "wrong tuning seed or time")
        gemm = key[0] == "gemm"
        candidates = info["candidates"]
        for row in candidates:
            if row.get("status", "valid") == "valid":
                times = row["times_ns"]
                require(len(times) == 3 and all(len(t) == 8 and all(map(policy.positive, t)) for t in times)
                        and row["median_ns"] == round(median(median(t) for t in times)), "invalid probe")
        valid = [r for r in candidates[2:] if r["status"] == "valid"] if gemm else candidates
        if valid:
            best = min(valid, key=lambda row: row["median_ns"])
            require(best["flags"] == info["flags"] and (not gemm or best["choice"] == info["choice"]),
                    "probe and selection disagree")
        else:
            require(not info["flags"], "unmeasured selection")
        for trial in trials:
            case = next(c for c in trial["cases"] if c["key"] == key)
            require(case["flags"] == (info["flags"] or policy.FLAGS[key[0]]), "flags changed")
            if gemm and info["flags"] and policy.eligible(case):
                require(policy.lt_signature(case["algorithm_info"]) == policy.lt_signature(info["choice"]),
                        "algorithm changed")


def common(boots):
    """Intersect the same decisions and their independent per-boot audit results."""
    require(3 <= len(boots) <= 64, "three independent boots required")
    first = boots[0]["manifest"]
    for entry in boots:
        doc = entry["manifest"]
        require(not doc["reviews"] and doc["keys"] == first["keys"]
                and entry["summary"]["selected"] > 0, "incompatible boot record")
        require(all(doc["context"][k] == first["context"][k]
                    for k in ("identity", "libraries", "tools", "host")), "different device, build or host")
    result = bench.review([entry["root"] / "confirm.json" for entry in boots])
    passed = set(policy.inspect(result, explicit=False))
    for entry in boots:
        passed.intersection_update(entry["passed"])
    require(passed, "no common audited rule")
    result["audited_keys"] = list(map(list, sorted(passed)))
    result["admission"] = dict(host=first["context"]["host"], tools=first["context"]["tools"],
                               records=[entry["summary"]["fingerprint"] for entry in boots])
    return policy.seal(result)


def verify_boot(root, manifest):
    screen = read(root / "screen.json")
    context, seeds, keys = manifest["context"], manifest["seeds"], manifest["keys"]
    require(screen["identity"] == context["identity"] and screen["runs"][0]["boot"] == context["boot"],
            "wrong screen device or boot")
    trials = screen["runs"][0]["trials"]
    require(len(trials) == 2 and all(t["libraries"] == context["libraries"] for t in trials),
            "unmatched screen libraries")
    validate_trials(trials[0], keys, seeds["first"])
    validate_trials(trials[1], keys, seeds["second"])
    verify_tuning(root, manifest, trials)
    bench.verify(screen, [root / "screen.gz"])
    winners = policy.inspect(screen, explicit=True)
    if not winners:
        return None
    doc = read(root / "confirm.json")
    run = doc["runs"][0]
    require(doc["identity"] == screen["identity"] and run["boot"] == context["boot"]
            and len(doc["runs"]) == 1 and run["trials"][:2] == trials and len(run["trials"]) == 3
            and run["trials"][-1]["source"] == screen["fingerprint"], "confirmation does not match screen")
    validate_trials(run["trials"][-1], list(map(list, winners)), seeds["confirm"])
    bench.verify_timings([run["trials"][-1]], [root / "confirm.gz"])
    return doc


def unique_provenance(manifest, processes, boots):
    seeds = list(manifest["seeds"].values())
    procs = list(processes)
    for entry in boots:
        seeds.extend(entry["manifest"]["seeds"].values())
        procs.extend(entry["processes"])
    require(len(set(seeds)) == len(seeds) and all(map(policy.valid_digest, procs))
            and len(set(procs)) == len(procs), "reused seeds or processes")


def verify(root, *, creating=False, nested=False):
    manifest = read(root / "manifest.json")
    validate_plan(manifest)
    context, seeds = manifest["context"], manifest["seeds"]
    require(context == read(root / "environment.json"), "wrong environment")
    reviewed = bool(manifest["reviews"])
    processes, passed, boots = [], set(), []
    if reviewed:
        require(not nested, "expected single-boot evidence")
        boots = [verify(root / "boots" / str(i), nested=True) for i in range(len(manifest["reviews"]))]
        require(manifest["reviews"] == [b["summary"]["fingerprint"] for b in boots]
                and manifest["keys"] == boots[0]["manifest"]["keys"], "review inputs changed")
        doc = common(boots)
        require(doc == read(root / "confirm.json") and doc["identity"] == context["identity"]
                and context["host"] == doc["admission"]["host"], "wrong final table source")
        phases = []
    else:
        doc = verify_boot(root, manifest)
        phases = ["screen"]
        if doc:
            phases.append("confirm")
    receipt = None
    selected = 0
    if doc:
        table = policy.compile_policy(doc)
        require(table == read(root / "execution.json") and table["libraries"] == context["libraries"],
                "compact table changed")
        rules = policy.unpack_policy(table, True)
        selected = len(rules)
        phases.extend(("replay", "audit"))
        replay = read(root / "replay.json")
        checked = [dict(key=k, expected_calls=n, reason="gpu_profile" if n == k[-1] and tuple(k) in rules
                        else "resident_inputs") for k in manifest["keys"] for n in (k[-1], 999)]
        require(replay == dict(fingerprint=doc["fingerprint"], seed=seeds["replay"], selected=selected,
                               checked=checked, execution=table["fingerprint"]), "replay mismatch")
        audit = read(root / "audit.json")
        validate_trials(audit, list(map(list, rules)), seeds["audit"])
        bench.verify_audit(root / "execution.json", root / "audit.json", root / "audit.gz",
                           expected=table, seed=seeds["audit"])
        passed = {tuple(case["key"]) for case in audit["cases"] if policy.eligible(case)}
    for phase in phases:
        phase_record = read(root / (phase + ".receipt"))
        processes.append(phase_record["process"])
        require(phase_record == record(root, phase, manifest, processes[-1]), "changed " + phase + " evidence")
    unique_provenance(manifest, processes, boots)
    if doc:
        receipt = dict(boot=context["boot"], manifest=manifest["fingerprint"], execution=table["fingerprint"],
                       evidence=phase_record["fingerprint"], replay=policy.digest(replay), audit=audit["fingerprint"],
                       timings=file_id(root / "audit.gz"), passed=len(passed))
    summary = policy.seal(dict(reviewed=reviewed, selected=selected, passed=len(passed),
                               evidence=phase_record["fingerprint"], manifest=manifest["fingerprint"]))
    if receipt:
        receipt["summary"] = summary["fingerprint"]
    if creating:
        write(root / "verified.json", summary)
    else:
        require(read(root / "verified.json") == summary, "verification record changed")
    result = dict(root=root, manifest=manifest, processes=processes, passed=passed, summary=summary, receipt=receipt)
    if reviewed and selected and len(passed) == selected:
        bound = dict(execution=table["fingerprint"], source=doc["fingerprint"], device=policy.digest(doc["identity"]),
                     libraries=policy.digest(table["libraries"]), tools=context["tools"],
                     records=[b["receipt"] for b in boots], final=receipt)
        result["bundle"] = policy.seal(dict(schema=policy.INSTALL_SCHEMA, table=table, receipt=bound))
        policy.installed_table(result["bundle"])
    return result


def collect(root, device, op=None, bits=None, side=None):
    keys = [[name, precision, m, k, n, 1000] for precision in (32, 64)
            for name, m, k, n in bench.SHAPES if (op is None or name == op)
            and (bits is None or bits == precision) and (side is None or m == k == side)]
    require(keys, "no matching shape")
    root.mkdir(parents=True)
    launch(root, device, "environment")
    manifest = plan(read(root / "environment.json"), keys)
    validate_plan(manifest)
    write(root / "manifest.json", manifest)
    launch(root, device, "screen")
    if policy.inspect(read(root / "screen.json"), explicit=True):
        for phase in ("confirm", "replay", "audit"):
            launch(root, device, phase)
    return verify(root, creating=True)["summary"]


def review(root, paths, device):
    require(3 <= len(paths) <= 64 and all(not root.resolve().is_relative_to(p.resolve()) for p in paths),
            "provide 3 to 64 boot directories and a separate review directory")
    root.mkdir(parents=True)
    boots = []
    for i, path in enumerate(paths):
        dest = root / "boots" / str(i)
        require(read(path / "manifest.json")["reviews"] == [], "a review cannot serve as boot evidence")
        copytree(path, dest, symlinks=True)
        require(not any(p.is_symlink() for p in dest.rglob("*")), "symlinks in boot evidence")
        boots.append(verify(dest, nested=True))
    doc = common(boots)
    table = policy.compile_policy(doc)
    launch(root, device, "environment")
    context = read(root / "environment.json")
    require(context["identity"] == doc["identity"] and context["host"] == doc["admission"]["host"]
            and table["libraries"] == context["libraries"], "final device or host does not match boots")
    manifest = plan(context, boots[0]["manifest"]["keys"], doc["admission"]["records"])
    validate_plan(manifest)
    unique_provenance(manifest, [], boots)
    write(root / "manifest.json", manifest)
    write(root / "confirm.json", doc)
    write(root / "execution.json", table)
    for phase in ("replay", "audit"):
        launch(root, device, phase)
    return verify(root, creating=True)["summary"]


def publish(directory, bundle, *, replace=False):
    table = policy.installed_table(bundle)
    policy.unpack_policy(table, False)
    key = table["identity"]["device_key"]
    require(isinstance(key, str) and key.isascii() and key.isdecimal() and len(key) <= 20, "invalid GPU key")
    directory.mkdir(parents=True, exist_ok=True)
    history = directory / "history" / key
    history.mkdir(parents=True, exist_ok=True)
    dest = directory / (key + ".json")
    prior = None
    with (history / ".lock").open("a") as lock, TemporaryDirectory(dir=directory) as temp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.exists() or dest.is_symlink():
            if not replace or dest.is_symlink():
                raise FileExistsError(dest)
            old = read(dest)
            require(policy.installed_table(old)["identity"]["device_key"] == key, "different installed device")
            prior = old["fingerprint"]
            require((history / (prior + ".json")).read_bytes() == dest.read_bytes(),
                    "current version absent from history")
        path = Path(temp) / dest.name
        write(path, bundle)
        snapshot = history / (bundle["fingerprint"] + ".json")
        if snapshot.exists():
            require(path.read_bytes() == snapshot.read_bytes(), "changed installation history")
        else:
            archived = Path(temp) / "immutable"
            write(archived, bundle)
            os.link(archived, snapshot)
        os.replace(path, dest)
    return dict(installed=dest.name, version=bundle["fingerprint"], previous=prior,
                selected=len(table["rules"]))


def install(root, directory, *, replace=False):
    checked = verify(root)
    require("bundle" in checked, "installation requires three independent boots and all final audit rules")
    return publish(directory, checked["bundle"], replace=replace)


def rollback(directory, key, version):
    require(key.isascii() and key.isdecimal() and len(key) <= 20 and policy.valid_digest(version),
            "invalid version or device")
    entry = read(directory / "history" / key / (version + ".json"))
    require(entry["fingerprint"] == version and policy.installed_table(entry)["identity"]["device_key"] == key,
            "rollback evidence changed")
    return publish(directory, entry, replace=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("collect", "review", "verify", "install", "rollback", "_phase"):
        p = commands.add_parser(name)
        if name != "rollback":
            p.add_argument("root", type=Path)
        if name in ("collect", "review", "_phase"):
            p.add_argument("--device", type=int, default=0)
        if name == "collect":
            p.add_argument("--op", choices=tuple(policy.FLAGS))
            p.add_argument("--bits", choices=(32,64), type=int)
            p.add_argument("--side", type=int)
        if name == "_phase":
            p.add_argument("phase", choices=("environment", *OUTPUTS))
        if name == "review":
            p.add_argument("boots", nargs="+", type=Path)
        if name in ("install", "rollback"):
            p.add_argument("--directory", required=True, type=Path)
        if name == "install":
            p.add_argument("--replace", action="store_true")
        if name == "rollback":
            p.add_argument("device_key")
            p.add_argument("version")
    args = cli.parse_args()
    try:
        if args.command == "_phase":
            return execute_phase(args.root, args.device, args.phase)
        if args.command == "collect":
            result = collect(args.root, args.device, args.op, args.bits, args.side)
        elif args.command == "review":
            result = review(args.root, args.boots, args.device)
        elif args.command == "verify":
            result = verify(args.root)["summary"]
        elif args.command == "install":
            result = install(args.root, args.directory, replace=args.replace)
        else:
            result = rollback(args.directory, args.device_key, args.version)
        print(json.dumps(result))
    except (ValueError, OSError, TypeError, IndexError, KeyError, EOFError, subprocess.CalledProcessError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
