#!/usr/bin/env python3
"""Read validated AXON measurement profiles. Each row describes one original file.

The optional Markdown index summarizes observations without applying a runtime setting.
Unset fields remain null. A complete measurement can include missed deadlines.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import device_profile
import rt_scaling

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
FOLDERS = {"device": "devices", "rt": "rt-scaling", "python": "python", "execution": "execution",
           "panel": "panels"}
HEADINGS = {"device": "Device measurements", "rt": "Real-time worker scaling",
            "python": "Python workloads", "execution": "CUDA graph execution",
            "panel": "Constant-matrix CPU panels"}


def subset(obj, *keys):
    return {key: obj.get(key) for key in keys}


def device(doc):
    count = device_profile.check(doc)
    info = doc["hardware"]
    hardware = subset(info, "arch", "model", "machine", "hardware_key", "allowed_cpus", "physical_bytes")
    runtime = dict(kernel_release=doc.get("kernel"), runtime_build_id=info.get("runtime_build"),
                   requests=count)
    if doc["schema"] == "axon.device-history.v1":
        hardware["cpus"] = info["cpus"]
        runtime["calibration"] = doc["calibration"]
        numeric = dict(math_build_id=None, numeric_calls=doc["summary"]["numeric_calls"])
    else:
        runtime["modes"] = doc["settings"]["modes"]
        numeric = dict(math_build_id=info["math_build"], workload="gemm",
                       side=doc["settings"]["side"], precision=doc["settings"]["precision"],
                       kernels=sorted({r["kernel"] for r in doc["runs"] if "failure" not in r}))
    return hardware, runtime, numeric, None, None


def realtime(doc):
    rt_scaling.validate(doc)
    info, protocol = doc["hardware"], doc["protocol"]
    hardware = subset(info, "arch", "model", "board", "isa", "allowed_cpus")
    hardware["physical_bytes"] = info.get("memory_bytes")
    runtime = dict(kernel_release=info["kernel"], os=info.get("os"))
    rt = subset(protocol, "period_ns", "guard_us", "fifo", "counts", "rounds", "external_load")
    rt.update(host_placement="checked" if doc["host_placement"] else "unverified",
              scheduled=sum(r["scheduled"] for r in doc["summary"]),
              deadline_misses=sum(r["deadline_misses"] for r in doc["summary"]),
              worst_worker_p999_ns=max(r["worst_worker_p999_ns"] for r in doc["summary"]),
              max_completion_ns=max(r["max_completion_ns"] for r in doc["summary"]))
    kernels = {worker["kernel"] for block in doc["blocks"] for worker in block["workers"]
               if worker.get("kernel")}
    # Older profiles recorded only the GEMV diagnostic. Never attribute it to a GEMM run.
    if not kernels and "gemm" not in protocol and doc["binaries"].get("gemv_kernel"):
        kernels.add(doc["binaries"]["gemv_kernel"])
    numeric = dict(math_build_id=doc["binaries"].get("build_id"), workload=protocol["workload"],
                   kernels=sorted(kernels))
    return hardware, runtime, numeric, None, rt


def python_record(doc):
    # The standalone board SDK need not ship the optional Python benchmark tools.
    import python_profile
    python_profile.check(doc)
    info = doc["conditions"]
    hardware = subset(info, "arch", "hardware_key", "allowed_cpus")
    hardware["model"] = info.get("cpu_model")
    runtime = subset(info, "kernel_release", "runtime_build_id")
    python = subset(info, "python_minor", "soabi", "numpy", "extension_sha256", "blas_inspected", "blas")
    samples = doc["measurements"]
    python["measurements"] = sorted(samples)
    # A single record may use different providers for each shape and transform.
    products = {key: subset(value, "precision", "rows", "cols", "k", "provider", "kernel")
                for key, value in samples.items() if key in ("python-f32", "python-f64")}
    numeric = dict(math_build_id=info.get("math_build_id"), products=products)
    if "python-device" in samples:
        hardware["gpu"] = samples["python-device"]["gpu"]
    if "python-fft" in samples:
        numeric["fft"] = subset(samples["python-fft"], "ops", "precisions", "lengths", "requested_provider")
    return hardware, runtime, numeric, python, None


def read_record(root, path, kind):
    raw = path.read_bytes()
    doc = json.loads(raw)
    if kind != "panel" and doc["target"] != path.parent.name:
        raise ValueError("target differs from directory")
    if kind == "device":
        if not re.fullmatch(r"[0-9]{8}(T[0-9]{6}Z)?", path.stem):
            raise ValueError("invalid device filename")
        parts = device(doc)
        when = doc.get("started")
    elif kind == "rt":
        if not re.fullmatch(r"[A-Za-z0-9_-]+", path.stem):
            raise ValueError("invalid RT filename")
        parts = realtime(doc)
        when = doc["started_utc"]
    elif kind == "execution":
        import execution_profile
        execution_profile.check(doc)
        when = doc["created_utc"]
        if when != path.stem:
            raise ValueError("filename differs from profile UTC timestamp")
        key = doc["blocks"][0]["key"]
        parts = (subset(key, "arch", "hardware_key", "allowed_cpus", "gpu", "driver"),
                 subset(key, "kernel_release", "runtime_sha256", "bindings_sha256", "polls", "calls"),
                 subset(key, "math_sha256", "m", "k", "n", "depth", "bits", "path", "io", "addresses"),
                 None, None)
    elif kind == "panel":
        # Keep the runtime's exact local record, including its fingerprint.
        # A deployment key contains no human-readable host label or UTC clock.
        import panel_profile
        panel_profile.panels.check(doc)
        key = doc["key"]
        stamp, _, fingerprint = path.stem.partition("-")
        if (doc["scope"] != "local" or not re.fullmatch(r"[0-9]{8}", stamp)
                or fingerprint != doc["fingerprint"]):
            raise ValueError("expected a dated local panel observation and matching fingerprint")
        when = datetime.strptime(stamp, "%Y%m%d").date().isoformat()
        hardware = dict(key["hardware"], allowed_cpus=key["affinity"])
        runtime = dict(kernel_release=key["kernel"], runtime_build_id=key["runtime"],
                       policy=key["policy"], calls=key["calls"])
        numeric = dict(math_build_id=key["math"], precision=key["precision"], a=key["a"], b=key["b"],
                       winner=doc["winner"], candidates=sorted(doc["runs"][0]["rows"]))
        parts = (hardware, runtime, numeric, subset(key, "interpreter", "numpy", "build"), None)
    else:
        if doc["schema"] != "axon.python-profile.v1":
            raise ValueError("unexpected Python profile schema")
        parts = python_record(doc)
        when = doc["created_utc"]
        if when != path.stem:
            raise ValueError("filename differs from profile UTC timestamp")
    hardware, runtime, numeric, python, rt = parts
    evidence = dict(kind=kind, schema=doc["schema"], path=path.relative_to(root).as_posix(),
                    target=path.parent.name, recorded_utc=when, status=doc.get("status", "complete"),
                    sha256=hashlib.sha256(raw).hexdigest())
    if doc["schema"] == "axon.device-history.v1":
        evidence["limitations"] = doc["limitations"]
    if kind == "python":
        evidence["boot_token"] = doc["boot_token"]
        evidence["quick"] = doc["quick"]
    if kind == "execution":
        evidence["boot_token"] = doc["blocks"][0]["boot_token"]
        evidence["quick"] = doc["blocks"][0]["key"]["calls"] < 1000
    if kind == "panel":
        evidence["boot_token"] = doc["runs"][0]["boot"]
        evidence["scope"] = doc["scope"]
        evidence["fingerprint"] = doc["fingerprint"]
    return dict(hardware=hardware, runtime=runtime, numeric=numeric, python=python, rt=rt, evidence=evidence)


def catalog(root=ROOT, target=None, kind=None):
    """Validate only the requested record families and return one envelope per file."""
    root = Path(root)
    if not root.is_dir() or kind is not None and kind not in FOLDERS:
        raise ValueError("invalid benchmark directory or profile kind")
    if target is not None:
        device_profile.target(target)
    rows = []
    for key, directory in FOLDERS.items():
        if kind is not None and key != kind:
            continue
        seen = set()
        for path in sorted((root / directory).glob("*/*.json")):
            if target is not None and target != path.parent.name:
                continue
            try:
                device_profile.target(path.parent.name)
                row = read_record(root, path, key)
                identity = (path.parent.name, row["evidence"]["recorded_utc"])
                if key == "rt" and identity in seen:
                    raise ValueError("duplicate RT recording")
                if key == "panel":
                    identity = row["evidence"]["fingerprint"]
                    if identity in seen:
                        raise ValueError("duplicate panel recording")
                seen.add(identity)
                rows.append(row)
            except (AttributeError, ImportError, KeyError, TypeError, IndexError, OverflowError, ValueError) as exc:
                raise ValueError(f"{path.relative_to(root)}: {exc}") from exc
    return rows


def recorded_time(value):
    if value is None:
        return "Unrecorded"
    if not isinstance(value, str):
        raise ValueError("invalid record timestamp")
    if re.fullmatch(r"\d{8}T\d{6}Z", value):
        return datetime.strptime(value, "%Y%m%dT%H%M%SZ").isoformat(" ")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return datetime.strptime(value, "%Y-%m-%d").date().isoformat()
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("record timestamp requires a UTC offset")
    return stamp.astimezone(timezone.utc).replace(tzinfo=None).isoformat(" ")


def markdown_index(records):
    # Include source fingerprints so a change to a measurement also invalidates the index.
    evidence = [r["evidence"] for r in records]
    fingerprint = hashlib.sha256("".join(e["sha256"] for e in evidence).encode()).hexdigest()
    lines = ["# AXON measurement profiles", "",
             f"These {len(records)} observations link to the original JSON files. "
             "A complete run can include missed deadlines. "
             "Measurements never change settings. [Runtime policies](../profiles/) require separate review.", "",
             f"<!-- Generated by tools/profile_catalog.py --write-index. Source digest {fingerprint} -->"]
    for kind in FOLDERS:
        rows = [e for e in evidence if e["kind"] == kind]
        if not rows:
            continue
        lines.extend(["", f"## {HEADINGS[kind]} ({len(rows)})", "",
                      "| Target | Status | Recorded (UTC) |", "|---|---|---|"])
        for e in rows:
            status = "quick" if e.get("quick") else e["status"]
            if status not in ("quick", "complete", "incomplete", "historical"):
                raise ValueError("invalid recording status")
            lines.append(f"| [{e['target']}]({e['path']}) | {status} | {recorded_time(e['recorded_utc'])} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT, help="benchmarks directory")
    parser.add_argument("--kind", choices=FOLDERS)
    parser.add_argument("--target")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true")
    output.add_argument("--write-index", action="store_true", help="generate PROFILES.md in the benchmark directory")
    output.add_argument("--check-index", action="store_true", help="verify PROFILES.md without writing")
    args = parser.parse_args()
    if (args.write_index or args.check_index) and (args.kind is not None or args.target is not None):
        parser.error("the full index cannot be filtered by --kind or --target")
    try:
        records = catalog(args.root, args.target, args.kind)
        if args.write_index or args.check_index:
            path = args.root / "PROFILES.md"
            expected = markdown_index(records).encode("utf-8")
            if args.write_index:
                path.write_bytes(expected)
            elif not path.is_file() or path.read_bytes() != expected:
                raise ValueError("missing or stale PROFILES.md, regenerate with --write-index")
            print(f"PROFILES.md contains {len(records)} measurement records.")
            return
        if args.json:
            print(json.dumps(records, indent=2, allow_nan=False))
            return
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print("Kind     Status       Architecture    Source")
    for record in records:
        hardware, evidence = record["hardware"], record["evidence"]
        arch = hardware.get("arch") or hardware.get("machine") or "unknown"
        status = "quick" if evidence.get("quick") else evidence["status"]
        print(f"{evidence['kind']:8} {status:12} {arch:15} {evidence['path']}")
    print(f"{len(records)} measurement records. This index does not apply runtime settings.")


if __name__ == "__main__":
    main()
