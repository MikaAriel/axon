#!/usr/bin/env python3
"""Read validated AXON measurement profiles. Each row describes one original file.

This index never selects a runtime setting or writes to a profile directory.
Unset fields remain null. A complete measurement can include missed deadlines.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import device_profile
import rt_scaling

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
FOLDERS = {"device": "devices", "rt": "rt-scaling", "python": "python"}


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
    if doc["target"] != path.parent.name:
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
    else:
        if doc["schema"] != "axon.python-profile.v1":
            raise ValueError("unexpected Python profile schema")
        parts = python_record(doc)
        when = doc["created_utc"]
        if when != path.stem:
            raise ValueError("filename differs from profile UTC timestamp")
    hardware, runtime, numeric, python, rt = parts
    evidence = dict(kind=kind, schema=doc["schema"], path=path.relative_to(root).as_posix(),
                    target=doc["target"], recorded_utc=when, status=doc.get("status", "complete"),
                    sha256=hashlib.sha256(raw).hexdigest())
    if doc["schema"] == "axon.device-history.v1":
        evidence["limitations"] = doc["limitations"]
    if kind == "python":
        evidence["boot_token"] = doc["boot_token"]
        evidence["quick"] = doc["quick"]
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
                seen.add(identity)
                rows.append(row)
            except (AttributeError, ImportError, KeyError, TypeError, IndexError, OverflowError, ValueError) as exc:
                raise ValueError(f"{path.relative_to(root)}: {exc}") from exc
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT, help="benchmarks directory")
    parser.add_argument("--kind", choices=FOLDERS)
    parser.add_argument("--target")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        records = catalog(args.root, args.target, args.kind)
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
