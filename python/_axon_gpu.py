"""Opt-in policies for prepared operations on resident CUDA arrays."""
import hashlib
import json
import os
import stat
from pathlib import Path
from functools import lru_cache
from types import MappingProxyType
from statistics import median

SCHEMA = "axon.cuda-policy.v1"
FLAGS = {"masked_pool": 1, "transpose": 2, "gemm": 4, "gemv": 8}
KERNELS = {"masked_pool": "masked_pool_parallel", "transpose": "transpose_tiled",
           "gemm": "cublaslt", "gemv": "l2_window"}
POOL_KERNELS = {1: "masked_pool_parallel", 16: "masked_pool_fused_64",
                32: "masked_pool_fused_128", 64: "masked_pool_fused_256"}
EXEC_SCHEMA = "axon.cuda-execution.v1"
INSTALL_SCHEMA = "axon.cuda-installation.v1"
# Increment when admission or numerical semantics change.
REVIEW_REVISION = 1
LT_FIELDS = ("algorithm", "slot", "budget_bytes", "workspace_bytes", "alignment_bytes",
             "lda", "ldb", "ldc", "compute", "tile", "stages", "split_k", "reduction",
             "swizzle", "custom", "config_key")
FIELDS = ("device_key", "name", "major", "minor", "driver_api", "build_api", "total_sms",
          "green", "mapped_io", "latency_polls", "l2_limit_bytes", "l2_capacity_bytes")


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def seal(doc):
    return {**doc, "fingerprint": digest({k: v for k, v in doc.items() if k != "fingerprint"})}


def boot():
    return digest(Path("/proc/sys/kernel/random/boot_id").read_text().strip())


def _mapped_library(name):
    """Use already mapped libraries only. Avoid guessing when several versions are present."""
    import ctypes
    try:
        with open("/proc/self/maps", encoding="utf8", errors="replace") as maps:
            paths = {line.split(maxsplit=5)[-1].strip() for line in maps if f"/lib{name}.so" in line}
        if len(paths) == 1:
            return ctypes.CDLL(paths.pop(), mode=os.RTLD_NOLOAD)
    except (AttributeError, OSError):
        pass
    return None


def lt_version():
    import ctypes
    get = getattr(_mapped_library("cublasLt"), "cublasLtGetVersion", None)
    if get:
        get.restype = ctypes.c_size_t
        return get()
    return None


def libraries():
    import ctypes
    get = getattr(_mapped_library("cublas"), "cublasGetProperty", None)
    version = []
    if get:
        for prop in (0, 1, 2):
            field = ctypes.c_int()
            if get(prop, ctypes.byref(field)) != 0:
                version = []
                break
            version.append(field.value)
    return dict(cublas=version, cublaslt=lt_version())


def identity(ctx):
    import axon
    details = json.loads(ctx.diagnostics())["cuda"]
    result = {k: details[k] for k in FIELDS}
    version = Path("/proc/driver/nvidia/version")
    result.update(runtime=axon.runtime_build_id, math=axon.math_build_id,
                  driver=digest(version.read_text()) if version.is_file() else None,
                  environment=digest({k: v for k, v in os.environ.items()
                                      if k.startswith(("CUBLAS_", "NVIDIA_TF32_", "CUDA_MPS_"))}))
    return result


def host_conditions():
    import sys
    import numpy as np
    return dict(cpus=sorted(os.sched_getaffinity(0)), python=list(sys.version_info[:3]), numpy=np.__version__,
                threads={k: os.getenv(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})


def check(test):
    if not test:
        raise ValueError("invalid CUDA measurement policy")


def positive(n):
    return type(n) is int and 0 < n < (1 << 63)


def batch_key(m, k, n, *, batch, slots, mode, ownership, visibility, weight, layout,
              calls, budget, pinned_budget):
    """Exact host-batch identity, deliberately outside the resident rule namespace."""
    check(all(positive(x) for x in (m, k, n, batch, calls)) and type(slots) is int and slots in (1, 2))
    check(all(isinstance(x, str) and x for x in (mode, ownership, visibility, weight, layout)))
    check(all(x is None or type(x) is int and 0 <= x < 2**64 for x in (budget, pinned_budget)))
    return digest(["axon.cuda-batch.f32", m, k, n, batch, slots, mode, ownership, visibility,
                   weight, layout, calls, budget, pinned_budget])


def workspace_exhausted(error):
    return isinstance(error, MemoryError) or str(error) in (
        "cuMemAlloc: out of memory", "cuMemAlloc: CUDA_ERROR_OUT_OF_MEMORY")


def lt_signature(info):
    return digest({k: info[k] for k in LT_FIELDS})


def valid_digest(v):
    return isinstance(v, str) and len(v) == 64 and set(v) <= set("0123456789abcdef")


def kernel_name(op, flags):
    if op == "masked_pool":
        return POOL_KERNELS[flags]
    return KERNELS[op]


def check_flags(op, flags):
    check(type(flags) is int)
    if op == "gemm":
        check(flags >= 0 and flags & ~0x17ff04 == 0 and flags & 4 and
              (flags >> 8 & 255) <= 8 and (flags >> 16 & 7) <= 5)
    elif op == "masked_pool":
        check(flags in POOL_KERNELS)
    else:
        check(flags == FLAGS[op])


def check_key(key):
    op, bits, m, k, n, calls = key
    check(op in FLAGS and type(bits) is int and bits in (32, 64)
          and all(positive(v) for v in (m, k, n, calls)))
    check((op != "gemv" or n == 1) and (op != "gemm" or n > 1) and
          (op != "transpose" or n == m))


def flags_for(op, decision):
    if op == "gemm" and len(decision) == 5:
        return decision[3]
    if op == "masked_pool" and decision != -1:
        return decision
    return FLAGS[op]


def reject_reasons(case):
    """Compare matched totals including preparation. Unavailable kernels never win."""
    op, bits, m, k, n, calls = case["key"]
    check_key(case["key"])
    flags = case.get("flags", FLAGS[op])
    check_flags(op, flags)
    pairs = case["pairs"]
    check(isinstance(pairs, list) and 0 < len(pairs) <= 100)
    check(type(case["algorithm"]) is int and type(case["verified"]) is bool)
    for pair in pairs:
        check(len(pair) == 2)
        for row in pair:
            check(all(positive(row[v]) for v in ("total_ns", "prepare_ns", "p50_ns", "p99_ns")))
            check(row["total_ns"] >= row["prepare_ns"] and row["p50_ns"] <= row["p99_ns"] and
                  type(row["over_ms"]) is int and 0 <= row["over_ms"] <= calls)
    if op == "gemm" and case["kernel"] == "cublaslt":
        info = case["algorithm_info"]
        check(info["backend"] == "cublaslt" and info["algorithm"] == case["algorithm"]
              and case["algorithm"] >= 0 and type(info["workspace_bytes"]) is int
              and info["workspace_bytes"] >= 0)
    if op != "gemm":
        check(case["algorithm"] == -1)
    base, trial = zip(*pairs)
    def mid(rows, key):
        return median(x[key] for x in rows)
    criteria = {
        "unverified": case["verified"],
        "samples": calls >= 1000 and len(pairs) >= 6 and not len(pairs) % 2,
        "kernel": case["kernel"] == kernel_name(op, flags),
        "wins": sum(t["total_ns"] < b["total_ns"] for b, t in pairs) * 6 >= 5 * len(pairs),
        "total": mid(trial, "total_ns") <= mid(base, "total_ns") * .90,
        "p99": mid(trial, "p99_ns") <= mid(base, "p99_ns") * 1.05,
        "over_ms": sum(t["over_ms"] for t in trial) <= sum(b["over_ms"] for b in base),
    }
    return [reason for reason, ok in criteria.items() if not ok]


def eligible(case):
    return not reject_reasons(case)


def inspect(doc, *, explicit):
    check(doc["schema"] == SCHEMA and doc["fingerprint"] == seal(doc)["fingerprint"])
    runs = doc["runs"]
    check(1 <= len(runs) <= 64 and isinstance(doc["identity"], dict))
    local = doc["scope"] == "local"
    check((local and explicit and len(runs) == 1) or (doc["scope"] == "reviewed" and len(runs) >= 3))
    tokens = {run["boot"] for run in runs}
    check(len(tokens) == len(runs) and all(isinstance(t, str) and len(t) == 64 and
                                          set(t) <= set("0123456789abcdef") for t in tokens))
    winners = None
    versions = []
    for run in runs:
        trials = run["trials"]
        check(2 <= len(trials) <= 32 and all(positive(t["seed"]) for t in trials)
              and len({t["seed"] for t in trials}) == len(trials))
        confirmed = trials[-1].get("mode") == "public_reload"
        check(local or confirmed)
        if confirmed:
            check(len(trials) == 3)
            source = dict(schema=SCHEMA, scope="local", identity=doc["identity"],
                          runs=[dict(boot=run["boot"], trials=trials[:2])])
            check(trials[-1]["source"] == digest(source))
            versions.append(trials[-1]["libraries"])
            check(versions[-1] == versions[0])
        for trial in trials:
            passed = {}
            seen = set()
            check(0 < len(trial["cases"]) <= 1024)
            for case in trial["cases"]:
                key = tuple(case["key"])
                check(key not in seen)
                seen.add(key)
                if eligible(case):
                    if key[0] == "gemm":
                        if positive(case.get("lt_version")):
                            info = case["algorithm_info"]
                            decision = (case["algorithm"], info["workspace_bytes"], case["lt_version"])
                            flags = case.get("flags", 4)
                            if "config_key" in info or flags != 4:
                                check(info["config_key"] and (not (flags >> 8 & 255) or
                                      (flags >> 8 & 255) == info["slot"]))
                                decision += (flags, lt_signature(info))
                            passed[key] = decision
                    else:
                        flags = case.get("flags", FLAGS[key[0]])
                        passed[key] = flags if key[0] == "masked_pool" and flags != 1 else -1
            winners = passed if winners is None else {k: v for k, v in winners.items() if passed.get(k) == v}
    if "audited_keys" in doc:
        # Filtering can only remove decisions already identical on every boot.
        keys = [tuple(k) for k in doc["audited_keys"]]
        check(not local and keys == sorted(set(keys)) and all(k in winners for k in keys))
        winners = {k: winners[k] for k in keys}
    return winners


def compile_policy(doc):
    """Produce a small, reproducible decision table from a verified observation."""
    winners = inspect(doc, explicit=True)
    runs = doc["runs"]
    check(all(r["trials"][-1].get("mode") == "public_reload" for r in runs))
    versions = [t["libraries"] for r in runs for t in r["trials"] if "libraries" in t]
    check(versions and all(v == versions[0] for v in versions))
    admission = {"admission": doc["admission"]} if "admission" in doc else {}
    return seal(dict(schema=EXEC_SCHEMA, revision=REVIEW_REVISION, source=doc["fingerprint"], **admission,
                     identity=doc["identity"], scope=doc["scope"], boots=[r["boot"] for r in runs],
                     libraries=versions[0], layout="packed_resident", precision="strict",
                     rules=[[list(key), list(value) if isinstance(value, tuple) else value]
                            for key, value in sorted(winners.items())]))


def unpack_policy(doc, explicit):
    check(doc["schema"] == EXEC_SCHEMA and type(doc["revision"]) is int and
          doc["revision"] == REVIEW_REVISION and
          doc["fingerprint"] == seal(doc)["fingerprint"] and valid_digest(doc["source"]))
    check(doc["layout"] == "packed_resident" and doc["precision"] == "strict")
    boots = doc["boots"]
    check(isinstance(boots, list) and len(set(boots)) == len(boots) and all(map(valid_digest, boots)))
    check((doc["scope"] == "local" and explicit and len(boots) == 1) or
          (doc["scope"] == "reviewed" and 3 <= len(boots) <= 64))
    check(isinstance(doc["libraries"], dict) and isinstance(doc["identity"], dict))
    rules = {}
    check(isinstance(doc["rules"], list) and len(doc["rules"]) <= 1024)
    for fields, value in doc["rules"]:
        key = tuple(fields)
        check_key(key)
        check(key not in rules and key[-1] >= 1000)
        op = key[0]
        if op == "gemm":
            check(isinstance(value, list) and len(value) in (3, 5))
            value = tuple(value)
            check(all(type(v) is int and v >= 0 for v in value[:2]) and positive(value[2]))
            check(value[2] == doc["libraries"]["cublaslt"])
            check(len(value) == 3 or valid_digest(value[4]))
        else:
            check(type(value) is int and (value == -1 or op == "masked_pool" and value in (16, 32, 64)))
        check_flags(op, flags_for(op, value))
        rules[key] = value
    return rules


def installed_table(bundle):
    """Check the offline installer's compact receipt, using a trusted directory."""
    check(bundle["schema"] == INSTALL_SCHEMA and bundle["fingerprint"] == seal(bundle)["fingerprint"])
    doc, receipt = bundle["table"], bundle["receipt"]
    check(doc["scope"] == "reviewed" and receipt["execution"] == doc["fingerprint"]
          and receipt["source"] == doc["source"] and receipt["device"] == digest(doc["identity"])
          and receipt["libraries"] == digest(doc["libraries"]) and valid_digest(receipt["tools"]))
    records, final = receipt["records"], receipt["final"]
    check(doc["admission"]["tools"] == receipt["tools"] and doc["admission"]["host"]["cpus"])
    check(doc["admission"]["records"] == [r["summary"] for r in records]
          and all(valid_digest(r["summary"]) for r in records))
    check([r["boot"] for r in records] == doc["boots"])
    check(final["execution"] == doc["fingerprint"] and final["passed"] == len(doc["rules"]) > 0)
    for record in [*records, final]:
        check(all(valid_digest(record[k]) for k in
                  ("boot", "manifest", "evidence", "execution", "replay", "audit", "timings")))
        check(type(record["passed"]) is int and record["passed"] >= len(doc["rules"]))
    for field in ("manifest", "evidence", "replay", "audit"):
        check(len({r[field] for r in [*records, final]}) == len(records) + 1)
    return doc


def _decode(raw, explicit):
    doc = json.loads(raw)
    if doc["schema"] == INSTALL_SCHEMA:
        doc = installed_table(doc)
    elif not explicit:
        # Environment and directory discovery require a verified installation.
        check(False)
    return doc


@lru_cache(maxsize=8)
def _compact(pid, raw, explicit):
    # The cache never retains context pointers, user arrays or execution plans.
    # Validate identity/boot/versions separately for every Runtime.
    doc = _decode(raw, explicit)
    return doc, MappingProxyType(unpack_policy(doc, explicit))


def load(path, ctx, explicit):
    try:
        with Path(path).open("rb") as f:
            info = os.fstat(f.fileno())
            check(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= 16 * 1024**2)
            raw = f.read(info.st_size + 1)
        check(len(raw) == info.st_size)
        if len(raw) <= 512 * 1024 and EXEC_SCHEMA.encode() in raw:
            doc, winners = _compact(os.getpid(), raw, explicit)
            token = doc["boots"][0]
            versions = [doc["libraries"]]
        else:
            doc = _decode(raw, explicit)
            if doc["schema"] == EXEC_SCHEMA:
                winners = unpack_policy(doc, explicit)
                token = doc["boots"][0]
                versions = [doc["libraries"]]
            else:
                winners = inspect(doc, explicit=explicit)
                token = doc["runs"][0]["boot"]
                versions = [t["libraries"] for r in doc["runs"] for t in r["trials"] if "libraries" in t]
        if "admission" in doc and doc["admission"]["host"] != host_conditions():
            return {}, "host_mismatch"
        if doc["identity"] != identity(ctx):
            return {}, "device_mismatch"
        if doc["scope"] == "local" and token != boot():
            return {}, "boot_mismatch"
        if versions and (versions[0] != libraries() or any(v != versions[0] for v in versions)):
            return {}, "library_mismatch"
        if any(k[0] == "gemm" for k in winners):
            version = versions[0]["cublaslt"] if versions else lt_version()
            winners = {k: v for k, v in winners.items() if k[0] != "gemm" or v[2] == version}
        return winners, doc["scope"]
    except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError, RecursionError) as error:
        if explicit:
            raise ValueError("cannot load CUDA measurement policy") from error
        return {}, "invalid"


def select(rt, ctx, op, a, n, calls):
    if not rt._gpu_profile and not rt._gpu_directory:
        return 0, -1
    if rt._gpu_rules is None or rt._gpu_pid != os.getpid():
        path = rt._gpu_profile
        if not path:
            key = json.loads(ctx.diagnostics())["cuda"]["device_key"]
            path = Path(rt._gpu_directory) / (str(key) + ".json")
            if not path.is_file():
                rt._gpu_rules, rt.gpu_profile_status = {}, "missing"
                rt._gpu_pid = os.getpid()
                return 0, -1
        rules, status = load(path, ctx, rt._gpu_explicit)
        rt._gpu_pid = os.getpid()
        rt._gpu_rules, rt.gpu_profile_status = rules, status
    key = (op, a.dtype.itemsize * 8, *a.shape, n, calls)
    algo = rt._gpu_rules.get(key)
    return (flags_for(op, algo), algo) if algo is not None else (0, -1)
