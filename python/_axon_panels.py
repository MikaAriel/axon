"""Shape- and environment-bound panel choices. No file or benchmark work in execute()."""
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys
import sysconfig
import tempfile
from time import perf_counter_ns

from _axon_environment import _arm_acpi_key, get_boot_token

VARIANTS = ("default", "tile6", "tile3x16", "padded", "prefetch2", "prefetch4", "prefetch8")
SCHEMA = "axon.panel-policy.v1"
_CPU_NAMES = ("hardware_key", "model", "arch", "abi")
_CPU_FLAGS = ("avx2", "fma", "neon", "hypervisor")
_CPU_SIZES = ("l1d_bytes", "l1d_sets", "l1d_ways", "l1d_line_bytes", "l2_bytes")


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def _hardware(rt):
    """Use the same Linux ARM ACPI identity as Python workload profiles."""
    info = rt._hardware()
    if (info["hardware_key"] or info["arch"] != "aarch64" or sys.platform != "linux"
            or sysconfig.get_platform() != "linux-aarch64"):
        return info
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text().splitlines()
    except OSError:
        return info
    key = _arm_acpi_key(sorted(info["cpus"]), cpuinfo)
    return dict(info, hardware_key=key)


def _key(rt, a, b, out, calls):
    import axon
    import numpy as np
    h = _hardware(rt)
    return dict(hardware={k: h[k] for k in _CPU_NAMES + _CPU_FLAGS + _CPU_SIZES},
                math=axon.math_build_id, runtime=axon.runtime_build_id,
                interpreter=sys.implementation.cache_tag, numpy=np.__version__, kernel=os.uname().release,
                build=rt._planner_id(), affinity=sorted(os.sched_getaffinity(0)),
                policy=rt.policy, precision=a.itemsize * 8, calls=calls,
                a=list(a.shape), b=list(b.shape), out=list(out.shape),
                offsets=[x.ctypes.data % 64 for x in (a, b, out)],
                strides=[list(x.strides) for x in (a, b, out)], constant_b=True)


def _validate_key(key):
    names = ("math", "runtime", "interpreter", "numpy", "kernel", "build")
    cpu = key["hardware"]
    cpus = key["affinity"]
    if (set(key) != {*names, "hardware", "affinity", "policy", "precision", "calls", "a", "b",
                     "out", "offsets", "strides", "constant_b"}
            or not all(isinstance(key[s], str) and key[s] for s in names)
            or not re.fullmatch("[0-9a-f]{64}", key["build"])
            or set(cpu) != set(_CPU_NAMES + _CPU_FLAGS + _CPU_SIZES)
            or not all(isinstance(cpu[s], str) and cpu[s] for s in _CPU_NAMES)
            or not all(type(cpu[s]) is bool for s in _CPU_FLAGS)
            or not all(type(cpu[s]) is int and cpu[s] >= 0 for s in _CPU_SIZES)
            or not cpus or not all(type(c) is int and c >= 0 for c in cpus)
            or cpus != sorted(set(cpus))):
        raise ValueError("invalid panel environment")
    shapes = [key[x] for x in ("a", "b", "out")]
    if (type(key["precision"]) is not int or key["precision"] not in (32, 64)
            or key["constant_b"] is not True or type(key["calls"]) is not int
            or not 20 <= key["calls"] < 2**63 or key["policy"] not in ("auto", "latency", "throughput")
            or any(len(s) != 2 or any(type(d) is not int or d <= 0 for d in s) for s in shapes)
            or key["a"][1] != key["b"][0] or key["out"] != [key["a"][0], key["b"][1]]):
        raise ValueError("invalid panel workload")
    unit = key["precision"] // 8
    if (len(key["offsets"]) != 3 or any(type(o) is not int or o % unit or not 0 <= o < 64
                                       for o in key["offsets"])
            or key["strides"] != [[s[1]*unit, unit] for s in shapes]
            or not all(type(t) is int for pair in key["strides"] for t in pair)):
        raise ValueError("invalid panel layout")


def _winner(key, rows):
    """Use uncertainty conservatively. A rule covers only its measured call count."""
    if not isinstance(rows, dict) or not {"plain", "default"} <= rows.keys():
        raise ValueError("missing panel control")
    count = key["calls"]
    scores = {}
    rounds = len(rows["default"]["execute_ns"])
    if not 3 <= rounds <= 101:
        raise ValueError("invalid panel rounds")
    for name, row in rows.items():
        times, prep = row["execute_ns"], row["prepare_ns"]
        if (name not in ("plain", *VARIANTS) or set(row) != {"execute_ns", "prepare_ns"}
                or len(times) != rounds or not isinstance(times, list)
                or any(type(t) is not int or not 0 < t < 2**63 for t in [prep, *times])):
            raise ValueError("invalid panel timings")
        samples = [t * count + prep for t in times]
        score = {"latency": max, "throughput": statistics.mean, "auto": statistics.median}[key["policy"]]
        scores[name] = score(samples), samples
    baseline, ref = scores["plain"]
    eligible = [k for k, (cost, samples) in scores.items() if cost <= baseline * .95
                and sum(t < control for t, control in zip(samples, ref)) * 3 >= rounds * 2]
    return min(eligible, key=lambda k: (scores[k][0], k), default="plain")


def _check(record):
    if (set(record) != {"schema", "scope", "fingerprint", "key", "runs", "winner"}
            or record["schema"] != SCHEMA or record["fingerprint"] != digest(
            {k: v for k, v in record.items() if k != "fingerprint"})):
        raise ValueError("invalid panel fingerprint")
    local = record["scope"] == "local"
    if not local and record["scope"] != "reviewed":
        raise ValueError("invalid panel scope")
    runs = record["runs"]
    _validate_key(record["key"])
    if not isinstance(runs, list) or (len(runs) != 1 if local else len(runs) < 3):
        raise ValueError("three independent boots required")
    boots = {r["boot"] for r in runs}
    if len(boots) != len(runs) or any(not isinstance(b, str) or len(b) != 64
                                      or any(c not in "0123456789abcdef" for c in b) for b in boots):
        raise ValueError("missing or duplicate boot token")
    for run in runs:
        if (set(run) != {"boot", "rows"} or set(run["rows"]) != set(runs[0]["rows"])
                or len(run["rows"]["plain"]["execute_ns"]) != len(runs[0]["rows"]["plain"]["execute_ns"])
                or _winner(record["key"], run["rows"]) != record["winner"]):
            raise ValueError("inconsistent panel recommendation")
    return record["winner"]


def check(record):
    try:
        return _check(record)
    except (KeyError, TypeError, IndexError, OverflowError, RecursionError) as exc:
        raise ValueError("malformed panel record") from exc


def review(records):
    for record in records:
        check(record)
    if not records or any(r["scope"] != "local" or r["key"] != records[0]["key"] for r in records):
        raise ValueError("expected local panel profiles for exactly one environment and workload")
    doc = dict(schema=SCHEMA, scope="reviewed", key=records[0]["key"],
               runs=[r["runs"][0] for r in records], winner=records[0]["winner"])
    doc["fingerprint"] = digest(doc)
    check(doc)
    return doc


def _load(path, key, local):
    try:
        if not path.is_file() or path.stat().st_size > 1024 * 1024:
            return None
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record["scope"] != ("local" if local else "reviewed") or record["key"] != key
                or (local and record["runs"][0]["boot"] != get_boot_token())):
            return None
        check(record)
        return record
    except (ValueError, TypeError, KeyError, IndexError, OSError, RecursionError, OverflowError):
        return None


def _save(path, record):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False) as f:
        try:
            json.dump(record, f, sort_keys=True, allow_nan=False)
            f.flush()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def _measure(rt, ctx, key, choices):
    """Use only private examples. Bound both simultaneous bytes and the number of trials."""
    import axon
    import numpy as np
    started = perf_counter_ns()
    m, k, n = key["a"][0], key["b"][0], key["b"][1]
    dtype = np.dtype("float64" if key["precision"] == 64 else "float32")
    unit = dtype.itemsize
    allowed_us, allowed_bytes = rt._budgets
    stop = started + (allowed_us or 50000) * 1000
    count = key["calls"]
    rounds = rt._rounds
    if not get_boot_token() or m < 1 or k > (1 << 20):
        return None, "unknown_environment"
    # No growth of the caller's pool, no user input or output used by calibration.
    if ((m*k + k*n + m*n)*unit + 192
            + sum(c["packed_bytes"] for c in choices.values() if c) > allowed_bytes):
        return None, "memory_budget"
    def scratch(length):
        return axon.BufferPool(length * unit, 1, budget_bytes=rt._budget).empty((length,), dtype=dtype)
    def example(shape, offset):
        items = shape[0] * shape[1]
        shift = offset // unit
        return scratch(items + 64 // unit)[shift:shift+items].reshape(shape)
    left, right, dest = [example(shape, offset) for shape, offset in
                         zip(((m,k), (k,n), (m,n)), key["offsets"])]
    left.fill(1)
    right.fill(1)
    right[0,0] = 2
    right.flags.writeable = False
    plans, rows = {}, {}
    for name, info in choices.items():
        if perf_counter_ns() >= stop:
            return None, "time_budget"
        begin = perf_counter_ns()
        packing = None
        if info:
            block = scratch(info["packed_bytes"] // unit)
            packing = ("shared", axon._pack_constant(ctx, right, block, m, name))
        plan = axon.prepare_matmul(left, right, dest, provider="axon", _context=ctx,
                                   expected_calls=count, _packing=packing)
        rows[name] = dict(prepare_ns=perf_counter_ns() - begin, execute_ns=[])
        plans[name] = plan
        dest.fill(0)
        plan.execute()
        if (dest[:, 0].min() != k+1 or dest[:, 0].max() != k+1 or
                dest[:, 1:].min() != k or dest[:, 1:].max() != k):
            raise RuntimeError("panel trial produced an invalid output")
        if name == "plain" and not rt._calibrate:
            # Estimate search cost from a warm control before reserving any panels.
            start = perf_counter_ns()
            plan.execute()
            one = max(1, perf_counter_ns() - start)
            projected = one * len(choices) * (rounds+1)
            if one * count // 10 <= projected + (perf_counter_ns() - started):
                return None, "cost_unprofitable"
            if perf_counter_ns() + projected > stop:
                return None, "time_budget"
    names = list(plans)
    for i in range(rounds):
        order = names[i % len(names):] + names[:i % len(names)]
        for name in order if i % 2 == 0 else reversed(order):
            begin = perf_counter_ns()
            if begin >= stop:
                return None, "time_budget"
            plans[name].execute()
            rows[name]["execute_ns"].append(perf_counter_ns() - begin)
    if perf_counter_ns() > stop:
        return None, "time_budget"
    record = dict(schema=SCHEMA, scope="local", key=key,
                  runs=[dict(boot=get_boot_token(), rows=rows)], winner=_winner(key, rows))
    record["fingerprint"] = digest(record)
    check(record)
    return record, "measured"


def select(rt, ctx, a, b, out, calls, skip=None):
    import axon
    m, k, n = a.size // b.shape[0], b.shape[0], b.shape[1]
    args = (ctx, a.itemsize * 8, m, k, n)
    base = axon._panel_info(*args, "default")
    if not base:
        return None, "unsupported"
    if rt.realtime:
        return base, "realtime"
    if not rt._panel_enabled or a.ndim != 2 or min(m, n, k) < 2:
        return base, "portable"
    eligible = rt._calibrate or rt._tune or (rt.policy != "latency" and calls >= 1000)
    if not (rt._directory or rt._panel_catalog or rt._panel_cache or eligible):
        return base, "portable"
    key = _key(rt, a, b, out, calls)
    if key["affinity"] != sorted(rt._hardware()["cpus"]):
        return base, "affinity_changed"
    if not all(key["hardware"][s] for s in _CPU_NAMES):
        return base, "unknown_environment"
    tag = digest(key)
    path = Path(rt._directory, "panel-" + tag + ".json") if rt._directory else None
    record = rt._panel_cache.get(tag)
    reason = "cached"
    if record is None and rt._panel_catalog:
        record = _load(Path(rt._panel_catalog, tag + ".json"), key, False)
        reason = "reviewed"
    if record is None and path:
        record = _load(path, key, True)
        reason = "local"
    if record is None:
        if rt._only or skip or not eligible or calls < 20:
            return base, skip or ("cache_only" if rt._only else "portable")
        variants = {name: axon._panel_info(*args, name) for name in VARIANTS}
        choices = {"plain": None, **{name: info for name, info in variants.items() if info}}
        try:
            record, reason = _measure(rt, ctx, key, choices)
        except MemoryError:
            return base, "memory_budget"
        if record is None:
            return base, reason
        if path:
            try:
                _save(path, record)
            except OSError:
                reason = "measured_not_saved"
    if rt._cache_size:
        rt._panel_cache[tag] = record
        rt._panel_cache.move_to_end(tag)
        if len(rt._panel_cache) > rt._cache_size:
            rt._panel_cache.popitem(last=False)
    rt._last_panel = record
    if record["winner"] == "plain":
        return None, reason
    winner = axon._panel_info(*args, record["winner"])
    return (winner, reason) if winner else (base, "unsupported")
