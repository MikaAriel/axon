#!/usr/bin/env python3
"""Run one CUDA diagnostic workload. Profiling times do not qualify a policy.

Use --probe to print Nsight commands without opening CUDA, --ncu-csv to
check an exported metric table, or run directly to validate the workload.
"""
import argparse
from contextlib import contextmanager
import csv
import ctypes
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import sys
from time import perf_counter_ns


SHAPES = {"gemv": (1024, 1024, 1), "masked_pool": (8, 2945, 32), "gemm": (256, 256, 256),
          "batch": (128, 128, 128)}
VARIANTS = {
    "gemv": {"baseline": 0, "l2": 8},
    "masked_pool": {"baseline": 0, "parallel": 1, "fused64": 16, "fused128": 32, "fused256": 64},
    "gemm": {"baseline": 0, "lt": 4},
    "batch": {"staged": None, "pinned": None, "events": None},
}
POOL = {0: "masked_pool", 1: "masked_pool_parallel", 16: "masked_pool_fused_64",
        32: "masked_pool_fused_128", 64: "masked_pool_fused_256"}
BUDGETS = (4, 0, 1, 4, 16, 32)


def nvtx_library():
    # libnvToolsExt may be provided by the system, the CUDA toolkit or a
    # Python CUDA distribution. No dependency on torch or on a GPU profiler.
    bridge = os.environ.get("AXON_TRACE_NVTX_LIBRARY")
    if bridge:
        lib = ctypes.CDLL(str(Path(bridge).resolve(strict=True)))
        lib.nvtxRangePushA = lib.axonTracePush
        lib.nvtxRangePop = lib.axonTracePop
        lib.nvtxRangePushA.argtypes = [ctypes.c_char_p]
        lib.nvtxRangePop.argtypes = []
        return lib
    candidates = ["libnvToolsExt.so.1", "libnvToolsExt.so", "/usr/local/cuda/lib64/libnvToolsExt.so.1"]
    for path in Path(sys.prefix).glob("lib/python*/site-packages/nvidia/nvtx/lib/libnvToolsExt.so.1"):
        candidates.append(str(path))
    for name in candidates:
        try:
            lib = ctypes.CDLL(name)
            lib.nvtxRangePushA.argtypes = [ctypes.c_char_p]
            lib.nvtxRangePop.argtypes = []
            return lib
        except (OSError, AttributeError):
            pass
    return None


@contextmanager
def mark(nvtx, name):
    if nvtx:
        nvtx.nvtxRangePushA(name.encode("ascii"))
    try:
        yield
    finally:
        if nvtx:
            nvtx.nvtxRangePop()


# Keep all-source and texture-origin reads separate, even if both counters
# are available. The requested raw names must also appear on this device.
L2_PREFIXES = ("lts__t_sectors_op_read", "lts__t_sectors_srcunit_tex_op_read",
               "lts__t_sectors_srcnode_gpc_op_read")
DRAM = ("dram__bytes_read.sum", "dram__bytes_write.sum")
OTHER = ("launch__registers_per_thread", "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
         "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum", "sm__warps_active.avg.pct_of_peak_sustained_active")
CANDIDATES = tuple(prefix + suffix for prefix in L2_PREFIXES for suffix in (".sum", "_lookup_hit.sum")) + DRAM + OTHER


def aggregate(launches, verified_results):
    """Never combine counters from different launch sets or use a partial denominator."""
    def counts(name):
        values = [records.get(name) for records in launches]
        if not values or any(v is None or not v.is_integer() or v < 0 for v in values):
            return None
        return [int(v) for v in values]

    l2 = {}
    for prefix in L2_PREFIXES:
        requests, hits = counts(prefix + ".sum"), counts(prefix + "_lookup_hit.sum")
        if requests and hits and all(h <= r for h, r in zip(hits, requests)):
            total, hit = sum(requests), sum(hits)
            l2[prefix] = dict(hit_sectors=hit, read_sectors=total, hit_ratio=hit / total if total else None)
    read, write = (counts(name) for name in DRAM)
    total = sum(read) + sum(write) if read and write else None
    return dict(l2_reads=l2, dram=dict(read_bytes=sum(read) if read else None,
                write_bytes=sum(write) if write else None, total_bytes=total,
                verified_results=verified_results,
                bytes_per_result=total / verified_results if total is not None and verified_results else None),
                per_launch={name: [records.get(name) for records in launches] for name in OTHER
                            if any(name in records for records in launches)})


def inspect_metrics(source, verified_results=None):
    """Read a long-form NCU details CSV with base units, or a redirected profiler error log."""
    if verified_results is not None and (type(verified_results) is not int or verified_results <= 0):
        raise ValueError("verified_results must be a positive integer")
    names, unavailable, launches = set(), set(), {}
    columns = None
    error = unsupported = missing = False
    with source.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        for row in csv.reader(stream):
            if not row:
                continue
            line = " ".join(row).lower()
            if "err_nvgpuctrperm" in line or "permission to access nvidia gpu performance counters" in line:
                return dict(status="counter_permission_denied")
            if "command not found" in line or "ncu: not found" in line:
                missing = True
            if line.lstrip().startswith(("==", "error:", "warning:", "ncu:")):
                if any(x in line for x in ("not supported", "unsupported", "unknown metric",
                                           "unrecognized metric", "not available on this device")):
                    unsupported = True
                elif "error" in line:
                    error = True
                continue
            row = [field.strip() for field in row]
            if "Metric Name" in row and "Metric Value" in row:
                columns = {field: i for i, field in enumerate(row)}
                continue
            if not columns or len(row) <= max(columns["Metric Name"], columns["Metric Value"]):
                continue

            def field(label):
                index = columns.get(label, len(row))
                return row[index] if index < len(row) else ""

            name, value, unit = field("Metric Name"), field("Metric Value"), field("Metric Unit")
            if not name:
                continue
            # A metric may be repeated in multiple sections for the same launch.
            key = tuple(field(x) for x in ("Process ID", "Device", "Context", "Stream", "ID", "Kernel Name"))
            records = launches.setdefault(key, {})
            if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", value):
                value = value.replace(",", "")
            try:
                numeric = float(value)
            except ValueError:
                numeric = None
            if numeric is None or not math.isfinite(numeric):
                unavailable.add(name)
                numeric = None
            if name not in CANDIDATES:
                if numeric is not None:
                    names.add(name)
                continue
            if (numeric is not None and (numeric < 0 or numeric >= 2**53) or
                    name in DRAM and unit.lower() not in ("", "byte", "bytes", "b") or
                    name.startswith(("lts__", "l1tex__")) and unit.lower() not in ("", "sector", "sectors") or
                    name in records and (records[name] != numeric or not field("ID"))):
                numeric = None
                unavailable.add(name)
            if numeric is not None:
                names.add(name)
            records[name] = numeric
    if missing:
        return dict(status="profiler_unavailable")
    if error:
        return dict(status="profiler_error")
    if unsupported or (not names and unavailable):
        return dict(status="unsupported", unavailable_metrics=sorted(unavailable))
    if len({key[1] for key in launches}) > 1:
        return dict(status="multiple_devices")
    return dict(status="metric_rows_present" if names else "no_metrics",
                numeric_metrics=sorted(names), unavailable_metrics=sorted(unavailable),
                kernels=[key[-1] for key in launches],
                launches=len(launches), **aggregate(list(launches.values()), verified_results))


def guidance(args, nvtx):
    prefix = f"axon-{args.op}-{args.variant}-f{args.bits}-gpu{args.device}"
    app = ["python3", sys.argv[0], "--op", args.op, "--variant", args.variant, "--device", str(args.device),
           "--bits", str(args.bits), "--shape", *map(str, args.shape),
           "--warmup", str(args.warmup), "--calls", str(args.calls)]
    if args.op == "batch":
        prefix += f"-b{args.batch}"
        app += ["--batch", str(args.batch)]
    if args.variant == "lt":
        app += ["--slot", str(args.slot), "--budget-mib", str(args.budget_mib)]
        if args.fixed:
            app.append("--fixed")
    tools = {name: bool(shutil.which(name) or shutil.which(name, path="/usr/local/cuda/bin"))
             for name in ("ncu", "nsys")}
    tool = {name: f"/usr/local/cuda/bin/{name}" if found and not shutil.which(name) else name
            for name, found in tools.items()}
    # Batch launches originate on the native worker, outside the caller's
    # NVTX stack. Its enqueue range also wraps the warm-up batches.
    worker = bool(nvtx and os.environ.get("AXON_TRACE_NVTX_LIBRARY"))
    selected = "axon_execute" if nvtx else None
    if args.op == "batch":
        selected = "axon_pipeline_enqueue" if worker else None
    ranges = ["--nvtx", "--nvtx-include", f"{selected}/"] if selected else []
    ncu = [tool["ncu"], "--replay-mode", "application", "--clock-control", "none", "--cache-control", "none",
           "--section", "MemoryWorkloadAnalysis", "--section", "LaunchStats", "--section", "Occupancy",
           "--section", "WarpStateStats", *ranges, "--export", prefix, *app]
    query = [tool["ncu"], "--query-metrics", "--query-metrics-mode", "all", "--devices", str(args.device)]
    # Nsight Compute only supports a device-dependent subset. Filter the
    # explicit raw metric request using a saved query from the same GPU.
    if args.metric_query:
        available = set(re.findall(r"[a-zA-Z0-9_.]+", args.metric_query.read_text()))
        chosen = [name for name in CANDIDATES if name in available]
        if not chosen:
            raise ValueError("no supported counters in the supplied device metric query")
        ncu[1:1] = ["--metrics", ",".join(chosen)]
    nsys = [tool["nsys"], "profile", "--sample=none", "--cpuctxsw=none", "--trace=cuda,nvtx",
            "--output", prefix, *app]
    return dict(tools=tools, nvtx_library=bool(nvtx), counters="not_collected",
                worker_nvtx=worker and args.op == "batch",
                ncu_scope=selected or "entire_process", ncu_includes_warmup=selected != "axon_execute",
                metric_candidates=CANDIDATES,
                commands=dict(ncu=shlex.join(ncu), nsys=shlex.join(nsys), query_metrics=shlex.join(query),
                              export_csv=f"{tool['ncu']} --import {prefix}.ncu-rep --page details "
                                         f"--print-units base --print-metric-name name --csv > {prefix}.csv"))


def arrays(args):
    import numpy as np
    m, k, n = args.shape
    rng = np.random.default_rng(721003)
    dtype = np.float32 if args.bits == 32 else np.float64

    def matrix(shape):
        return rng.integers(-3, 4, size=shape, dtype=np.int8).astype(dtype)

    a = matrix((m, k))
    if args.op != "masked_pool":
        b = matrix((k, n))
        return [a, b], a @ b
    mask = (rng.random(a.shape) > .2).astype(dtype)
    if m > 1:
        mask[0] = 0
    v = matrix((m * k, n))
    v[mask.ravel() == 0] = np.nan
    a[mask == 0] = np.nan
    weights = np.exp(np.where(mask, a, -np.inf).astype("d"))
    weights /= np.where(mask.any(axis=1), weights.sum(axis=1), 1)[:, None]
    return [a, mask, v], np.einsum("ij,ijk->ik", weights, np.nan_to_num(v).reshape(m, k, n))


def batch_workload(args, nvtx):
    import axon
    import numpy as np
    m, k, n = args.shape
    rng = np.random.default_rng(721003)
    a = rng.integers(-3, 4, (args.batch, m, k), dtype=np.int8).astype(np.float32)
    b = rng.integers(-3, 4, (k, n), dtype=np.int8).astype(np.float32)
    reference = a @ b
    out = np.empty_like(reference)
    with mark(nvtx, "axon_initialize"):
        runtime = axon.Runtime(profile="off", cuda_ordinal=args.device)
    with mark(nvtx, "axon_prepare"):
        plan = runtime.prepare_gemm_pipeline(m, b, slots=2)
    with mark(nvtx, "axon_reserve_worker"):
        plan.reserve_async(args.batch, _transfer=args.variant)
    timings = []
    for i in range(-args.warmup, args.calls):
        # Change inputs between submissions and poison the full destination.
        np.negative(a, out=a)
        np.negative(reference, out=reference)
        out.fill(np.nan)
        with mark(nvtx, "axon_warmup" if i < 0 else "axon_execute"):
            start = perf_counter_ns()
            with mark(nvtx, "axon_batch_submit"):
                ticket = plan.submit(a, out=out)
            with mark(nvtx, "axon_wait_and_publish"):
                published = ticket.wait()
            elapsed = perf_counter_ns() - start
        with mark(nvtx, "axon_verify"):
            if published is not out:
                raise AssertionError("batch result was not published to the requested output")
            np.testing.assert_array_equal(out, reference)
        del ticket
        if i >= 0:
            timings.append(elapsed)
    meta = json.loads(plan.diagnostics())
    applied = meta["transfer"] == args.variant and meta["slots"] == 2
    with mark(nvtx, "axon_release"):
        del plan, runtime
    return dict(status="ok" if applied else "candidate_unavailable", verified=True,
                verified_results=args.calls * args.batch, verified_warmup_results=args.warmup * args.batch,
                verified_elements=args.calls * int(out.size), synchronized_host_ns=sum(timings),
                submit_wait_ns=timings, plan=meta)


def workload(args, nvtx):
    if args.op == "batch":
        return batch_workload(args, nvtx)
    import axon
    import numpy as np
    flags = VARIANTS[args.op][args.variant]
    if args.variant == "lt":
        flags |= args.slot << 8 | BUDGETS.index(args.budget_mib) << 16 | int(args.fixed) << 20
    host, ref = arrays(args)
    with mark(nvtx, "axon_initialize"):
        runtime = axon.Runtime(profile="off", cuda_ordinal=args.device)
        ctx = runtime.cuda
    with mark(nvtx, "axon_upload"):
        operands = [ctx.upload(x) for x in host]
        dest = ctx.empty(ref.shape, host[0].dtype)
    with mark(nvtx, "axon_prepare"):
        if args.op == "masked_pool":
            plan = ctx._prepare_row(args.op, *operands, out=dest, _flags=flags)
        else:
            plan = ctx.prepare_matmul(*operands, out=dest, _flags=flags)
    with mark(nvtx, "axon_warmup"):
        for _ in range(args.warmup):
            plan.execute()
    with mark(nvtx, "axon_reset"):
        dest.copy_from(np.full(ref.shape, np.nan, dtype=host[0].dtype))
    before = json.loads(ctx.diagnostics())["cuda"]
    with mark(nvtx, "axon_execute"):
        start = perf_counter_ns()
        for _ in range(args.calls):
            plan.execute()
        elapsed = perf_counter_ns() - start
    after = json.loads(ctx.diagnostics())["cuda"]
    meta = json.loads(plan.diagnostics())
    with mark(nvtx, "axon_download"):
        actual = plan.out.to_host()
    with mark(nvtx, "axon_verify"):
        if args.op == "masked_pool":
            tol = 2e-5 if args.bits == 32 else 2e-12
            np.testing.assert_allclose(actual, ref, rtol=tol, atol=tol, equal_nan=False)
        else:
            np.testing.assert_array_equal(actual, ref)
    windows = after["l2_windows"] - before["l2_windows"]
    if args.op == "gemv":
        applied = windows == (args.calls if flags else 0)
    elif args.op == "gemm":
        applied = meta["gemm"]["backend"] == ("cublaslt" if flags else "cublas")
        if args.slot:
            applied &= meta["gemm"]["slot"] == args.slot
    else:
        applied = meta["operator_kernels"][0] == POOL[flags]
    with mark(nvtx, "axon_release"):
        del plan, operands, dest, ctx, runtime
    return dict(status="ok" if applied else "candidate_unavailable", verified=True, flags=flags,
                synchronized_host_ns=elapsed, l2_windows=windows,
                l2_skipped=after["l2_skipped"] - before["l2_skipped"],
                device_name=after["name"], l2_limit_bytes=after["l2_limit_bytes"], plan=meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--probe", action="store_true")
    mode.add_argument("--ncu-csv", type=Path)
    parser.add_argument("--verified-results", type=int, help="verified output matrices covered by the NCU report")
    parser.add_argument("--metric-query", type=Path, help="saved output of ncu --query-metrics --query-metrics-mode all")
    parser.add_argument("--op", choices=SHAPES, default="gemv")
    parser.add_argument("--variant", help="baseline, l2, parallel, fused64/128/256, lt, staged, pinned, events")
    parser.add_argument("--batch", type=int, help="matrices per batch request (default 8)")
    parser.add_argument("--bits", type=int, choices=(32, 64), default=32)
    parser.add_argument("--shape", type=int, nargs=3, metavar=("M", "K", "N"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--calls", type=int, default=1)
    parser.add_argument("--slot", type=int, choices=range(9), default=0)
    parser.add_argument("--budget-mib", type=int, choices=(0, 1, 4, 16, 32), default=4)
    parser.add_argument("--fixed", action="store_true")
    args = parser.parse_args()
    if args.verified_results is not None and (not args.ncu_csv or args.verified_results <= 0):
        parser.error("--verified-results requires --ncu-csv and a positive count")
    if args.ncu_csv:
        try:
            result = inspect_metrics(args.ncu_csv, args.verified_results)
        except (OSError, csv.Error):
            result = dict(status="metric_table_unavailable")
        print(json.dumps(result))
        return 0 if result["status"] == "metric_rows_present" else 77
    args.shape = args.shape or SHAPES[args.op]
    if args.variant is None:
        args.variant = "events" if args.op == "batch" else "baseline"
    if args.op == "batch" and args.batch is None:
        args.batch = 8
    if (args.device < 0 or min(args.shape) <= 0 or args.calls <= 0 or args.warmup < 0
            or (args.op == "batch" and (args.bits != 32 or args.batch <= 0))
            or (args.op != "batch" and args.batch is not None)
            or args.variant not in VARIANTS[args.op]
            or (args.op == "gemv" and args.shape[2] != 1) or (args.op == "gemm" and args.shape[2] <= 1)
            or (args.variant != "lt" and (args.slot or args.fixed or args.budget_mib != 4))):
        parser.error("invalid operation, variant or workload parameters")
    try:
        if args.metric_query:
            # ncu writes permission and driver errors to the query output
            # even when it has already printed the correct device name.
            status = inspect_metrics(args.metric_query)["status"]
            if status in ("counter_permission_denied", "profiler_error", "profiler_unavailable"):
                print(json.dumps(dict(status=status)))
                return 77
        nvtx = nvtx_library()
        commands = guidance(args, nvtx)
    except ValueError as exc:
        print(json.dumps(dict(status="unsupported", error=str(exc))))
        return 77
    except (AttributeError, OSError) as exc:
        print(json.dumps(dict(status="dependency_unavailable", error=str(exc))))
        return 77
    result = dict(operation=args.op, variant=args.variant, bits=args.bits, shape=args.shape, device=args.device,
                  warmup=args.warmup, calls=args.calls, diagnostic_only=True, **commands)
    if args.op == "batch":
        result["batch"] = args.batch
    if args.probe:
        result["status"] = "probe_only"
    else:
        try:
            result.update(workload(args, nvtx))
        except (ImportError, OSError) as exc:
            result.update(status="dependency_unavailable", error=str(exc))
        except (RuntimeError, ValueError, AssertionError, MemoryError) as exc:
            result.update(status="workload_failed", error=str(exc))
    print(json.dumps(result))
    if result["status"] == "workload_failed":
        return 1
    return 0 if result["status"] in ("probe_only", "ok") else 77


if __name__ == "__main__":
    sys.exit(main())
