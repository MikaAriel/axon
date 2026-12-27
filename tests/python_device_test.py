"""Validate CUDA records on any host. AXON_TEST_CUDA=1 enables actual GPU work."""
import copy
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import benchmark_python_device as bench
import benchmark_cuda_reference as control
from benchmark_python import fingerprint


def fixture():
    """Synthetic 2×3 @ 3×4 record. The tuned path selects CPU."""
    gpu = dict.fromkeys(bench.GPU_KEYS, 1)
    gpu.update(name="fixture", device=0)
    doc = dict(schema=bench.SCHEMA, status="complete", verified=True, shape=[2, 3, 4],
               quick=True, seed=51, boot_token=None, benchmark_sha256="c"*64,
               precision=32, rounds=1, iterations=1, expected_calls=1, gpu=gpu,
               conditions=dict(extension_sha256="a"*64, math_build_id="fixture", allowed_cpus=[0]),
               runtime_c_sha256="b"*64, results={})
    for name in bench.PATHS:
        gpu_path = name not in ("auto", "cpu")
        row = dict(binding="ctypes" if name.startswith("ctypes_") else "extension",
                   device="cuda" if gpu_path else "cpu", provider="cublas" if gpu_path else "axon",
                   kernel="cublas" if gpu_path else "baseline", setup_ns=30, first_call_ns=20,
                   first_readback_ns=0, setup_to_first_host_ns=50, calls=1, elapsed_ns=1000,
                   cpu_ns=500, cpu_percent=50.0, throughput_calls_s=1e6, round_wall_cpu_ns=[[1000, 500]],
                   latency_ns=dict(samples=[100], p50=100, p95=100, p99=100, max=100))
        if name != "cpu":
            plan = dict.fromkeys(bench.TRAFFIC, 0)
            if gpu_path and name != "ctypes_resident":
                # Three executions, 72 input bytes and 32 output bytes each.
                plan.update(h2d_bytes=216, d2h_bytes=96,
                            host_copy_bytes=0 if name == "ctypes_pinned" else 312)
            if name.startswith("ctypes_"):
                context = dict(plan, pinned_peak_bytes=1024, device_peak_bytes=4096)
                if name == "ctypes_pinned":
                    context.update(host_copy_bytes=168)
                if name == "ctypes_resident":
                    context.update(h2d_bytes=72, d2h_bytes=96, host_copy_bytes=168)
                row["context"] = context
            row["plan"] = dict(plan, calls=3, selection="calibrated" if name == "auto" else "explicit",
                               calibration_rounds=7 if name == "auto" else 0, expected_calls=1,
                               cpu_ns=10, gpu_ns=20)
        doc["results"][name] = row
    doc["fingerprint"] = fingerprint(doc)
    return doc


class DeviceTests(unittest.TestCase):
    command = [sys.executable, "-B", str(TOOLS/"benchmark_python_device.py"), "--quick", "--json"]

    def test_direct_cublas_control(self):
        order = control.schedule(2, 11)
        self.assertEqual(sorted(order), ["AB", "BA"])
        times = [200 if item == "A" else 100 for pair in order for item in pair] + [50, 60]
        self.assertEqual(control.summary(times, order)["paired_axon_over_cublas"], 2)
        doc = fixture()
        doc.update(schema=control.SCHEMA, pairs=2, order=order, seed=11, warmups=3,
                   cublas_version=120600, adapter_sha256="a"*64, results={})
        doc["gpu"]["latency_polls"] = 0
        for mode in control.MODES:
            plan = bench.traffic(doc["shape"], 4, 5, "cuda", "ctypes_"+mode)
            plan.update(device=0, provider="cublas", calls=5, workspace_bytes=4194304)
            waits = dict(axon_query_hits=0, cublas_query_hits=0, axon_blocking=5, cublas_blocking=5)
            doc["results"][mode] = dict(verified_calls=12, times=times, plan=plan, waits=waits,
                                       **control.summary(times, order))
        doc["fingerprint"] = fingerprint(doc)
        control.validate(doc)
        for part, key in [("plan", "h2d_bytes"), ("waits", "cublas_blocking"),
                          ("axon_host_ns", "p50"), ("cublas_stream_ns", "p99")]:
            broken = copy.deepcopy(doc)
            broken["results"]["resident"][part][key] += 1
            broken["fingerprint"] = fingerprint(broken)
            with self.assertRaises(ValueError):
                control.validate(broken)
        with self.assertRaises(ValueError):
            control.check_shape([32, 32, 1])
        with self.assertRaises(ValueError):
            control.schedule(3, 11)

    @unittest.skipUnless(os.environ.get("AXON_TEST_CUDA_REFERENCE") == "1",
                         "set AXON_TEST_CUDA_REFERENCE=1 with an AXON CUDA build and SDK")
    def test_direct_cublas_hardware(self):
        cmd = [sys.executable, "-B", str(TOOLS/"benchmark_cuda_reference.py"),
               "--quick", "--shape", "17", "23", "13", "--json"]
        control.validate(json.loads(subprocess.check_output(cmd)))

    def test_cpu_and_no_device(self):
        code = """
import axon, numpy as np
a = np.eye(8, dtype=np.float32)
p = axon.prepare_matmul(a, a, device="cpu")
if p.device != "cpu":
    raise AssertionError("CPU request changed device")
np.testing.assert_array_equal(p.execute(), a)
for cls in (axon.DeviceContext, axon.DeviceArray, axon.DevicePlan, axon.DeviceGraph):
    try:
        cls()
    except TypeError:
        continue
    raise AssertionError("device handles require a native owner")
try:
    axon.Runtime(device="cuda").cuda
except RuntimeError:
    pass
else:
    raise AssertionError("missing CUDA context must be reported")
for name in ("cuda", "auto"):
    try:
        axon.prepare_matmul(a, a, device=name)
    except RuntimeError:
        continue
    raise AssertionError("missing CUDA device must be reported")
"""
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1")
        subprocess.run([sys.executable, "-B", "-c", code], check=True, env=env)
        result = subprocess.run(self.command, env=env, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout)

    def test_measurement_validation(self):
        doc = fixture()
        self.assertEqual(bench.validate_device(doc), 6)
        for path, key in (("auto", "plan"), ("cpu", "kernel"),
                          ("cuda_pageable", "device"), ("ctypes_pinned", "context")):
            altered = copy.deepcopy(doc)
            del altered["results"][path][key]
            altered["fingerprint"] = fingerprint(altered)
            with self.assertRaises(ValueError):
                bench.validate_device(altered)
        for path, section, key in (("ctypes_resident", "plan", "h2d_bytes"),
                                   ("ctypes_pinned", "plan", "host_copy_bytes"),
                                   ("cuda_pageable", "plan", "d2h_bytes"),
                                   ("ctypes_resident", "context", "h2d_bytes"),
                                   ("auto", "plan", "expected_calls"), ("cpu", "latency_ns", "p99")):
            altered = copy.deepcopy(doc)
            altered["results"][path][section][key] += 1
            altered["fingerprint"] = fingerprint(altered)
            with self.assertRaises(ValueError):
                bench.validate_device(altered)

    def test_tuning_option_limits(self):
        import axon
        for name, invalid in (("cuda_ordinal", [-1, True, 2**31, "0"]),
                              ("tune_rounds", [2, True, 102, 5.0])):
            for value in invalid:
                with self.assertRaises(ValueError):
                    axon.Runtime(**{name: value})

    def test_reuse_only_miss_never_opens_cuda(self):
        import axon
        import numpy as np
        a = np.eye(8, dtype="f")
        out = np.full_like(a, -1)
        ctx = axon._device_context(device="auto", expected_calls=100, calibration_budget_bytes=1)
        def lookup(calls, target="auto", reuse=True):
            return axon.prepare_matmul(a, a, out, device=target, expected_calls=calls,
                                       _context=ctx, _reuse_only=reuse)
        for target in ("cuda", "cpu"):
            with self.assertRaises(ValueError):
                lookup(100, target)
        with self.assertRaisesRegex(RuntimeError, "expected call count"):
            lookup(101)
        with self.assertRaises(TypeError):
            lookup(100, reuse=1)
        plan = lookup(100)
        self.assertFalse(plan.cache_hit)
        self.assertEqual(plan.device, "cpu")
        self.assertEqual(json.loads(plan.diagnostics())["calibration_rounds"], 0)
        np.testing.assert_array_equal(out, -1)
        np.testing.assert_array_equal(plan.execute(), a)
        self.assertIsNone(json.loads(ctx.diagnostics())["cuda"])

    def test_invalid_shapes(self):
        result = subprocess.run(self.command + ["--shape", "1", "0", "8"], capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout)

    @unittest.skipUnless(os.environ.get("AXON_TEST_CUDA") == "1", "set AXON_TEST_CUDA=1 to use CUDA")
    def test_auto_uses_matching_device_measurement(self):
        import axon
        import numpy as np
        a = np.eye(8, dtype="f")
        out = np.empty_like(a)
        rt = axon.Runtime(device="auto", cuda_ordinal=0, tune_rounds=5)
        def bind():
            return rt.prepare_matmul(a, a, out, expected_calls=100)
        first = bind()
        self.assertFalse(first.cache_hit)
        self.assertEqual(rt.last_selection["cache"], "miss")
        self.assertEqual(rt.last_selection["cuda_ordinal"], 0)
        second = bind()
        self.assertTrue(second.cache_hit)
        self.assertEqual(rt.last_selection["cache"], "hit")
        reused = json.loads(second.diagnostics())
        self.assertEqual(reused["calibration_action"], "reused")
        self.assertEqual(reused["calibration_rounds"], 5)
        self.assertEqual(reused["calibration_ns"], 0)
        if second.device == "cpu":
            self.assertTrue(reused["numeric_plan_reused"])
        # A declined search should use a matching result without running a
        # new comparison. Unknown costs and a known loss both take this path.
        for costs in ({}, dict(baseline_ns=10, candidate_ns=20, fixed_ns=0, transfer_ns=0)):
            out.fill(-1)
            cached = rt.prepare_matmul(a, a, out, expected_calls=100, tuning_costs=costs)
            self.assertTrue(cached.cache_hit)
            self.assertEqual(cached.device, second.device)
            self.assertEqual(rt.last_selection["cache"], "hit")
            detail = json.loads(cached.diagnostics())
            self.assertEqual(detail["calibration_action"], "reused")
            self.assertEqual(detail["calibration_ns"], 0)
            self.assertEqual(detail["calibration_revision"], reused["calibration_revision"])
            np.testing.assert_array_equal(out, -1)
            np.testing.assert_array_equal(cached.execute(), a)
        rt.clear_cache()
        self.assertFalse(bind().cache_hit)
        from unittest.mock import patch
        with patch.dict(os.environ, {"OMP_WAIT_POLICY": "PASSIVE" if
                            os.getenv("OMP_WAIT_POLICY") != "PASSIVE" else "ACTIVE"}):
            self.assertFalse(bind().cache_hit)
        self.assertTrue(bind().cache_hit)
        info = json.loads(first.diagnostics())
        self.assertEqual(info["selection"], "calibrated")
        self.assertEqual(info["calibration_revision"], json.loads(second.diagnostics())["calibration_revision"])
        np.testing.assert_array_equal(second.execute(), a)
        with self.assertRaises(ValueError):
            axon.Runtime(device="auto", cache_only=True).prepare_matmul(a, a, out)
        with self.assertRaises(RuntimeError):
            axon.Runtime(device="auto", calibration_budget_bytes=1).prepare_matmul(a, a, out)

    @unittest.skipUnless(os.environ.get("AXON_TEST_CUDA") == "1", "set AXON_TEST_CUDA=1 to use CUDA")
    def test_short_tuned_comparison(self):
        import axon
        import numpy as np
        a = np.eye(32, dtype="f")
        out = np.empty_like(a)
        for count in (1, 10):
            out.fill(-3)
            rt = axon.Runtime(device="auto", tune_kernels=True)
            first = rt.prepare_matmul(a, a, out, expected_calls=count)
            second = rt.prepare_matmul(a, a, out, expected_calls=count)
            self.assertFalse(first.cache_hit)
            self.assertTrue(second.cache_hit)
            np.testing.assert_array_equal(out, -3)
            np.testing.assert_array_equal(second.execute(), a)

    @unittest.skipUnless(os.environ.get("AXON_TEST_CUDA") == "1", "set AXON_TEST_CUDA=1 to use CUDA")
    def test_exact_comparison_budget_uses_the_measured_cpu_plan(self):
        import axon
        import numpy as np
        # Keep both arrays on a cache line. Comparison examples use all 16 KiB.
        mem = np.empty(8192 + 64, dtype="u1")
        start = -mem.ctypes.data % 64
        x, y = mem[start:start+8192].view("f").reshape(2, 32, 32)
        x[:] = np.eye(32)
        y.fill(-3)
        rt = axon.Runtime(device="auto", tune_kernels=True, calibration_budget_bytes=16384)
        plan = rt.prepare_matmul(x, x, y, expected_calls=100)
        info = json.loads(plan.diagnostics())
        if plan.device == "cpu":
            self.assertTrue(info["numeric_plan_reused"])
            self.assertEqual(info["numeric"]["calibration_budget_bytes"], 0)
        np.testing.assert_array_equal(y, -3)
        np.testing.assert_array_equal(plan.execute(), x)

    @unittest.skipUnless(os.environ.get("AXON_TEST_CUDA") == "1", "set AXON_TEST_CUDA=1 to use CUDA")
    def test_device_default_budget_includes_both_outputs(self):
        import axon
        import numpy as np
        matrix = np.eye(1024, dtype=np.float32)
        x = np.ones((1024, 1), dtype=np.float32)
        y = np.full_like(x, -3)
        rt = axon.Runtime(device="auto")
        with self.assertRaisesRegex(RuntimeError, "budget"):
            rt.prepare_matmul(matrix, x, out=y, expected_calls=100)
        np.testing.assert_array_equal(y, -3)

    @unittest.skipUnless(os.environ.get("AXON_TEST_CUDA") == "1", "set AXON_TEST_CUDA=1 to use CUDA")
    def test_cuda(self):
        import axon
        import numpy as np
        a = np.eye(8, dtype=np.float32)
        b = np.ones((8, 1), dtype=np.float32)
        for target in ("cuda", "auto"):
            plan = axon.Runtime(device=target).prepare_matmul(a, b, expected_calls=123)
            if target == "auto":
                self.assertEqual(json.loads(plan.diagnostics())["expected_calls"], 123)
            else:
                self.assertEqual((plan.device, plan.provider), ("cuda", "cublas"))
            for value in (1, 7):
                b[0] = value
                np.testing.assert_array_equal(plan.execute(), a @ b)
        doc = json.loads(subprocess.check_output(self.command + ["--shape", "32", "16", "24"]))
        self.assertEqual(bench.validate_device(doc), 6)
        self.assertEqual(doc["results"]["ctypes_pinned"]["plan"]["host_copy_bytes"], 0)
        self.assertEqual(doc["results"]["ctypes_resident"]["plan"]["d2h_bytes"], 0)
        self.assertEqual(doc["results"]["auto"]["plan"]["selection"], "calibrated")


@unittest.skipUnless(os.environ.get("AXON_TEST_CUDA") == "1", "set AXON_TEST_CUDA=1 to use CUDA")
class DeviceBufferTests(unittest.TestCase):
    def setUp(self):
        import axon
        import numpy as np
        self.np = np
        self.runtime = axon.Runtime(device="cuda")
        self.ctx = self.runtime.cuda
        self.assertIs(self.runtime.cuda, self.ctx)

    def counters(self):
        return json.loads(self.ctx.diagnostics())

    def test_pinned_plan_and_lifetime(self):
        np = self.np
        storage = self.ctx.pinned((5, 4))
        a = storage[1:4]
        b = self.ctx.pinned((4, 2))
        out = self.ctx.pinned((3, 2))
        self.assertFalse(a.any())
        a[:] = np.arange(12).reshape(a.shape)
        b.fill(1)
        plan = self.runtime.prepare_matmul(a, b, out=out, expected_calls=17)
        del storage
        gc.collect()
        for i in (2, 5):
            b[0] = i
            self.assertIs(plan.execute(), out)
            np.testing.assert_array_equal(out, a @ b)
        stats = json.loads(plan.diagnostics())
        self.assertEqual(stats["host_copy_bytes"], 0)
        self.assertEqual(stats["h2d_bytes"], 2 * (a.nbytes + b.nbytes))
        self.assertEqual(stats["d2h_bytes"], 2 * out.nbytes)
        self.assertEqual(self.counters()["calls"], 2)
        expected = a @ b
        out.flags.writeable = False
        with self.assertRaises(ValueError):
            plan.execute()
        del self.ctx, self.runtime, a, b, plan
        gc.collect()
        np.testing.assert_array_equal(out, expected)

    def test_release_after_last_view_and_graph(self):
        before = self.counters()
        host = self.ctx.pinned((6, 4))
        row = host[1:2]
        data = self.ctx.upload(host[:4])
        graph = self.ctx.graph([data, data, data])
        graph.execute()
        graph.execute()
        del host, data
        gc.collect()
        live = self.counters()
        for key in ("pinned_reserved_bytes", "device_reserved_bytes"):
            self.assertGreater(live[key], before[key])
        del graph
        gc.collect()
        self.assertEqual(self.counters()["device_reserved_bytes"], before["device_reserved_bytes"])
        self.assertFalse(row.any())
        del row
        gc.collect()
        self.assertEqual(self.counters()["pinned_reserved_bytes"], before["pinned_reserved_bytes"])

    def test_copy_and_resident_execution(self):
        np = self.np
        for dtype in (np.float32, np.float64):
            a = self.ctx.pinned((3, 4), dtype=dtype)
            b = self.ctx.pinned((4, 2), dtype=dtype)
            a[:] = np.arange(12).reshape(a.shape)
            b.fill(2)
            output = self.ctx.pinned((3, 2), dtype=dtype)
            before = self.counters()
            x = self.ctx.upload(a)
            y = self.ctx.empty(b.shape, dtype=dtype)
            plan = self.ctx.prepare_matmul(x, y)
            self.assertEqual((x.dtype, x.shape), (a.dtype, a.shape))
            with self.assertRaises(ValueError):
                y.to_host()
            with self.assertRaises(ValueError):
                plan.execute()
            with self.assertRaises(ValueError):
                plan.out.to_host()
            self.assertIs(y.copy_from(b), y)
            b.fill(3)
            for _ in range(3):
                self.assertIs(plan.execute(), plan.out)
            self.assertIs(plan.out.to_host(out=output), output)
            np.testing.assert_array_equal(output, a @ np.full_like(b, 2))
            after = self.counters()
            self.assertEqual(after["h2d_bytes"] - before["h2d_bytes"], a.nbytes + b.nbytes)
            self.assertEqual(after["d2h_bytes"] - before["d2h_bytes"], output.nbytes)
            self.assertEqual(after["host_copy_bytes"], before["host_copy_bytes"])
            stats = json.loads(plan.diagnostics())
            self.assertEqual(stats["calls"], 3)
            self.assertTrue(all(stats[key] == 0 for key in bench.TRAFFIC))
            y.copy_from(b)
            np.testing.assert_array_equal(plan.execute().to_host(), a @ b)
            z = self.ctx.upload(b * 2)
            alt = self.ctx.empty(output.shape, dtype)
            self.assertIs(plan.execute(inputs=(x, z), out=alt), alt)
            np.testing.assert_array_equal(alt.to_host(), a @ (2 * b))
            np.testing.assert_array_equal(plan.execute().to_host(), a @ b)

    def test_resident_graph_modes_share_context(self):
        np = self.np
        a = np.arange(12, dtype=np.float32).reshape(3, 4)
        b = np.ones((4, 2), dtype=np.float32)
        c = np.arange(6, dtype=np.float32).reshape(2, 3)
        inputs = [self.ctx.upload(x) for x in (a, b, c)]
        out = self.ctx.empty((3, 3))
        with self.assertRaises(ValueError):
            self.ctx.graph(inputs, _mode="auto")
        with self.assertRaises(TypeError):
            self.ctx.graph(inputs, _mode=None)
        with self.assertRaises(TypeError):
            self.ctx.graph(inputs, out, "staged")
        with self.assertRaises(TypeError):
            self.ctx.prepare_matmul(*inputs[:2], _mode="staged")

        # All three plans are live simultaneously. Mode changes must not
        # replace the session or mutate its default for subsequent plans.
        plans = {mode: self.ctx.graph(inputs, out=out, _mode=mode)
                 for mode in ("replay", "staged", "chained")}
        self.assertEqual(json.loads(self.ctx.graph(inputs).diagnostics())["mode"], "replay")
        for i in range(1, 4):
            inputs[1].copy_from(b * i)
            for mode, plan in plans.items():
                before = self.counters()
                self.assertIs(plan.execute(), out)
                after = self.counters()
                for key in (*bench.TRAFFIC, "device_reserved_bytes"):
                    self.assertEqual(after[key], before[key], key)
                self.assertEqual(after["calls"] - before["calls"], 2)
                np.testing.assert_array_equal(out.to_host(), a @ (b * i) @ c)
                stats = json.loads(plan.diagnostics())
                self.assertEqual(stats["mode"], mode)
                self.assertEqual(stats["staged_calls"], i if mode == "staged" else 0)
                self.assertEqual(stats["chained_calls"] + stats["replay_calls"],
                                 0 if mode == "staged" else i)
                if mode != "replay":
                    self.assertEqual(stats["captures"] + stats["capture_failures"] +
                                     stats["replay_calls"], 0)

    def test_graph_replay_and_rebinding(self):
        np = self.np
        a = np.arange(12, dtype=np.float32).reshape(3, 4)
        b = np.ones((4, 2), dtype=np.float32)
        c = np.arange(6, dtype=np.float32).reshape(2, 3)
        x, y, z = (self.ctx.upload(v) for v in (a, b, c))
        out = self.ctx.empty((3, 3))
        graph = self.ctx.graph([x, y, z], out=out)
        before = self.counters()
        for _ in range(4):
            self.assertIs(graph.execute(), out)
        stats = json.loads(graph.diagnostics())
        self.assertEqual(stats["mode"], "replay")
        self.assertEqual(stats["chained_calls"] + stats["replay_calls"], 4)
        self.assertGreater(stats["replay_calls"] + stats["capture_failures"], 0)
        self.assertEqual(stats["intermediate_bytes"], 3 * 2 * 4)
        after = self.counters()
        for key in (*bench.TRAFFIC, "device_reserved_bytes"):
            self.assertEqual(before[key], after[key], key)
        np.testing.assert_array_equal(out.to_host(), a @ b @ c)
        y.copy_from(b * 3)
        np.testing.assert_array_equal(graph.execute().to_host(), a @ (b * 3) @ c)
        alt = self.ctx.empty(out.shape)
        rhs = self.ctx.upload(c * 5)
        for _ in range(3):
            self.assertIs(graph.execute((x, y, rhs), out=alt), alt)
            np.testing.assert_array_equal(alt.to_host(), a @ (b * 3) @ (c * 5))
        self.assertIs(graph.out, out)
        del self.ctx, self.runtime, x, y, z, alt, rhs, out
        gc.collect()
        np.testing.assert_array_equal(graph.execute().to_host(), a @ (b * 3) @ c)

    def test_reject_invalid_before_write(self):
        import axon
        np = self.np
        ctx = self.ctx
        host = np.eye(4, dtype=np.float32)
        x = ctx.upload(host)
        foreign = axon.Runtime(device="cuda").cuda.upload(host)
        mismatched = ctx.upload(host.astype(np.float64))
        wrong = ctx.upload(host[:2])
        output = ctx.upload(host * 9)
        for op in [ctx.prepare_matmul(x, x, output), ctx.graph([x, x], output)]:
            for bad in (foreign, mismatched, wrong, ctx.empty(host.shape)):
                with self.assertRaises(ValueError):
                    op.execute(inputs=[x, bad])
            for bad in (x, wrong, mismatched, foreign):
                with self.assertRaises(ValueError):
                    op.execute(out=bad)
            with self.assertRaises(ValueError):
                op.execute([x, x, x])
            np.testing.assert_array_equal(output.to_host(), host * 9)
        with self.assertRaises(ValueError):
            ctx.graph([x])
        with self.assertRaises(ValueError):
            ctx.graph([x, wrong, x])
        with self.assertRaises(ValueError):
            ctx.prepare_matmul(x, x, out=x)
        with self.assertRaises(TypeError):
            ctx.prepare_matmul(x, host)
        for bad in (host[:1], host.astype(np.float64), host.T, host.ravel()):
            with self.assertRaises(ValueError):
                x.copy_from(bad)
            with self.assertRaises(ValueError):
                x.to_host(bad)
        host.flags.writeable = False
        with self.assertRaises(ValueError):
            x.to_host(host)
        for alloc in (ctx.pinned, ctx.empty):
            with self.assertRaises(TypeError):
                alloc((2, 3), dtype=np.int32)
            for shape in ((0, 3), (-1, 3), (sys.maxsize, 3)):
                with self.assertRaises(ValueError):
                    alloc(shape)
        np.testing.assert_array_equal(x.to_host(), host)


if __name__ == "__main__":
    unittest.main()
