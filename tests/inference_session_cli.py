"""Exercise the native Session runner, including an installed SDK executable."""

import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OMP_NUM_THREADS="1")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "inference"))
sys.path.insert(0, str(ROOT / "python"))
import compare
import axon_adaptive


class SessionCLI(unittest.TestCase):
    outputs = itertools.count()

    @classmethod
    def setUpClass(cls):
        from axon_export import export
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        torch.manual_seed(compare.SEED)
        cls.net = compare.model(64, "gemm")
        x = torch.randn(8, 64)
        export(torch.export.export(cls.net, (x,)), cls.root / "model.axir")
        # Same shape, topology and execution settings, different payload.
        other = compare.model(64, "gemm")
        export(torch.export.export(other, (x,)), cls.root / "other.axir")
        cls.refs = {}
        for i, val in enumerate((x, torch.randn_like(x))):
            val.numpy().tofile(cls.root / f"x{i}")
            for name, net in (("model", cls.net), ("other", other)):
                cls.refs[name, i] = net(val).numpy()

    def invoke(self, *args):
        env = dict(os.environ, PYTHONPATH="", PYTHONHOME="", CUDA_VISIBLE_DEVICES="")
        return subprocess.run([BINARY, *args], cwd=self.root, env=env,
                              capture_output=True, text=True, timeout=60)

    def test_external_probes_require_explicit_device_and_digest(self):
        for args in (["--cuda-probes", "x0"], ["--payload-sha256", "0"*64],
                     ["--payload-sha256", "0"*64, "--cuda-probes", "x0"]):
            result = self.invoke("model.axir", *args)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("external CUDA probes require", result.stderr)

    def infer(self, *options, model="model", index=0, samples=16):
        output = self.root / f"output{next(self.outputs)}"
        p = self.invoke(model+".axir", f"x{index}", output, "--samples", str(samples), "--warmup", "2",
                        *options)
        self.assertEqual(p.returncode, 0, p.stderr)
        row = json.loads(p.stdout)
        info = row["explain"]
        expected = True if "--deadline-us" in options and "--period-us" in options else None
        self.assertIs(row["qualified"], expected)
        self.assertIs(info["qualified"], expected)
        self.assertEqual(info["schema"], "axon.inference.session.v1")
        self.assertRegex(info["key"], r"^[0-9a-f]{64}$")
        self.assertEqual(axon_adaptive.workload_key(**info["binding"]), info["key"])
        self.assertTrue(info["selected"])
        self.assertFalse(info["hard_rt"])
        self.assertFalse(info["wcet_proven"])
        self.assertFalse(info["machine"]["cuda"])
        self.assertFalse(info["machine"]["scheduler_changed"])
        self.assertEqual(info["validation"]["n"], samples)
        self.assertEqual(info["samples"], samples)
        self.assertEqual(info["binding"]["calls"], info["expected_calls"])
        self.assertIs(info["total_measured"], False)
        chosen, = [c for c in info["candidates"] if c["name"] == info["selected"]]
        self.assertEqual(chosen["reason"], "selected")
        self.assertEqual([r["n"] for r in chosen["rounds"]], [samples, samples])
        self.assertEqual(info["queued"], row["queued"])
        self.assertEqual(info["trace"]["recorded"], 1)
        self.assertEqual(info["trace"]["dropped"], 0)
        self.assertGreater(info["observed_max_ns"], 0)
        self.assertEqual(row["async"], "--async" in options)
        self.assertEqual(row["trace_written"], "--trace" in options)
        self.assertFalse(row["synthetic"])
        got = np.fromfile(output, np.float32).reshape(8, 64)
        self.assertAlmostEqual(got.sum(dtype=np.float64), row["checksum"])
        np.testing.assert_allclose(got, self.refs[model, index], atol=compare.ATOL,
                                   rtol=compare.RTOL, equal_nan=False)
        return row

    def test_option_forms(self):
        for flag in ("--help", "-h"):
            help_result = self.invoke(flag)
            self.assertEqual(help_result.returncode, 0)
            self.assertIn("--samples", help_result.stdout)
            self.assertIn("--repeats", help_result.stdout)
            self.assertIn("--cuda-idle", help_result.stdout)
        direct = self.infer("--device", "cpu", "--mode", "latency", "--shape", "8x64")
        inline = self.infer("--device=cpu", "--mode=latency", "--shape=8x64")
        self.assertEqual(inline["explain"]["key"], direct["explain"]["key"])
        for option, flags in (("--samples", ["--samples=1"]),
                              ("--expected-calls", ["--expected-calls=0"]),
                              ("--expected-calls", ["--expected-calls=9223372036854775808"]),
                              ("--samples", ["--samples=2", "--samples", "3"]),
                              ("--mode", ["--mode", "--async"]),
                              ("--period-us", ["--period-us=18446744073709552"]),
                              ("--device", ["--device=cuda:0"]),
                              ("--async", ["--async=no"]),
                              ("--deadline-us", ["--mode=strict"]),
                              ("--trace", ["--trace="]),
                              ("--misspelled", ["--misspelled"])):
            with self.subTest(flags=flags):
                p = self.invoke("model.axir", "x0", "bad", *flags)
                self.assertEqual(p.returncode, 1)
                self.assertIn(option, p.stderr)
                self.assertFalse(p.stdout)
                self.assertFalse((self.root / "bad").exists())

    def test_real_requests(self):
        direct = self.infer("--shape", "8x64", "--mode", "latency", "--latency-us", "100000")
        self.assertEqual(direct["explain"]["cache"], "disabled")
        self.assertFalse(direct["queued"])
        key = direct["explain"]["key"]
        opts = ("--latency-us", "100000", "--require-key", key, "--require-route", "cpu")
        self.assertEqual(self.infer(*opts)["explain"]["key"], key)
        for args, reason in ((opts + ("--contention", "other"), "required session key mismatch"),
                             ((*opts[:-1], "cpu-fused"), "required session route mismatch")):
            p = self.invoke("model.axir", "x0", "rejected.f32", "--samples", "16", "--warmup", "2", *args)
            self.assertIn(reason, p.stderr)
            self.assertGreater(p.returncode, 0)
            self.assertFalse((self.root / "rejected.f32").exists())
        self.assertEqual(direct["explain"]["latency_ns"], 100_000_000)
        if sys.platform == "linux":
            pinned = self.infer("--affinity", "--max-work", "32768", "--max-dma-bytes", "1")
            self.assertTrue(pinned["queued"])
            self.assertEqual(pinned["explain"]["work_limit"], 32768)
            self.assertEqual(pinned["explain"]["dma_limit"], 1)
        for flags in ((), ("--async",)):
            trace = self.root / f"trace-{len(flags)}"
            row = self.infer("--mode", "strict", "--deadline-us", "100000", "--concurrency", "2",
                             "--trace", trace, *flags, index=1)
            self.assertTrue(row["queued"])
            self.assertEqual(row["explain"]["deadline_ns"], 100_000_000)
            self.assertGreater(row["explain"]["admission_ns"], 0)
            if flags:
                self.assertGreater(row["service_ns"], 0)
                self.assertGreaterEqual(row["queue_ns"], 0)
                self.assertGreaterEqual(row["delivery_ns"], row["service_ns"])
                self.assertEqual(row["explain"]["trace"]["app_consumed"], 1)
                self.assertFalse(row["delivery_late"])
            event, = map(json.loads, trace.read_text().splitlines())
            self.assertEqual(event["kind"], 5)
            analysis = axon_adaptive.analyze([event], seen=1, dropped=0)
            self.assertEqual(analysis["delivery_ns"], [event["end_ns"]-event["begin_ns"]+event["queue_ns"]])
            self.assertFalse(analysis["alias_hints"])
            for bad in (dict(failed=True), dict(queue_ns=event["begin_ns"]+1),
                        dict(bytes=1), dict(correlation=2)):
                with self.assertRaises(ValueError):
                    axon_adaptive.analyze([{**event, **bad}], seen=1, dropped=0)
            self.assertFalse(event["failed"])
            self.assertEqual(event["device"], -1)
            self.assertGreaterEqual(event["end_ns"], event["begin_ns"])

    def test_horizon_and_canaries(self):
        first = self.infer("--expected-calls=1000")["explain"]
        second = self.infer("--expected-calls", "1000", samples=2)["explain"]
        self.assertEqual(first["expected_calls"], second["expected_calls"])
        self.assertNotEqual(first["key"], second["key"])
        self.assertEqual(first["input_binding"], "example")
        self.assertNotEqual(first["key"], self.infer("--expected-calls=1")["explain"]["key"])
        a, b = [(self.root / name).read_bytes() for name in ("x0", "x1")]
        pair = self.root / "canaries"
        pair.write_bytes(a + b)
        opts = ("--canaries", pair, "--expected-calls=1000")
        family = self.infer(*opts)["explain"]
        self.assertEqual(family["input_binding"], "canary_pair")
        scheduled = self.infer(*opts, "--period-us", "50000", "--deadline-us", "500000",
                               "--concurrency", "2", "--burst", "2", samples=5)
        self.assertTrue(scheduled["qualified"])
        info = scheduled["explain"]
        self.assertEqual(info["input_binding"], "canary_pair")
        chosen, = [c for c in info["candidates"] if c["name"] == info["selected"]]
        for stage in ("rounds", "checks"):
            self.assertEqual([w["canary_submitted"] for w in chosen[stage]], [[3, 2], [2, 3]])
        self.assertEqual(info["validation"]["canary_submitted"], [3, 2])
        # The one-slot control rejects the second arrival of each simultaneous
        # pair. Denials must not advance the submitted counters or shift phases.
        control, = [c for c in info["candidates"] if c["slots"] == 1]
        for phase, w in enumerate(control["rounds"]):
            submitted = w["canary_submitted"]
            self.assertEqual(sum(submitted), w["foreground"]["submitted"])
            self.assertLess(sum(submitted), w["foreground"]["offered"])
            if not w["foreground"]["skipped"]:
                self.assertEqual(submitted[1-phase], 0)
        self.assertNotEqual(first["key"], family["key"])
        self.assertEqual(self.infer(*opts, index=1)["explain"]["key"], family["key"])
        pair.write_bytes(b + a)
        self.assertNotEqual(self.infer(*opts)["explain"]["key"], family["key"])
        for bad in (a, a+a, b+a+b, a+np.full(512, np.inf, np.float32).tobytes()):
            pair.write_bytes(bad)
            self.assertEqual(self.invoke("model.axir", *opts).returncode, 1)

    def test_local_profile(self):
        profiles = self.root / "cache"
        profiles.mkdir(mode=0o700)
        opts = ("--mode", "throughput", "--profiles", profiles)
        first = self.infer(*opts)["explain"]
        self.assertNotEqual(first["cache"], "hit")
        receipt = profiles / (first["key"] + ".inference")
        self.assertEqual(receipt.stat().st_mode & 0o077, 0)
        reloaded = self.infer(*opts)["explain"]
        self.assertEqual(reloaded["key"], first["key"])
        self.assertEqual(reloaded["cache"], "stale" if reloaded["cache_drift"] else "hit")
        # Valid checksum, impossibly fast reference. Even with no target the
        # cached shortlist must be rejected after two degraded windows.
        lines = receipt.read_bytes().splitlines(keepends=True)
        lines[2] = b"cpu 1 1 1 0 0\n"
        body = b"".join(lines[:3])
        receipt.write_bytes(body + hashlib.sha256(body).hexdigest().encode() + b"\n")
        stale = self.infer(*opts)["explain"]
        self.assertEqual(stale["cache"], "stale")
        self.assertTrue(stale["cache_drift"])
        self.assertEqual(stale["evidence"], "measured_survey")
        for other in (self.infer(*opts, "--contention", "mixed"),
                      self.infer(*opts, "--period-us", "100"),
                      self.infer(*opts, index=1), self.infer(*opts, model="other")):
            self.assertNotEqual(other["explain"]["key"], first["key"])
            self.assertNotEqual(other["explain"]["cache"], "hit")
        receipt.write_bytes(b"corrupt")
        self.assertNotEqual(self.infer(*opts)["explain"]["cache"], "hit")
        profiles.chmod(0o755)
        p = self.invoke("model.axir", "x0", "untrusted", *opts)
        self.assertGreater(p.returncode, 0)
        self.assertFalse((self.root / "untrusted").exists())

    def test_fixed_arrivals(self):
        profiles = self.root / "fixed"
        profiles.mkdir(mode=0o700)
        opts = ("--mode", "latency", "--period-us", "50000", "--profiles", profiles)
        period_only = self.infer(*opts, samples=4)
        self.assertIsNone(period_only["qualified"])
        self.assertFalse(period_only["queued"])
        fixed = (*opts, "--deadline-us", "500000")
        first = self.infer(*fixed, samples=4)["explain"]
        hit = self.infer(*fixed, samples=4)["explain"]
        self.assertEqual(hit["cache"], "hit")
        self.assertEqual(hit["key"], first["key"])
        self.assertEqual(len(hit["candidates"][0]["checks"]), 2)
        self.assertEqual([w["n"] for w in hit["candidates"][0]["rounds"]], [4, 4])
        changed = self.infer(*fixed, "--repeats", "3", samples=4)["explain"]
        self.assertEqual(len({period_only["explain"]["key"], first["key"], changed["key"]}), 3)
        for info, repeats in ((first, 2), (changed, 3)):
            self.assertTrue(info["queued"])
            self.assertNotEqual(info["cache"], "hit")
            chosen, = [c for c in info["candidates"] if c["name"] == info["selected"]]
            self.assertEqual(len(chosen["checks"]), repeats)
            for w in (*chosen["checks"], info["validation"]):
                self.assertTrue(w["passed"])
                self.assertNotIn("canary_submitted", w)
                self.assertEqual(w["horizon_ns"], 200_000_000)
                self.assertEqual(w["misses"], 0)
                self.assertEqual(w["foreground"]["offered"], 4)
                self.assertEqual(w["foreground"]["on_time"], 4)
                self.assertEqual(w["reservation_ns"], sum(w[k] for k in (
                    "max_submit_ns", "max_dispatch_ns", "max_service_ns",
                    "max_unshared_collect_ns", "max_consume_ns")))
                self.assertEqual(w["background"]["offered"], 0)
        partial = self.infer(*fixed, "--concurrency", "2", "--burst", "2", samples=3)["explain"]
        self.assertEqual(partial["slots"], 2)
        self.assertEqual(partial["validation"]["horizon_ns"], 100_000_000)
        self.assertEqual(partial["validation"]["foreground"]["on_time"], 3)
        p = self.invoke("model.axir", "x0", "stale.f32", *fixed, "--samples", "4", "--warmup", "2",
                        "--burst", "2", "--require-key", first["key"], "--require-route", first["selected"])
        self.assertEqual(p.returncode, 1)
        self.assertIn("required session key mismatch", p.stderr)
        self.assertFalse((self.root / "stale.f32").exists())

    def test_unqualified(self):
        profiles = self.root / "failed"
        profiles.mkdir(mode=0o700)
        opts = ("--samples", "16", "--warmup", "2", "--deadline-us", "500000",
                "--period-us", "10000", "--profiles", profiles, "--trace", "failed.trace")
        for mode, flags in (("strict", ("--async", "--concurrency", "1", "--burst", "2")),
                            ("throughput", ("--background-period-us", "1000",
                                            "--min-background-per-second", "1000000"))):
            with self.subTest(mode=mode):
                p = self.invoke("model.axir", "x0", "failed.f32", "--mode", mode, *opts, *flags)
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertTrue(p.stderr)
                self.assertFalse((self.root / "failed.f32").exists())
                self.assertFalse((self.root / "failed.trace").exists())
                self.assertEqual(list(profiles.glob("*.inference")), [])
                row = json.loads(p.stdout)
                self.assertIs(row["qualified"], False)
                info = row["explain"]
                self.assertIs(info["qualified"], False)
                self.assertIsNone(info["selected"])
                self.assertIsNone(info["validation"])
                self.assertTrue(info["candidates"])
                for candidate in info["candidates"]:
                    self.assertEqual(len(candidate["rounds"]), 2)
                    self.assertEqual(len(candidate["checks"]), 2)
                    for w in (*candidate["rounds"], *candidate["checks"]):
                        self.assertFalse(w["passed"])
                        fg, bg = w["foreground"], w["background"]
                        for stream in (fg, bg):
                            states = ("busy", "denied", "skipped", "delivered", "expired", "uncertain", "errors")
                            self.assertEqual(stream["offered"], sum(stream[s] for s in states))
                            self.assertEqual(stream["delivered"], stream["on_time"] + stream["late"])
                        self.assertEqual(fg["offered"], 16)
                        self.assertEqual(w["misses"], 16 - fg["on_time"])
                        if mode == "strict":
                            self.assertEqual(candidate["slots"], 1)
                            self.assertGreaterEqual(w["misses"], 8)
                            self.assertEqual(bg["offered"], 0)
                        else:
                            self.assertEqual(bg["offered"], 160)
                            self.assertLess(bg["delivered_per_second"], 1_000_000)

    def test_no_schedulable_candidate(self):
        # Resource constraints leave no candidate, even before warmup.
        p = self.invoke("model.axir", "--mode", "strict", "--period-us", "2000",
                        "--deadline-us", "1000", "--slot-bytes", "1")
        self.assertEqual(p.returncode, 2, p.stderr)
        info = json.loads(p.stdout)["explain"]
        self.assertIs(info["qualified"], False)
        self.assertIsNone(info["selected"])
        self.assertTrue(info["excluded"])
        self.assertFalse(info["candidates"])

    def test_shape_only(self):
        p = self.invoke("model.axir", "--shape", "8x64", "--samples", "8")
        self.assertEqual(p.returncode, 0, p.stderr)
        row = json.loads(p.stdout)
        self.assertTrue(row["synthetic"])
        x = ((torch.arange(8*64) % 31 - 15).float()/16).reshape(8, 64)
        self.assertAlmostEqual(row["checksum"], self.net(x).double().sum().item(), delta=1e-3)

    def test_rejected(self):
        original = (self.root / "x0").read_bytes()
        for flags in (("--mode", "strict"), ("--mode", "unknown"), ("--max-work", "1"),
                      ("--burst", "0"), ("--burst", "257"), ("--repeats", "1"), ("--repeats", "17"),
                      ("--background-period-us", "18446744073709552"),
                      ("--min-background-per-second", "18446744073709551616"),
                      ("--shape", "16x32"), ("--shape", "8x64x1"), ("--warmup", "0"),
                      ("--samples", "1"), ("--concurrency", "0"), ("--cuda-idle",),
                      ("--samples", "4097"), ("--require-split",), ("--ttl-seconds", "604801"),
                      ("--async", "--slot-bytes", "1"), ("--period-us", "18446744073709552"),
                      ("--mode", "latency", "--mode", "strict"), ("--trace", "x0"),
                      ("--trace", "./bad"), ("--unknown",)):
            with self.subTest(flags=flags):
                p = self.invoke("model.axir", "x0", "bad", *flags)
                self.assertEqual(p.returncode, 1)
                self.assertTrue(p.stderr)
                self.assertFalse((self.root / "bad").exists())
        self.assertGreater(self.invoke("model.axir", "x0", "x0").returncode, 0)
        self.assertEqual((self.root / "x0").read_bytes(), original)
        (self.root / "short").write_bytes(original[:-4])
        self.assertGreater(self.invoke("model.axir", "short", "bad").returncode, 0)
        self.assertFalse((self.root / "bad").exists())
        np.full((8, 64), np.nan, np.float32).tofile(self.root / "nonfinite")
        self.assertGreater(self.invoke("model.axir", "nonfinite", "bad").returncode, 0)
        self.assertFalse((self.root / "bad").exists())


if __name__ == "__main__":
    BINARY = Path(sys.argv.pop(1)).resolve(strict=True)
    sdk = BINARY.parent.parent / "share" / "axon"
    sys.path.insert(0, str(sdk if (sdk / "axon_export.py").is_file() else ROOT / "python"))
    unittest.main()
