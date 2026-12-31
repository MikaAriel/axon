"""Exercise startup and offline qualification through the native CPU CLI."""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OMP_NUM_THREADS="1")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "inference"))
import compare

# Give functional checks enough scheduling slack on shared CI machines.
# The benchmark separately compares 10 ms arrivals on the one-slot route.
FIXED = ("--mode", "strict", "--period-us", "100000", "--deadline-us", "1000000")


class AutomaticSessionCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from axon_export import export
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        torch.manual_seed(compare.SEED)
        net = compare.model(64, "gemm")
        x = torch.randn(8, 64)
        export(torch.export.export(net, (x,)), cls.root / "model.axir")
        x.numpy().tofile(cls.root / "input.f32")
        cls.reference = net(x).numpy()

    def setUp(self):
        self.base = self.root / self._testMethodName
        self.base.mkdir(mode=0o700)
        self.cache = self.base / "axon"
        self.env = dict(os.environ, HOME=str(self.base), XDG_CACHE_HOME=str(self.base),
                        PYTHONHOME="", PYTHONPATH="")
        self.calls = 0

    def invoke(self, *args, code=0, timeout=15, device="cpu"):
        self.calls += 1
        output = self.base / f"out-{self.calls}.f32"
        trace = self.base / f"trace-{self.calls}.jsonl"
        process = subprocess.run([BINARY, "model.axir", "input.f32", output, "--device", device,
                                  "--samples", "4", "--warmup", "2", "--trace", trace, *args],
                                 cwd=self.root, env=self.env, capture_output=True, text=True,
                                 timeout=timeout)
        self.assertEqual(process.returncode, code, process.stderr + process.stdout)
        if code:
            self.assertFalse(output.exists())
            self.assertFalse(trace.exists())
            self.assertTrue(process.stderr)
            if code == 1:
                return process.stderr
        row = json.loads(process.stdout)
        info = row["explain"]
        if code == 2:
            self.assertIs(row["qualified"], False)
            self.assertIs(info["qualified"], False)
            self.assertIsNone(info["selected"])
        else:
            self.assertTrue(trace.is_file())
            self.assertFalse(info["machine"]["cuda"])
            self.assertFalse(info["hard_rt"])
            self.assertFalse(info["wcet_proven"])
            expected = True if "--deadline-us" in args and "--period-us" in args else None
            self.assertIs(row["qualified"], expected)
            self.assertIs(info["qualified"], expected)
            got = np.fromfile(output, np.float32).reshape(self.reference.shape)
            np.testing.assert_allclose(got, self.reference, atol=compare.ATOL, rtol=compare.RTOL,
                                       equal_nan=False)
        return info

    def test_specialized_requires_fixed_idle_gpu(self):
        for opts in ((), ("--profiling", "qualify"), (*FIXED, "--profiling", "auto")):
            self.assertIn("specialized rows", self.invoke("--specialized-rows", *opts, code=1))

    def test_specialized_rejects_incompatible_goals_before_device_probe(self):
        flags = ("--specialized-rows", "--cuda-idle")
        self.assertIn("CUDA_VISIBLE_DEVICES", self.invoke(*flags, *FIXED, "--profiling=qualify",
                                                         device="auto", code=1))
        # Pass CLI UUID syntax checks only. Goal validation must fail before detection.
        self.env["CUDA_VISIBLE_DEVICES"] = "GPU-00000000-0000-0000-0000-000000000000"
        for opts in ((*FIXED, "--profiling=standard"),
                     ("--deadline-us=1000000", "--profiling=qualify"),
                     (*FIXED, "--profiling=qualify", "--background"),
                     (*FIXED, "--profiling=auto", "--background-period-us=100000"),
                     (*FIXED, "--profiling=qualify", "--require-split")):
            with self.subTest(opts=opts):
                self.assertIn("specialized rows", self.invoke(*flags, *opts, device="auto", code=1))
        self.assertFalse(self.cache.exists())

    def test_cache_is_opt_in_and_private(self):
        self.assertEqual(self.invoke("--profiling=standard")["cache"], "disabled")
        self.assertFalse(self.cache.exists())
        opts = ("--profiling", "auto", "--prepare-budget-ms", "2000")
        first = self.invoke(*opts)
        self.assertEqual(first["cache"], "miss")
        self.assertEqual(self.cache.stat().st_mode & 0o777, 0o700)
        hint = self.cache / (first["key"] + ".inference")
        self.assertEqual(hint.stat().st_mode & 0o777, 0o600)
        second = self.invoke(*opts)
        self.assertEqual(second["key"], first["key"])
        # Performance drift can prompt a new survey even with a matching file.
        self.assertIn(second["cache"], ("hit", "stale", "reselected"))
        self.assertEqual(second["evidence"], "measured_survey" if second["cache"] == "stale"
                         else "remeasured_shortlist")
        refreshed = self.invoke("--profiling=qualify")
        self.assertEqual(refreshed["cache"], "refresh")
        self.assertEqual(refreshed["evidence"], "measured_survey")
        self.assertFalse(list(self.cache.glob("*.qualified")))

    def test_auto_never_replays_long_schedule_at_startup(self):
        refused = self.invoke("--profiling", "auto", "--mode", "strict", "--deadline-us", "50000",
                              "--period-us", "60000000", code=2, timeout=5)
        self.assertEqual(refused["cache"], "miss")
        self.assertFalse(list(self.cache.iterdir()))

    def test_ordinary_profile_cannot_authorize_periodic_auto(self):
        profiles = self.base / "custom"
        profiles.mkdir(mode=0o700)
        opts = (*FIXED, "--profiles", profiles)
        first = self.invoke(*opts, "--profiling", "standard")
        self.assertTrue((profiles / (first["key"] + ".inference")).is_file())
        self.invoke(*opts, "--profiling", "auto", code=2)
        self.assertFalse(list(profiles.glob("*.qualified")))
        self.assertFalse(self.cache.exists())

    def test_offline_qualification_and_reuse(self):
        proof = self.invoke(*FIXED, "--profiling", "qualify")
        self.assertEqual(proof["evidence"], "fixed_arrivals")
        chosen, = [r for r in proof["candidates"] if r["name"] == proof["selected"]]
        self.assertEqual(len(chosen["checks"]), 2)
        self.assertTrue(chosen["confirmation"]["passed"])
        receipt = self.cache / (proof["key"] + ".qualified")
        self.assertEqual(receipt.stat().st_mode & 0o777, 0o600)
        original = receipt.read_bytes()
        lock = self.cache / (proof["key"] + ".qualifying")
        with lock.open("r+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            self.assertIn("writer busy", self.invoke(*FIXED, "--profiling", "qualify", code=1))
            self.assertEqual(receipt.read_bytes(), original)
        opts = (*FIXED, "--profiling", "auto")
        fast = self.invoke(*opts)
        self.assertEqual(fast["evidence"], "cached_qualification")
        self.assertEqual(fast["cache"], "hit")
        self.assertEqual(fast["qualification_windows"], 3)
        self.assertEqual(fast["qualification_arrivals"], 12)
        self.assertTrue(fast["target_met"])
        self.assertEqual(fast["key"], proof["key"])
        self.assertEqual(fast["selected"], proof["selected"])
        self.assertFalse(any(r["checks"] for r in fast["candidates"]))
        self.assertEqual(receipt.read_bytes(), original)
        for flag in ("--contention=mixed", "--repeats=3", "--expected-calls=256"):
            with self.subTest(flag=flag):
                self.invoke(*opts, flag, code=2)
        receipt.write_bytes(original[:-1] + b"!")
        self.assertEqual(self.invoke(*opts, code=2)["cache"], "invalid")
        receipt.write_bytes(original)
        # A caller can tighten the maximum age. File mtimes are not evidence.
        time.sleep(1.05)
        self.assertEqual(self.invoke(*opts, "--ttl-seconds=1", code=2)["cache"], "expired")

    def test_background_contract_survives_restart_without_replaying_load(self):
        load = (*FIXED, "--background-period-us", "100000")
        opts = (*load, "--min-background-per-second", "5")
        proof = self.invoke(*opts, "--profiling", "qualify")
        chosen, = [r for r in proof["candidates"] if r["name"] == proof["selected"]]
        for window in (*chosen["rounds"], *chosen["checks"], chosen["confirmation"]):
            self.assertEqual(window["foreground"]["offered"], 4)
            self.assertEqual(window["foreground"]["on_time"], 4)
            self.assertEqual(window["background"]["offered"], 4)
            self.assertGreaterEqual(window["background"]["delivered_per_second"], 5)
        fast = self.invoke(*opts, "--profiling", "auto")
        self.assertEqual(fast["key"], proof["key"])
        self.assertEqual(fast["evidence"], "cached_qualification")
        self.assertEqual(fast["validation"]["background_completed"], 0)
        self.assertNotIn("background", fast["validation"])
        self.invoke(*load, "--min-background-per-second", "6", "--profiling", "auto", code=2)

    def test_failed_survey_does_not_publish(self):
        # Two simultaneous arrivals cannot both enter a single-slot queue.
        opts = (*FIXED, "--burst", "2", "--concurrency", "1")
        self.invoke(*opts, "--profiling", "qualify", code=2)
        self.assertFalse(list(self.cache.glob("*.qualified")))
        self.invoke(*opts, "--profiling", "auto", code=2)

    def test_budget_exhaustion_cannot_publish_partial_measurements(self):
        # A lock on this test's private cache gives a deterministic delay
        # independent of CPU speed and of other workers on the CI runner.
        self.cache.mkdir(mode=0o700)
        directory = os.open(self.cache, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(directory, fcntl.LOCK_EX)
            reason = self.invoke("--profiling=auto", "--prepare-budget-ms=20", code=1, timeout=5)
        finally:
            os.close(directory)
        self.assertIn("budget", reason)
        self.assertFalse(list(self.cache.glob("*.inference")))
        self.assertFalse(list(self.cache.glob("*.qualified")))

    def test_invalid_profiling_options(self):
        for flags in (("--profiling=unknown",), ("--prepare-budget-ms=100",),
                      ("--profiling=auto", "--prepare-budget-ms=0"),
                      ("--profiling=auto", "--period-us=60000000"),
                      ("--profiling=auto", "--mode=strict", "--deadline-us=50000"),
                      ("--profiling=qualify", "--prepare-budget-ms=100")):
            with self.subTest(flags=flags):
                self.invoke(*flags, code=1)


if __name__ == "__main__":
    BINARY = Path(sys.argv.pop(1)).resolve(strict=True)
    sdk = BINARY.parent.parent / "share" / "axon"
    sys.path.insert(0, str(sdk if (sdk / "axon_export.py").is_file() else ROOT / "python"))
    unittest.main()
