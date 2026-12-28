"""Local one-shot Python workers only. Never invoke an inference runtime."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

SCRIPT = Path(__file__).resolve()
TOOL = SCRIPT.parents[1] / "tools" / "fabric_llama.py"


def mock():
    _, _, lane, fault, path, *tail = sys.argv
    flags = dict(zip(tail[::2], tail[1::2]))
    trial = int(flags["--trial"])
    length = int(flags["--input-tokens"])
    directory = Path(path)
    with (directory / "trace").open("a") as trace:
        print(trial, lane, length, file=trace)
    if fault == "timeout":
        time.sleep(10)
    if trial == 3 and fault == "barrier":
        # The paired arm must have both workers in flight before either returns.
        (directory / lane).touch()
        deadline = time.monotonic() + 5
        while not (directory / str(1 - int(lane))).exists():
            if time.monotonic() > deadline:
                return 2
            time.sleep(.005)
    row = dict(schema="llama-baseline-v1", trial=trial, model_sha256_declared=flags["--model-sha256"],
               architecture="mock", ftype=15, layers=1, parameters=1, model_tensor_bytes=4,
               gpu_layers_requested=0, gpu_layers_reported=None, threads=1, ctx=256,
               batch=128, ubatch=128, sampler="greedy", seed=0, seed_applied=False, warmups=0,
               input_tokens=length, output_tokens=16, input_ids=list(range(length)),
               output_ids=list(range(length, length + 16)), setup_ns=100, prefill_ns=10,
               token_interval_ns=[20]+[10]*15, gpu_free_before_bytes=0,
               gpu_free_ready_bytes=0, gpu_free_after_bytes=0, ttft_ns=20, decode_ns=150, request_ns=170, cold_e2e_ns=270)
    if lane == "1" and trial == 1:
        if fault == "interval":
            row["token_interval_ns"][1] += 1
        if fault == "offload":
            row["gpu_layers_requested"] = 99
        if fault == "tokens":
            row["input_ids"][-1] += 1
        if fault == "seed":
            row["seed"] = 1
        if fault == "batch":
            row["batch"] = 1
    if trial == 3 and lane == "1":
        if fault == "drop":
            print(path, file=sys.stderr)
            return 2
        if fault == "output":
            row["output_ids"][-1] += 1
    print(json.dumps(row))
    return 0


class Tests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.trace = self.root / "trace"

    def run_tool(self, fault, success=False, trusted=True, count=2):
        workers = [dict(argv=[sys.executable, "-B", str(SCRIPT), "--mock", str(i), fault, str(self.root)],
                        model_sha256="a" * 64, runtime_sha256="b" * 64, ftype=15) for i in range(2)]
        if fault in ("runtime_sha256", "model_sha256", "ftype"):
            workers[1][fault] = 9 if fault == "ftype" else "c" * 64
        timeout = "0.25" if fault == "timeout" else "10"
        args = [sys.executable, "-B", str(TOOL), "--requests", str(count), "--timeout", timeout]
        if trusted:
            args.append("--trusted")
        run = subprocess.run(args, input=json.dumps(dict(workers=workers)), capture_output=True,
                             text=True, timeout=30)
        self.assertEqual(run.returncode == 0, success)
        self.assertNotIn(str(self.root), run.stdout + run.stderr)
        self.assertNotIn(str(SCRIPT), run.stdout + run.stderr)
        return json.loads(run.stdout) if run.stdout else None

    def test_preflight(self):
        self.run_tool("ok", trusted=False)
        self.run_tool("ok", count=18)
        for key in ("runtime_sha256", "model_sha256", "ftype"):
            self.assertEqual(self.run_tool(key)["status"], "invalid_manifest")
        self.assertFalse(self.trace.exists())
        for key in ("tokens", "seed", "batch", "offload", "interval"):
            self.assertEqual(self.run_tool(key)["status"], "probe_failed_no_retry")
        self.assertTrue(all(line.startswith("1 ") for line in self.trace.read_text().splitlines()))

    def test_timeout(self):
        result = self.run_tool("timeout")
        self.assertEqual(result["status"], "probe_failed_no_retry")
        self.assertNotIn("single", result)
        if self.trace.exists():
            self.assertEqual(self.trace.read_text().splitlines(), ["1 0 32"])

    def test_schedule(self):
        report = self.run_tool("barrier", success=True, count=4)
        self.assertEqual(report["status"], "matched")
        self.assertEqual(len(report["probes"]), 4)
        self.assertEqual(len(self.trace.read_text().splitlines()), 12)
        self.assertEqual({r["worker"] for r in report["single"]["samples"]}, {report["single_worker"]})
        self.assertEqual({r["worker"] for r in report["pair"]["samples"]}, {0, 1})
        for arm in ("single", "pair"):
            records = report[arm]["samples"]
            self.assertEqual([r["id"] for r in records], list(range(4)))
            self.assertEqual([r["input_tokens"] for r in records], [32, 128, 32, 128])
            self.assertEqual(report[arm]["inter_token_count"],60)
            self.assertEqual(report[arm]["inter_token_p99_ns"],10)
            self.assertEqual(report[arm]["output_tps"], 64e9 / report[arm]["wall_ns"])
            last = {0: 0, 1: 0}
            for r in records:
                self.assertLessEqual(last[r["worker"]], r["queue_ns"])
                self.assertEqual(r["service_ns"] + r["queue_ns"], r["latency_ns"])
                last[r["worker"]] = r["latency_ns"]

    def test_no_retry(self):
        for fault in ("drop", "output"):
            result = self.run_tool(fault)
            self.assertEqual(result["status"], "pair_failed_no_retry")
            self.assertNotIn("throughput_ratio", result)
            calls = [s for s in self.trace.read_text().splitlines() if s.startswith("3 ")]
            self.assertEqual(sorted(calls), ["3 0 32", "3 1 128"])
            self.trace.unlink()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--mock"]:
        sys.exit(mock())
    unittest.main()
