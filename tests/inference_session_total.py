"""Exercise the installed total-cost probe and the paired policy."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

BINARY = Path(sys.argv.pop(1)).resolve(strict=True)
sdk = BINARY.parent.parent / "share" / "axon"
sys.path.insert(0, str(sdk if (sdk / "axon_session_total.py").is_file()
                       else Path(__file__).resolve().parents[1] / "python"))
from axon_packed import Graph, Op
import axon_session_total as total


class Total(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.model = self.root / "m.axir"
        g = Graph((128, 4))
        bias = g.weight(np.arange(4, dtype=np.float32))
        y = g.emit(Op.ADD_BIAS, g.input, bias)
        g.save(self.model, g.emit(Op.RELU, y))
        self.options = dict(binary=BINARY, calls=17, samples=2, profiles=self.root)

    def test_measured_sessions(self):
        for name, extra in (("session", []), ("cpu-tile", ["--tile-rows", "32"])):
            proc = subprocess.run([sys.executable, "-B", "-m", "axon_session_total", self.model,
                                   "--binary", BINARY, "--candidate", name, "--samples", "2",
                                   "--calls", "17", "--profiles", self.root, *extra],
                                  capture_output=True, text=True, timeout=90, cwd=self.root,
                                  env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=sys.path[0]))
            self.assertIn(proc.returncode, (0, 2), proc.stderr)
            r = json.loads(proc.stdout)
            self.assertEqual(r["decision"]["accepted"], proc.returncode == 0)
            self.assertEqual(r["published"], r["decision"]["accepted"])
            self.assertFalse(r["activated"])
            self.assertEqual(len(r["rows"]), 7)
            self.assertEqual(r["holdout"], total.summarize(r["rows"][1:]))
            self.assertEqual(r["holdout"]["pairs"], 6)
            for i, pair in enumerate(r["rows"]):
                self.assertEqual(pair["phase"], "holdout" if i else "proposal")
                self.assertEqual(pair["order"], [name, "cpu"] if i % 2 else ["cpu", name])
                for run in (pair["baseline"], pair["candidate"]):
                    self.assertEqual(run["seed"], i+471)
                    self.assertEqual(run["calls"], 17)
                    self.assertGreater(run["total_ns"], run["setup_ns"] + run["first_ns"])
                    self.assertEqual(run["max_abs_error"], 0)
                    self.assertGreaterEqual(run["max_ns"], run["p99_ns"])
                    self.assertEqual(run["device"], -1)
                self.assertEqual(pair["baseline"]["checksum"], pair["candidate"]["checksum"])
                self.assertEqual(bool(pair["candidate"]["session_key"]), name == "session")
            self.assertFalse(list(self.root.glob("*.inference")))

    def test_rejections(self):
        for options in ({"pairs": 4}, {"pairs": 7}, {"candidate": "cpu-tile"},
                        {"baseline": "cpu-fused", "candidate": "cpu-fused"}, {"calls": 4097}):
            with self.assertRaises(ValueError):
                total.compare(self.model, **(self.options | options))
        for args in (["--calls", "1"], ["--calls", "10", "--cuda-idle"],
                     ["--calls", "10", "--tile-rows", "42"]):
            p = subprocess.run([BINARY, self.model, "--route", "cpu", "--seed", "1", *args],
                               capture_output=True)
            self.assertEqual(p.returncode, 1)
            self.assertFalse(p.stdout)
        with self.assertRaisesRegex(ValueError, "insufficient|unavailable|CUDA|UUID|route"):
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""):
                total.compare(self.model, **self.options, cuda_idle=True)
        self.assertFalse(list(self.root.glob("*.json")))

    def test_holdout_veto(self):
        # Feed controlled clock values through the adapter using real reports.
        # No simulated timing is ever published.
        actual = subprocess.run
        for reject in ("total", "warm_p99", None):
            def timed(cmd, **kwargs):
                proc = actual(cmd, **kwargs)
                record = json.loads(proc.stdout)
                base = record["route"] == "cpu"
                slow = not base and record["seed"] == 477
                ns = 100 if base else 50
                record.update(setup_ns=100, first_ns=ns, total_ns=100 + 17*ns,
                              p50_ns=ns, p95_ns=ns, p99_ns=ns, p999_ns=ns,
                              max_ns=200, warm_p50_ns=ns, warm_p99_ns=ns)
                if slow and reject:
                    record["total_ns" if reject == "total" else "warm_p99_ns"] = (
                        2000 if reject == "total" else 120)
                proc.stdout = json.dumps(record)
                return proc

            with patch.object(total.subprocess, "run", timed):
                r = total.compare(self.model, **(self.options | dict(candidate="cpu-fused", profiles=None)))
            self.assertEqual(r["decision"]["accepted"], reject is None)
            self.assertEqual(r["decision"]["reason"], reject or "qualified")
            self.assertFalse(r["published"])

    def test_cuda_gap_preserves_order_and_fails_closed(self):
        # The next pair starts with the same GPU route that ended the first pair.
        # An unavailable device must abort it without retrying or falling back.
        events = []

        def launch(cmd, **kwargs):
            events.append(cmd[cmd.index("--route") + 1])
            if events.count("session") == 2:
                return subprocess.CompletedProcess(cmd, 1, "", "GPU active")
            return subprocess.CompletedProcess(cmd, 0, "{}", "")

        with patch.object(total.subprocess, "run", launch), \
             patch.object(total.time, "sleep", events.append), \
             patch.object(total, "_inspect", return_value={}), \
             self.assertRaisesRegex(ValueError, "GPU active"):
            total.compare(self.model, **self.options, cuda_idle=True)
        self.assertEqual(events, ["cpu", 1.25, "session", 1.25, "session"])
        self.assertFalse(list(self.root.glob("*.json")))

    def test_both_devices_need_two_complete_measurements(self):
        w = dict(n=8, setup_ns=1, elapsed_ns=80, p50_ns=10, p95_ns=10,
                 p99_ns=10, p999_ns=10, max_ns=10, misses=0, background_completed=0)
        cpu = dict(device=-1, rounds=[w, w], reason="selected")
        gpu = dict(device=0, rounds=[w, w], reason="no consistent advantage over selected route")
        info = dict(candidates=[cpu, gpu], validation=w)
        self.assertEqual(total._survey(info, 8, True), [cpu, gpu])
        with self.assertRaisesRegex(ValueError, "no measured CUDA"):
            total._survey(dict(info, candidates=[cpu, dict(gpu, reason="failed")]), 8, True)
        for c in (cpu, gpu):
            for rounds in ([], [w], [w, dict(w, n=7)], [w, dict(w, misses=1)]):
                c["rounds"] = rounds
                with self.assertRaisesRegex(ValueError, "no measured"):
                    total._survey(info, 8, True)
            c["rounds"] = [w, w]
        with self.assertRaisesRegex(ValueError, "measurement window"):
            total._survey(dict(info, validation=dict(w, n=7)), 8, True)


if __name__ == "__main__":
    unittest.main()
