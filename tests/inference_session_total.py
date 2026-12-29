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


if __name__ == "__main__":
    unittest.main()
