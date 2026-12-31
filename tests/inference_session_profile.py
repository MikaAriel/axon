"""Exercise the offline policy with a real native binary and synthetic AXIR."""
import copy
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

BINARY = Path(sys.argv.pop(1)).resolve(strict=True)
sdk = BINARY.parent.parent / "share" / "axon"
MODULES = sdk if (sdk / "axon_session_profile.py").is_file() else Path(__file__).resolve().parents[1] / "python"
sys.path.insert(0, str(MODULES))
import axon_adaptive as policy
import axon_session_profile as helper


def fixture(fusion):
    # Packed ReLU, optionally preceded by a linear transform and row bias.
    rows, cols = 64, 128
    shape = struct.pack("<III", rows, cols, cols)
    absent = 2**64 - 1
    weights, shapes = b"", shape
    if fusion:
        weights = struct.pack("<f", 1/cols)*cols**2
        weights += struct.pack("<128f", *[(i % 5 - 2) / 8 for i in range(cols)])
        shapes += struct.pack("<III", cols, cols, cols) + struct.pack("<III", 1, cols, cols)
        nodes = [(17, 0, 1), (18, 3, 2), (11, 4, absent)]
    else:
        nodes = [(11, 0, absent)]
    ops = b"".join(struct.pack("<IIQQQdd", op, 1, a, b, absent, 1e-5, 1.) for op, a, b in nodes)
    payload = shapes + shape*len(nodes) + ops + weights
    header = struct.pack("<8sIIIIQ32s", b"AXONIR1\0", 1, 32, 2 if fusion else 0, len(nodes), len(weights),
                         hashlib.sha256(payload).digest())
    return header + payload


class SessionProfile(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.profiles = self.root / "profiles"
        self.profiles.mkdir(mode=0o700)
        self.model = self.root / "model.axir"
        self.model.write_bytes(fixture(True))

    def invoke(self, *args, rejected=False):
        proc = subprocess.run([sys.executable, "-B", "-m", "axon_session_profile", self.model,
                               "--binary", BINARY, "--profiles", self.profiles, *args],
                              env=dict(os.environ, PYTHONPATH=str(MODULES), CUDA_VISIBLE_DEVICES=""),
                              capture_output=True, text=True, cwd=self.root, timeout=60)
        if rejected is not None:
            self.assertEqual(proc.returncode, int(rejected), proc.stderr or proc.stdout)
        row = json.loads(proc.stdout)
        self.assertEqual(row["activated"], "--apply" in args and proc.returncode == 0)
        if proc.returncode:
            self.assertEqual(proc.returncode, 1)
            self.assertEqual(row["status"], "rejected")
        else:
            self.assertRegex(row["key"], "^[a-f0-9]{64}$")
            self.assertFalse(list(self.profiles.glob("*.inference")))
        return row

    def test_control(self):
        self.model.write_bytes(fixture(False))
        report = self.invoke()
        self.assertEqual(report["status"], "control")
        self.assertEqual(report["reason"], "no_fusion_candidate")
        self.assertEqual(report["resolved"], "cpu")
        self.assertFalse(report["published"])
        self.assertEqual(list(self.profiles.iterdir()), [])
        changed = self.invoke("--contention", "other")
        self.assertNotEqual(report["key"], changed["key"])

    def test_fresh_measurements(self):
        x = self.root / "input.f32"
        x.write_bytes(struct.pack("<f", 0.25)*8192)
        args = ("--input", x, "--samples", "100")
        report = self.invoke(*args)
        self.assertEqual((report["samples"], report["expected_calls"]), (100, 128))
        other = self.invoke(*args, "--expected-calls", "4096")
        self.assertNotEqual(report["key"], other["key"])
        self.assertEqual((other["samples"], other["expected_calls"]), (100, 4096))
        self.assertEqual(len(report["decisions"]), 2)
        self.assertEqual(len(set(report["window_ids"])), 2)
        approved = report["selected"] == "cpu-fused" and report["decisions"] == ["prepared"]*2
        self.assertEqual(report["published"], approved)
        self.assertEqual(report["status"], "approved" if approved else "control")
        self.assertEqual(report["resolved"], "prepared" if approved else "cpu")
        receipt = self.profiles / (report["key"] + ".json")
        self.assertEqual(receipt.exists(), approved)
        self.assertEqual(x.read_bytes(), struct.pack("<f", 0.25)*8192)
        out = self.root / "output.f32"
        args += ("--apply", report["key"], "--output", out)
        if not approved:
            self.assertIn("unapproved", self.invoke(*args, rejected=True)["reason"])
            self.assertFalse(out.exists())
            return
        original = receipt.read_bytes()
        saved = json.loads(original)["current"]
        self.assertEqual([saved["train_id"], saved["holdout_id"]], report["window_ids"])
        self.assertEqual(policy.resolve(self.profiles, report["key"], "cpu",
                                        allowed=("cpu", "prepared"), mode="apply", calls=128,
                                        pinned_bytes=0, device_bytes=0), "prepared")
        with patch.object(policy.time, "time", return_value=saved["created"] + saved["ttl"]):
            with self.assertRaisesRegex(ValueError, "expired"):
                helper.profile(self.model, binary=BINARY, profiles=self.profiles, samples=100,
                               input_path=x, apply=report["key"], output=out)
        self.model.write_bytes(fixture(False))
        self.assertIn("key mismatch", self.invoke(*args, rejected=True)["reason"])
        self.model.write_bytes(fixture(True))
        self.assertIn("key mismatch", self.invoke(*args, "--contention", "busy", rejected=True)["reason"])
        self.assertFalse(out.exists())
        applied = self.invoke(*args, rejected=None)
        self.assertEqual(receipt.read_bytes(), original)
        if applied["activated"]:
            self.assertEqual(applied["status"], "applied")
            self.assertFalse(applied["published"])
            self.assertEqual(applied["key"], report["key"])
            self.assertEqual(applied["decisions"], ["prepared"]*2)
            self.assertNotEqual(applied["window_ids"], report["window_ids"])
            expected = struct.pack("<128f", *[(i % 5)/8 for i in range(128)])*64
            self.assertEqual(out.read_bytes(), expected)
        else:
            self.assertIn(applied["reason"], ("required session route mismatch",
                                              "fresh measurements did not requalify"))
            self.assertFalse(out.exists())

    def test_rejections(self):
        out = self.root / "output.f32"
        self.invoke("--output", out, rejected=True)
        self.invoke("--apply", "0"*64, "--output", out, rejected=True)
        self.assertFalse(out.exists())
        self.assertIn("invalid", self.invoke("--apply", "x"*64, rejected=True)["reason"])
        self.assertIn("unapproved", self.invoke("--apply", "0"*64, rejected=True)["reason"])
        self.assertIn("new output", self.invoke("--apply", "0"*64, "--input", self.model,
                                                "--output", self.model, rejected=True)["reason"])
        self.invoke("--samples", "99", rejected=True)
        self.invoke("--ttl-seconds", "0", rejected=True)
        self.invoke("--input", self.model, rejected=True)
        self.profiles.chmod(0o755)
        self.invoke(rejected=True)
        self.profiles.chmod(0o700)
        self.model.write_bytes(self.model.read_bytes()[:-1])
        self.invoke(rejected=True)
        self.assertEqual(list(self.profiles.iterdir()), [])

    def test_tamper(self):
        # Validation-only mutations of a fresh receipt never reach publish().
        raw = subprocess.check_output([BINARY, self.model, "--no-optimize", "--no-cpu-tiles",
                                       "--mode", "latency",
                                       "--samples", "100"], env=helper.ENV)
        source = json.loads(raw)
        graph, shape, _ = helper._model(self.model)
        helper._inspect(source, 100, graph, shape, True)
        for path, value in (
            (("optimize",), True), (("engine", "cpu_panel"), 32),
            (("candidates", 1, "cpu_panel"), 16), (("candidates", 0, "single_wait"), True),
            (("engine", "contract", "single_wait"), True), (("engine", "cpu_threads"), 2),
            (("binding", "calls"), 101), (("trace", "uncertain"), 1),
            (("machine", "cuda"), True), (("cache",), "hit"),
            (("candidates", 0, "rounds", 1, "n"), 0),
            (("candidates", 1, "slots"), 1), (("candidates", 1, "device"), 0),
            (("candidates", 1, "reason"), "failed"), (("engine", "contract", "failed"), True),
            (("candidates", 1, "replay"), True), (("trace", "recorded"), True),
        ):
            with self.subTest(field=path):
                row = copy.deepcopy(source)
                target = row["explain"]
                for part in path[:-1]:
                    target = target[part]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    helper._inspect(row, 100, graph, shape, True)


if __name__ == "__main__":
    unittest.main()
