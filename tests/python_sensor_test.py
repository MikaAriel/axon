"""Exercise the stdio protocol and independent spectral replay without sysfs."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import benchmark_sensor as sensor

CLI = [sys.executable, "-B", str(TOOLS / "benchmark_sensor.py")]


class SensorTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.fixture = Path(directory.name) / "input"
        self.command = CLI + ["--serve", "--fixture", str(self.fixture)]

    def test_flat_window_has_tied_non_dc_peaks(self):
        self.fixture.write_text("48000\n" * 68)
        raw = subprocess.check_output(CLI + ["--samples", "5", "--"] + self.command)
        doc = json.loads(raw)
        self.assertEqual(doc["device"]["source"], "fixture")
        self.assertEqual(len(doc["rows"]), 68)
        for row in doc["rows"][63:]:
            self.assertEqual(row["magnitude"], [64 * 48000] + [0] * 32)
        record = self.fixture.with_suffix(".json")
        record.write_bytes(raw)
        result = json.loads(subprocess.check_output(CLI + ["--check", str(record)]))
        self.assertEqual(result["samples"], 5)
        doc["rows"][-1]["peak"] = 32
        doc["digest"] = sensor.digest(doc)
        sensor.validate(doc)

    def test_independent_replay_includes_warmup(self):
        self.fixture.write_text("51000\n49000\n" * 66)
        doc = sensor.measure(self.command + ["--size", "128"], 5, 15)
        self.assertEqual(doc["rows"][-1]["peak"], 64)
        doc["digest"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "digest"):
            sensor.validate(doc)
        for index, key, value in ((0, "mc", 51001), (-1, "peak", 4), (-1, "seq", 0),
                                  (-1, "magnitude", [0.] * 65), (-1, "rtt_ns", 0)):
            with self.subTest(field=key):
                bad = copy.deepcopy(doc)
                bad["rows"][index][key] = value
                bad["digest"] = sensor.digest(bad)
                with self.assertRaises(ValueError):
                    sensor.validate(bad)
        doc["summary_ns"]["rtt_ns"]["p50"] = 0
        doc["digest"] = sensor.digest(doc)
        with self.assertRaisesRegex(ValueError, "summary"):
            sensor.validate(doc)

    def test_invalid_sensor_read_ends_run_without_report(self):
        self.fixture.write_text("42000\nbad\n")
        result = subprocess.run(CLI + ["--samples", "2", "--"] + self.command,
                                capture_output=True, timeout=20)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, b"")
        self.assertIn(b"sensor stream closed", result.stderr)

    def test_timeout_on_partial_reply(self):
        with self.assertRaises(TimeoutError):
            sensor.measure([sys.executable, "-c",
                            "import time; print('{', end='', flush=True); time.sleep(4)"], 1, 0.2)


if __name__ == "__main__":
    unittest.main()
