"""Offline negative tests for the evidence package and the HTML renderer."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import metal_report as report


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = report.read_archive(report.ROOT, "measurements")

    def test_unverified_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "measurements.sha256").write_text("0" * 64 + "  measurements.json.gz\n")
            (root / "measurements.json.gz").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "changed measurements"):
                report.read_archive(root, "measurements")

    def test_compiler_package(self):
        records = copy.deepcopy(self.data["compiled"])
        records[-1]["aoti_sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "compiled package drift"):
            list(
                report.inference(
                    "cpu1", "mlp-8-64", records, self.data["fixtures"]["mlp-8-64"], compiled=True
                )
            )

    def test_contract_drift(self):
        fixture = "mlp-8-64"
        meta = self.data["fixtures"][fixture]
        for key, value in [
            ("input_sha256", "0" * 64),
            ("samples", 100),
            ("threads", 4),
            ("gpu_model", report.GPUS["sm86"]),
            ("vram_sampled_bytes", None),
        ]:
            group = copy.deepcopy(self.data["inference"]["sm120"][fixture])
            group[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                list(report.inference("sm120", fixture, group, meta))

    def test_incomplete_replay(self):
        for key, value in (("audit_order", False), ("gpu_model", report.GPUS["sm86"])):
            data = copy.deepcopy(self.data)
            data["order"]["sm120"]["mlp-8-64"][1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                list(report.ordered_diagnostic(data))

    def test_nonfinite_csv_values(self):
        data = copy.deepcopy(self.data["telemetry"])
        data["sm86"][0][0] = float("nan")
        with self.assertRaises(ValueError):
            list(report.telemetry(data))

    def test_embedded_data_cannot_close_tag(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "report.html"
            probe = {"probe": "</script><p>"}
            report.render(probe, dest)
            payload = dest.read_text().split('id="measurements">')[1].split("</script>")[0]
            self.assertNotIn("<", payload)
            self.assertEqual(json.loads(payload), probe)


if __name__ == "__main__":
    unittest.main()
