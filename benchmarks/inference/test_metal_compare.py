"""Offline tests for paired warm intervals. No inference libraries required."""

import json
import unittest

from metal_compare import compare, unique_fields


def trials(count=10, target="fused"):
    rows = []
    for i in range(count):
        for j, mode in enumerate(("ort", target)[:: -1 if i % 2 else 1]):
            unit = 1000 * (i + 1)
            p50 = unit * (2 if mode == "ort" else 1)
            p99 = unit * (3 if mode == "ort" else 4)
            rows.append(
                dict(
                    round=i,
                    position=j,
                    mode=mode,
                    route=mode,
                    fixture="mlp",
                    device="cpu",
                    threads=1,
                    samples=100,
                    input_sha256="a" * 64,
                    model_sha256="b" * 64,
                    max_abs=0,
                    vram_sampled_bytes=None,
                    checksum=1.0,
                    rss_kib=64,
                    prepare_ns=10,
                    first_ns=20,
                    elapsed_ns=[30, 200, 900, 1000, 5000],
                    audit_order=False,
                    warm_ns=dict(p50=p50, p95=2 * unit, p99=p99, max=5 * unit),
                    warm_total_ns=200 * unit,
                )
            )
    return rows


class Warm(unittest.TestCase):
    def test_rounds_are_paired(self):
        report = compare(trials(), "ort", "fused")
        self.assertEqual(report["p50"]["ci95"], [2, 2])
        self.assertEqual(report["p50"]["wins"], 10)
        self.assertEqual(report["p50"]["base_us"], 11)
        self.assertEqual(report["p99"]["ci95"], [0.75, 0.75])
        self.assertEqual(report["p99"]["losses"], 10)

    def test_median_of_ratios_and_pilot(self):
        rows = trials(3)
        rows[0]["warm_ns"]["p50"] = 1000
        rows[2]["warm_ns"]["p50"] = 4000
        stats = compare(rows, "ort", "fused", 3)["p50"]
        self.assertEqual(stats["ties"], 2)
        self.assertEqual(stats["speedup"], 1)
        self.assertNotEqual(stats["speedup"], stats["base_us"] / stats["target_us"])
        self.assertIsNone(stats["ci95"])

    def test_short_or_mismatched(self):
        for key, value in (
            ("mode", "fused"),
            ("round", 0),
            ("position", 0),
            ("audit_order", True),
            ("model_sha256", "c" * 64),
            ("warm_ns", {}),
        ):
            rows = trials(2)
            rows[-1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(rows, "ort", "fused", 2)
        for base, target in (("ort", "ort"), ("missing", "ort")):
            with self.assertRaises(ValueError):
                compare(trials(2), base, target, 2)
        with self.assertRaises(ValueError):
            compare(trials(9), "ort", "fused")

    def test_gpu_and_compiler_identity(self):
        rows = trials(2, "aoti")
        for row in rows:
            row.update(device="cuda", gpu_model="A", vram_sampled_bytes=1)
            row.update(aoti_sha256="e" * 64, aoti_build_ns=30)
        compare(rows, "ort", "aoti", 2)
        for key, val in (("gpu_model", "B"), ("vram_sampled_bytes", None), ("aoti_sha256", "a" * 64)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare([*rows[:-1], {**rows[-1], key: val}], "ort", "aoti", 2)

    def test_session_selection_counts_and_key(self):
        rows = trials(2, "native-python")
        for i in (1, 2):
            rows[i]["session"] = dict(selected=f"path{i}", key="k", evidence="survey", cache="miss")
        stats = compare(rows, "ort", "native-python", 2)
        self.assertEqual(stats["native_python_selections"], {"path1": 1, "path2": 1})
        rows[1]["session"]["key"] = "other"
        with self.assertRaises(ValueError):
            compare(rows, "ort", "native-python", 2)

    def test_fixed_cpu_requires_probe_evidence(self):
        rows = trials(2, "fixed-python")
        for i in (1, 2):
            rows[i]["engine"] = dict(device=-1, candidate_selected=True, parity_probes=2)
        compare(rows, "ort", "fixed-python", 2)
        for k, v in (("device", 0), ("candidate_selected", 1), ("parity_probes", 0)):
            damaged = dict(rows[2], engine={**rows[2]["engine"], k: v})
            with self.subTest(key=k), self.assertRaises(ValueError):
                compare([*rows[:2], damaged, rows[3]], "ort", "fixed-python", 2)
        del rows[2]["engine"]
        with self.assertRaises(ValueError):
            compare(rows, "ort", "fixed-python", 2)

    def test_duplicate_json_field(self):
        with self.assertRaises(ValueError):
            json.loads('{"warm_ns":{"p50":9, "p50":1}}', object_pairs_hook=unique_fields)


if __name__ == "__main__":
    unittest.main()
