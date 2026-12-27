"""Check the public projection without shipping the private benchmark archives."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import device_legacy as legacy


class LegacyReportTests(unittest.TestCase):
    def setUp(self):
        path = ROOT / "benchmarks/devices/raspberry-pi-zero-w/20261227.json"
        self.doc = json.loads(path.read_text(encoding="utf-8"))

    def test_historical_totals(self):
        legacy.check_pi(self.doc)
        summary = self.doc["summary"]
        self.assertEqual(summary["requests"], 60480)
        self.assertEqual(summary["runs"], 3 * summary["conditions"])
        candidates = self.doc["observed_candidates"]
        self.assertEqual(len(candidates), 12)
        self.assertEqual(sum(row["wins"] == 3 for row in candidates), 2)
        self.assertEqual(sum(not row["same_winner_combined"] for row in candidates), 3)
        self.assertEqual(self.doc["calibration"]["replay_hits"], 42)

    def test_changed_measurement_or_added_field(self):
        for update in ({"status": "active"}, {"host": "unpublished"}, {"source_sha256": {}}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                legacy.check_pi({**self.doc, **update})
        self.doc["observed_candidates"][0]["wins"] += 1
        with self.assertRaises(ValueError):
            legacy.check_pi(self.doc)

    def test_missing_unknown_and_ambiguous_archives(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "expected one"):
                legacy.import_pi(root)
            (root / "AXON-ALL-a.zip").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "digest"):
                legacy.import_pi(root)
            (root / "AXON-ALL-b.zip").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "expected one"):
                legacy.import_pi(root)

    def test_nearest_rank_includes_tail(self):
        self.assertEqual(legacy._p99(range(1, 101)), 99)
        self.assertEqual(legacy._p99(range(1, 361)), 357)

    def test_round_and_combined_winners_can_differ(self):
        trials = {}
        for mode in ("local_heap", "local_pool"):
            for depth in (1, 4, 8):
                times = [100, 100, 100]
                if mode == "local_heap" and depth == 1:
                    times = [10, 10, 1000]
                if mode == "local_pool" and depth == 1:
                    times = [20, 20, 20]
                trials[mode, 32, 16, depth] = [
                    dict(p99=ns, rate=1e9 / ns, elapsed=[ns], duration=ns) for ns in times]
        prior = dict(mode="local_heap", depth=1, p99_ms=0.0, rate=1e8)
        shape = dict(precision_bits=32, m=16, n=16, k=16, minimum_observed_median_run_p99=prior,
                     maximum_observed_median_run_throughput=prior)
        for row in legacy._candidates(trials, {"measured_candidates": [shape]}):
            self.assertEqual(row["wins"], 2)
            self.assertEqual(row["combined_p99_ns"], 1000)
            self.assertFalse(row["same_winner_combined"])


if __name__ == "__main__":
    unittest.main()
