"""No database, model file or device is required."""
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import axon_db_path as db


def fixture(route="direct", run=1):
    records = [dict(kind="start", run=run, driver="sqlite", route=route, rows=8,
                    offered=5, burst=2, slots=2, deadline_ns=90, period_ns=10**9, interval_ns=3*10**9,
                    background_offered=12, background_period_ns=250000000, prepare_ns=500)]
    for i, (state, ns) in enumerate([("consumed", 40), ("busy", 2), ("consumed", 30),
                                      ("expired", 90), ("consumed", 110)]):
        ok = state == "consumed"
        reads = {"keys": 8, "delta": int(i == 0)}.get(route, 1) if ok else 0
        records.append(dict(kind="cycle", run=run, i=i, arrival_ns=(i // 2) * 10**9,
                            state=state, producer_ns=1, e2e_ns=ns, late=ns >= 90,
                            committed=ok or state == "expired", ack=ok,
                            read_queries=reads, queries=reads + 3 if ok else 0,
                            session_sequence=i + 1 if ok else 0, input_bytes=128 if ok else 0,
                            output_bytes=128 if ok else 0, **{k: i if ok else 0 for k in db.STAGES}))
    records.append(dict(kind="summary", run=run, delivered=2, background_delivered=9,
                        p50_ns=40, p95_ns=110, p99_ns=110, p999_ns=110, max_ns=110, verified=True))
    return records


class VerifyTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write(self, rows, name="trace.jsonl"):
        path = self.root / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def test_gzip(self):
        source = self.write(fixture(), "raw.jsonl")
        archive = self.root / "raw.jsonl.gz"
        archive.write_bytes(gzip.compress(source.read_bytes()))
        self.assertEqual(db.verify([source]), db.verify([archive]))

    def test_entry_point(self):
        records = [{"kind": "plan"}] + fixture("keys") + fixture("delta", 2) + [{"kind": "recommend"}]
        result = subprocess.run([sys.executable, db.__file__, "verify", str(self.write(records)),
                                 "--paired", "--details", "--min-background-per-second", "3"],
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        keys, delta = map(json.loads, result.stdout.splitlines())
        self.assertEqual(keys["misses"], 3)
        self.assertEqual(keys["late"], 2)
        self.assertEqual(keys["late_consumed"], 1)
        self.assertEqual(keys["committed_unacked"], 1)
        self.assertEqual(keys["offered_per_s"], 5/3)
        self.assertEqual(keys["delivered_per_s"], 2/3)
        self.assertEqual(keys["background_offered_per_s"], 4)
        self.assertEqual(keys["background_delivered_per_s"], 3)
        self.assertEqual(keys["distributions"]["read_ns"]["p50"], 2)
        self.assertEqual(keys["distributions"]["producer_ns"]["n"], 5)
        self.assertEqual(keys["distributions"]["queries"]["total"], 33)
        self.assertEqual(delta["distributions"]["queries"]["total"], 10)

    def test_nearest_rank(self):
        self.assertEqual(db._distribution(range(2000, 0, -1)),
                         dict(p50=1000, p95=1900, p99=1980, p999=1998, max=2000))

    def test_all_rejected(self):
        records = fixture()
        for row in records[1:-1]:
            row.update(state="rejected", ack=False, committed=False, queries=0, read_queries=0,
                       session_sequence=0, input_bytes=0, output_bytes=0)
        records[-1].update(delivered=0, p50_ns=0, p95_ns=0, p99_ns=0, p999_ns=0, max_ns=0)
        report, = db.verify([self.write(records)])
        self.assertEqual(report["misses"], 5)
        self.assertEqual(report["p99_ns"], 0)

    def test_tamper(self):
        cases = [(0, "period_ns", 1), (0, "offered", 6), (0, "slots", 0),
                 (1, "ack", False), (1, "committed", False), (1, "queries", 3),
                 (1, "read_queries", 0), (1, "input_bytes", 0), (1, "output_bytes", 127), (1, "e2e_ns", True),
                 (1, "producer_ns", 41), (1, "read_ns", -1), (2, "i", 0), (2, "run", 9),
                 (2, "ack", True), (2, "state", "duplicate"), (2, "queries", 1),
                 (3, "arrival_ns", 1), (3, "session_sequence", 1), (3, "read_ns", 31),
                 (4, "late", False), (5, "state", "other"), (-1, "p50_ns", 30),
                 (-1, "p999_ns", 109), (-1, "delivered", 3), (-1, "background_delivered", 13),
                 (-1, "verified", 1)]
        for idx, field, value in cases:
            records = fixture()
            records[idx][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                db.verify([self.write(records)])

    def test_gaps_and_duplicates(self):
        rows = fixture()
        for records in ([], rows[:-1], rows[:3] + rows[4:], rows[1:], rows + rows):
            with self.assertRaises(ValueError):
                db.verify([self.write(records)])
        path = self.write(rows)
        path.write_text(path.read_text().replace('"i": 0', '"i": 1, "i": 0'))
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            db.verify([path])

    def test_pairing_and_floor(self):
        path = self.write(fixture())
        other = self.write(fixture("range"), "other.jsonl")
        self.assertEqual(len(db.verify([path, other], paired=True)), 2)
        with self.assertRaises(ValueError):
            db.verify([path, path], paired=True)
        with self.assertRaises(ValueError):
            db.verify([path], paired=True)
        with self.assertRaises(ValueError):
            db.verify([path], min_background_per_second=4)
        different = fixture("prepared")
        different[0]["background_offered"] = 11
        with self.assertRaises(ValueError):
            db.verify([path, self.write(different, "other.jsonl")], paired=True)


if __name__ == "__main__":
    unittest.main()
