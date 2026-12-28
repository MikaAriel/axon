"""Synthetic capture tests. No CUDA installation or accelerator required."""
import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import verify_pcie as pcie


def fixture(session, mode="mixed", *, enabled=False):
    header = dict(device="Test, GPU", session=session, mode=mode, driver=13000,
                  cc=89, cpu=0, headers=13000,
                  setup_ns=[1100, 1300, 1200][session-1], gdr_setup_ns=100,
                  gdr="ready" if enabled else "unavailable", gdr_ready=enabled,
                  mapped=enabled, batch=enabled, avx2=enabled, avx512=False, movdir64b=enabled)
    rows = [header]
    sizes = (64, 4096, 1048576) if mode == "mixed" else [4**i for i in range(1, 12)]
    for direction in ("h2d", "d2h", "ping"):
        for size in sizes:
            paths = ["pinned", "staged"]
            if enabled:
                paths += ["mapped", "batch"]
                if direction != "d2h" and size <= 65536:
                    paths += ["gdr"]
                    if size >= 64:
                        paths += ["avx2", "movdir64b"]
            for path in paths:
                # Only session one beats both pinned quantiles. The other two tie one each.
                steady = (20, 60) if path == "pinned" else [(10, 40), (20, 50), (15, 60)][session-1]
                first = [300, 50, 70][session-1]
                count = 1024 if size <= 16384 else 256 if size <= 262144 else 64
                pair = [[3, steady[0], 5], [6, steady[1], 90]]
                rows.append(dict(path=path, direction=direction, bytes=size, verified=count + 1,
                                 samples=[[1, first, 100]] + pair * (count // 2)))
    return rows


class CaptureTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def write(self, name, rows):
        with gzip.open(self.directory/f"{name}.jsonl.gz", "wt") as stream:
            for row in rows:
                print(json.dumps(row), file=stream)

    def run_cli(self):
        return subprocess.run([sys.executable, pcie.__file__, str(self.directory)],
                              capture_output=True, text=True)

    def test_complete(self):
        for i in (3, 1, 2):
            self.write(f"mixed-{i}", fixture(i))
            self.write(f"solo-{i}", fixture(i, "solo", enabled=True))
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Test, GPU", result.stderr)
        rows = list(csv.DictReader(result.stdout.splitlines()))
        self.assertEqual(len(rows), 18 + 132 + 16 + 24)
        keys = [(r["mode"], r["direction"], int(r["bytes"]), r["path"]) for r in rows]
        self.assertEqual(keys, sorted(keys))
        row = rows[keys.index(("mixed", "ping", 64, "staged"))]
        self.assertEqual([int(row[k]) for k in ("n", "p50_ns", "p99_ns", "p999_ns", "max_ns",
                                                "submit_p50_ns", "cpu_p50_ns", "first_p50_ns",
                                                "setup_first_p50_ns", "wins_vs_pinned")],
                         [3072, 20, 60, 60, 60, 3, 5, 70, 1250, 1])
        self.assertEqual(float(row["logical_GBps"]), 6.4)
        gdr = rows[keys.index(("solo", "h2d", 64, "avx2"))]
        self.assertEqual(int(gdr["setup_first_p50_ns"]), 1350)
        self.assertEqual(float(gdr["logical_GBps"]), 3.2)

    def test_rank(self):
        values = list(range(1, 2001))
        self.assertEqual([pcie.rank(values, p) for p in (500, 990, 999)], [1000, 1980, 1998])

    def test_sessions(self):
        for i in (1, 2):
            self.write(i, fixture(i))
        with self.assertRaisesRegex(ValueError, "sessions"):
            pcie.records(self.directory)
        self.write(3, fixture(1))
        with self.assertRaisesRegex(ValueError, "duplicate session"):
            pcie.records(self.directory)
        for field in ("driver", "cpu", "cc", "headers"):
            rows = fixture(3)
            rows[0][field] += 1
            self.write(3, rows)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "conditions"):
                pcie.records(self.directory)

    def test_capabilities(self):
        for i in range(1, 4):
            rows = fixture(i)
            rows[0]["avx512"] = True  # without GDRCopy the instruction alone enables no arm
            self.write(i, rows)
        self.assertEqual(len(pcie.records(self.directory)), 18)
        for path in ("gdr", "avx2", "movdir64b", "mapped", "batch"):
            rows = fixture(3, enabled=True)
            rows.remove(next(r for r in rows if r.get("path") == path))
            self.write(3, rows)
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "missing arms"):
                pcie.records(self.directory)

    def test_invalid_rows(self):
        for i in (1, 2):
            self.write(i, fixture(i))
        for change in (
            lambda r: r.pop(1), lambda r: r.append(r[-1]), lambda r: r[1].update(verified=2),
            lambda r: r[1].update(samples=[[1, 2, 3]], verified=1),
            lambda r: r[1].update(samples=r[1]["samples"][:2], verified=2),
            lambda r: r[1].update(path="gdr"), lambda r: r[1].update(bytes=16),
            lambda r: r[0].update(gdr="ready"), lambda r: r[0].update(batch=True),
            lambda r: r[0].update(batch=1), lambda r: r[0].update(gdr_setup_ns=2000),
            lambda r: r[0].update(session=True), lambda r: r[0].update(cpu=False),
        ):
            rows = fixture(3)
            change(rows)
            self.write(3, rows)
            with self.subTest(change=change), self.assertRaises(ValueError):
                pcie.records(self.directory)
        for sample in ([1, 2], [1, 0, 1], [3, 2, 1], [True, 2, 1], [1, 2, 1.0], [1, 2, -1]):
            rows = fixture(3)
            rows[1]["samples"][0] = sample
            self.write(3, rows)
            with self.subTest(sample=sample), self.assertRaises(ValueError):
                pcie.records(self.directory)

    def test_no_partial_output(self):
        for i in range(1, 4):
            self.write(i, fixture(i))
        with gzip.open(self.directory/"z.jsonl.gz", "wt") as stream:
            stream.write('{"session":1,"session":2}\n')
        result = self.run_cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("duplicate JSON key", result.stderr)
        self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
