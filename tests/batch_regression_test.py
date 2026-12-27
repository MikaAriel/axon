"""Verify order diagnostics without relying on shared CI runner speed."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import batch_regression as br


def seal(doc):
    doc["digest"] = br.fingerprint(doc)
    return doc


def fixture(boot=1, b=80):
    def make(ns):
        return ",".join(br.HEADER)+"\n"+"".join(
            f"{n},0,{i},{order},11,{ns},1\n"
            for n in br.SIZES for i, order in enumerate(br.ORDERS))
    blocks = [dict(pair=pair, seed=seed, csv=[make(100 if x == "A" else b) for x in pair])
              for pair, seed in br.schedule(4, 1)]
    return seal(dict(schema=br.SCHEMA, binaries={"A": "1"*64, "B": "2"*64},
                     boot=f"{boot:064x}", machine="f"*64, blocks=blocks, pairs=4, rounds=1, cpu=11, seed=1))


class TestRegression(unittest.TestCase):
    def test_matched(self):
        rows = list(br.compare([fixture()]))
        self.assertEqual(len(rows), 45)
        for r in rows:
            self.assertEqual(r["diagnostic"], "inconclusive")
            self.assertEqual(r["b_over_a"], .8)
            self.assertEqual(r["ab_b_over_a"], r["ba_b_over_a"])
            self.assertIsNone(r["median_interval_95"])

    def test_interval(self):
        self.assertIsNone(br.median_interval(range(5)))
        self.assertEqual(br.median_interval(range(6)), (0, 5))
        for ratio, status in ((80, "improved"), (101, "within_tolerance"), (120, "regression")):
            self.assertEqual(next(br.compare([fixture(i, ratio) for i in range(6)]))["diagnostic"], status)

    def test_controls(self):
        docs = [fixture(i) for i in range(6)]
        for pair in ("AA", "AB"):
            changed = copy.deepcopy(docs)
            for doc in changed:
                for block in doc["blocks"]:
                    if block["pair"] == pair:
                        block["csv"][1] = block["csv"][1].replace(",80,1", ",150,1").replace(",100,1", ",150,1")
                seal(doc)
            self.assertEqual(next(br.compare(changed))["diagnostic"], "inconclusive")

    def test_incomplete(self):
        for old, new in [(",11,", ",10,"), (",1\n", ",0\n"), ("ordered", "reverse"), ("128,", "256,")]:
            doc = fixture()
            raw = doc["blocks"][0]["csv"]
            raw[0] = raw[0].replace(old, new, 1)
            with self.assertRaises(ValueError):
                br.check(seal(doc))
        with self.assertRaises(ValueError):
            br.schedule(3, 0)
        doc = fixture()
        doc["blocks"].pop()
        with self.assertRaises(ValueError):
            br.check(seal(doc))

    def test_identity(self):
        with self.assertRaises(ValueError):
            list(br.compare([fixture(), fixture()]))
        doc = fixture(2)
        doc["machine"] = "c"*64
        with self.assertRaises(ValueError):
            br.check(doc)
        with self.assertRaises(ValueError):
            list(br.compare([fixture(), seal(doc)]))


if __name__ == "__main__":
    unittest.main()
