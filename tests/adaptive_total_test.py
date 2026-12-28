"""Measured-total guards. Optional C++ parity and archived startup diagnostics."""
import argparse
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import axon_adaptive as api

BINARY = None
KEY = api.digest(["paired-fixture", [16, 2, 1], 128])
REQUEST = dict(state="fresh", calls=128, device_bytes=1024, pinned_bytes=512,
               bar_bytes=0, deadline_ns=None)
BASE = api.Candidate("cpu", 50, 100, 120, 128, correct=True, ordered=True, available=True)
ALT = replace(BASE, route="cpu1", setup_ns=130, p50_ns=80, p99_ns=90)


def sessions(count=7, state="fresh"):
    return [(api.TotalRun(BASE, 15000, 100, KEY, i, state, warm_p50_ns=100),
             api.TotalRun(ALT, 12000, 80, KEY, i, state, warm_p50_ns=80))
            for i in range(1, count+1)]


def fixture(rows, request, split=1):
    """The C++ reader uses the actual RowPlan memory and placement checks."""
    r = request
    tokens = ["pair", r["key"], r["state"], split, len(rows)-split, r["calls"],
              r["pinned_bytes"], r["device_bytes"], r["bar_bytes"], r["deadline_ns"] or 0,
              r["mode"] == "tune", r.get("realtime", False)]
    for pair in rows:
        for run in pair:
            tokens.extend([run.key, run.state, run.session, run.direct, run.total_ns, run.first_ns,
                           run.warm_p50_ns, *asdict(run.candidate).values()])
    return " ".join(str(int(t)) if type(t) is bool else str(t) for t in tokens)


def parity(commands, expected):
    if BINARY:
        result = subprocess.run([BINARY], input="\n".join(commands)+"\n", text=True,
                                stdout=subprocess.PIPE, check=True, timeout=30)
        if result.stdout.splitlines() != expected:
            raise AssertionError("C++ replay diverged from measured-total policy")


class Gate(unittest.TestCase):
    def test_cold_loss_and_guards(self):
        commands, outputs = [], []

        def check(rows, reason, *, split=1, **kwargs):
            request = dict(REQUEST, key=KEY, mode="tune") | kwargs
            d = api.assess_total(rows[:split], rows[split:], **request)
            self.assertEqual((d.reason, d.accepted), (reason, reason == "qualified"))
            commands.append(fixture(rows, request, split))
            outputs.append(f"{int(d.accepted)} {reason} {d.break_even_calls or 0}")
            return d

        def change(reason, **options):
            rows = sessions()
            a, b = rows[-1]
            rows[-1] = a, replace(b, **options)
            return check(rows, reason)

        for state in ("fresh", "new_shape", "reuse"):
            self.assertEqual(check(sessions(state=state), "qualified", state=state).break_even_calls, 5)
        check(sessions(8), "qualified", split=2)
        # One unusually slow first call evades a warm p99 score at N=128.
        self.assertIs(api.choose(BASE, [ALT], calls=128, pinned_bytes=512, device_bytes=1024,
                                 mode="tune"), ALT)
        change("total", total_ns=18290, first_ns=8000)
        change("total", total_ns=15000)
        change("indirect", direct=False)
        change("identity", state="reuse")
        change("identity", key="a"*64)
        change("session", session=1)
        change("invalid_timing", total_ns=209)
        change("invalid_timing", candidate=replace(ALT, n=127))
        change("ineligible", candidate=replace(ALT, correct=False))
        change("ineligible", candidate=replace(ALT, ordered=False))
        change("ineligible", candidate=replace(ALT, available=False))
        change("same_route", candidate=BASE)
        change("route_drift", candidate=replace(ALT, route="dma", pinned_bytes=256, device_bytes=512))
        change("p99", candidate=replace(ALT, p99_ns=121))
        change("proposal", candidate=replace(ALT, p50_ns=101, p99_ns=105))
        change("proposal", candidate=replace(ALT, gpu_ns=160))
        check(sessions(6), "insufficient_sessions")
        check(sessions(), "insufficient_tail", calls=1)
        check(sessions(), "disabled", mode="off")
        check(sessions(), "disabled", realtime=True)
        check(sessions(), "deadline", deadline_ns=89)
        rows = sessions()
        rows[-1] = rows[0]
        check(rows, "session")
        rows = [(a, replace(b, candidate=replace(ALT, route="pinned", pinned_bytes=256,
                                               device_bytes=512))) for a, b in sessions()]
        check(rows, "qualified")
        check(rows, "ineligible", pinned_bytes=255)
        check(rows, "ineligible", device_bytes=511)
        # Exact threshold and +/-1ns near int64 maximum. Distinct denominators
        # catch sorting by unpaired times or ratios rounded to binary64.
        t = (2**63-1)//10
        for n in (7, 8):
            for delta in (-1, 0, 1):
                rows = [(replace(a, total_ns=(t-i)*10), replace(b, total_ns=(t-i)*9+delta))
                        for i, (a, b) in enumerate(sessions(n))]
                check(rows, "qualified" if delta <= 0 else "insufficient_gain")
        rng = random.Random(123)
        for _ in range(36):
            rows = sessions(rng.randrange(7, 15))
            for i, (a, b) in enumerate(rows):
                ns = rng.randrange(10**9, 2**63)
                rows[i] = replace(a, total_ns=ns), replace(b, total_ns=rng.randrange(4*ns//5, ns))
            d = api.assess_total(rows[:1], rows[1:], mode="tune", key=KEY, **REQUEST)
            check(rows, d.reason)
        parity(commands, outputs)

    def test_break_even(self):
        cases = [(150, 210, 100, 80, 5), (10, 10, 2, 1, 2), (20, 10, 2, 1, 1),
                 (11, 15, 10, 11, None), (2, 3, 0, 1, None), (5, 1, 10, 10, None),
                 (1, 2**63-1, 2, 1, None), (1, 2**63-2, 2, 1, 2**63-1)]
        for *args, expected in cases:
            self.assertEqual(api.break_even_calls(*args), expected)
        parity(["estimate "+" ".join(map(str, row[:-1])) for row in cases],
               [str(row[-1] or 0) for row in cases])

    def test_duplex_needs_matched_pinned_control(self):
        def decision(base, alt, ns=12000):
            rows = [(replace(a, candidate=base), replace(b, candidate=alt, total_ns=ns))
                    for a, b in sessions()]
            return api.assess_total(rows[:1], rows[1:], key=KEY, mode="tune", **REQUEST)
        pinned = replace(BASE, route="pinned", pinned_bytes=256, device_bytes=512)
        duplex = replace(ALT, route="duplex", pinned_bytes=512, device_bytes=1024)
        self.assertTrue(decision(pinned, duplex).accepted)
        self.assertFalse(decision(BASE, duplex).accepted)
        self.assertFalse(decision(pinned, replace(duplex, pinned_bytes=0)).accepted)
        self.assertFalse(decision(pinned, replace(duplex, device_bytes=0)).accepted)
        self.assertFalse(decision(pinned, duplex, 13501).accepted)

    def test_store_expiry_and_corruption(self):
        rows = sessions()
        with tempfile.TemporaryDirectory() as root:
            def put(**kwargs):
                return api.publish_total(root, KEY, rows[:1], rows[1:],
                                         **(dict(REQUEST, mode="tune") | kwargs))

            def get(**kwargs):
                return api.resolve_total(root, KEY, "cpu",
                    **(dict(REQUEST, mode="apply", allowed=["cpu", "cpu1"]) | kwargs))

            self.assertIsNone(put(realtime=True))
            self.assertIsNone(put(mode="off"))
            with patch.object(api.time, "time", return_value=10000):
                self.assertEqual(put(ttl_s=60), "cpu1")
                self.assertEqual(get(), "cpu1")
                for kw in ({"allowed":["cpu"]}, {"calls":127}, {"state":"reuse"}, {"deadline_ns":1},
                           {"pinned_bytes":513}, {"mode":"off"}, {"realtime":True}):
                    self.assertEqual(get(**kw), "cpu")
                self.assertEqual(put(ttl_s=1), "cpu1")
            with patch.object(api.time, "time", return_value=10001):
                self.assertEqual(get(), "cpu")
                self.assertTrue(api.rollback_total(root, KEY, "fresh", mode="apply"))
                self.assertEqual(get(), "cpu1")
                path, = Path(root).glob("*.json")
                doc = json.loads(path.read_text())
                doc["current"]["holdout"][-1][2][0] = 18000
                doc["fingerprint"] = api.fingerprint(doc)
                path.write_text(json.dumps(doc))
                self.assertEqual(get(), "cpu")
                path.write_text("{")
                self.assertEqual(get(), "cpu")
                self.assertIsNone(put(ttl_s=True))


def replay(root):
    """Reconstruct startup estimates only. Legacy sums cannot qualify a route."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
    import analyze_adaptive as old
    decisions = json.loads((root/"decisions.json").read_text())
    commands, expected, rows = [], [], []
    for tag in old.DEVICES:
        list(old.fresh(root, tag, decisions[tag]))  # Existing checksum, order, route and count checks.
        for session in range(1, 7):
            raw = (root/"fresh"/f"fresh-{tag}-{session}.jsonl").read_text().splitlines()
            by_mode = {(r["case"], r["mode"]): r for r in map(json.loads, raw)}
            for case in old.CASES:
                a, b = (by_mode[case, mode] for mode in ("baseline", "apply"))
                start = [r["init"]+r["setup"]+r["start_ns"]+r["first"] for r in (a, b)]
                sums = [s+sum(r["ns"])+r["finish_ns"] for r, s in zip((a, b), start)]
                warm = [old.rank(r["ns"]) for r in (a, b)]
                n = api.break_even_calls(*start, *warm)
                commands.append("estimate "+" ".join(map(str, start+warm)))
                expected.append(str(n or 0))
                rows.append(dict(device=tag, case=case, session=session, baseline=a["route"],
                                 alternative=b["route"], calls=1+old.N, base_sum_ns=sums[0],
                                 alt_sum_ns=sums[1], base_warm_ns=warm[0], alt_warm_ns=warm[1],
                                 break_even_calls=n, reason="indirect"))
    parity(commands, expected)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--replay", type=Path)
    args, rest = parser.parse_known_args()
    BINARY = args.binary.resolve() if args.binary else None
    result = unittest.main(argv=[sys.argv[0], *rest], exit=False)
    if not result.result.wasSuccessful():
        sys.exit(1)
    if args.replay:
        replay(args.replay)
