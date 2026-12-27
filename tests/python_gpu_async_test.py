"""Offline rejection tests for fixed-batch timing reviews."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
import benchmark_gpu_async as bench


class TimingReview(unittest.TestCase):
    def trial(self, i, count=12, step=10):
        rows = [dict(mode=m, total_ns=100 if m=="sync" else 80)
                for _ in range(count) for m in bench.MODES]
        doc = {key: [1] for key in ("shapes", "batches", "factors", "identity", "host",
                                     "libraries", "boot", "caller", "worker_cpu")}
        return dict(doc, blocks=count, process=bench.policy.digest(i), seed=i,
                    cases=[dict(steps=[step], workers={}, rows=rows)])

    def setUp(self):
        self.docs = [self.trial(i) for i in range(3)] + [self.trial(3, 10000)]
        # Only isolate the cross-process gate. The full record reader is also
        # exercised on the bundled measurements by the evidence verifier.
        def summary(doc):
            return dict(cases=[dict(median_ns={"events":80,"sync":100},
                                    wins_vs_sync={"events":doc["blocks"]})])
        mock = patch.object(bench, "verify", side_effect=summary)
        mock.start()
        self.addCleanup(mock.stop)

    def test_requires_fresh_compatible_trials(self):
        for bad in (self.docs[1:], self.docs[:3]+self.docs[:1],
                    [self.trial(11,11), *self.docs[1:]], [*self.docs[:3], self.trial(4,50)],
                    [self.trial(31,step=15), *self.docs[1:]],
                    [dict(self.docs[0], identity=[7]), *self.docs[1:]]):
            with self.assertRaises(ValueError):
                bench.review(bad)

    def test_p99_and_optional_deadline(self):
        self.assertTrue(bench.review(self.docs)["timing_ok"])
        tail = self.docs[-1]["cases"][0]["rows"]
        for i in range(100):
            tail[i*5+4]["total_ns"] = 106
        self.assertIsNone(bench.review(self.docs)["deadline_ok"])
        self.assertTrue(bench.review(self.docs)["p99_ok"])
        self.assertFalse(bench.review(self.docs, 106)["timing_ok"])
        tail[100*5+4]["total_ns"] = 106
        self.assertFalse(bench.review(self.docs)["p99_ok"])

    def test_growth_and_wait_accounting(self):
        size = 128*128*4
        d = dict(slots=2, peak_bytes=(4<<20)+10*size, async_bytes=16*size, allocations=1,
                 reserved_budget_bytes=(4<<20)+26*size, pinned_slot_bytes=4*size,
                 pinned_startup_bytes=5*size, async_pinned_bytes=16*size, transfer="events",
                 fallback="none", pending=False, host_copy_bytes=16*size, h2d_bytes=8*size,
                 d2h_bytes=8*size, host_waits=2, reuse_stream_waits=6,
                 worker_start_ns=1, allocation_ns=1, first_touch_ns=0, queue_ns=1, worker_ns=8,
                 snapshot_ns=1, slot_wait_ns=1, enqueue_ns=7, gil_reacquire_ns=0, publish_ns=1)
        row = dict(mode="events", steps=0, submit_ns=1, wait_ns=2, work_ns=3,
                   total_ns=6, minor=0, major=0, diagnostics=d)
        bench.verify_row(row, "events", 128, 8, 0, 8, 1)
        for field in ("host_waits", "reuse_stream_waits", "host_copy_bytes", "allocations", "async_bytes"):
            with self.assertRaises(ValueError):
                bench.verify_row(dict(row, diagnostics=dict(d, **{field: d[field]+1})),
                                 "events", 128, 8, 0, 8, 1)


if __name__ == "__main__":
    unittest.main()
