"""Check RT sweep order and per-worker evidence without scheduling RT tasks."""

from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import rt_scaling as scale


class ScheduleTests(unittest.TestCase):
    def test_alternating_widths_rotate_the_cpu_order(self):
        cpus = [2, 5, 7, 9]
        self.assertEqual(scale.schedule(cpus, [1, 2, 4], 2), [
            [2], [2, 5], [2, 5, 7, 9],
            [5, 7, 9, 2], [5, 7], [5],
        ])
        self.assertEqual(cpus, [2, 5, 7, 9])

    def test_full_rotation_gives_equal_coverage_per_width(self):
        cpus = [0, 1, 2, 3]
        widths = [1, 2, 3, 4]
        steps = scale.schedule(cpus, widths, 4)
        self.assertEqual(len(steps), 16)
        for width in widths:
            assigned = Counter(cpu for group in steps if len(group) == width for cpu in group)
            self.assertEqual(assigned, {cpu: width for cpu in cpus})

    def test_one_cpu_board(self):
        self.assertEqual(scale.schedule([0], [1], 2), [[0], [0]])

    def test_invalid_plans(self):
        for cpus, counts, rounds in [
            ([], [1], 1), ([0, 0], [1], 1), ([-1, 2], [1], 1),
            ([0], [], 1), ([0], [0], 1), ([0], [2], 1),
            ([0, 1], [2, 1], 1), ([0, 1], [1, 1], 1),
            ([0], [1], 0), ([0], [1], -1),
        ]:
            with self.subTest(cpus=cpus, counts=counts, rounds=rounds):
                with self.assertRaises(ValueError):
                    scale.schedule(cpus, counts, rounds)


ORIGIN = 33_000_000_000_000


def worker():
    # Three skipped releases, two expired requests, one completed late.
    elapsed = 29_999_020_000
    return dict(
        dispatch="inline", cpu=2, pinned_cpu=2, worker_cpu=-1, rt_kernel=True,
        lock_current=True, fifo_priority=50, guard_us=100, period_ns=1_000_000,
        iterations=30_000, skipped_releases=3, expired_before_submission=2,
        accepted_slots=0, returned_slots=0, expired_before_dispatch=0, verified=29_995,
        completed_late=1, on_time_verified=29_994, deadline_misses=6,
        origin_mono_ns=ORIGIN, measured_end_mono_ns=ORIGIN + elapsed, elapsed_ns=elapsed,
        process_cpu_us=3_122_000, voluntary_switches=29_991, involuntary_switches=4,
        minor_faults=0, major_faults=0, queue_ns=None,
        resume_delay_ns=dict(count=29_997, p50=13000, p99=18100, p999=32200, max=3222222),
        release_delay_ns=dict(count=29_997, p50=35, p99=160, p999=730, max=3122222),
        service_ns=dict(count=29_995, p50=15100, p99=17400, p999=20300, max=1001000),
        scheduled_to_completion_ns=dict(count=29_995, p50=15200, p99=17900, p999=21600, max=1002000),
    )


def validate(row):
    scale.validate_worker(row, 2, ORIGIN, 30_000, 100, 50)


class WorkerTests(unittest.TestCase):
    def test_deadline_misses_are_valid_measurements(self):
        validate(worker())

    def test_wrong_placement_or_policy(self):
        for key, bad in dict(cpu=3, pinned_cpu=1, dispatch="slot", worker_cpu=0,
                             rt_kernel=False, lock_current=False, fifo_priority=0,
                             guard_us=0, period_ns=2_000_000, iterations=29_999).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(dict(worker(), **{key: bad}))

    def test_wrong_clock_or_truncated_interval(self):
        row = worker()
        for changes in [
            dict(origin_mono_ns=ORIGIN + 1, measured_end_mono_ns=row["measured_end_mono_ns"] + 1),
            dict(elapsed_ns=row["elapsed_ns"] - 1),
            dict(elapsed_ns=1_000_000, measured_end_mono_ns=ORIGIN + 1_000_000),
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate(dict(row, **changes))

    def test_all_releases_must_be_accounted_for(self):
        for key in ("skipped_releases", "expired_before_submission", "verified",
                    "completed_late", "on_time_verified", "deadline_misses"):
            row = worker()
            row[key] -= 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(row)
        with self.assertRaises(ValueError):
            validate(dict(worker(), skipped_releases=-1, expired_before_submission=6))
        with self.assertRaises(ValueError):
            validate(dict(worker(), accepted_slots=1, returned_slots=1))

    def test_invalid_latency_series(self):
        for field in ("scheduled_to_completion_ns", "service_ns"):
            for key, bad in (("count", 30_000), ("p50", -1), ("p999", 1), ("max", 10)):
                row = worker()
                row[field][key] = bad
                with self.subTest(field=field, key=key), self.assertRaises(ValueError):
                    validate(row)


class ProfileTests(unittest.TestCase):
    def setUp(self):
        blocks = [dict(cpus=[2], origin_mono_ns=ORIGIN, workers=[worker()])]
        self.data = dict(
            schema=scale.SCHEMA, target="test-board", host_placement=None,
            started_utc="2026-12-26T12:00:00+00:00", finished_utc="2026-12-26T12:00:32+00:00",
            protocol=dict(workload=scale.WORKLOAD, cpus=[2], counts=[1], rounds=1, iterations=30_000,
                          fifo=50, guard_us=100, period_ns=scale.PERIOD, lead_ms=1000,
                          external_load="none_injected", thread_env=scale.THREAD_ENV),
            hardware=dict(kernel="test", arch="aarch64", allowed_cpus=[2]),
            binaries=dict(sha256={name: "0" * 64 for name in (
                "axon_periodic_bench", "axon_rt_profile", "axon_profile", "libaxon_math.so")}),
            blocks=blocks, summary=scale.summarize(blocks, [1]))

    def test_missing_and_inconsistent_measurements(self):
        scale.validate(self.data)
        with self.assertRaises(ValueError):
            scale.validate(dict(self.data, blocks=[]))
        self.data["summary"][0]["deadline_misses"] = 0
        with self.assertRaises(ValueError):
            scale.validate(self.data)

    def test_gemm_workload_is_bound_to_measurement(self):
        protocol = self.data["protocol"]
        protocol.update(gemm=16, precision=64, period_ns=500000,
                        workload=scale.workload_id(16, 64, 500000))
        row = self.data["blocks"][0]["workers"][0]
        with self.assertRaises(ValueError):
            scale.validate(self.data)
        row.update(operation="gemm", size=16, precision=64, period_ns=500000,
                   provider="axon", kernel="baseline", cpp_allocations=0)
        scale.validate(self.data)
        for key, bad in dict(size=32, precision=32, operation="gemv", period_ns=1000000,
                             provider="vendor", kernel="", cpp_allocations=-1).items():
            saved = row[key]
            row[key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                scale.validate(self.data)
            row[key] = saved
        protocol.update(workload=scale.WORKLOAD)
        with self.assertRaises(ValueError):
            scale.validate(self.data)

    def test_strict_requires_complete_zero_fault_evidence(self):
        self.data["protocol"]["strict"] = True
        row = self.data["blocks"][0]["workers"][0]
        with self.assertRaises(ValueError):
            scale.validate(self.data)
        row.update(skipped_releases=0, expired_before_submission=0, completed_late=0,
                   on_time_verified=30000, verified=30000, deadline_misses=0)
        for name in ("service_ns", "scheduled_to_completion_ns"):
            row[name].update(count=30000, max=500000)
        def refresh():
            self.data["summary"] = scale.summarize(self.data["blocks"], [1])
            scale.validate(self.data)
        with self.assertRaises(ValueError):
            refresh()
        row["cpp_allocations"] = 0
        refresh()
        for field in ("cpp_allocations", "minor_faults", "major_faults"):
            row[field] = 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                refresh()
            row[field] = 0

    def test_unsynchronized_workers(self):
        self.data["blocks"][0]["origin_mono_ns"] += 1
        with self.assertRaises(ValueError):
            scale.validate(self.data)

    def test_insufficient_host_coverage_and_smt(self):
        proof = dict(status="passed", restored=True, drift=False, vcpus=3, before=[0, 1, 2],
                     after=[0, 1, 2], smt=[[0], [1], [2]], checks=311,
                     duration_ns=31_000_000_000, max_interval_ns=100_000_000)
        scale.validate(dict(self.data, host_placement=proof))
        scale.validate(dict(self.data, host_placement=proof), require_placement=True)
        for missing in (None, dict(proof, checks=2, max_interval_ns=31_000_000_000),
                        dict(proof, max_interval_ns=800_000_000)):
            with self.assertRaises(ValueError):
                scale.validate(dict(self.data, host_placement=missing), require_placement=True)
        for update in (dict(duration_ns=5_000_000), dict(smt=[[0, 1], [0, 1], [2]]),
                       dict(drift=True), dict(restored=False)):
            with self.assertRaises(ValueError):
                scale.validate(dict(self.data, host_placement=dict(proof, **update)))

    def test_catalog_keeps_misses_and_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / self.data["target"]
            folder.mkdir()
            (folder / "first.json").write_text(json.dumps(self.data))
            (folder / "second.partial").write_text("incomplete")
            table = scale.catalog(Path(root))
            self.assertIn("30,000 | 6 |", table)
            self.assertIn("미검증", table)
            (folder / "copy.json").write_text(json.dumps(self.data))
            with self.assertRaises(ValueError):
                scale.catalog(Path(root))


if __name__ == "__main__":
    unittest.main()
