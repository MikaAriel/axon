"""Exercise count reconciliation, admission boundaries and a real nonblocking producer."""
import copy
from argparse import Namespace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import rt_followup as rt


BENCH = sys.argv.pop(1) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else None


def fixture():
    p = dict(cpus=[1], counts=[1], worker_cpu=0, iterations=200, slots=2, period_us=1000, guard_us=100,
             freshness_us=2000, sim_delay_us=0, lead_ms=500, rt=True, required=False, device=-1,
             target="vm", thread_env=rt.THREAD_ENV, load="none", rounds=1)
    row = dict.fromkeys(rt.COUNT, 0)
    row.update(schema="axon.rt-followup.v1", cpu=1, device=-1, backend="simulation", worker_cpu=0,
               rt_kernel=True, lock_current=True, worker_normal=True, fifo=50, slots=2, slot_bytes=8192,
               period_us=1000, guard_us=100, sim_delay_us=0, freshness_us=2000, required=False,
               scheduled=200, cpu_on_time=200, busy=20, accepted=180, returned=179, pending=1,
               expired_dispatch=4, worker_late=1, fresh=174, joint_on_time=174, service_late=1,
               origin_mono_ns=1_000_000_000, end_mono_ns=1_200_000_100, max_queue_ns=1000, max_service_ns=3000000,
               cpu_completion_ns=dict(count=200, p50=110, p99=130, p999=150, max=150),
               worker_consumption_age_ns=dict(count=175, p50=1000000, p99=1010000, p999=3020000, max=3020000))
    blocks = [dict(cpus=[1], workers=[row], origin_mono_ns=row["origin_mono_ns"], end_mono_ns=row["end_mono_ns"])]
    hardware = dict(allowed=[0, 1], kernel="test", arch="test", boot="b"*64, hypervisor_visible=False,
                    siblings={"0":[0,2],"1":[1,3]})
    return rt.signed(dict(schema=rt.SCHEMA, protocol=p, hardware=hardware, nonce="0"*32, host_placement=None,
                          blocks=blocks, bench_sha256="a"*64, summary=rt.summarize(blocks,p)))


def guarded():
    doc = fixture()
    vcpus = [dict(tid=i+1, start=99, allowed=[i], siblings=[i, i+2]) for i in (0, 1)]
    doc["host_placement"] = dict(nonce=doc["nonce"], status="passed", phase="after", command_exit=0,
                                 guest_fingerprint=doc["fingerprint"], initial=dict(pid=1, vcpus=vcpus),
                                 checks=5, during=3, duration_ns=400000000, max_interval_ns=100000000)
    return rt.signed(doc)


class Protocol(unittest.TestCase):
    def test_checkpoint_counters_and_windows(self):
        doc = fixture()
        p = doc["protocol"]
        p["collect_us"] = 300
        row = doc["blocks"][0]["workers"][0]
        row.update(collect_us=300, checkpoint_checks=179, checkpoint_missed=1,
                   checkpoint_returns=100, checkpoint_fresh=99, checkpoint_over_guard=1,
                   producer_cpu_ns=1000, max_collect_ns=100,
                   release_delay_ns=dict(count=200, p50=10, p99=20, p999=30, max=40))
        doc["summary"] = rt.summarize(doc["blocks"], p)
        rt.validate(rt.signed(doc))
        for key, bad in (("collect_us",0), ("checkpoint_checks",150), ("checkpoint_missed",100),
                         ("checkpoint_returns",180), ("checkpoint_fresh",101),
                         ("checkpoint_over_guard",200), ("producer_cpu_ns",0),
                         ("release_delay_ns",dict(row["release_delay_ns"], max=151))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                rt.verify_worker(dict(row, **{key:bad}), 1, row["origin_mono_ns"], p)
        for bad in (-1, True, 900, 1001):
            with self.subTest(collect_us=bad), self.assertRaises(ValueError):
                rt.plan(dict(p, collect_us=bad))
        del p["collect_us"]
        with self.assertRaises(ValueError):
            rt.validate(rt.signed(doc))

    def test_optional_accelerator_not_promoted_to_required_cuda(self):
        doc = fixture()
        rt.validate(doc)
        for args in (dict(strict=True), dict(require_vm=True), dict(require_cuda=True),
                     dict(require_joint=True), dict(long_run=True)):
            with self.assertRaises(ValueError):
                rt.validate(doc, **args)
        doc = guarded()
        rt.validate(doc, strict=True, require_vm=True)
        with self.assertRaises(ValueError):
            rt.validate(doc, strict=True, long_run=True)
        with self.assertRaises(ValueError):
            rt.validate(doc, require_cuda=True)

    def test_virtual_guest_cannot_present_as_physical_host(self):
        doc = fixture()
        doc["protocol"]["target"] = "bare-metal"
        rt.validate(rt.signed(doc), strict=True)
        doc["hardware"]["hypervisor_visible"] = True
        with self.assertRaises(ValueError):
            rt.validate(rt.signed(doc), strict=True)

    def test_guard_matches_guest_command_and_observed_placement(self):
        before = guarded()["host_placement"]["initial"]
        script = """
import json, sys, time
sys.path.insert(0, sys.argv[1])
import rt_followup as rt
doc = json.loads(sys.argv[2])
doc["nonce"] = sys.argv[3]
time.sleep(0.3)
print(json.dumps(rt.signed(doc)))
"""
        with tempfile.TemporaryDirectory() as folder, patch.object(rt.rt_vm, "snapshot", return_value=before):
            output = Path(folder) / "host.json"
            command = ["--", sys.executable, "-B", "-c", script, str(Path(rt.__file__).parent),
                       json.dumps(fixture()), "{nonce}"]
            rt.guard(Namespace(pid=1, vcpus=2, output=str(output), guest=command))
            rt.validate(json.loads(output.read_text()), strict=True, require_vm=True)

    def test_reconciliation(self):
        for key in ("accepted", "busy", "expired_submit", "skipped", "cpu_late", "pending", "returned",
                    "joint_on_time", "fresh", "worker_late", "stale", "required_misses", "expired_dispatch"):
            doc = fixture()
            doc["blocks"][0]["workers"][0][key] += 1
            doc["summary"] = rt.summarize(doc["blocks"], doc["protocol"])
            with self.subTest(key=key), self.assertRaises(ValueError):
                rt.validate(rt.signed(doc))

    def test_missing_fresh_results_are_misses_when_required(self):
        doc = fixture()
        doc["protocol"].update(required=True, target="bare-metal")
        row = doc["blocks"][0]["workers"][0]
        row["required"] = True
        with self.assertRaises(ValueError):
            rt.validate(rt.signed(doc))
        row["required_misses"] = 26
        doc["summary"] = rt.summarize(doc["blocks"], doc["protocol"])
        rt.validate(rt.signed(doc))
        with self.assertRaises(ValueError):
            rt.validate(rt.signed(doc), strict=True)

    def test_strict_faults_and_allocations(self):
        for field in ("producer_minor_faults", "producer_major_faults", "producer_cpp_allocations"):
            doc = fixture()
            doc["protocol"]["target"] = "bare-metal"
            doc["blocks"][0]["workers"][0][field] += 1
            doc["summary"] = rt.summarize(doc["blocks"], doc["protocol"])
            rt.validate(rt.signed(doc))
            with self.assertRaises(ValueError):
                rt.validate(rt.signed(doc), strict=True)

    def test_host_coverage_and_integrity(self):
        for key, value in (("phase", "during"), ("nonce", "1"*32), ("checks", 2), ("during", 0),
                           ("duration_ns", 100), ("max_interval_ns", 800000000), ("command_exit", 1),
                           ("guest_fingerprint", "a"*64)):
            doc = guarded()
            doc["host_placement"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                rt.validate(rt.signed(doc))
        doc = guarded()
        doc["host_placement"]["initial"]["vcpus"][1]["siblings"] = [0,1]
        with self.assertRaises(ValueError):
            rt.validate(rt.signed(doc))
        doc = guarded()
        doc["protocol"]["load"] = "network"
        with self.assertRaises(ValueError):
            rt.validate(rt.signed(doc))

    def test_invalid_protocol_and_truncation(self):
        base = fixture()
        for field, value in (("cpus", [0]), ("guard_us",1000), ("slots",0), ("device",-2),
                             ("iterations",0), ("freshness_us",0), ("worker_cpu",True)):
            doc = copy.deepcopy(base)
            doc["protocol"][field] = value
            with self.assertRaises(ValueError):
                rt.validate(rt.signed(doc))
        base["blocks"].clear()
        with self.assertRaises(ValueError):
            rt.validate(rt.signed(base))


@unittest.skipUnless(BENCH and len(os.sched_getaffinity(0)) >= 2, "two allowed CPUs needed")
class Live(unittest.TestCase):
    def test_checkpoint_is_optional_and_does_not_extend_freshness(self):
        for offset in (0, 300):
            cmd = [BENCH, "--iterations", "50", "--period-us", "1000", "--guard-us", "100",
                   "--collect-us", str(offset), "--freshness-us", "700", "--required"]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            row = json.loads(result.stdout)
            self.assertEqual(row["fresh"], row["checkpoint_fresh"])
            self.assertEqual(row["scheduled"], row["joint_on_time"]+row["required_misses"])
            self.assertLessEqual(row["checkpoint_returns"], row["returned"])
            self.assertEqual(row["producer_cpp_allocations"], 0)
            if not offset:
                self.assertEqual(row["required_misses"], 50)
                self.assertEqual(row["checkpoint_checks"], 0)
            else:
                self.assertGreaterEqual(row["checkpoint_checks"] + row["checkpoint_missed"],
                                        row["accepted"])
        for invalid in ("900", "1000", "-1"):
            bad = subprocess.run([BENCH, "--collect-us", invalid, "--guard-us", "100"],
                                 capture_output=True, timeout=10)
            self.assertEqual(bad.returncode, 2)

    def test_injected_backlog_producer_keeps_own_deadline_accounting(self):
        result = subprocess.run([BENCH, "--iterations", "60", "--sim-delay-us", "12000", "--slots", "1",
                                 "--required", "--strict"], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 1, result.stderr)
        row = json.loads(result.stdout)
        self.assertEqual(row["required_misses"], 60)
        self.assertEqual(row["fresh"], 0)
        self.assertEqual(row["cpu_on_time"]+row["cpu_late"]+row["skipped"], 60)
        self.assertEqual(row["accepted"]+row["expired_submit"]+row["busy"]+row["skipped"], 60)
        self.assertEqual(row["producer_cpp_allocations"], 0)

    def test_capture_and_check(self):
        cpus = sorted(os.sched_getaffinity(0))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "series.json"
            cmd = [sys.executable, "-B", str(Path(rt.__file__)), "run", "--bench", BENCH,
                   "--cpus",str(cpus[0]),"--worker-cpu",str(cpus[1]),"--iterations","40",
                   "--guard-us","0","--target","vm","--output",str(path)]
            subprocess.run(cmd, check=True, capture_output=True, timeout=15)
            doc = json.loads(path.read_text())
            rt.validate(doc)
            with self.assertRaises(ValueError):
                rt.validate(doc, require_vm=True)
            self.assertEqual(doc["summary"][0]["scheduled"],40)
            self.assertFalse(path.with_suffix(".json.partial").exists())


if __name__ == "__main__":
    unittest.main()
