"""Test KVM placement against private procfs/sysfs files and a local child process."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import rt_vm as vm


class PlacementTests(unittest.TestCase):
    def setUp(self):
        tree = tempfile.TemporaryDirectory()
        self.addCleanup(tree.cleanup)
        self.root = Path(tree.name)
        self.tasks = self.root / "proc/123/task"
        for pair in ((14, 58), (19, 63), (16, 60), (17, 61)):
            for cpu in pair:
                path = self.topology(cpu)
                path.parent.mkdir(parents=True)
                path.write_text(",".join(map(str, pair)) + "\n")
        # Start out with the four individual pins from the VM 213 trial.
        for i, cpu in reversed(list(enumerate((14, 63, 60, 17)))):
            self.thread(i, cpu)
        (self.tasks / "123").mkdir()
        (self.tasks / "123/comm").write_text("kvm\n")

    def topology(self, cpu):
        return self.root / f"sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"

    def thread(self, index, cpu, *, allowed=None, start=100, tid=None):
        folder = self.tasks / str(tid or 124 + index)
        folder.mkdir(parents=True, exist_ok=True)
        name = f"CPU {index}/KVM"
        (folder / "comm").write_text(name + "\n")
        (folder / "status").write_text(f"Cpus_allowed_list:\t{allowed or cpu}\n")
        fields = ["S"] + ["0"] * 36
        fields[19], fields[36] = str(start), str(cpu)
        (folder / "stat").write_text(f"{folder.name} ({name}) " + " ".join(fields) + "\n")

    def sample(self):
        return vm.snapshot(123, 4, self.root)

    def test_individual_pins(self):
        report = vm.guard(self.sample, [])
        self.assertEqual(report["status"], "passed")
        self.assertEqual([r["allowed"] for r in report["initial"]["vcpus"]], [[14], [63], [60], [17]])

    def test_shared_masks_do_not_launch_command(self):
        for last in (14, 63):
            with self.subTest(last=last), patch.object(vm.subprocess, "Popen") as launch:
                self.thread(0, 14, allowed="14,63")
                self.thread(1, last, allowed="14,63")
                report = vm.guard(self.sample, ["benchmark"])
                self.assertEqual(report["status"], "rejected")
                self.assertEqual([p["vcpu"] for p in report["problems"]], [0, 1])
                launch.assert_not_called()

    def test_all_on_one_cpu(self):
        for i in range(4):
            self.thread(i, 60)
        report = vm.guard(self.sample, [])
        self.assertEqual(report["status"], "rejected")
        self.assertEqual(report["problems"][0], dict(reason="same_cpu", vcpus=[0, 1]))

    def test_different_threads_same_physical_core(self):
        self.thread(3, 16)
        report = vm.guard(self.sample, [])
        self.assertEqual(report["problems"], [dict(reason="same_core", vcpus=[2, 3])])

    def test_incomplete_or_inconsistent_topology(self):
        self.topology(63).unlink()
        self.assertEqual(vm.guard(self.sample, [])["status"], "unverified")
        self.topology(63).write_text("14,58")
        self.assertEqual(vm.guard(self.sample, [])["status"], "unverified")

    def test_missing_and_duplicate_vcpus(self):
        with self.assertRaises(ValueError):
            vm.snapshot(123, 5, self.root)
        self.thread(1, 63, tid=130)
        self.assertEqual(vm.guard(self.sample, [])["status"], "unverified")

    def test_transient_change_invalidates_measurement(self):
        first = self.sample()
        self.thread(0, 58)
        samples = iter([first, self.sample(), first])
        with patch.object(vm.subprocess, "Popen") as launch:
            child = launch.return_value.__enter__.return_value
            child.wait.side_effect = [subprocess.TimeoutExpired("benchmark", 0.1), 0]
            child.returncode = 0
            report = vm.guard(lambda: next(samples), ["benchmark"])
        self.assertEqual((report["phase"], report["status"], report["command_exit"]),
                         ("during", "rejected", 0))
        self.assertEqual(report["problems"], [dict(reason="placement_changed", vcpu=0)])

    def test_vm_restarted(self):
        first = self.sample()
        samples = iter([first, dict(first, pid=125)])
        report = vm.guard(lambda: next(samples), [sys.executable, "-c", "pass"], interval=3)
        self.assertEqual(report["problems"], [dict(reason="pid_changed")])

    def test_missing_status_during_measurement(self):
        def sample():
            result = self.sample()
            (self.tasks / "124/status").unlink()
            return result

        report = vm.guard(sample, [sys.executable, "-c", "pass"], interval=3)
        self.assertEqual((report["status"], report["command_exit"]), ("unverified", 0))

    def test_reused_tid_detected_even_on_short_command(self):
        first = self.sample()
        self.thread(1, 63, start=101)
        samples = iter([first, self.sample()])
        report = vm.guard(lambda: next(samples), [sys.executable, "-c", "pass"], interval=3)
        self.assertEqual(report["phase"], "after")
        self.assertEqual(report["problems"], [dict(reason="thread_changed", vcpu=1)])

    def test_lost_host_information(self):
        with patch.object(vm.subprocess, "Popen") as launch:
            report = vm.guard(lambda: vm.snapshot(999, 4, self.root), ["benchmark"])
            self.assertEqual(report["status"], "unverified")
            launch.assert_not_called()

    def test_command_status_and_proxmox_pid(self):
        argv = ["rt_vm", "--vmid", "213", "--vcpus", "4", "--", sys.executable, "-c", "raise SystemExit(42)"]
        sample = self.sample()
        with patch.object(sys, "argv", argv), patch.object(vm, "read", return_value="123") as read, \
                patch.object(vm, "snapshot", return_value=sample) as snapshot, \
                contextlib.redirect_stderr(io.StringIO()) as messages:
            self.assertEqual(vm.main(), 42)
            read.assert_called_with(Path("/run/qemu-server/213.pid"))
            snapshot.assert_called_with(123, 4)
        result = json.loads(messages.getvalue())
        self.assertEqual((result["status"], result["command_exit"]), ("command_failed", 42))


if __name__ == "__main__":
    unittest.main()
