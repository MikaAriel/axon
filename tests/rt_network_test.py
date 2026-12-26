"""Exercise IRQ routing and rollback against a private procfs/sysfs fixture."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import rt_network as rt


class NetworkTests(unittest.TestCase):
    def setUp(self):
        tree = tempfile.TemporaryDirectory()
        self.addCleanup(tree.cleanup)
        self.root = Path(tree.name)
        device = self.root / "sys/devices/test/virtio7"
        device.mkdir(parents=True)
        interface = self.root / "sys/class/net/data0"
        interface.mkdir(parents=True)
        (interface / "device").symlink_to(device, target_is_directory=True)

        def file(path, data):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(data + "\n")
            return path

        for irq, action in [(47, "config"), (51, "input.2"), (58, "output.2")]:
            file(device.parent / "msi_irqs" / str(irq), "")
            file(self.root / f"sys/kernel/irq/{irq}/actions", f"virtio7-{action}")
            if action != "config":
                file(self.root / f"proc/irq/{irq}/smp_affinity_list", "2")
                file(self.root / f"proc/irq/{irq}/effective_affinity_list", "0")
        self.xps = file(interface / "queues/tx-2/xps_cpus", "5")
        self.rps = file(interface / "queues/rx-2/rps_cpus", "0")

    def test_boundaries(self):
        self.assertEqual(rt.parse_cpus("0,2-4"), {0, 2, 3, 4})
        self.assertEqual(rt.mask([1, 33]), "00000002,00000002")
        for bad in ("", "-1", "3-2", "0,", "0-65536"):
            with self.assertRaises(ValueError):
                rt.parse_cpus(bad)
        for name in ("..", "data0/../bad", "data0\0"):
            with self.assertRaises(ValueError):
                rt.plan(name, {0}, self.root)
        (self.root / "sys/kernel/irq/58/actions").write_text("virtio7-output.2,other")
        with self.assertRaises(ValueError):
            rt.plan("data0", {0, 1}, self.root)

    def test_rollback(self):
        changes = rt.plan("data0", {0, 1}, self.root)
        self.assertEqual(len(changes), 4)
        self.assertEqual(rt.read(self.xps), "5")
        with self.assertRaises(InterruptedError):
            with rt.temporary(changes):
                self.assertTrue(rt.matches(self.xps, "1"))
                self.assertTrue(rt.matches(self.rps, "0"))
                raise InterruptedError
        for path, (old, _) in changes.items():
            self.assertTrue(rt.matches(path, old))

    def test_rejected_affinity(self):
        changes = rt.plan("data0", {0, 1}, self.root)
        (self.root / "proc/irq/58/effective_affinity_list").write_text("2")
        with patch.object(rt.time, "monotonic", side_effect=[0, 3]):
            with self.assertRaisesRegex(RuntimeError, "effective affinity"):
                with rt.temporary(changes):
                    self.fail("entered trial on unverified CPU")
        for path, (old, _) in changes.items():
            self.assertTrue(rt.matches(path, old))


if __name__ == "__main__":
    unittest.main()
