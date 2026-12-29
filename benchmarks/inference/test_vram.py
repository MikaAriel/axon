"""No driver, GPU or NVML binding required."""

from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import compare


class SampleVRAM(unittest.TestCase):
    def sample(self, values):
        self.nv = MagicMock(NVMLError=OSError)
        self.nv.nvmlDeviceGetComputeRunningProcesses.side_effect = [
            [SimpleNamespace(pid=7, usedGpuMemory=9000), SimpleNamespace(pid=8, usedGpuMemory=v)]
            for v in values]
        with patch.dict("sys.modules", pynvml=self.nv), patch("subprocess.Popen") as launch:
            child = launch.return_value.__enter__.return_value
            child.pid, child.returncode = 8, 0
            child.poll.side_effect = [None] * len(values) + [0]
            return compare.sample_process(["test"], ".", {"CUDA_VISIBLE_DEVICES": "mock"})

    def test_only_child_peak(self):
        _, result = self.sample([800, 500])
        self.assertEqual(result, dict(samples=2, requested_interval_ms=10, observed_peak_bytes=800))
        self.nv.nvmlDeviceGetHandleByUUID.assert_called_once_with("mock")
        self.nv.nvmlShutdown.assert_called_once()

    def test_missing_or_unavailable(self):
        for values in ([], [0], [None], [2**64 - 1]):
            with self.subTest(values=values), self.assertRaises(RuntimeError):
                self.sample(values)
            self.nv.nvmlShutdown.assert_called_once()


if __name__ == "__main__":
    unittest.main()
