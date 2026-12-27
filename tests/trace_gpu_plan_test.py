"""Offline tests of the profiler driver. No CUDA, Nsight or AXON module required."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import trace_gpu_plan as trace


HEADER = "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"
TOTAL = "lts__t_sectors_op_read.sum"
HITS = "lts__t_sectors_op_read_lookup_hit.sum"


def cli(*arguments, nvtx=None):
    stream = io.StringIO()
    with patch.object(sys, "argv", ["driver", *arguments]), redirect_stdout(stream), \
            patch.object(trace, "nvtx_library", return_value=nvtx):
        rc = trace.main()
    return rc, json.loads(stream.getvalue())


class Counters(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.csv = Path(folder.name) / "metrics.csv"

    def read(self, body, results=None):
        self.csv.write_text(body, encoding="utf-8-sig")
        return trace.inspect_metrics(self.csv, results)

    def test_error_status_overrides_partial_measurements(self):
        for message, status in (
                ("==ERROR== ERR_NVGPUCTRPERM", "counter_permission_denied"),
                ("==ERROR== Driver failed", "profiler_error"),
                ("==ERROR== Unsupported GPU", "unsupported"),
                ("ncu: command not found", "profiler_unavailable")):
            with self.subTest(message=message):
                data = self.read(HEADER + "1,g,dram__bytes_read.sum,byte,0\n" + message)
                self.assertEqual(data["status"], status)
                self.assertNotIn("dram", data)
                self.assertEqual(cli("--ncu-csv", str(self.csv))[0], 77)
                self.csv.write_text("Device NVIDIA GB10\n" + message)
                code, result = cli("--probe", "--metric-query", str(self.csv))
                self.assertEqual((code, result["status"]), (77, status))

    def test_empty_unsupported_and_missing(self):
        self.assertEqual(self.read("==WARNING== No kernels were profiled.")["status"], "no_metrics")
        for value in ("n/a", "NaN", "-inf", "infinity", "", "-1", '"12,34"'):
            with self.subTest(value=value):
                result = self.read(HEADER + f"0,g,dram__bytes_read.sum,byte,{value}\n")
                self.assertEqual(result["status"], "unsupported")
        self.csv.unlink()
        self.assertEqual(cli("--ncu-csv", str(self.csv)), (77, dict(status="metric_table_unavailable")))

    def test_sum_launch_counts_and_deduplicate_sections(self):
        result = self.read(HEADER +
            f'0,g,{TOTAL},sector,"1,000"\n0,g,{HITS},sector,250\n'
            '0,g,dram__bytes_read.sum,byte,400\n0,g,dram__bytes_write.sum,byte,10\n'
            '0,g,launch__registers_per_thread,register/thread,32\n'
            '0,g,sm__warps_active.avg.pct_of_peak_sustained_active,%,34.5\n' +
            HEADER +
            f'1,h,{TOTAL},sector,200\n1,h,{HITS},sector,200\n1,h,{TOTAL},sector,200\n'
            '1,h,dram__bytes_read.sum,byte,100\n1,h,dram__bytes_write.sum,byte,10\n'
            '1,h,launch__registers_per_thread,register/thread,64\n', 4)
        self.assertEqual(result["status"], "metric_rows_present")
        self.assertEqual(result["launches"], 2)
        self.assertEqual(result["kernels"], ["g", "h"])
        self.assertEqual(result["l2_reads"][TOTAL[:-4]], dict(hit_sectors=450, read_sectors=1200,
                                                               hit_ratio=450 / 1200))
        self.assertEqual(result["dram"], dict(read_bytes=500, write_bytes=20, total_bytes=520,
                                              verified_results=4, bytes_per_result=130))
        self.assertEqual(result["per_launch"]["launch__registers_per_thread"], [32, 64])
        self.assertEqual(result["per_launch"]["sm__warps_active.avg.pct_of_peak_sustained_active"],
                         [34.5, None])
        self.assertEqual(cli("--ncu-csv", str(self.csv), "--verified-results", "4"), (0, result))

    def test_real_zero_vs_undefined(self):
        body = HEADER + f"0,g,{TOTAL},sector,0\n0,g,{HITS},sector,0\n" + \
            "0,g,dram__bytes_read.sum,byte,0\n0,g,dram__bytes_write.sum,byte,0\n"
        result = self.read(body, 8)
        self.assertEqual(result["status"], "metric_rows_present")
        self.assertIsNone(result["l2_reads"][TOTAL[:-4]]["hit_ratio"])
        self.assertEqual(result["dram"]["bytes_per_result"], 0)
        self.assertIsNone(self.read(body)["dram"]["bytes_per_result"])
        self.assertEqual(self.read(body.replace(TOTAL + ",sector,0", TOTAL + ",sector,2"))
                         ["l2_reads"][TOTAL[:-4]]["hit_ratio"], 0)

    def test_reject_mismatched_scopes_and_incomplete_denominators(self):
        for other in (f"1,h,{HITS},sector,1", f"0,g,{HITS},sector,11", f"0,g,{HITS},%,1",
                      "0,g,lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum,sector,1",
                      f"0,g,{HITS},sector,2\n0,g,{HITS},sector,3"):
            with self.subTest(other=other):
                result = self.read(HEADER + f"0,g,{TOTAL},sector,10\n{other}\n" +
                                   "0,g,dram__bytes_read.sum,Kbyte,2\n0,g,dram__bytes_write.sum,byte,1\n", 1)
                self.assertEqual(result["l2_reads"], {})
                self.assertIsNone(result["dram"]["bytes_per_result"])
        multi = "ID,Device,Metric Name,Metric Value\n1,A,dram__bytes_read.sum,0\n1,B,dram__bytes_write.sum,1\n"
        self.assertEqual(self.read(multi)["status"], "multiple_devices")

    def test_filter_candidates_and_choose_worker_range(self):
        self.csv.write_text("dram__bytes_read.sum and unrelated.sum\n")
        with patch.dict(trace.os.environ, AXON_TRACE_NVTX_LIBRARY="/bridge.so"):
            rc, probe = cli("--probe", "--op", "batch", "--variant", "events", "--batch", "3",
                            "--metric-query", str(self.csv), nvtx=object())
        self.assertEqual(rc, 0)
        self.assertEqual(probe["ncu_scope"], "axon_pipeline_enqueue")
        self.assertTrue(probe["ncu_includes_warmup"])
        self.assertIn("--nvtx-include axon_pipeline_enqueue/", probe["commands"]["ncu"])
        self.assertIn("--metrics dram__bytes_read.sum ", probe["commands"]["ncu"])
        self.assertNotIn("unrelated", probe["commands"]["ncu"])
        self.assertIn("--batch 3", probe["commands"]["nsys"])
        self.assertIn("--print-metric-name name", probe["commands"]["export_csv"])
        self.csv.write_text("unrelated.sum")
        self.assertEqual(cli("--probe", "--metric-query", str(self.csv))[0], 77)
        self.assertEqual(cli("--probe", "--op", "batch", nvtx=object())[1]["ncu_scope"], "entire_process")
        self.assertEqual(cli("--probe", "--op", "gemv", nvtx=object())[1]["ncu_scope"], "axon_execute")

    def test_invalid_workloads(self):
        for arguments in (("--op", "batch", "--bits", "64"), ("--op", "batch", "--batch", "0"),
                          ("--op", "batch", "--variant", "lt"), ("--batch", "4"),
                          ("--verified-results", "1"), ("--ncu-csv", str(self.csv), "--verified-results", "0")):
            with self.subTest(arguments=arguments), self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                cli(*arguments)


class Pipeline(unittest.TestCase):
    def test_submit_wait_verify_all_batches(self):
        import numpy as np
        labels, stack = [], []
        def push(label):
            labels.append(label)
            stack.append(label)
        nvtx = SimpleNamespace(nvtxRangePushA=push, nvtxRangePop=stack.pop)
        snapshots = []

        class Plan:
            def __init__(self, m, right, *, slots):
                self.right, self.slots = right.copy(), slots

            def reserve_async(self, capacity, *, _transfer):
                self.capacity, self.mode = capacity, _transfer

            def submit(self, a, *, out):
                test.assertTrue(np.isnan(out).all())
                test.assertEqual(len(a), self.capacity)
                snapshots.append(a.copy())
                def wait():
                    np.matmul(snapshots[-1], self.right, out=out)
                    if corrupt and len(snapshots) == 2:
                        out[-1, -1, -1] += 1
                    return out
                return SimpleNamespace(wait=wait)

            def diagnostics(self):
                return json.dumps(dict(transfer="staged" if fallback else self.mode, slots=self.slots))

        test = self
        fake = SimpleNamespace(Runtime=lambda **_: SimpleNamespace(prepare_gemm_pipeline=Plan))
        with patch.dict(sys.modules, {"axon": fake}):
            for mode, fallback, corrupt, expected in (
                    ("events", False, False, "ok"), ("staged", False, False, "ok"),
                    ("pinned", False, False, "ok"), ("events", True, False, "candidate_unavailable"),
                    ("events", False, True, "workload_failed")):
                snapshots.clear()
                labels.clear()
                _, result = cli("--op", "batch", "--variant", mode, "--shape", "4", "3", "2",
                                "--batch", "3", "--warmup", "1", "--calls", "3", nvtx=nvtx)
                self.assertEqual(result["status"], expected)
                self.assertFalse(stack)
                if corrupt:
                    self.assertEqual(len(snapshots), 2)
                    continue
                self.assertEqual(result["verified_results"], 9)
                self.assertEqual(result["verified_warmup_results"], 3)
                self.assertEqual(result["verified_elements"], 72)
                self.assertEqual(len(result["submit_wait_ns"]), 3)
                self.assertEqual(labels.count(b"axon_batch_submit"), 4)
                self.assertEqual(labels.count(b"axon_wait_and_publish"), 4)
                self.assertEqual(labels.count(b"axon_reserve_worker"), 1)
                np.testing.assert_array_equal(snapshots[0], -snapshots[1])


if __name__ == "__main__":
    unittest.main()
