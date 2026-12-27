"""Tiled transfers retain synchronous NumPy publication and resident output leases."""
import gc
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import axon


class Options(unittest.TestCase):
    def test_validation_does_not_open_device(self):
        rt = axon.Runtime()
        for kwargs in (dict(transfer="unrecognized"), dict(tile_bytes=8192),
                       dict(transfer="whole", tile_bytes=4096),
                       dict(transfer="tile_in", tile_bytes=True, stage_host=True),
                       dict(transfer="tile_in", tile_bytes=16385, stage_host=True),
                       dict(transfer="tile_private", tile_bytes=4096),
                       dict(transfer="tile_in", tile_bytes=4096, stage_host=True, mode="staged")):
            with self.assertRaises(ValueError):
                rt.prepare_cuda_slots([], **kwargs)
        self.assertFalse(rt._devices)
        with self.assertRaises(ValueError):
            axon.Runtime(realtime=True).prepare_cuda_slots([], stage_host=True, transfer="tile_in",
                                                          tile_bytes=4096)


@unittest.skipUnless(os.getenv("AXON_TEST_CUDA") == "1", "CUDA test")
class Streaming(unittest.TestCase):
    def setUp(self):
        self.rt = axon.Runtime()
        self.ctx = self.rt.cuda

    def prepare(self, args, route="tile_in", mode="chained", **kw):
        return self.rt.prepare_cuda_slots(args, stage_host=True, mode=mode,
                                          transfer=route, tile_bytes=4096, **kw)

    def test_boundaries_and_replay(self):
        for dtype in (np.float32, np.float64):
            page = 4096//np.dtype(dtype).itemsize
            for rows in (1, page-1, page, page+1, 4*page+13):
                x = np.arange(rows, dtype=dtype).reshape(rows, 1) % 17
                w = np.array([[1, -1, 3]], dtype=dtype)
                weights = self.ctx.upload(w)
                for route in ("tile_in", "tile_private"):
                    slot, = self.prepare([x, weights], route, "replay")
                    out = np.empty((rows, 3), dtype=dtype)
                    for rep in range(4):
                        x[0] = rep
                        if route == "tile_in":
                            y = slot.execute(x, out=out)
                            self.assertIs(out, y)
                        else:
                            y = slot.execute(x)
                            with self.assertRaises(ValueError):
                                slot.execute(x, out=out)
                        np.testing.assert_array_equal(y, x @ w)
                    d = json.loads(slot.diagnostics())
                    self.assertEqual(d["captures"], 1)
                    self.assertEqual(d["replay_calls"], 3)
                    self.assertEqual(d["tiled_exchanges"], 4)
                    self.assertEqual(d["transfer_host_copy_bytes"], 4*(x.nbytes+out.nbytes))
                    waits = max(0, (x.nbytes+4095)//4096-2)
                    if route == "tile_private":
                        waits += (out.nbytes+4095)//4096
                    self.assertEqual(d["tile_waits"], waits*4)

    def test_slots_and_resident(self):
        x = np.arange(3012, dtype="f").reshape(-1, 3) % 11
        a = self.ctx.upload(2*np.eye(3, dtype="f"))
        b = self.ctx.upload(-np.eye(3, dtype="f"))
        for route in ("tile_in", "tile_private"):
            slots = self.prepare((x, a, b), route, "replay", slots=2)
            slot = slots[0]
            frozen = np.frombuffer(x.tobytes(), "f").reshape(x.shape)
            result = slot.execute(frozen)
            with slot.borrow(x+1) as y:
                with self.assertRaises(RuntimeError):
                    slot.execute(x)
                np.testing.assert_array_equal(slots[1].execute(x+2), -2*(x+2))
                np.testing.assert_array_equal(y.to_host(), -2*(x+1))
            d = json.loads(slot.diagnostics())
            self.assertEqual((d["upload_bytes"], d["download_bytes"]), (2*x.nbytes, x.nbytes))
            self.assertEqual(d["resident_uploads"], 1)
            self.assertEqual(d["captures"], 1)
            np.testing.assert_array_equal(result, -2*x)
            np.testing.assert_array_equal(slot.execute(x), -2*x)

    def test_alias_batch_and_metadata(self):
        x = np.ones((913, 3), dtype="d")
        w = self.ctx.upload(2*np.eye(3))
        slot, = self.prepare([x, w])
        self.assertIs(slot.execute(x, out=x), x)
        np.testing.assert_array_equal(x, 2)
        frames = np.stack([x, 2*x, 3*x])
        dest = np.empty_like(frames)
        self.assertIs(slot.execute_batch(frames, out=dest), dest)
        np.testing.assert_array_equal(dest, 2*frames)
        with self.assertRaises(ValueError):
            slot.execute_batch(frames, out=frames)
        dest.flags.writeable = False
        with self.assertRaises(ValueError):
            slot.execute_batch(frames, out=dest)
        for value in (x.T, x[1:], x[:, ::-1], x.astype("f")):
            with self.assertRaises(ValueError):
                slot.execute(value, out=frames[0])
        np.testing.assert_array_equal(frames[0], 2)
        other, = self.prepare([x, w], "tile_private")
        with self.assertRaises(ValueError):
            slot._slot._plan._transfer(other._binding, x)
        np.testing.assert_array_equal(other.execute_batch(frames), 2*frames)

    def test_budget_and_release(self):
        rt = axon.Runtime(memory_limit="512KiB")
        x = np.ones((32769, 4), dtype="f")
        w = rt.cuda.upload(np.eye(4, dtype="f"))
        for route in ("whole", "tile_in"):
            with self.assertRaises(MemoryError):
                rt.prepare_cuda_slots([x,w], stage_host=True, mode="chained", transfer=route,
                                      tile_bytes=4096 if route=="tile_in" else None)
        slot, = rt.prepare_cuda_slots([x,w], stage_host=True, mode="chained",
                                      transfer="tile_private", tile_bytes=4096)
        page = max(4096,os.sysconf("SC_PAGE_SIZE"))
        self.assertEqual(json.loads(rt.cuda.diagnostics())["pinned_reserved_bytes"], 2*page)
        np.testing.assert_array_equal(slot.execute(x), x)
        del slot
        gc.collect()
        self.assertEqual(json.loads(rt.cuda.diagnostics())["pinned_reserved_bytes"], 0)

    def test_reviewed_route_and_default_fallback(self):
        x = np.ones((3145, 3), dtype="f")
        w = np.eye(3, dtype="f")
        args = (x, self.ctx.upload(w), self.ctx.upload(w*3))
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, AXON_TRANSFER_PROFILE_DIR=root):
            for route, tile in (("whole", 0), ("tile_in", 4096)):
                with patch("_axon_transfer.select", return_value=(route, tile, "test")):
                    slot, = self.rt.prepare_cuda_slots(args, stage_host=True, expected_calls=1000)
                self.assertEqual(self.rt.last_selection["transfer"], route)
                np.testing.assert_array_equal(slot.execute(x), 3*x)
            slot, = self.rt.prepare_cuda_slots(args, stage_host=True, expected_calls=1000)
            self.assertEqual(self.rt.last_selection["transfer"], "whole")
            np.testing.assert_array_equal(slot.execute(x), 3*x)


if __name__ == "__main__":
    unittest.main()
