"""Offline accounting regressions for offer_pair. No accelerator or training."""

import unittest
from threading import Event

import numpy as np

import offer_pair as op
from offer_pair_verify import checked_counts


class CounterTests(unittest.TestCase):
    def test_absolute_timestamps(self):
        ticks = [100]

        def wait(dt):
            ticks[0] += round(dt * 1e9)

        def consume(index):
            ticks[0] += [150, 0, 100, 70][index]

        row = op.replay(op.trace(4, 100, 2), 100, 100, 400, consume, now=lambda: ticks[0], wait=wait)
        self.assertEqual((row["delivered"], row["on_time"], row["late"], row["busy"]), (3, 1, 2, 5))
        self.assertEqual(row["arrival_to_consume_ns"]["max"], 150)
        self.assertEqual(row["misses"], 7)
        checked_counts(row, 8, 400, 100)
        with self.assertRaises(RuntimeError):
            checked_counts(dict(row, misses=6), 8, 400, 100)

    def test_expiry_without_admission(self):
        row = op.replay(op.trace(2, 10, 1), 100, 10, 20, lambda _: self.fail(), now=lambda: 120)
        self.assertEqual(row["expired"], 2)
        self.assertIsNone(row["arrival_to_consume_ns"])
        checked_counts(row, 2, 20, 10)

    def test_error_stops_both_workers(self):
        stop = Event()

        def fault(_):
            raise ValueError("injected error")

        with self.assertRaises(ValueError):
            op.checked_replay(stop, op.trace(1, 100, 1), 1, 100, 100, fault, lambda: 1)
        self.assertTrue(stop.is_set())
        with self.assertRaises(RuntimeError):
            op.replay(op.trace(1, 100, 1), 1, 100, 100, self.fail, now=lambda: 1, stop=stop)

    def test_equal_sum_is_not_a_reference(self):
        first = np.arange(512, dtype=np.float32).reshape(op.SHAPE)
        inputs = [first, first[:, ::-1].copy()]
        with self.assertRaises(RuntimeError):
            op.checked_consumer(lambda _: first, inputs, inputs)

    def test_hash_binds_offsets_and_inputs(self):
        offers = op.trace(16, 1000, 4)
        self.assertNotEqual(op.trace_id(offers), op.trace_id(op.trace(16, 999, 4)))
        self.assertNotEqual(op.trace_id(offers), op.trace_id(offers[1:]))
        self.assertEqual(len(set(i for _, i in offers[::4])), 16)

    def test_small_windows_do_not_claim_p999(self):
        self.assertNotIn("p999", op.percentiles(range(99_999)))
        self.assertEqual(op.percentiles(range(100_000))["p999"], 99_899)


if __name__ == "__main__":
    unittest.main()
