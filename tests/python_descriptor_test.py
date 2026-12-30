"""Only operand order may be reused across expression preparations."""
import gc
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import axon


def multiply(x, w):
    return x @ w


class Descriptor(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[1, 2], [3, 4]], dtype="f")
        self.w = np.array([[1, 1], [0, 1]], dtype="f")

    def test_runtime_local_lru_and_live_plans(self):
        rt = axon.Runtime(cache_size=2)
        reverse = lambda x, w: w @ x
        triple = lambda x, w: x @ w @ w

        def prepare(fn, expected):
            plan = rt.prepare(fn, self.x, self.w)
            self.assertEqual(plan.selection["descriptor_cache"], expected)
            self.assertLessEqual(len(rt._expression_cache), 2)
            return plan

        original = prepare(multiply, "miss")
        prepare(reverse, "miss")
        with patch("dis.get_instructions", side_effect=AssertionError("decoded twice")):
            prepare(multiply, "hit")
        prepare(triple, "miss")
        prepare(reverse, "miss")
        rt.clear_cache()
        self.assertFalse(rt._expression_cache)
        np.testing.assert_array_equal(original(self.x, self.w), self.x @ self.w)
        prepare(multiply, "miss")
        other = axon.Runtime()
        self.assertEqual(other.prepare(multiply, self.x, self.w).selection["descriptor_cache"], "miss")
        disabled = axon.Runtime(cache_size=0)
        for _ in range(2):
            plan = disabled.prepare(multiply, self.x, self.w)
            self.assertEqual(plan.selection["descriptor_cache"], "disabled")
        self.assertFalse(disabled._expression_cache)

    def test_rechecks_examples_constants_and_device(self):
        rt = axon.Runtime(calibration_budget_bytes=0)
        first = rt.prepare(multiply, self.x, self.w, constants=(1,))
        x = np.ones((3, 4), dtype="d")
        w = np.ones((4, 5), dtype="d")
        second = rt.prepare(multiply, x, w, device="auto", expected_calls=1000)
        self.assertEqual(second.selection["descriptor_cache"], "hit")
        self.assertEqual(second.selection["device"], "cpu")
        self.assertEqual(second.selection["reason"], "memory_budget")
        self.assertFalse(rt._devices)
        np.testing.assert_array_equal(second(x, 2*w), x @ (2*w))
        np.testing.assert_array_equal(first(self.x), self.x @ self.w)
        with self.assertRaises(ValueError):
            rt.prepare(multiply, x)
        with self.assertRaises(ValueError):
            rt.prepare(multiply, x[:, ::-1], w)
        with self.assertRaises(ValueError):
            rt.prepare(multiply, x, w[:2])
        with self.assertRaises(TypeError):
            rt.prepare(multiply, x, w.astype("f"))
        with self.assertRaises(ValueError):
            rt.prepare(multiply, x, w, constants=(1, 1))

    def test_constant_names_follow_parameters_on_cache_hits(self):
        rt = axon.Runtime()

        def repeat(weights, frame):
            return frame @ weights @ weights

        x, w = self.x, self.w
        expected = repeat(w, x)
        fixed = rt.prepare(repeat, w, x, constants="weights")
        self.assertEqual(fixed.selection["arguments"], (1,))
        for spec in ("frame", 1, (1,), ["frame"]):
            other = rt.prepare(repeat, w, x, constants=spec)
            self.assertEqual(other.selection["descriptor_cache"], "hit")
            self.assertEqual(other.selection["arguments"], (0,))
            np.testing.assert_array_equal(other(2*w), 4*expected)
        w.fill(0)
        np.testing.assert_array_equal(fixed(x), expected)

    def test_constant_names_validate_before_binding(self):
        rt = axon.Runtime()
        for spec in ("unknown", "W", ["w", "w"], ("w", 1), ("x", "w"),
                     True, -1, 2, [None], {"w"}, None):
            with self.subTest(constants=spec), self.assertRaises(ValueError):
                rt.prepare(multiply, self.x, self.w, constants=spec)
            self.assertIsNone(rt.last_selection)
        with self.assertRaises(ValueError):
            rt.prepare(None, self.x, self.w, constants="w")

    def test_code_replacement_and_no_retained_owners(self):
        rt = axon.Runtime()
        fn = lambda x, w: x @ w
        rt.prepare(fn, self.x, self.w)
        fn.__code__ = (lambda x, w: x + w).__code__
        with self.assertRaises(ValueError):
            rt.prepare(fn, self.x, self.w)
        fn.__code__ = (lambda x, w: w @ x).__code__
        swapped = rt.prepare(fn, self.x, self.w)
        np.testing.assert_array_equal(swapped(self.x, self.w), self.w @ self.x)

        def transient():
            a, b = self.x.copy(), self.w.copy()
            op = lambda p=a, q=b: p @ q
            # A replacement code object has no parent holding it in co_consts.
            op.__code__ = op.__code__.replace()
            rt.prepare(op, a, b)
            return [weakref.ref(obj) for obj in (op, op.__code__, a, b)]

        refs = transient()
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))


if __name__ == "__main__":
    unittest.main()
