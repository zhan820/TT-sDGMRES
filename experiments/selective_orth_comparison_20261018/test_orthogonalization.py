"""Small geometric checks for the experimental orthogonalization policy.

The exact dense backend isolates direction selection and MGS ordering from
the TT truncation implementation, which is unchanged by this experiment.
"""
from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace
import time
import unittest

import numpy as np

from orthogonalization import Orthogonalizer


class DenseVector:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=float).copy()

    def scaled(self, coefficient):
        return DenseVector(float(coefficient) * self.values)


class ExactCore:
    @staticmethod
    def ttn_inner(x, y):
        return float(x.values @ y.values)

    @staticmethod
    def ttn_norm(x):
        return float(np.linalg.norm(x.values))


class ExactRounder:
    def __init__(self):
        self.single_calls = 0
        self.sum_calls = 0

    def round(self, x, eps):
        self.single_calls += 1
        return DenseVector(x.values)

    def sum_round(self, tensors, weights, eps):
        self.sum_calls += 1
        return DenseVector(sum(float(a) * x.values for a, x in zip(weights, tensors)))


class Timer:
    def __init__(self):
        self.times = defaultdict(float)
        self.counts = defaultdict(int)

    def call(self, key, function, *args, **kwargs):
        started = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            self.times[key] += time.perf_counter() - started
            self.counts[key] += 1


def unused_original(*args, **kwargs):
    raise AssertionError("Selective mode unexpectedly delegated to window MGS")


class SelectiveOrthogonalizationTests(unittest.TestCase):
    def selective(self, values, basis, threshold=0.1):
        solver = SimpleNamespace(core=ExactCore, _next_basis=unused_original)
        orth = Orthogonalizer(solver, "selective", threshold)
        rounder = ExactRounder()
        answer, norm = orth(DenseVector(values), basis, rounder, 1e-11, 1, Timer())
        return answer, norm, orth.steps[-1], rounder

    def test_finds_an_old_direction_outside_the_recent_window(self):
        axes = np.eye(6)
        basis = [DenseVector(axis) for axis in axes]
        # The first direction is old; the newest is the sixth. The small
        # fifth component survives, providing an independent next direction.
        answer, norm, step, rounder = self.selective(
            axes[0] + 0.01 * axes[4] + 0.6 * axes[5], basis)
        self.assertEqual(step["old_selected"], [1])
        self.assertEqual(step["old_corrected"], [1])
        self.assertEqual(step["screen_dots"], 5)
        self.assertEqual(rounder.sum_calls, 2)
        self.assertAlmostEqual(norm, 0.01)
        np.testing.assert_allclose(answer.values, axes[4], atol=1e-14)

    def test_refreshing_coefficients_avoids_subtracting_a_removed_component(self):
        axes = np.eye(4)
        basis = [DenseVector(axes[0]),
                 DenseVector((axes[0] + axes[1]) / np.sqrt(2.0)),
                 DenseVector(axes[2])]
        # Both old directions pass the initial screen. Correcting against
        # the second removes the entire first component as well. Reusing
        # its screening coefficient would erroneously reintroduce e_1.
        answer, norm, step, rounder = self.selective(
            axes[0] + axes[1] + 0.4 * axes[2] + 0.2 * axes[3], basis)
        self.assertEqual(step["old_selected"], [2, 1])
        self.assertEqual(step["old_corrected"], [2])
        self.assertIsNone(step["repair_index"])
        self.assertEqual(rounder.sum_calls, 2)
        self.assertAlmostEqual(norm, 0.2)
        np.testing.assert_allclose(answer.values, axes[3], atol=1e-14)

    def test_budget_stops_after_one_repair_even_with_remaining_correlation(self):
        axes = np.eye(4)
        basis = [DenseVector(axes[0]),
                 DenseVector((axes[0] + axes[1]) / np.sqrt(2.0)),
                 DenseVector(axes[2])]
        answer, norm, step, rounder = self.selective(
            axes[0] + 2.0 * axes[1] + 0.4 * axes[2] + 0.1 * axes[3], basis)
        self.assertEqual(step["old_corrected"], [2, 1])
        self.assertEqual(step["repair_index"], 2)
        self.assertEqual(step["corrections"], 4)
        self.assertEqual(rounder.sum_calls, 4)
        self.assertEqual(rounder.single_calls, 1)
        # A fixed budget intentionally does not enforce global orthogonality.
        self.assertGreater(abs(ExactCore.ttn_inner(basis[0], answer)), 0.1)
        self.assertGreater(norm, 0.0)
        self.assertAlmostEqual(ExactCore.ttn_norm(answer), 1.0)

    def test_exact_breakdown_returns_no_direction(self):
        axis = DenseVector([1.0, 0.0])
        answer, norm, step, rounder = self.selective([2.0, 0.0], [axis])
        self.assertIsNone(answer)
        self.assertEqual(norm, 0.0)
        self.assertEqual(step["screen_dots"], 0)
        self.assertEqual(rounder.sum_calls, 1)

    def test_ell1_delegates_to_original_with_window_one(self):
        calls = []
        sentinel = DenseVector([0.0, 1.0])

        def original(*args):
            calls.append(args)
            return sentinel, 0.25

        solver = SimpleNamespace(core=ExactCore, _next_basis=original)
        orth = Orthogonalizer(solver, "ell1")
        av = DenseVector([1.0, 2.0])
        basis = [DenseVector([1.0, 0.0])]
        rounder, timer = ExactRounder(), Timer()
        answer, norm = orth(av, basis, rounder, 1e-11, 9, timer)
        self.assertIs(answer, sentinel)
        self.assertEqual(norm, 0.25)
        self.assertEqual(len(calls), 1)
        passed = calls[0]
        self.assertIs(passed[0], av)
        self.assertIs(passed[1], basis)
        self.assertIs(passed[2], rounder)
        self.assertEqual(passed[3], 1e-11)
        self.assertEqual(passed[4], 1)
        self.assertIs(passed[5], timer)
        self.assertEqual(rounder.single_calls + rounder.sum_calls, 0)


if __name__ == "__main__":
    unittest.main()
