"""Tiny exact-algebra tests; no solver benchmark or physical residual test."""
from __future__ import annotations

import sys
import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

BACKEND = (Path(__file__).resolve().parents[1] / 'pytorch_version')
sys.path.insert(0, str(BACKEND))
import runtime_setup  # noqa: F401
import tt_core as core

from orthogonalization import SelectedFusedOrthogonalizer


class Timer:
    def __init__(self):
        self.counts = defaultdict(int)

    def call(self, key, fn, *args, **kwargs):
        self.counts[key] += 1
        return fn(*args, **kwargs)


def tt(values):
    return core.TTN([torch.as_tensor(values, dtype=torch.float64).reshape(1, -1, 1)])


def vector(x):
    return x.cores[0].numpy().reshape(-1)


class IdentitySketch:
    def __init__(self):
        self.calls = []

    def apply(self, x):
        self.calls.append(x)
        return x.cores[0].reshape(-1)


class ExactRounder:
    def __init__(self):
        self.round_calls = 0
        self.sum_calls = 0

    def round(self, x, eps):
        self.round_calls += 1
        return x.copy()

    def sum_round(self, tensors, weights, eps):
        self.sum_calls += 1
        return tt(sum(float(a) * vector(x) for x, a in zip(tensors, weights)))


class DistortingRounder(ExactRounder):
    def sum_round(self, tensors, weights, eps):
        result = super().sum_round(tensors, weights, eps)
        values = vector(result).copy()
        values[0] += 0.03
        return tt(values)


class OrthogonalizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        core.configure_tt("cpu")

    def setup_orth(self, basis, recent=2, older=2, mode="selected_fused", sketch=None):
        sketch = sketch if sketch is not None else IdentitySketch()
        timer = Timer()
        orth = SelectedFusedOrthogonalizer(core, sketch, recent, older, mode)
        for vi in basis:
            orth.register(vi, timer)
        return orth, timer, sketch

    def test_picks_old_direction_outside_recent_window(self):
        basis = [tt(row) for row in np.eye(7)[:6]]
        orth, timer, _ = self.setup_orth(basis)
        _, _, info = orth.next_basis(tt([0.9, 0.1, 0.05, 0.02, 0.3, 0.4, 0.2]),
                                    basis, ExactRounder(), 1e-8, timer)
        self.assertEqual(info["older_indices"], [0, 1])
        self.assertEqual(info["selected_indices"], [0, 1, 4, 5])
        self.assertEqual(info["recent_indices"], [4, 5])

    def test_nonorthogonal_triangular_correction_matches_sequential_mgs(self):
        values = [np.array([1., 0., 0., 0., 0.]),
                  np.array([1., 2., 0., 0., 0.]),
                  np.array([0., 1., 2., 1., 0.])]
        basis = [tt(v / np.linalg.norm(v)) for v in values]
        av = tt([1.3, -0.2, 0.7, 0.1, 0.4])
        expected = vector(av).copy()
        for vi in basis:
            expected -= np.dot(vector(vi), expected) * vector(vi)
        orth, timer, _ = self.setup_orth(basis, mode="fixed_fused")
        rounder = ExactRounder()
        actual, wn, info = orth.next_basis(av, basis, rounder, 1e-8, timer)
        np.testing.assert_allclose(vector(actual) * wn, expected, rtol=2e-14, atol=2e-14)
        self.assertEqual(rounder.round_calls, 1)
        self.assertEqual(rounder.sum_calls, 1)
        self.assertEqual(info["gram_cache"]["misses"], 3)
        orth.next_basis(av, basis, rounder, 1e-8, timer)
        self.assertEqual(orth.stats["gram_cache_misses"], 3)
        self.assertEqual(orth.stats["gram_cache_hits"], 3)

    def test_register_caches_actual_rounded_direction(self):
        sketch = IdentitySketch()
        basis = [tt([1., 0., 0., 0.]), tt([0., 1., 0., 0.])]
        orth, timer, _ = self.setup_orth(basis, sketch=sketch)
        direction, _, _ = orth.next_basis(tt([0.4, 0.2, 0.7, 0.3]), basis,
                                         DistortingRounder(), 1e-8, timer)
        before = len(sketch.calls)
        orth.register(direction, timer)
        self.assertEqual(len(sketch.calls), before + 1)
        self.assertIs(sketch.calls[-1], direction)
        np.testing.assert_array_equal(orth._sketches[-1], vector(direction))
        self.assertNotEqual(float(orth._sketches[-1][0]), 0.0)

    def test_selection_is_sign_and_scale_invariant(self):
        basis = [tt(row) for row in np.eye(7)[:6]]
        query = tt([0.9, 0.1, 0.05, 0.02, 0.3, 0.4, 0.2])
        orth, timer, _ = self.setup_orth(basis)
        _, _, first = orth.next_basis(query, basis, ExactRounder(), 1e-8, timer)
        # Registering unnormalized directions is not a valid Gram use case,
        # but _choose itself must normalize each stored sketch independently.
        factors = [-2., 0.2, -7., 4., 0.5, -3.]
        orth._sketches = [v * a for v, a in zip(orth._sketches, factors)]
        orth._sketch_norms = [float(np.linalg.norm(v)) for v in orth._sketches]
        chosen, old, _, _, _ = orth._choose(len(basis), -13. * vector(query))
        self.assertEqual(chosen, first["selected_indices"])
        self.assertEqual(old, first["older_indices"])

    def test_early_iterations_budget_and_ties(self):
        basis = [tt(row) for row in np.eye(8)[:7]]
        orth, timer, _ = self.setup_orth(basis)
        chosen, old, recent, _, _ = orth._choose(7, np.ones(8))
        self.assertEqual(old, [0, 1])
        self.assertEqual(recent, [5, 6])
        self.assertEqual(chosen, [0, 1, 5, 6])
        for count in (1, 2, 3, 4):
            early = basis[:count]
            one, one_timer, _ = self.setup_orth(early)
            _, _, info = one.next_basis(tt(np.ones(8)), early, ExactRounder(), 1e-8, one_timer)
            self.assertEqual(info["selected_indices"], list(range(count)))
        fixed, fixed_timer, _ = self.setup_orth(basis, mode="fixed_fused")
        _, _, info = fixed.next_basis(tt(np.ones(8)), basis, ExactRounder(), 1e-8, fixed_timer)
        self.assertEqual(info["selected_indices"], [3, 4, 5, 6])
        self.assertEqual(fixed_timer.counts["orth_sketch"], 0)

    def test_breakdown_and_invalid_parameters(self):
        basis = [tt([1., 0., 0.])]
        orth, timer, _ = self.setup_orth(basis)
        direction, wn, _ = orth.next_basis(basis[0], basis, ExactRounder(), 1e-8, timer)
        self.assertIsNone(direction)
        self.assertEqual(wn, 0.0)
        for kwargs in (dict(recent=0), dict(recent=1.5), dict(recent=True),
                       dict(older=-1), dict(older=2.2), dict(mode="unknown")):
            with self.assertRaises(ValueError):
                SelectedFusedOrthogonalizer(core, IdentitySketch(), **kwargs)
        with self.assertRaises(ValueError):
            SelectedFusedOrthogonalizer(core, None)
        with self.assertRaises(ValueError):
            orth.register(basis[0], timer)
        with self.assertRaises(ValueError):
            orth.next_basis(basis[0], [basis[0].copy()], ExactRounder(), 1e-8, timer)
        with self.assertRaises(ValueError):
            orth.next_basis(basis[0], basis, ExactRounder(), float("nan"), timer)


if __name__ == "__main__":
    unittest.main(verbosity=2)
