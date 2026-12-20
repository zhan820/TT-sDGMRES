"""Small independent dense oracles for the TT sketch-and-select adapter.

The backend deliberately rejects TT inner products. Controlled sum-round
perturbations exercise the actual stored sketch, rather than an unrounded
algebraic surrogate. These tests consume no production benchmark RNG state.
"""
from collections import Counter
from types import SimpleNamespace
import unittest

import numpy as np
import scipy.linalg as la

from orthogonalization import IncrementalSketchQR, SketchSelectOrthogonalizer


class Vector:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=float).copy()

    def scaled(self, factor):
        return Vector(self.values*float(factor))


class Timer:
    def __init__(self):
        self.counts = Counter()

    def call(self, label, fn, *args, **kwargs):
        self.counts[label] += 1
        return fn(*args, **kwargs)


class DenseSketch:
    def __init__(self, matrix):
        self.matrix = np.asarray(matrix, dtype=float)
        self.inputs = []

    def apply(self, vector):
        self.inputs.append(vector.values.copy())
        return self.matrix @ vector.values


class Rounder:
    def __init__(self, perturbation=None):
        self.calls = []
        self.perturbation = perturbation

    def sum_round(self, tensors, weights, eps):
        self.calls.append((list(tensors), list(weights), eps))
        result = np.column_stack([v.values for v in tensors]) @ np.asarray(weights)
        if self.perturbation is not None:
            result = result + self.perturbation
        return Vector(result)


class ForbiddenCore:
    def __getattr__(self, name):
        raise AssertionError('No physical TT inner product/norm is needed: '+name)


def make_orth(matrix, budget=2, basis=None):
    timer = Timer()
    orth = SketchSelectOrthogonalizer(SimpleNamespace(core=ForbiddenCore()),
                                      DenseSketch(matrix), budget=budget)
    if basis is None:
        basis = [Vector(np.eye(matrix.shape[1])[0])]
        basis[0] = orth.initialize(basis[0], timer)
    else:
        # Install an independently assembled stored basis to isolate the
        # nonorthogonal selection case; normal calls build this state in order.
        orth.basis = list(basis)
        for vector in basis:
            orth.cache.append(matrix @ vector.values)
    return orth, basis, timer


class SketchSelectTests(unittest.TestCase):
    def test_initialization_uses_sketch_norm_not_physical_norm(self):
        matrix = np.diag([3., 2., 1.])
        orth, basis, timer = make_orth(matrix)
        np.testing.assert_allclose(basis[0].values, [1/3, 0, 0])
        np.testing.assert_allclose(orth.B[:, 0], matrix @ basis[0].values)
        self.assertEqual(timer.counts['selection_sketch'], 1)
        self.assertEqual(len(orth.steps), 0)

    def test_full_ls_coefficient_selection_differs_from_correlation(self):
        # c=(2,-1) gives t=(1.2,-.6,.5); correlation magnitudes are
        # (1.2,.6), whereas the second coefficient magnitude is 1.
        # Add a third direction whose correlation is higher than the second.
        dense = np.array([[1., .8, 0.], [0., .6, 0.], [0., 0., 1.], [0., 0., 0.]])
        basis = [Vector(dense[:, i]) for i in range(3)]
        target = dense @ np.array([2., -1., .8]) + np.array([0., 0., 0., .5])
        orth, basis, timer = make_orth(np.eye(4), budget=2, basis=basis)
        correlations = np.argsort(-abs(dense.T @ target))[:2]
        rr = Rounder()
        out, norm = orth(Vector(target), basis, rr, 1e-11, 'pure_rr', timer)
        self.assertEqual(orth.steps[-1]['selected_indices'], [0, 1])
        self.assertEqual(list(correlations), [0, 2])
        np.testing.assert_allclose(orth.steps[-1]['selected_coefficients'], [2., -1.])
        np.testing.assert_allclose(out.values*norm, [.0, .0, .8, .5], atol=1e-15)
        self.assertEqual(len(rr.calls), 1)

    def test_pinv_does_not_refit_selected_subset(self):
        dense = np.array([[1., .8], [0., .6], [0., 0.]])
        basis = [Vector(dense[:, i]) for i in range(2)]
        raw = dense @ np.array([2., -1.]) + np.array([0., 0., .5])
        orth, basis, timer = make_orth(np.eye(3), budget=1, basis=basis)
        out, norm = orth(Vector(raw), basis, Rounder(), 1e-11, 'pure_rr', timer)
        self.assertAlmostEqual(orth.steps[-1]['selected_coefficients'][0], 2.)
        self.assertNotAlmostEqual(orth.steps[-1]['selected_coefficients'][0], float(dense[:, 0] @ raw))
        np.testing.assert_allclose(out.values*norm, raw-2*dense[:, 0], atol=1e-15)

    def test_rounding_perturbation_is_in_cached_sketch(self):
        matrix = np.diag([2., 3., 4.])
        orth, basis, timer = make_orth(matrix, budget=1)
        perturbation = np.array([.07, -.04, .03])
        rr = Rounder(perturbation)
        out, norm = orth(Vector([.5, 1., 0.]), basis, rr, 1e-11, 'pure_rr', timer)
        unrounded = np.array([0., 1., 0.])
        np.testing.assert_allclose(out.values*norm, unrounded+perturbation, atol=2e-15)
        np.testing.assert_allclose(orth.B[:, -1], matrix @ out.values, atol=2e-15)
        self.assertGreater(la.norm(orth.B[:, -1]-(matrix @ unrounded)/norm), .01)
        self.assertAlmostEqual(la.norm(matrix @ out.values), 1.)
        self.assertEqual(timer.counts['selection_sketch'], 3)
        self.assertEqual(len(rr.calls), 1)

    def test_zero_raw_sketch_has_no_round_or_append(self):
        orth, basis, timer = make_orth(np.eye(2))
        rr = Rounder()
        out, norm = orth(Vector([0., 0.]), basis, rr, 1e-11, 'pure_rr', timer)
        self.assertIsNone(out)
        self.assertEqual(norm, 0.)
        self.assertEqual(len(rr.calls), 0)
        self.assertEqual(orth.B.shape, (2, 1))
        self.assertEqual(orth.steps[-1]['status'], 'zero_raw_sketch')

    def test_exact_dependent_direction_breaks_down_without_appending(self):
        orth, basis, timer = make_orth(np.eye(2))
        out, norm = orth(Vector([2., 0.]), basis, Rounder(), 1e-11, 'pure_rr', timer)
        self.assertIsNone(out)
        self.assertEqual(norm, 0.)
        self.assertEqual(len(orth.basis), 1)
        self.assertEqual(orth.steps[-1]['status'], 'post_round_sketch_breakdown')
        self.assertEqual(timer.counts['selection_sketch'], 3)

    def test_kernel_of_sketch_is_not_labeled_physical_happy_breakdown(self):
        orth, basis, timer = make_orth(np.array([[1., 0.]]))
        out, _ = orth(Vector([0., 1.]), basis, Rounder(), 1e-11, 'pure_rr', timer)
        self.assertIsNone(out)
        self.assertEqual(orth.steps[-1]['status'], 'zero_raw_sketch')

    def test_rank_deficient_basis_uses_finite_minimum_norm_coefficients(self):
        basis = [Vector([1., 0., 0.]), Vector([1., 0., 0.])]
        orth, basis, timer = make_orth(np.eye(3), budget=2, basis=basis)
        out, norm = orth(Vector([3., 2., 0.]), basis, Rounder(), 1e-11, 'pure_rr', timer)
        np.testing.assert_allclose(orth.steps[-1]['selected_coefficients'], [1.5, 1.5], atol=2e-15)
        np.testing.assert_allclose(out.values, [0., 1., 0.], atol=2e-15)
        self.assertAlmostEqual(norm, 2.)
        self.assertTrue(orth.steps[-1]['ls_rank_deficient'])
        self.assertEqual(orth.steps[-1]['ls_method'], 'svd_minimum_norm')

    def test_nonfinite_input_and_post_round_output_are_rejected(self):
        orth, basis, timer = make_orth(np.eye(2))
        with self.assertRaises(FloatingPointError):
            orth(Vector([np.nan, 1.]), basis, Rounder(), 1e-11, 'pure_rr', timer)
        with np.errstate(invalid='ignore'):
            with self.assertRaises(FloatingPointError):
                orth(Vector([.2, 1.]), basis, Rounder([0., np.inf]), 1e-11, 'pure_rr', timer)
        self.assertEqual(len(orth.basis), 1)

    def test_invalid_initialization_and_stale_cache_are_rejected(self):
        orth, basis, timer = make_orth(np.eye(2))
        with self.assertRaises(ValueError):
            orth.initialize(Vector([1., 0.]), timer)
        with self.assertRaises(ValueError):
            orth(Vector([0., 1.]), [Vector([1., 0.])], Rounder(), 1e-11, 'pure_rr', timer)
        other = SketchSelectOrthogonalizer(SimpleNamespace(), DenseSketch(np.eye(2)))
        with self.assertRaises(FloatingPointError):
            other.initialize(Vector([0., 0.]), timer)

    def test_qr_cache_and_small_ls_match_independent_svd(self):
        rng = np.random.default_rng(71)
        cache = IncrementalSketchQR()
        columns = rng.normal(size=(35, 16))
        columns[:, 6] = columns[:, 2]  # exercise the dependent-column QR path
        for k in range(16):
            cache.append(columns[:, k])
            expected = columns[:, :k+1]
            np.testing.assert_allclose(cache.q @ cache.r, expected, rtol=3e-14, atol=3e-14)
            np.testing.assert_allclose(cache.q.T @ cache.q, np.eye(cache.q.shape[1]), atol=3e-14)
            target = rng.normal(size=35)
            coeff, diagnostic = cache.solve(target)
            oracle, _, rank, _ = la.lstsq(expected, target,
                cond=max(expected.shape)*np.finfo(float).eps, lapack_driver='gelsd')
            np.testing.assert_allclose(coeff, oracle, rtol=3e-12, atol=3e-13)
            self.assertEqual(diagnostic['numerical_ls_rank'], rank)

    def test_wide_small_matrix_uses_minimum_norm_svd(self):
        rng = np.random.default_rng(572)
        matrix = rng.normal(size=(3, 5))
        cache = IncrementalSketchQR()
        for column in matrix.T:
            cache.append(column)
        target = rng.normal(size=3)
        coeff, diagnostic = cache.solve(target)
        np.testing.assert_allclose(coeff, la.lstsq(matrix, target)[0], rtol=2e-13, atol=2e-14)
        self.assertEqual(diagnostic['ls_method'], 'svd_minimum_norm')

    def test_successive_rounded_vectors_keep_qr_and_actual_sketches_consistent(self):
        rng = np.random.default_rng(984)
        matrix = rng.normal(size=(24, 18)) / np.sqrt(24)
        orth, basis, timer = make_orth(matrix, budget=2)
        rr = Rounder(.002*rng.normal(size=18))
        for k in range(1, 10):
            raw = rng.normal(size=18)
            actual_before = matrix @ np.column_stack([v.values for v in basis])
            coefficients = la.lstsq(actual_before, matrix @ raw)[0]
            indices = np.argsort(-abs(coefficients), kind='stable')[:min(2, k)]
            expected = raw - np.column_stack([basis[i].values for i in indices]) @ coefficients[indices]
            expected += rr.perturbation
            out, norm = orth(Vector(raw), basis, rr, 1e-11, 'pure_rr', timer)
            self.assertIsNotNone(out)
            np.testing.assert_allclose(out.values*norm, expected, rtol=2e-12, atol=3e-13)
            basis.append(out)
            actual = matrix @ np.column_stack([v.values for v in basis])
            np.testing.assert_allclose(orth.B, actual, rtol=2e-12, atol=3e-13)
            np.testing.assert_allclose(orth.cache.q @ orth.cache.r, actual, rtol=2e-12, atol=3e-13)
        self.assertEqual(timer.counts['selection_sketch'], 1+2*9)
        self.assertEqual(len(rr.calls), 9)


if __name__ == '__main__':
    unittest.main(verbosity=2)
