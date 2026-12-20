"""Small geometric tests: no TT benchmark work or production RNG is consumed.

An exact dense backend isolates selection/projection logic. Controlled errors
in the final sum emulate truncation and test the *stored-vector* acceptance
rule, rather than only checking a pre-round algebraic prediction.
"""
from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np

from orthogonalization import JointGuardedOrthogonalizer, choose_subset


class Vector:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=float).copy()

    def scaled(self, factor):
        return Vector(float(factor) * self.values)


class Core:
    @staticmethod
    def ttn_inner(x, y):
        return float(x.values @ y.values)

    @staticmethod
    def ttn_norm(x):
        return float(np.linalg.norm(x.values))


class Timer:
    def call(self, label, function, *args, **kwargs):
        return function(*args, **kwargs)


class Rounder:
    def __init__(self, perturbation=None, perturb_every_call=False):
        self.calls = 0
        self.term_counts = []
        self.perturbation = perturbation
        self.perturb_every_call = perturb_every_call

    def sum_round(self, tensors, weights, eps):
        self.calls += 1
        self.term_counts.append(len(tensors))
        values = np.column_stack([v.values for v in tensors]) @ np.asarray(weights)
        if self.perturbation is not None and (self.calls == 1 or self.perturb_every_call):
            values = values + self.perturbation
        return Vector(values)


def make_guard(basis, **kwargs):
    guard = JointGuardedOrthogonalizer(SimpleNamespace(core=Core), None, **kwargs)
    # Cases with an existing multi-vector basis test the same invariant that
    # preceding accepted calls establish, using an independently formed Gram.
    if len(basis) > 1:
        dense = np.column_stack([v.values for v in basis])
        guard.gram = dense.T @ dense
    return guard


class GuardGeometryTests(unittest.TestCase):
    def test_zero_operator_image_is_breakdown(self):
        basis=[Vector([1.,0.])]
        guard=make_guard(basis,overlap_max=.7)
        rr=Rounder()
        answer,norm=guard(Vector([0.,0.]),basis,rr,1e-11,'pure_rr',Timer())
        self.assertIsNone(answer)
        self.assertEqual(norm,0)
        self.assertEqual(rr.calls,0)

    def test_raw_scale_is_preserved_in_returned_norm(self):
        basis=[Vector([1.,0.])]
        guard=make_guard(basis,overlap_max=.7)
        answer,norm=guard(Vector([3.,4.]),basis,Rounder(),1e-11,'pure_rr',Timer())
        np.testing.assert_allclose(answer.values,[0.,1.],atol=1e-15)
        self.assertAlmostEqual(norm,4.)

    def test_nonfinite_input_is_rejected(self):
        basis=[Vector([1.,0.])]
        guard=make_guard(basis,overlap_max=.7)
        with self.assertRaises(FloatingPointError):
            guard(Vector([np.nan,1.]),basis,Rounder(),1e-11,'pure_rr',Timer())

    def test_benign_candidate_needs_only_latest_and_one_round(self):
        axes = np.eye(4)
        basis = [Vector(row) for row in axes[:3]]
        guard = make_guard(basis, overlap_max=.7)
        rr = Rounder()
        answer, _ = guard(Vector(.5*axes[2] + .8*axes[3]), basis, rr,
                          1e-11, 'pure_rr', Timer())
        np.testing.assert_allclose(answer.values, axes[3], atol=2e-15)
        self.assertEqual(rr.calls, 1)
        self.assertEqual(guard.steps[-1]['correction_terms'], [1])
        self.assertEqual(guard.steps[-1]['global_fallbacks'], 0)

    def test_nonorthogonal_selected_basis_uses_joint_gram_solve(self):
        axes = np.eye(3)
        dense = np.column_stack([axes[0], .8*axes[0]+.6*axes[1]])
        basis = [Vector(dense[:, i]) for i in range(2)]
        guard = make_guard(basis, overlap_max=.01, subset_cap=2)
        rr = Rounder()
        raw = dense @ np.array([.7, -.2]) + .03*axes[2]
        answer, _ = guard(Vector(raw), basis, rr, 1e-11, 'pure_rr', Timer())
        np.testing.assert_allclose(answer.values, axes[2], atol=2e-13)
        self.assertEqual(guard.steps[-1]['correction_terms'], [2])
        np.testing.assert_allclose(guard.gram[:2, 2], np.zeros(2), atol=2e-13)

    def test_many_small_correlations_require_disclosed_global_fallback(self):
        axes = np.eye(11)
        basis = [Vector(row) for row in axes[:10]]
        guard = make_guard(basis, overlap_max=.7, subset_cap=2)
        rr = Rounder()
        # Every individual correlation is about .312, but aggregate overlap
        # is .988. Two old-direction removals cannot meet the .7 gate.
        raw = .2*np.sum(axes[:10], axis=0) + .1*axes[10]
        answer, _ = guard(Vector(raw), basis, rr, 1e-11, 'pure_rr', Timer())
        np.testing.assert_allclose(answer.values, axes[10], atol=2e-14)
        self.assertEqual(guard.steps[-1]['global_fallbacks'], 1)
        self.assertEqual(guard.steps[-1]['correction_terms'], [10])
        self.assertEqual(rr.calls, 1)

    def test_actual_post_round_error_triggers_repair(self):
        axes = np.eye(3)
        basis = [Vector(axes[0]), Vector(axes[1])]
        guard = make_guard(basis, overlap_max=.7)
        # The prediction is orthogonal. Simulate a substantial round error
        # into an old direction; acceptance must measure and reject it.
        rr = Rounder(perturbation=2*axes[0])
        answer, _ = guard(Vector(.5*axes[1]+axes[2]), basis, rr,
                          1e-11, 'pure_rr', Timer())
        self.assertGreater(guard.steps[-1]['initial_overlap'], .7)
        self.assertEqual(guard.steps[-1]['global_fallbacks'], 1)
        self.assertEqual(rr.calls, 2)
        np.testing.assert_allclose(answer.values, axes[2], atol=2e-15)

    def test_persistent_round_error_is_not_accepted_silently(self):
        axes = np.eye(3)
        basis = [Vector(axes[0]), Vector(axes[1])]
        guard = make_guard(basis, overlap_max=.7)
        old_gram = guard.gram.copy()
        rr = Rounder(perturbation=2*axes[0], perturb_every_call=True)
        with self.assertRaisesRegex(FloatingPointError, 'conditioning gate'):
            guard(Vector(.5*axes[1]+axes[2]), basis, rr,
                  1e-11, 'pure_rr', Timer())
        self.assertEqual(rr.calls, 3)
        self.assertEqual(guard.steps[-1]['status'], 'condition_gate_failed')
        np.testing.assert_array_equal(guard.gram, old_gram)
        self.assertEqual(len(guard.basis), len(basis))

    def test_exact_dependent_candidate_reports_breakdown_without_appending(self):
        basis = [Vector([1., 0.])]
        guard = make_guard(basis)
        rr = Rounder()
        answer, norm = guard(Vector([2., 0.]), basis, rr,
                             1e-11, 'pure_rr', Timer())
        self.assertIsNone(answer)
        self.assertEqual(norm, 0.)
        self.assertEqual(guard.gram.shape, (1, 1))
        self.assertEqual(guard.steps[-1]['status'], 'local_breakdown')

    def test_cached_gram_and_condition_match_independent_dense_basis(self):
        rng = np.random.default_rng(1043)
        basis = [Vector(np.eye(18)[0])]
        guard = make_guard(basis, kappa_max=4, overlap_max=.7, subset_cap=3)
        for j in range(1, 13):
            dense = np.column_stack([v.values for v in basis])
            raw = dense @ rng.normal(size=len(basis)) + .2*np.eye(18)[j]
            answer, _ = guard(Vector(raw), basis, Rounder(),
                              1e-11, 'pure_rr', Timer())
            self.assertIsNotNone(answer)
            basis.append(answer)
            stored = np.column_stack([v.values for v in basis])
            np.testing.assert_allclose(guard.gram, stored.T @ stored,
                                       rtol=2e-14, atol=2e-14)
            self.assertLessEqual(np.linalg.cond(stored), 4*(1+1e-12))
            q, _ = np.linalg.qr(stored[:, :-1], mode='reduced')
            self.assertLessEqual(np.linalg.norm(q.T @ stored[:, -1]), .7+1e-12)

    def test_greedy_prediction_matches_independent_projection(self):
        rng = np.random.default_rng(23)
        dense = rng.normal(size=(12, 5))
        dense /= np.linalg.norm(dense, axis=0)
        raw = rng.normal(size=12)
        raw /= np.linalg.norm(raw)
        gram, b = dense.T @ dense, dense.T @ raw
        ids, coeff, enough = choose_subset(gram, b, 5, 30, .3, mandatory=4)
        self.assertEqual(ids[0], 4)
        self.assertTrue(enough)
        residual = raw-dense[:, ids] @ coeff
        np.testing.assert_allclose(dense[:, ids].T @ residual, 0., atol=2e-15)
        q, _ = np.linalg.qr(dense, mode='reduced')
        self.assertLessEqual(np.linalg.norm(q.T @ residual)/np.linalg.norm(residual), .3+1e-14)


if __name__ == '__main__':
    unittest.main(verbosity=2)
