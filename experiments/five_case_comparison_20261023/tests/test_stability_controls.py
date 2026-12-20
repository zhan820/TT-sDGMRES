"""Dense small-matrix oracles for monitoring and cache amortization controls."""
from __future__ import annotations

import math
import unittest
from unittest.mock import patch

import numpy as np
import scipy.linalg as la

from ..stability_controls import IncrementalSketchQR, choose_operator_cache


class IncrementalSketchQRTests(unittest.TestCase):
    def test_every_prefix_matches_full_qr_gram_and_reconstruction(self):
        rng = np.random.default_rng(813)
        Z = rng.normal(size=(37, 9))
        monitor = IncrementalSketchQR()
        for k in range(1, Z.shape[1] + 1):
            report = monitor.append(Z[:, k - 1])
            _, batch_T = la.qr(Z[:, :k], mode="economic")
            T, Q = report["triangular"], monitor.Q
            self.assertTrue(report["full_column_rank"])
            self.assertEqual(report["rank"], k)
            self.assertEqual(T.shape, (k, k))
            np.testing.assert_allclose(Q @ T, Z[:, :k], atol=2e-14)
            np.testing.assert_allclose(Q.T @ Q, np.eye(k), atol=2e-14)
            np.testing.assert_allclose(T.T @ T, batch_T.T @ batch_T, atol=5e-13)
            np.testing.assert_allclose(np.tril(T, -1), 0., atol=0.)
            self.assertAlmostEqual(report["condition"], np.linalg.cond(Z[:, :k]), places=12)
        self.assertEqual(monitor.stats["append_calls"], 9)
        self.assertEqual(monitor.stats["condition_evaluations"], 9)
        self.assertEqual(monitor.stats["mgs_inner_products"], 9 * 8)
        self.assertGreaterEqual(monitor.stats["total_seconds"], monitor.stats["svd_seconds"])
        self.assertGreaterEqual(monitor.stats["total_seconds"], monitor.stats["mgs_seconds"])

    def test_whitening_has_same_objective_as_batch_qr(self):
        rng = np.random.default_rng(301)
        Z, W, rhs = rng.normal(size=(30, 7)), rng.normal(size=(25, 7)), rng.normal(size=25)
        monitor = IncrementalSketchQR(rows=30)
        for col in Z.T:
            monitor.append(col)
        _, batch_T = la.qr(Z, mode="economic")
        T = monitor.T
        ours = la.solve_triangular(T.T, W.T, lower=True).T
        batch = la.solve_triangular(batch_T.T, W.T, lower=True).T
        # Q factors can differ by column signs. The transformed physical
        # objective and whitening metric must nevertheless agree.
        np.testing.assert_allclose(ours @ ours.T, batch @ batch.T, rtol=5e-13, atol=5e-14)
        whitened_Z = la.solve_triangular(T.T, Z.T, lower=True).T
        np.testing.assert_allclose(whitened_Z.T @ whitened_Z, np.eye(7), atol=2e-14)
        y_ours = la.solve_triangular(T, la.lstsq(ours, rhs)[0])
        y_batch = la.solve_triangular(batch_T, la.lstsq(batch, rhs)[0])
        y_direct = la.lstsq(W, rhs)[0]
        np.testing.assert_allclose(y_ours, y_batch, rtol=5e-13, atol=5e-14)
        np.testing.assert_allclose(y_ours, y_direct, rtol=5e-13, atol=5e-14)

    def test_nearly_dependent_columns_are_reorthogonalized(self):
        # Second column remains numerically independent, despite condition
        # about 2e10. Two-pass MGS must preserve its small new direction.
        Z = np.zeros((8, 3))
        Z[0, 0] = Z[0, 1] = 1.
        Z[1, 1] = 1e-10
        Z[0, 2], Z[1, 2], Z[2, 2] = .7, .2, 1.
        monitor = IncrementalSketchQR(rows=8)
        for col in Z.T:
            report = monitor.append(col)
        self.assertTrue(report["full_column_rank"])
        self.assertGreater(report["condition"], 1e10)
        self.assertLess(abs(report["condition"] / np.linalg.cond(Z) - 1.), 1e-7)
        np.testing.assert_allclose(monitor.Q.T @ monitor.Q, np.eye(3), atol=1e-14)
        np.testing.assert_allclose(monitor.Q @ monitor.T, Z, atol=2e-15)

    def test_exact_rank_deficiency_never_invents_orthogonal_columns(self):
        rng = np.random.default_rng(511)
        a, b = rng.normal(size=11), rng.normal(size=11)
        Z = np.column_stack((np.zeros(11), a, 2 * a, b, a - 3 * b))
        monitor = IncrementalSketchQR()
        for k, col in enumerate(Z.T, start=1):
            report = monitor.append(col)
            self.assertFalse(report["full_column_rank"])
            self.assertTrue(math.isinf(report["condition"]))
            self.assertEqual(report["triangular"].shape[1], k)
        self.assertEqual(report["rank"], 2)
        self.assertEqual(report["qr_rank"], 2)
        self.assertEqual(monitor.Q.shape, (11, 2))
        self.assertEqual(monitor.T.shape, (2, 5))
        self.assertEqual(monitor.stats["rejected_columns"], 3)
        np.testing.assert_allclose(monitor.Q.T @ monitor.Q, np.eye(2), atol=2e-14)
        np.testing.assert_allclose(monitor.Q @ monitor.T, Z, atol=5e-14)

    def test_explicit_deflation_threshold_records_reconstruction_defect(self):
        Z = np.column_stack(([1., 0., 0., 0.], [1., 1e-10, 0., 0.]))
        monitor = IncrementalSketchQR(rank_tolerance=1e-8)
        monitor.append(Z[:, 0])
        report = monitor.append(Z[:, 1])
        self.assertFalse(report["accepted_new_direction"])
        self.assertEqual(report["qr_rank"], 1)
        self.assertEqual(report["rank"], 1)
        self.assertTrue(math.isinf(report["condition"]))
        self.assertAlmostEqual(report["discarded_residual_norm"], 1e-10, places=20)
        self.assertAlmostEqual(float(la.norm(Z - monitor.Q @ monitor.T)),
                               report["discarded_residual_frobenius"], places=20)

    def test_more_columns_than_rows_produce_rectangular_factor(self):
        Z = np.array([[1., 0., 1., 2.], [0., 1., 1., -1.]])
        monitor = IncrementalSketchQR(2)
        for col in Z.T:
            report = monitor.append(col)
        self.assertEqual(monitor.Q.shape, (2, 2))
        self.assertEqual(monitor.T.shape, (2, 4))
        self.assertEqual(report["rank"], 2)
        self.assertFalse(report["full_column_rank"])
        np.testing.assert_allclose(monitor.Q @ monitor.T, Z, atol=1e-14)

    def test_invalid_column_preserves_previous_factorization(self):
        monitor = IncrementalSketchQR(rows=4)
        monitor.append(np.arange(4.))
        old_Q, old_T, old_calls = monitor.Q.copy(), monitor.T.copy(), monitor.stats["append_calls"]
        for bad in ([1., 2.], [1., 2., np.nan, 4.], np.ones((4, 1)), np.ones(4) + 1j):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                monitor.append(bad)
            np.testing.assert_array_equal(monitor.Q, old_Q)
            np.testing.assert_array_equal(monitor.T, old_T)
            self.assertEqual(monitor.stats["append_calls"], old_calls)
        with self.assertRaises(ValueError):
            monitor.T[0, 0] = 9.

    def test_no_full_qr_is_called_during_append(self):
        monitor = IncrementalSketchQR(9)
        with patch("scipy.linalg.qr", side_effect=AssertionError("Full QR must not be repeated")), \
                patch("numpy.linalg.qr", side_effect=AssertionError("Full QR must not be repeated")):
            for col in np.eye(9)[:, :4].T:
                monitor.append(col)
        self.assertEqual(monitor.stats["accepted_columns"], 4)


def cache_settings(**changes):
    values = dict(preparation_seconds=2., cached_apply_seconds=1., chain_apply_seconds=1.5,
                  expected_uses=5, cache_bytes=128, memory_budget_bytes=256)
    values.update(changes)
    return values


class OperatorCacheDecisionTests(unittest.TestCase):
    def test_strict_amortization_boundary(self):
        equal = choose_operator_cache(**cache_settings(expected_uses=4))
        self.assertEqual(equal["projected_cached_seconds"], equal["projected_chain_seconds"])
        self.assertFalse(equal["use_cache"])
        self.assertEqual(equal["reason"], "setup_not_amortized")
        beneficial = choose_operator_cache(**cache_settings(expected_uses=5))
        self.assertTrue(beneficial["use_cache"])
        self.assertEqual(beneficial["first_profitable_integer_uses"], 5)
        self.assertEqual(beneficial["projected_saving_seconds"], .5)
        self.assertFalse(beneficial["expected_uses_is_guaranteed"])
        self.assertFalse(beneficial["probe_seconds_in_criterion"])

    def test_memory_constraint_cannot_be_overridden_by_speed(self):
        result = choose_operator_cache(**cache_settings(cache_bytes=257, expected_uses=100))
        self.assertTrue(result["time_criterion_met"])
        self.assertFalse(result["memory_allowed"])
        self.assertFalse(result["use_cache"])
        self.assertEqual(result["reason"], "memory_budget_exceeded")
        result = choose_operator_cache(**cache_settings(cache_bytes=256))
        self.assertTrue(result["use_cache"])

    def test_crossover_report_agrees_with_strict_float_totals(self):
        result = choose_operator_cache(**cache_settings(
            preparation_seconds=.3, cached_apply_seconds=.1,
            chain_apply_seconds=.2, expected_uses=3))
        self.assertFalse(result["use_cache"])
        self.assertEqual(result["first_profitable_integer_uses"], 4)

    def test_actual_measurement_sequences_use_medians(self):
        result = choose_operator_cache(**cache_settings(
            cached_apply_seconds=[.9, 1., 10.], chain_apply_seconds=[1.4, 1.5, 30.]))
        self.assertTrue(result["use_cache"])
        self.assertEqual(result["cached_apply_seconds"], 1.)
        self.assertEqual(result["chain_apply_seconds"], 1.5)
        self.assertEqual(result["cached_apply_samples"], [.9, 1., 10.])
        self.assertEqual(result["sample_aggregation"], "median")

    def test_zero_uses_and_nonfaster_cache_are_rejected(self):
        for changes, reason in ((dict(expected_uses=0), "no_expected_uses"),
                                (dict(cached_apply_seconds=1.5), "cached_apply_not_faster"),
                                (dict(cached_apply_seconds=2.), "cached_apply_not_faster")):
            with self.subTest(changes=changes):
                result = choose_operator_cache(**cache_settings(**changes))
                self.assertFalse(result["use_cache"])
                self.assertEqual(result["reason"], reason)
        free_setup = choose_operator_cache(**cache_settings(preparation_seconds=0., expected_uses=1))
        self.assertTrue(free_setup["use_cache"])
        self.assertEqual(free_setup["first_profitable_integer_uses"], 1)

    def test_invalid_costs_are_not_silently_estimated(self):
        for changes in (dict(preparation_seconds=-1), dict(cached_apply_seconds=[]),
                        dict(chain_apply_seconds=[1., float("nan")]), dict(expected_uses=-1),
                        dict(expected_uses=2.5), dict(cache_bytes=True),
                        dict(memory_budget_bytes=-1), dict(cached_apply_seconds=float("inf"))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                choose_operator_cache(**cache_settings(**changes))


if __name__ == "__main__":
    unittest.main()
