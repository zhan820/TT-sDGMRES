"""Rank-cap behavior, actual deterministic error, and empirical KRP honesty."""
import math
import unittest
from unittest.mock import patch

from .. import backend
from ..rank_capped_rounding import (
    CappedDeterministicRounder, CappedAdaptiveKRPRounder, RandomRoundFailure,
)

core, np, torch = backend.core, backend.np, backend.torch


def tensor(shape=(5, 4, 5), seed=23):
    return core.ttn_from_dense(np.random.default_rng(seed).normal(size=shape), eps=0.)


class RankCappedRounderTests(unittest.TestCase):
    def test_deterministic_rank_two_has_exact_discarded_svd_error(self):
        x = core.ttn_from_dense(np.diag([4., 3., 2., 1.]), eps=0.)
        rounder = CappedDeterministicRounder(core, max_rank=2)
        result = rounder.round(x, 1e-12)
        self.assertEqual(result.ranks, (2,))
        self.assertAlmostEqual(rounder.last_info["absolute_error"], math.sqrt(5.), places=13)
        self.assertAlmostEqual(float(torch.linalg.vector_norm(x.dense()-result.dense())), math.sqrt(5.), places=13)
        self.assertFalse(rounder.last_info["tolerance_met"])
        self.assertTrue(rounder.last_info["rank_cap_hit"])
        self.assertTrue(rounder.last_info["forced_rank_cap_acceptance"])
        self.assertEqual(rounder.stats["forced_rank_cap_acceptances"], 1)
        self.assertEqual(rounder.stats["tolerance_unmet_calls"], 1)

    def test_deterministic_actual_rank_1000_boundary(self):
        # Direct TT representation avoids a preliminary dense-to-TT SVD.
        n = 1001
        values = torch.arange(n, 0, -1, dtype=torch.float64)
        x = core.TTN([torch.eye(n, dtype=torch.float64).reshape(1, n, n),
                      torch.diag(values).reshape(n, n, 1)])
        rounder = CappedDeterministicRounder(core, max_rank=1000)
        result = rounder.round(x, 0.)
        self.assertEqual(result.ranks, (1000,))
        self.assertEqual(rounder.last_info["local_errors"][0]["epsilon_rank"], 1001)
        self.assertAlmostEqual(rounder.last_info["absolute_error"], 1., places=12)
        self.assertAlmostEqual(float(torch.linalg.vector_norm(x.dense()-result.dense())),
                               1., places=12)
        self.assertFalse(rounder.last_info["tolerance_met"])
        self.assertTrue(rounder.last_info["forced_rank_cap_acceptance"])
        self.assertEqual(rounder.stats["max_output_rank"], 1000)
        self.assertEqual(rounder.stats["tolerance_unmet_calls"], 1)

    def test_deterministic_multimode_tail_rss_matches_actual_error(self):
        x = tensor()
        for cap in (2, 3):
            rounder = CappedDeterministicRounder(core, max_rank=cap)
            result = rounder.round(x, 1e-12)
            self.assertLessEqual(max(result.ranks), cap)
            actual = float(torch.linalg.vector_norm(x.dense()-result.dense()))
            self.assertAlmostEqual(rounder.last_info["absolute_error"], actual, delta=1e-12)
            tails = [item["discarded_svd_tail_norm"] for item in rounder.last_info["local_errors"]]
            self.assertAlmostEqual(math.hypot(*tails), actual, delta=1e-12)
            self.assertFalse(rounder.last_info["tolerance_met"])

    def test_no_deterministic_cap_preserves_original_core_values(self):
        x, y = tensor(seed=2), tensor(seed=3)
        for eps in (0., 1e-10, .08):
            rounder = CappedDeterministicRounder(core, max_rank=None)
            result = rounder.round(x, eps)
            expected = core.ttn_round(x, eps)
            for actual_g, expected_g in zip(result.cores, expected.cores):
                self.assertTrue(torch.equal(actual_g, expected_g))
            result = rounder.sum_round([x, y], [1., -.2], eps)
            expected = core.ttn_round(core.ttn_linear_combination([x, y], [1., -.2]), eps)
            for actual_g, expected_g in zip(result.cores, expected.cores):
                self.assertTrue(torch.equal(actual_g, expected_g))
            self.assertFalse(rounder.last_info["forced_rank_cap_acceptance"])

    def test_deterministic_epsilon_can_keep_less_than_cap(self):
        x = core.ttn_from_dense(np.diag([4., .03, .02, .01]), eps=0.)
        rounder = CappedDeterministicRounder(core, max_rank=3)
        result = rounder.round(x, .1)
        self.assertEqual(result.ranks, (1,))
        self.assertTrue(rounder.last_info["tolerance_met"])
        self.assertFalse(rounder.last_info["rank_cap_hit"])

    def test_owned_sum_workspace_does_not_mutate_inputs(self):
        x, y = tensor(seed=11), tensor(seed=12)
        originals = [[g.clone() for g in v.cores] for v in (x, y)]
        rounder = CappedDeterministicRounder(core, max_rank=2)
        result = rounder.sum_round([x, y], [1., -.2], 1e-12)
        for vector, saved in zip((x, y), originals):
            for actual, expected in zip(vector.cores, saved):
                self.assertTrue(torch.equal(actual, expected))
        self.assertLessEqual(max(result.ranks), 2)
        actual_error = float(torch.linalg.vector_norm(x.dense()-.2*y.dense()-result.dense()))
        self.assertAlmostEqual(actual_error, rounder.last_info['absolute_error'], delta=1e-11)

    def test_adaptive_user_caps_return_with_explicit_failed_tolerance(self):
        x = tensor()
        for cap in (2, 3):
            rounder = CappedAdaptiveKRPRounder(core, 121, max_rank=cap,
                                              initial_block=2, increment=2, validation_samples=8)
            result = rounder.round(x, 1e-12)
            self.assertLessEqual(max(result.ranks), cap)
            self.assertTrue(rounder.last_info["rank_cap_hit"])
            self.assertTrue(rounder.last_info["forced_rank_cap_acceptance"])
            self.assertFalse(rounder.last_info["empirical_tolerance_met"])
            self.assertIsNone(rounder.last_info["tolerance_met"])
            self.assertFalse(rounder.last_info["certified_probability_bound"])
            self.assertEqual(rounder.last_info["error_estimate_kind"], "fresh_independent_KRP_empirical")
            self.assertGreater(rounder.last_info["estimated_absolute_error"], 0.)
            self.assertGreater(float(torch.linalg.vector_norm(x.dense()-result.dense())), 1e-6)
            self.assertGreater(rounder.stats["forced_rank_cap_acceptances"], 0)
            self.assertEqual(rounder.stats["tolerance_unmet_calls"], 1)
            self.assertEqual(rounder.stats["failures"], 0)

    def test_adaptive_fused_sum_never_materializes_formal_sum(self):
        x, y = tensor(seed=7), tensor(seed=8)
        rounder = CappedAdaptiveKRPRounder(core, 13, max_rank=2,
                                          initial_block=2, increment=2, validation_samples=8)
        with patch.object(core, "ttn_linear_combination", side_effect=AssertionError("Formal sum forbidden")):
            result = rounder.sum_round([x, y], [1., -.3], 1e-12)
        self.assertLessEqual(max(result.ranks), 2)
        self.assertEqual(rounder.stats["sum_calls"], 1)
        self.assertEqual(rounder.stats["max_summands"], 2)
        self.assertTrue(rounder.last_info["forced_rank_cap_acceptance"])

    def test_adaptive_without_user_cap_preserves_original_rng_path(self):
        x = tensor((3, 4, 2))
        arguments = dict(initial_block=4, increment=2, validation_samples=8)
        original = backend._adaptive.OversampledKRPRounder(core, 58, max_rank=None, **arguments)
        rounder = CappedAdaptiveKRPRounder(core, 58, max_rank=None, **arguments)
        expected, actual = original.round(x, 1e-8), rounder.round(x, 1e-8)
        for a, b in zip(actual.cores, expected.cores):
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(rounder.last_info["empirical_tolerance_met"])
        self.assertEqual(rounder.stats["gaussian_columns"], original.stats["gaussian_columns"])
        self.assertEqual(rounder.stats["reused_extra_initial_columns"], original.stats["reused_extra_initial_columns"])

    def test_failed_validation_at_full_natural_rank_still_raises(self):
        class BrokenValidation(CappedAdaptiveKRPRounder):
            @staticmethod
            def _orthogonal_residual(sample, q):
                return torch.ones_like(sample)
        x = tensor((4, 4))
        for cap in (None, 4, 99):
            rounder = BrokenValidation(core, 17, max_rank=cap,
                                       initial_block=8, validation_samples=8)
            with self.assertRaisesRegex(RandomRoundFailure, "Natural KRP rank exhausted"):
                rounder.round(x, 1e-12)
            self.assertEqual(rounder.last_info["status"], "failed")
            self.assertEqual(rounder.stats["failures"], 1)
            self.assertEqual(rounder.stats["forced_rank_cap_acceptances"], 0)

    def test_zero_and_one_mode_reset_last_info(self):
        x = tensor()
        vector = core.TTN([torch.tensor([1., 2., 3.], dtype=torch.float64).reshape(1, 3, 1)])
        for rounder in (CappedDeterministicRounder(core, 2),
                        CappedAdaptiveKRPRounder(core, 12, max_rank=2, validation_samples=8)):
            rounder.round(x, 1e-12)
            self.assertTrue(rounder.last_info["forced_rank_cap_acceptance"])
            result = rounder.round(core._ttn_zero(x.shape), 1e-12)
            self.assertEqual(float(core.ttn_norm(result)), 0.)
            self.assertFalse(rounder.last_info["forced_rank_cap_acceptance"])
            self.assertFalse(rounder.last_info["rank_cap_hit"])
            self.assertEqual(rounder.last_info["local_errors"], [])
            result = rounder.round(vector, 1e-12)
            self.assertEqual(rounder.last_info["ranks"], [])
            self.assertFalse(rounder.last_info["rank_cap_hit"])
            self.assertTrue(torch.equal(result.cores[0], vector.cores[0]))

    def test_nonfinite_inputs_and_weights_are_not_silently_accepted(self):
        x = tensor((3, 3))
        bad = x.copy()
        bad.cores[0][0, 0, 0] = float("nan")
        for make in (lambda: CappedDeterministicRounder(core, 2),
                     lambda: CappedAdaptiveKRPRounder(core, 13, max_rank=2)):
            for action in (lambda r: r.round(bad, 1e-8),
                           lambda r: r.sum_round([x], [float("inf")], 1e-8),
                           lambda r: r.round(x, float("nan"))):
                rounder = make()
                with self.assertRaises((FloatingPointError, ValueError)):
                    action(rounder)
                self.assertEqual(rounder.last_info["status"], "failed")
                self.assertEqual(rounder.stats["failures"], 1)
                self.assertFalse(rounder.last_info["forced_rank_cap_acceptance"])


if __name__ == "__main__":
    unittest.main()
