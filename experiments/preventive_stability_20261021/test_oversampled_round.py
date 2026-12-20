"""Small algebra/implementation tests; this is not a solver benchmark.

The adverse factor test deliberately supplies a nearly dependent deterministic
sample. It demonstrates the numerical mechanism, not its frequency for a
Gaussian draw and not the cause of any particular historical failure.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "sketch_comparison_20261018"))
# Windows MKL initialization must precede the torch import in either rounder.
import problem_solver as common
from oversampled_round import OversampledKRPRounder, RandomRoundFailure, _BASE

torch = common.torch
torch.set_num_threads(1)


def matrix_tt(rows, columns, rank, seed=921):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    left = torch.randn((rows, rank), dtype=torch.float64, generator=generator)
    left = torch.linalg.qr(left, mode="reduced").Q
    if columns == rank:
        right = torch.eye(rank, dtype=torch.float64)
    else:
        right = torch.randn((rank, columns), dtype=torch.float64, generator=generator)
    return common.core.TTN([left.reshape(1, rows, rank), right.reshape(rank, columns, 1)])


def original(seed=52):
    return _BASE.KRPRounder(common.core, seed, initial_block=8, increment=8,
                           validation_samples=16, safety_factor=0.5)


def experimental(seed=52, enabled=True):
    return OversampledKRPRounder(common.core, seed, initial_block=8, increment=8,
                                 validation_samples=16, safety_factor=0.5,
                                 oversample_small_cap=enabled)


class FactorRecorder:
    def _factors(self, *args, **kwargs):
        factors = super()._factors(*args, **kwargs)
        self.factor_log.append({k: value.clone() for k, value in factors.items()})
        return factors


class RecordedOriginal(FactorRecorder, _BASE.KRPRounder):
    pass


class RecordedExperimental(FactorRecorder, OversampledKRPRounder):
    pass


class AdverseInitialFactor:
    def _factors(self, *args, **kwargs):
        factors = super()._factors(*args, **kwargs)
        if not self.initial_replaced:
            self.initial_replaced = True
            first = torch.eye(8, dtype=torch.float64)
            first[:, 7] = first[:, 0]
            first[7, 7] = 1e-8
            factors[1] = torch.cat([first, torch.eye(8, dtype=torch.float64)], dim=1)
        return factors


class AdverseOriginal(AdverseInitialFactor, _BASE.KRPRounder):
    pass


class AdverseExperimental(AdverseInitialFactor, OversampledKRPRounder):
    pass


class TestOversampledRound(unittest.TestCase):
    def assert_same_cores(self, first, second):
        self.assertEqual(len(first.cores), len(second.cores))
        for a, b in zip(first.cores, second.cores):
            self.assertTrue(torch.equal(a, b))

    def test_disabled_path_is_bitwise_original(self):
        value = matrix_tt(20, 8, 8)
        first, second = original(), experimental(enabled=False)
        self.assert_same_cores(first.round(value, 1e-11), second.round(value, 1e-11))
        self.assertTrue(torch.equal(first.generator.get_state(), second.generator.get_state()))
        self.assertEqual(second.stats["oversampled_cap_initializations"], 0)

    def test_large_cap_path_is_bitwise_original(self):
        value = matrix_tt(20, 20, 12)
        first, second = original(), experimental()
        self.assert_same_cores(first.round(value, 1e-11), second.round(value, 1e-11))
        self.assertTrue(torch.equal(first.generator.get_state(), second.generator.get_state()))
        self.assertEqual(second.stats["oversampled_cap_initializations"], 0)

    def test_reuses_existing_factors_and_keeps_fresh_validation(self):
        value = matrix_tt(20, 8, 8)
        first = RecordedOriginal(common.core, 52)
        second = RecordedExperimental(common.core, 52)
        first.factor_log, second.factor_log = [], []
        a, b = first.round(value, 1e-11), second.round(value, 1e-11)
        self.assertEqual(len(first.factor_log), 2)
        self.assertEqual(len(first.factor_log), len(second.factor_log))
        for old, new in zip(first.factor_log, second.factor_log):
            for index in old:
                self.assertTrue(torch.equal(old[index], new[index]))
        self.assertFalse(torch.equal(second.factor_log[0][1], second.factor_log[1][1]))
        self.assertEqual(first.stats["gaussian_columns"], second.stats["gaussian_columns"])
        self.assertEqual(second.stats["oversampled_cap_initializations"], 1)
        self.assertEqual(second.stats["reused_extra_initial_columns"], 8)
        self.assertEqual(first.last_info["local_threshold"], second.last_info["local_threshold"])
        self.assertEqual(first.last_info["input_norm_estimate"], second.last_info["input_norm_estimate"])
        error = float(torch.linalg.vector_norm(b.dense() - value.dense()))
        self.assertLess(error, 1e-12)
        self.assertEqual(a.ranks, b.ranks)

    def test_adverse_square_sample_can_be_resolved_without_threshold_change(self):
        value = matrix_tt(20, 8, 8)
        first = AdverseOriginal(common.core, 52)
        second = AdverseExperimental(common.core, 52)
        first.initial_replaced, second.initial_replaced = False, False
        with self.assertRaisesRegex(RandomRoundFailure, "KRP rank cap"):
            first.round(value, 1e-11)
        result = second.round(value, 1e-11)
        self.assertEqual(result.ranks, (8,))
        self.assertLess(float(torch.linalg.vector_norm(result.dense() - value.dense())), 1e-12)
        self.assertEqual(first.safety_factor, second.safety_factor)
        self.assertEqual(second.stats["failures"], 0)
        self.assertEqual(second.stats["deterministic_rounding_fallbacks"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
