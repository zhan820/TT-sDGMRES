"""Small dense-oracle tests; these are not performance experiments."""

import importlib.util
from pathlib import Path
import sys
import unittest

import torch

BACKEND = (Path(__file__).resolve().parents[1] / 'pytorch_version')
sys.path.insert(0, str(BACKEND))
import tt_core as core

spec = importlib.util.spec_from_file_location("random_round_local", Path(__file__).with_name("random_round.py"))
rr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rr)
torch.set_num_threads(2)


def random_tt(shape, rank, seed):
    gen = torch.Generator().manual_seed(seed)
    ranks = [1] + [rank] * (len(shape) - 1) + [1]
    return core.TTN([torch.randn((ranks[k], n, ranks[k + 1]),
                                 generator=gen, dtype=torch.float64) / rank ** 0.5
                     for k, n in enumerate(shape)])


class TestKRPRound(unittest.TestCase):
    def test_single_round_dense_oracle(self):
        for seed in range(3):
            x = random_tt((4, 5, 4, 3), 5, seed)
            rnd = rr.KRPRounder(core, seed + 101, initial_block=3, increment=3)
            y = rnd.round(x, 1e-8)
            error = torch.linalg.vector_norm(x.dense() - y.dense()) / torch.linalg.vector_norm(x.dense())
            self.assertLess(float(error), 1e-8)
            self.assertEqual(rnd.stats["deterministic_rounding_fallbacks"], 0)

    def test_sum_round_dense_oracle(self):
        xs = [random_tt((4, 3, 5, 4), 3, seed) for seed in range(7)]
        weights = [0.2, -0.3, 1.1, -0.8, 0.4, 0.7, -0.5]
        reference = sum(a * x.dense() for a, x in zip(weights, xs))
        rnd = rr.KRPRounder(core, 71, initial_block=3, increment=3)
        y = rnd.sum_round(xs, weights, 1e-8)
        error = torch.linalg.vector_norm(reference - y.dense()) / torch.linalg.vector_norm(reference)
        self.assertLess(float(error), 1e-8)
        self.assertEqual(rnd.stats["max_summands"], 7)

    def test_compressible_sum(self):
        x = random_tt((5, 4, 3, 4), 2, 90)
        xs = [x.copy() for _ in range(10)]
        rnd = rr.KRPRounder(core, 72, initial_block=3, increment=3)
        y = rnd.sum_round(xs, [0.1] * 10, 1e-8)
        error = torch.linalg.vector_norm(x.dense() - y.dense()) / torch.linalg.vector_norm(x.dense())
        self.assertLess(float(error), 1e-8)
        self.assertLessEqual(max(y.ranks), 3)

    def test_zero_and_exact_cancellation(self):
        x = random_tt((3, 4, 5), 3, 100)
        rnd = rr.KRPRounder(core, 1)
        self.assertEqual(float(torch.linalg.vector_norm(rnd.sum_round([x, x], [1, -1], 1e-8).dense())), 0)
        self.assertEqual(float(torch.linalg.vector_norm(rnd.sum_round([x, x.copy()], [1, -1], 1e-8).dense())), 0)
        self.assertEqual(float(torch.linalg.vector_norm(rnd.round(x.scaled(0), 1e-8).dense())), 0)

    def test_near_cancellation_same_input(self):
        x = random_tt((3, 4, 5), 3, 100)
        rnd = rr.KRPRounder(core, 1)
        y = rnd.sum_round([x, x], [1, -(1 - 1e-10)], 1e-8)
        reference = (1 - (1 - 1e-10)) * x.dense()
        error = torch.linalg.vector_norm(reference - y.dense()) / torch.linalg.vector_norm(reference)
        self.assertLess(float(error), 1e-8)

    def test_one_mode(self):
        x = random_tt((7,), 1, 4)
        rnd = rr.KRPRounder(core, 2)
        self.assertTrue(torch.equal(rnd.round(x, 1e-8).dense(), x.dense()))
        self.assertTrue(torch.allclose(rnd.sum_round([x, x], [2, -0.5], 1e-8).dense(), 1.5 * x.dense()))

    def test_cap_is_failure_not_silent_acceptance(self):
        x = random_tt((5, 5, 5), 4, 5)
        rnd = rr.KRPRounder(core, 3, max_rank=1)
        with self.assertRaises(rr.RandomRoundFailure):
            rnd.round(x, 1e-10)
        self.assertEqual(rnd.stats["failures"], 1)

    def test_tolerance_is_not_just_full_rank_copy(self):
        # A much smaller random TT perturbation should be discarded.
        x = random_tt((5, 4, 5, 4), 2, 14)
        noise = random_tt(x.shape, 5, 15)
        rnd = rr.KRPRounder(core, 16, initial_block=2, increment=2)
        y = rnd.sum_round([x, noise], [1.0, 1e-9], 1e-6)
        ref = x.dense() + 1e-9 * noise.dense()
        error = torch.linalg.vector_norm(ref - y.dense()) / torch.linalg.vector_norm(ref)
        self.assertLess(float(error), 1e-6)
        self.assertLess(max(y.ranks), 7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
