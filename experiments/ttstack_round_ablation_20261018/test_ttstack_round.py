"""Small, explicit correctness checks for the internal TTStack rounder.

Dense physical tensors occur only in these tiny test oracles.  The rounder
itself operates exclusively on TT cores.  This suite does not time kernels or
claim a certified failure probability for empirical residual estimation.

Run after any active timing experiment has finished::

    python experiments/ttstack_round_ablation_20261018/test_ttstack_round.py -v
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "sketch_comparison_20261018"))

from problem_solver import core  # noqa: E402
from ttstack_round import TTStackRounder, RandomRoundFailure, _base  # noqa: E402
import torch  # noqa: E402


def random_tt(shapes, seed):
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return core.TTN([torch.randn(shape, dtype=torch.float64,
                                 generator=generator) for shape in shapes])


def compressible_cp(seed=441):
    """Eight orthogonal CP terms, with only three appreciable coefficients."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    n, rank, order = 8, 8, 4
    factors = [torch.linalg.qr(torch.randn(n, rank, generator=generator,
                                           dtype=torch.float64))[0]
               for _ in range(order)]
    weights = torch.tensor([1.0, 0.2, 0.04, 1e-7, 8e-8, 6e-8, 4e-8, 2e-8],
                           dtype=torch.float64)
    cores = [(factors[0] * weights).reshape(1, n, rank)]
    diagonal = torch.arange(rank)
    for factor in factors[1:-1]:
        g = torch.zeros(rank, n, rank, dtype=torch.float64)
        g[diagonal, :, diagonal] = factor.T
        cores.append(g)
    cores.append(factors[-1].T.reshape(rank, n, 1))
    return core.TTN(cores)


def relative_dense_error(actual, expected):
    return float(torch.linalg.vector_norm(actual - expected)
                 / torch.linalg.vector_norm(expected))


class TTStackRoundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.tiny = random_tt([(1, 3, 2), (2, 4, 3), (3, 2, 1)], 42)

    def test_dense_suffix_oracle_all_cuts_and_partial_blocks(self):
        """Check every stored suffix against its explicit random TT matrix."""
        x = self.tiny
        for rank in (1, 4, 8):
            with self.subTest(block_rank=rank):
                sampler = TTStackRounder(core, 91, block_rank=rank)
                factors = sampler._factors(x.shape, 0, 7)
                tails = sampler._tails([x], factors, 0, 7)[0]
                for cut in range(x.d):
                    physical = x.cores[cut]
                    for g in x.cores[cut + 1:]:
                        physical = torch.tensordot(physical, g, dims=([-1], [0]))
                    matrix = physical.reshape(x.cores[cut].shape[0], -1)
                    blocks = []
                    for p in range(factors.blocks):
                        random = factors.cores[cut][p]
                        for k in range(cut + 1, x.d):
                            random = torch.tensordot(
                                random, factors.cores[k][p], dims=([-1], [0]))
                        blocks.append(random.reshape(rank, -1))
                    omega = torch.cat(blocks, dim=0).T[:, :7] * math.sqrt(rank)
                    torch.testing.assert_close(tails[cut], matrix @ omega,
                                               atol=1e-11, rtol=1e-12)

    def test_rank_one_sample_equals_krp_with_same_seed(self):
        a = _base.KRPRounder(core, 11)
        b = TTStackRounder(core, 11, block_rank=1)
        fa = a._factors(self.tiny.shape, 1, 7)
        fb = b._factors(self.tiny.shape, 1, 7)
        ta = a._tails([self.tiny], fa, 1, 7)[0]
        tb = b._tails([self.tiny], fb, 1, 7)[0]
        for cut in ta:
            torch.testing.assert_close(ta[cut], tb[cut], atol=1e-13, rtol=1e-13)

    def test_rank_one_end_to_end_equals_old_adaptive_rounder(self):
        x = random_tt([(1, 5, 5), (5, 6, 12), (12, 7, 5), (5, 5, 1)], 818)
        for weighted_sum in (False, True):
            with self.subTest(weighted_sum=weighted_sum):
                options = dict(initial_block=2, increment=2, validation_samples=4)
                a = _base.KRPRounder(core, 111, **options)
                b = TTStackRounder(core, 111, block_rank=1, **options)
                if weighted_sum:
                    terms = [x, x.scaled(0.1)]
                    ya = a.sum_round(terms, [1.0, -2.0], 1e-8)
                    yb = b.sum_round(terms, [1.0, -2.0], 1e-8)
                else:
                    ya, yb = a.round(x, 1e-8), b.round(x, 1e-8)
                torch.testing.assert_close(ya.dense(), yb.dense(),
                                           atol=1e-10, rtol=1e-10)
                self.assertEqual(ya.ranks, yb.ranks)
                self.assertEqual(a.stats["basis_expansions"],
                                 b.stats["basis_expansions"])
                self.assertGreater(b.stats["basis_expansions"], 0)
                self.assertEqual(a.stats["validation_tests"],
                                 b.stats["validation_tests"])

    def test_compressible_round_and_weighted_sum_actual_error(self):
        x = compressible_cp()
        eps = 1e-3
        expected = x.dense()
        self.assertEqual(max(x.ranks), 8)
        for rank in (1, 4, 8):
            with self.subTest(block_rank=rank):
                sampler = TTStackRounder(
                    core, 314, initial_block=2, increment=2,
                    validation_samples=8, safety_factor=0.25, block_rank=rank)
                y = sampler.round(x, eps)
                self.assertLessEqual(relative_dense_error(y.dense(), expected), eps)
                self.assertLess(max(y.ranks), max(x.ranks))
                # Distinct cores bypass exact-repeat merging and exercise true
                # per-summand contraction, without forming a formal TT sum.
                z = sampler.sum_round([x, x.scaled(0.2)], [1.0, -2.0], eps)
                self.assertLessEqual(relative_dense_error(z.dense(), 0.6 * expected), eps)
                self.assertLess(max(z.ranks), max(x.ranks))
                self.assertEqual(sampler.stats["deterministic_rounding_fallbacks"], 0)

    def test_insufficient_rank_cap_is_an_explicit_failure(self):
        x = random_tt([(1, 5, 5), (5, 6, 12), (12, 7, 5), (5, 5, 1)], 18)
        for rank in (4, 8):
            with self.subTest(block_rank=rank):
                sampler = TTStackRounder(core, 8, block_rank=rank, max_rank=1)
                with self.assertRaisesRegex(RandomRoundFailure, "rank cap"):
                    sampler.round(x, 1e-10)
                self.assertEqual(sampler.stats["failures"], 1)
                self.assertEqual(sampler.stats["deterministic_rounding_fallbacks"], 0)

    def test_expected_squared_norm_normalization(self):
        """Finite Monte Carlo check; the assertion accounts for its SE."""
        x = self.tiny
        exact = float(torch.sum(x.dense() ** 2))
        estimates = {}
        for rank in (1, 4, 8):
            with self.subTest(block_rank=rank):
                sampler = TTStackRounder(core, 12345, block_rank=rank)
                values = []
                for _ in range(512):
                    factors = sampler._factors(x.shape, 1, 16)
                    tail = sampler._tails([x], factors, 1, 16)[0][1]
                    sample = x.cores[0].reshape(3, 2) @ tail
                    values.append(float(torch.sum(sample * sample)) / 16 / exact)
                values = torch.tensor(values, dtype=torch.float64)
                mean = float(values.mean())
                se = float(values.std(unbiased=True)) / math.sqrt(values.numel())
                estimates[rank] = {"mean": mean, "standard_error": se}
                self.assertLess(abs(mean - 1.0), 6.0 * se)
        print("\nSquared-norm Monte Carlo check (512 draws):", estimates)

    def test_private_generator_leaves_global_rng_unchanged(self):
        x = compressible_cp()
        torch.manual_seed(887)
        before = torch.get_rng_state().clone()
        sampler = TTStackRounder(core, 1001, block_rank=4)
        sampler.round(x, 1e-3)
        sampler.sum_round([x, x.scaled(0.2)], [1.0, -2.0], 1e-3)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
