"""Small FP64 CPU checks. Run directly with python -B test_fast_round.py."""
from types import SimpleNamespace
import unittest

import torch

from fast_round import KRPRounder, RandomRoundFailure


class TTN:
    """Minimal independent TT storage and dense reference contraction."""

    def __init__(self, cores):
        self.cores = list(cores)
        self.d = len(self.cores)
        self.shape = tuple(g.shape[1] for g in self.cores)
        self.ranks = tuple(g.shape[2] for g in self.cores[:-1])
        self.device, self.dtype = self.cores[0].device, self.cores[0].dtype

    def dense(self):
        v = self.cores[0]
        for g in self.cores[1:]:
            v = torch.tensordot(v, g, dims=([-1], [0]))
        return v.reshape(self.shape)


def tensor(shape, ranks, seed):
    rng = torch.Generator().manual_seed(seed)
    r = (1, *ranks, 1)
    return TTN([torch.randn(r[k], n, r[k+1], generator=rng, dtype=torch.float64)
                for k, n in enumerate(shape)])


def make_rounder(**kw):
    return KRPRounder(SimpleNamespace(TTN=TTN), seed=61, **kw)


class FastRoundTests(unittest.TestCase):
    eps = 1.e-8

    def check_result(self, result, reference):
        self.assertEqual(result.shape, tuple(reference.shape))
        norm = torch.linalg.vector_norm
        self.assertLessEqual(norm(result.dense()-reference), self.eps*norm(reference))
        for g in result.cores[:-1]:
            q = g.reshape(-1, g.shape[-1])
            torch.testing.assert_close(q.T @ q, torch.eye(q.shape[1], dtype=q.dtype),
                                       rtol=0, atol=5.e-12)

    def test_weighted_sum_and_seed(self):
        xs = [tensor((3, 5, 4, 2), ranks, i) for i, ranks in
              enumerate([(2, 3, 2), (1, 2, 2), (2, 4, 1)])]
        weights = [1., -0.75, 0.2]
        ref = sum(a*x.dense() for a, x in zip(weights, xs))
        y, z = [make_rounder().sum_round(xs, weights, self.eps) for _ in range(2)]
        self.check_result(y, ref)
        self.assertEqual(y.ranks, z.ranks)
        for g, h in zip(y.cores, z.cores):
            torch.testing.assert_close(g, h, rtol=0, atol=0)

    def test_exact_and_partial_cancellation(self):
        rr = make_rounder()
        x = tensor((6, 4, 3), (3, 2), 1)
        y = tensor(x.shape, (2, 3), 2)
        zero = rr.sum_round([x, x], [1., -1.], self.eps)
        self.assertEqual(torch.count_nonzero(zero.dense()).item(), 0)
        answer = rr.sum_round([x, y, x], [1., 1.e-5, -1.], self.eps)
        self.check_result(answer, 1.e-5*y.dense())

    def test_compressible_sum_with_many_terms(self):
        # A long reconstruction with a negligible tail and mixed input ranks.
        xs = [tensor((3,)*5, (1, 1+i%3, 2, 1), i+12) for i in range(40)]
        weights = [1., -0.3] + [1.e-13]*38
        ref = sum(a*x.dense() for a, x in zip(weights, xs))
        self.check_result(make_rounder().sum_round(xs, weights, self.eps), ref)

    def test_changing_ranks_and_modes(self):
        rr = make_rounder()
        low = tensor((8,)*4, (1, 1, 1), 4)
        high = tensor(low.shape, (8, 48, 8), 5)
        for x in [low, high, low, tensor((3, 1, 7), (3, 3), 6)]:
            y = rr.round(x, self.eps)
            self.check_result(y, x.dense())
            self.assertEqual(tuple(rr.last_info["ranks"]), y.ranks)
            if x is high:
                self.assertGreaterEqual(y.ranks[1], 48)
        self.assertEqual(rr.stats["failures"], 0)

    def test_rank_cap_rejects_inaccurate_result(self):
        rr = make_rounder(max_rank=1)
        with self.assertRaises(RandomRoundFailure):
            rr.round(tensor((4, 5, 3), (3, 2), 7), self.eps)
        self.assertEqual(rr.stats["failures"], 1)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
