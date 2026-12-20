"""Small dense references for the independent SRC kernel; no solver changes."""
from pathlib import Path
import sys
import unittest

BACKEND = (Path(__file__).resolve().parents[1] / 'pytorch_version')
sys.path.insert(0, str(BACKEND))
import runtime_setup  # noqa: F401
import torch
import tt_core as core

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src_round import SRCFailure, SRCRounder

torch.set_num_threads(1)


def dense_tt(x):
    z = x.cores[0][0]
    for g in x.cores[1:]:
        z = torch.tensordot(z, g, dims=([-1], [0]))
    return z.squeeze(-1)


def dense_mpo(hs):
    z = hs[0][0]
    for h in hs[1:]:
        z = torch.tensordot(z, h, dims=([-1], [0]))
    z = z.squeeze(-1)
    order = len(hs)
    z = z.permute(*range(0, 2 * order, 2), *range(1, 2 * order, 2))
    return z.reshape(-1, int(torch.tensor([h.shape[2] for h in hs]).prod()))


def random_tt(shape, rank=2, seed=1):
    gen = torch.Generator().manual_seed(seed)
    ranks = [1] + [rank] * (len(shape) - 1) + [1]
    return core.TTN([torch.randn((ranks[j], n, ranks[j + 1]),
                                dtype=torch.float64, generator=gen)
                     for j, n in enumerate(shape)])


def random_mpo(out_shape, in_shape, rank=2, seed=2):
    gen = torch.Generator().manual_seed(seed)
    ranks = [1] + [rank] * (len(out_shape) - 1) + [1]
    return tuple(torch.randn((ranks[j], no, ni, ranks[j + 1]),
                             dtype=torch.float64, generator=gen)
                 for j, (no, ni) in enumerate(zip(out_shape, in_shape)))


class SRCTests(unittest.TestCase):
    def assertRightCanonical(self, x):
        for g in x.cores[1:]:
            z = g.reshape(g.shape[0], -1)
            self.assertLess(float(torch.linalg.matrix_norm(z @ z.T - torch.eye(
                z.shape[0], dtype=torch.float64))), 2e-11)

    def assertRelative(self, x, expected, tolerance=2e-10):
        err = float(torch.linalg.vector_norm(dense_tt(x) - expected))
        nrm = float(torch.linalg.vector_norm(expected))
        self.assertLess(err / max(nrm, 1e-300), tolerance)
        self.assertRightCanonical(x)

    def test_rectangular_product_and_input_immutability(self):
        x = random_tt((2, 3, 2))
        hs = random_mpo((3, 2, 4), x.shape)
        before = [g.clone() for g in (*x.cores, *hs)]
        rr = SRCRounder(core, 11, initial_block=2, increment=2, validation_samples=24)
        answer = rr.sum_products([(hs, x, 1.)], 1e-10)
        ref = (dense_mpo(hs) @ dense_tt(x).reshape(-1)).reshape(3, 2, 4)
        self.assertRelative(answer, ref)
        for old, new in zip(before, (*x.cores, *hs)):
            self.assertTrue(torch.equal(old, new))
        self.assertFalse(rr.stats['assembled_product_cores'])

    def test_joint_weighted_product_and_identity_terms(self):
        x, y, z = [random_tt((3, 3, 3, 3), seed=s) for s in (31, 32, 33)]
        hs = random_mpo(x.shape, x.shape, seed=34)
        rr = SRCRounder(core, 35, initial_block=2, increment=2, validation_samples=24)
        answer = rr.sum_products([(hs, x, .7), (None, y, -.4), (None, z, 1.2)], 1e-10)
        ref = (.7 * (dense_mpo(hs) @ dense_tt(x).reshape(-1)).reshape(x.shape)
               - .4 * dense_tt(y) + 1.2 * dense_tt(z))
        self.assertRelative(answer, ref)
        self.assertGreater(rr.stats['basis_expansions'], 0)

    def test_exact_low_rank_and_seed_reproducibility(self):
        x = random_tt((4, 4, 4, 4), rank=2, seed=43)
        a = SRCRounder(core, 44).sum_products([(None, x, 1.)], 1e-10)
        b = SRCRounder(core, 44).sum_products([(None, x, 1.)], 1e-10)
        self.assertRelative(a, dense_tt(x))
        self.assertLessEqual(max(a.ranks), 2)
        for ga, gb in zip(a.cores, b.cores):
            self.assertTrue(torch.equal(ga, gb))

    def test_genuine_approximation_respects_dense_norm(self):
        full = torch.zeros((4, 4, 4), dtype=torch.float64)
        for i, value in enumerate((1., .1, 1e-6, 1e-8)):
            full[i, i, i] = value
        x = core.ttn_from_dense(full, eps=1e-15)
        rr = SRCRounder(core, 51, max_rank=2, validation_samples=32)
        answer = rr.sum_products([(None, x, 1.)], 1e-4)
        self.assertRelative(answer, full, 1e-4)
        self.assertGreater(float(torch.linalg.vector_norm(dense_tt(answer) - full)), 1e-8)
        self.assertLessEqual(max(answer.ranks), 2)

    def test_whole_sum_norm_under_strong_cancellation(self):
        x = random_tt((3, 3, 3), seed=61)
        target = dense_tt(random_tt((3, 3, 3), seed=62))
        y = core.ttn_from_dense(dense_tt(x) - 1e-4 * target, eps=1e-15)
        rr = SRCRounder(core, 63, validation_samples=32)
        answer = rr.sum_products([(None, x, 1.), (None, y, -1.)], 1e-8)
        self.assertRelative(answer, dense_tt(x) - dense_tt(y), 2e-8)
        self.assertLess(rr.last_info['input_norm_estimate'], .01 * float(
            torch.linalg.vector_norm(dense_tt(x))))

    def test_exact_zero_is_right_canonical(self):
        x = random_tt((3, 4, 2), seed=71)
        rr = SRCRounder(core, 72)
        answer = rr.sum_products([(None, x, 1.), (None, x, -1.)], 1e-10)
        self.assertEqual(float(torch.linalg.vector_norm(dense_tt(answer))), 0.)
        self.assertRightCanonical(answer)

    def test_one_site_mixed_rectangular_products(self):
        x, y = random_tt((3,), seed=81), random_tt((2,), seed=82)
        hs = random_mpo((2,), (3,), seed=83)
        rr = SRCRounder(core, 84)
        answer = rr.sum_products([(hs, x, 2.), (None, y, -1.)], 1e-10)
        self.assertRelative(answer, 2. * (dense_mpo(hs) @ dense_tt(x)) - dense_tt(y))

    def test_rank_cap_failure_is_explicit(self):
        x = random_tt((4, 4, 4), rank=3, seed=91)
        rr = SRCRounder(core, 92, max_rank=1, validation_samples=32)
        with self.assertRaises(SRCFailure):
            rr.sum_products([(None, x, 1.)], 1e-10)
        self.assertEqual(rr.stats['failures'], 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
