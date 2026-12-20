"""Small CPU checks. Run with python -m unittest discover -s tests -v."""

import unittest

import numpy as np
import torch

from tt_sdgmres import tt_sdgmres
from tt_sdgmres.example import neumann
from tt_sdgmres._round import Rounder
from tt_sdgmres._sketch import make_sketch
from tt_sdgmres._tt import power_action

F64 = torch.float64


def dense(x):
    # This helper is confined to the tiny reference problems.
    v = x[0].reshape(-1, x[0].shape[-1])
    for core in x[1:]:
        v = (v @ core.flatten(1)).reshape(-1, core.shape[-1])
    return v.flatten()


def laplacian():
    eye = torch.eye(3, dtype=F64)
    d = eye[1:] - eye[:-1]
    L = d.T @ d
    return (torch.kron(L, torch.kron(eye, eye)) +
            torch.kron(eye, torch.kron(L, eye)) +
            torch.kron(eye, torch.kron(eye, L)))


class SolverTests(unittest.TestCase):
    def test_numpy_default_call(self):
        A = np.diag([2., 3., 0.])
        b = np.array([2., 6., 1.])
        x, info = tt_sdgmres(A, b, tol=1e-8)
        self.assertIsInstance(x, np.ndarray)
        np.testing.assert_allclose(x, [1., 2., 0.], atol=1e-12)
        self.assertTrue(info["converged"])
        self.assertLess(info["residual"], 1e-12)

    def test_extreme_rhs_scales(self):
        for scale in (1e-180, 1e180):
            x, info = tt_sdgmres(np.diag([1., 0.]), np.array([scale, 2 * scale]))
            self.assertTrue(info["converged"])
            self.assertEqual(info["iterations"], 1)
            self.assertAlmostEqual(x[0] / scale, 1.0)

    def test_oblique_drazin_solution(self):
        # A^D = A/4. Least-squares pseudoinversion gives a different x.
        A = torch.tensor([[2., 1.], [0., 0.]])
        b = torch.tensor([1., 2.])
        x, info = tt_sdgmres(A, b)
        self.assertTrue(info["converged"])
        torch.testing.assert_close(x, torch.tensor([1., 0.], dtype=F64))

    def test_index_two_with_nilpotent_rhs_component(self):
        A = torch.tensor([[2., 0., 0.], [0., 0., 1.], [0., 0., 0.]])
        x, info = tt_sdgmres(A, torch.tensor([2., 3., 5.]), index=2)
        torch.testing.assert_close(x, torch.tensor([1., 0., 0.], dtype=F64))
        self.assertTrue(info["converged"])

    def test_nonsingular(self):
        x, info = tt_sdgmres(np.diag([2, 3]), np.array([4, 6]), index=0)
        self.assertTrue(info["converged"])
        np.testing.assert_allclose(x, [2., 2.], atol=1e-12)

    def test_zero_transformed_rhs(self):
        for b in (np.zeros(3), np.array([0, 0, 1])):
            x, info = tt_sdgmres(np.diag([2, 3, 0]), b)
            np.testing.assert_array_equal(x, np.zeros(3))
            self.assertEqual(info["iterations"], 0)
            self.assertEqual(info["residual"], 0)
            self.assertTrue(info["converged"])

    def test_neumann_both_sketches(self):
        A, b = neumann()
        L, f = laplacian(), dense(b)
        expected = torch.linalg.pinv(L, hermitian=True) @ f
        for kind in ("btts", "krp"):
            with self.subTest(sketch=kind):
                x, info = tt_sdgmres(A, b, sketch=kind, rows=64, check_every=1, maxiter=25)
                self.assertTrue(info["converged"])
                self.assertEqual(len(x), 3)
                torch.testing.assert_close(dense(x), expected, rtol=1e-7, atol=1e-9)
                actual = torch.linalg.vector_norm(L @ (f - L @ dense(x))) / torch.linalg.vector_norm(L @ f)
                self.assertAlmostEqual(info["residual"], float(actual), delta=1e-12)
                self.assertEqual(info["history"][0]["step"], 0)
                self.assertEqual(len(info["history"]), info["iterations"] + 1)
                self.assertGreater(info["basis_rounding"]["predicted_splits"], 0)

    def test_numpy_cores(self):
        A, b = neumann()
        op = tuple(c.numpy() for c in A)
        rhs = tuple(c.numpy() for c in b)
        x, info = tt_sdgmres(op, rhs)
        self.assertTrue(info["converged"])
        self.assertTrue(all(isinstance(c, np.ndarray) for c in x))

    def test_unconverged_return_is_checked(self):
        A, b = neumann()
        x, info = tt_sdgmres(A, b, maxiter=2, rank_cap=1)
        self.assertEqual(info["status"], "iteration_limit")
        self.assertFalse(info["converged"])
        self.assertEqual(info["iterations"], 2)
        self.assertGreater(info["solution_rounding"]["forced_splits"], 0)
        self.assertEqual(max(t.shape[-1] for t in x), 1)
        L, f = laplacian(), dense(b)
        rho = torch.linalg.vector_norm(L @ (f - L @ dense(x))) / torch.linalg.vector_norm(L @ f)
        self.assertAlmostEqual(info["residual"], float(rho), delta=1e-12)

    def test_sketch_alone_cannot_declare_success(self):
        x, info = tt_sdgmres(np.diag([1., 2., 0.]), np.ones(3), rows=1, maxiter=1)
        self.assertLess(info["sketch_residual"], 1e-8)
        self.assertGreater(info["residual"], 1e-8)
        self.assertFalse(info["converged"])

    def test_rng_isolation_and_subsampling(self):
        A, b = neumann()
        state = torch.random.get_rng_state()
        options = dict(select=2, candidate_size=3, maxiter=6, seed=17)
        x, info = tt_sdgmres(A, b, **options)
        y, other = tt_sdgmres(A, b, **options)
        self.assertEqual(info["selected"], other["selected"])
        self.assertTrue(all(len(ids) <= 2 for ids in info["selected"]))
        torch.testing.assert_close(dense(x), dense(y))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state))

    def test_input_validation(self):
        A, b = neumann()
        for opts in (dict(index=-1), dict(rank_cap=0), dict(rows=21, block_rank=8),
                     dict(tol=0), dict(check_every=0), dict(candidate_size=1),
                     dict(sketch="invalid"), dict(maxiter=0)):
            with self.subTest(options=opts), self.assertRaises(ValueError):
                tt_sdgmres(A, b, **opts)
        with self.assertRaises(ValueError):
            tt_sdgmres(A[:-1], b)
        with self.assertRaises(ValueError):
            tt_sdgmres(np.eye(2), np.ones(3))
        with self.assertRaises(TypeError):
            tt_sdgmres(np.eye(2, dtype=complex), np.ones(2))

    def test_direct_sketch_contractions(self):
        A, b = neumann()
        for kind in ("btts", "krp"):
            S = make_sketch((3, 3, 3), kind, 64, 8, 13, "cpu")
            for power in (1, 2, 3):
                torch.testing.assert_close(S.apply_chain((A,) * power, b),
                                           S(power_action(A, b, power)),
                                           rtol=1e-12, atol=1e-12)

    def test_exact_cancellation(self):
        _, b = neumann()
        copy = tuple(g.clone() for g in b)
        z = Rounder(8, 4).sum_round([b, copy], [1., -1.], 1e-8)
        self.assertEqual(float(dense(z).abs().max()), 0.)

    def test_history_reuses_the_previous_rank(self):
        eye = torch.eye(40, dtype=F64)
        v = (eye.unsqueeze(0), eye.unsqueeze(-1))
        rr = Rounder(40, 3)
        x = rr.sum_round([v], [1.], 1e-8)
        first = rr.stats["basis_expansions"]
        y = rr.sum_round([v], [1.], 1e-8)
        self.assertGreater(first, 0)
        self.assertEqual(rr.stats["basis_expansions"], first)
        for z in (x, y):
            torch.testing.assert_close(dense(z), eye.flatten(), rtol=1e-10, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
