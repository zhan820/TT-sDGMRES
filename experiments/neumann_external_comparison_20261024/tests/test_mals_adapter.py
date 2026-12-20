"""Small independent dense checks; production adapters never form these arrays."""
import unittest
from unittest.mock import patch

from experiments.five_case_comparison_20261023.backend import core
import numpy as np
from experiments.five_case_comparison_20261023.cases import neumann
from experiments.neumann_external_comparison_20261024 import mals_adapter


def dense_vector(x):
    y = x.cores[0].detach().cpu().numpy()[0]
    for g in x.cores[1:]:
        y = np.tensordot(y, g.detach().cpu().numpy(), axes=(-1, 0))
    return y[..., 0].reshape(-1)


def independent_neumann(n, d):
    local = np.diag([1.] + [2.] * (n - 2) + [1.])
    local -= np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)
    out = np.zeros((n**d, n**d))
    for axis in range(d):
        term = np.array([[1.]])
        for k in range(d):
            term = np.kron(term, local if k == axis else np.eye(n))
        out += term / (4 * d)
    return out


class MALSAdapterTests(unittest.TestCase):
    def test_projected_operator_matvec_matches_independent_kronecker(self):
        rng = np.random.default_rng(17)
        h1, h2 = (rng.normal(size=(2, 2)) for _ in range(2))
        h1, h2 = h1.T @ h1 + np.eye(2), h2.T @ h2 + np.eye(2)
        projected = mals_adapter._ProjectedTwoSite(
            np.eye(2).reshape(2, 1, 2), h1.reshape(1, 2, 2, 1),
            h2.reshape(1, 2, 2, 1), np.eye(3).reshape(3, 1, 3),
            np.zeros(24), lambda: 0., 30.)
        matrix = np.kron(np.kron(np.kron(np.eye(2), h1), h2), np.eye(3))
        vector = rng.normal(size=24)
        np.testing.assert_allclose(projected @ vector, matrix @ vector, atol=2e-14)
        np.testing.assert_allclose(projected.diagonal, np.diag(matrix), atol=2e-14)

    def test_small_two_site_solve_matches_independent_dense(self):
        problem = neumann.build(n=3, d=3)
        # Trap any accidental reference read by the solver.
        reference = problem.pop("reference")
        observations = []
        result = mals_adapter.solve(problem, dict(tol=1e-11, roundtol=1e-13,
                                                 max_sweeps=8, max_seconds=30),
                                    lambda x, row: observations.append(row["sweep"]))
        matrix = independent_neumann(3, 3)
        q = np.ones(27) / np.sqrt(27)
        b = dense_vector(problem["b"])
        expected = np.linalg.solve(matrix + np.outer(q, q), b - q * (q @ b))
        computed = dense_vector(result["solution"])
        self.assertLess(np.linalg.norm(computed - expected) / np.linalg.norm(expected), 1e-10)
        self.assertLess(abs(q @ computed), 1e-12)
        self.assertEqual(result["summary"]["status"], "iterate_change_tolerance_met")
        self.assertEqual(observations, list(range(len(result["history"]))))
        self.assertEqual(result["summary"]["local_solves"], 3 * result["summary"]["sweeps"])
        self.assertFalse(result["summary"]["global_dense_matrix"])
        self.assertIsNotNone(reference)

    def test_local_budget_stops_before_dense_projected_allocation(self):
        problem = neumann.build(n=3, d=3)
        result = mals_adapter.solve(problem, dict(local_workspace_bytes=1,
                                                 max_sweeps=3, max_seconds=30))
        self.assertEqual(result["summary"]["status"], "local_workspace_limit")
        self.assertEqual(result["summary"]["local_solves"], 0)
        self.assertEqual(result["summary"]["sweeps"], 0)

    def test_forced_matrix_free_cg_matches_direct_sweep_solution(self):
        problem = neumann.build(n=4, d=4)
        cfg = dict(tol=1e-10, roundtol=1e-12, max_sweeps=6, max_seconds=30.)
        direct = mals_adapter.solve(problem, cfg)
        iterative = mals_adapter.solve(problem, dict(cfg, mals_direct_max_dimension=0))
        x, y = dense_vector(direct["solution"]), dense_vector(iterative["solution"])
        self.assertLess(np.linalg.norm(x - y) / np.linalg.norm(x), 2e-10)
        self.assertGreater(iterative["summary"]["matrix_free_local_solves"], 0)
        self.assertEqual(iterative["summary"]["direct_local_solves"], 0)
        self.assertEqual(iterative["summary"]["status"], "iterate_change_tolerance_met")

    def test_production_adapter_uses_no_vendor_dense_expansion(self):
        TT, _ = mals_adapter._load_vendor()
        problem = neumann.build(n=3, d=3)
        with patch.object(TT, "full", side_effect=AssertionError("global expansion")):
            with patch.object(TT, "matricize", side_effect=AssertionError("global expansion")):
                result = mals_adapter.solve(problem, dict(max_sweeps=3, max_seconds=30))
        self.assertGreater(result["summary"]["sweeps"], 0)

    def test_local_cg_failure_is_reported(self):
        problem = neumann.build(n=4, d=4)
        result = mals_adapter.solve(problem, dict(mals_direct_max_dimension=0,
                                                 mals_local_maxiter=1, max_seconds=30))
        self.assertEqual(result["summary"]["status"], "local_cg_not_converged")
        self.assertFalse(result["summary"]["converged"])
        self.assertGreater(result["summary"]["local_cg_failure_info"], 0)


if __name__ == "__main__":
    unittest.main()
