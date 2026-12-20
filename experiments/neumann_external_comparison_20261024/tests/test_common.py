"""Check Drazin equivalence using a small independently formed Kronecker matrix."""
import unittest
from experiments.five_case_comparison_20261023.backend import torch, np
from experiments.five_case_comparison_20261023.cases import build_case
from experiments.five_case_comparison_20261023.cases._common import neumann_laplacian
from experiments.five_case_comparison_20261023.metrics import dense_vector, apply_mpo_dense
from ..common import make_neumann_spd


class NeumannConstraintTests(unittest.TestCase):
    def test_spd_reformulation_has_unique_drazin_solution(self):
        n, d = 4, 2
        problem = build_case("neumann", dict(n=n, d=d))
        G, rhs, metadata = make_neumann_spd(problem)
        L = neumann_laplacian(n).numpy() / (4 * d)
        I = np.eye(n)
        A = np.kron(L, I) + np.kron(I, L)
        q = np.ones(n**d) / np.sqrt(n**d)
        expected_G = A + np.outer(q, q)
        actual_G = np.column_stack([
            apply_mpo_dense(G, torch.tensor(np.eye(n**d)[:,j]).reshape(n,n)).numpy().reshape(-1)
            for j in range(n**d)])
        np.testing.assert_allclose(actual_G, expected_G, atol=2e-15)
        self.assertGreater(np.linalg.eigvalsh(actual_G).min(), 0.)
        f = dense_vector(rhs).numpy().reshape(-1)
        b = dense_vector(problem["b"]).numpy().reshape(-1)
        np.testing.assert_allclose(f, b - q * (q @ b), atol=2e-15)
        x = np.linalg.solve(actual_G, f)
        ref = dense_vector(problem["reference"]).numpy().reshape(-1)
        np.testing.assert_allclose(x, ref, atol=2e-14)
        self.assertLess(abs(q @ x), 1e-14)
        self.assertFalse(metadata["reference_used"])
        problem.pop("reference")
        make_neumann_spd(problem)

    def test_constraint_is_not_silently_reused_for_nonsymmetric_case(self):
        problem = build_case("jordan", dict(n=4, d=2))
        with self.assertRaises(ValueError):
            make_neumann_spd(problem)


if __name__ == "__main__":
    unittest.main()
