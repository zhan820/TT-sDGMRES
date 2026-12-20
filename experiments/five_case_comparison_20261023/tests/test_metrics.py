"""Small dense oracles for the offline transformed backward-error metric."""
import math
import unittest

import numpy as np

from experiments.five_case_comparison_20261023 import backend
from experiments.five_case_comparison_20261023.metrics import (
    BackwardErrorEvaluator, stable_difference_norm,
)


def tt(array):
    return backend.core.ttn_from_dense(np.asarray(array), eps=0.0)


class BackwardErrorTests(unittest.TestCase):
    def test_index_one_against_dense_oracle_with_inconsistent_rhs(self):
        left = np.diag([0.0, 1.0, 3.0])
        right = np.diag([1.0, 2.0])
        operator = [backend.torch.tensor(m, dtype=backend.torch.float64).reshape(1, *m.shape, 1)
                    for m in (left, right)]
        A = np.kron(left, right)
        xref = np.array([0.0, 0.0, 1.0, -2.0, 0.5, 0.25])
        b = A @ xref + np.array([2.0, -1.0, 0.0, 0.0, 0.0, 0.0])
        x = xref + np.array([0.2, -0.1, 0.03, -0.04, 0.02, 0.01])
        problem = dict(operator_cores=operator, b=tt(b.reshape(3, 2)),
                       reference=tt(xref.reshape(3, 2)), index=1)
        evaluator = BackwardErrorEvaluator(problem)
        row = evaluator(tt(x.reshape(3, 2)), {})
        M, c = A @ A, A @ b
        expected = np.linalg.norm(c-M@x) / (np.linalg.norm(M, "fro")*np.linalg.norm(x)+np.linalg.norm(c))
        original = np.linalg.norm(b-A@x) / (np.linalg.norm(A, "fro")*np.linalg.norm(x)+np.linalg.norm(b))
        self.assertAlmostEqual(row["backward_error"], expected, delta=1e-14)
        self.assertAlmostEqual(row["original_backward_error"], original, delta=1e-14)
        self.assertAlmostEqual(row["relative_solution_error"], np.linalg.norm(x-xref)/np.linalg.norm(xref), delta=1e-14)
        exact = evaluator(problem["reference"], {})
        self.assertLess(exact["backward_error"], 1e-14)
        self.assertGreater(exact["original_backward_error"], 0.01)

    def test_high_index_uses_correct_power(self):
        A = np.array([[0., 1., 0.], [0., 0., 0.], [0., 0., 2.]])
        b, x = np.array([3., 2., 4.]), np.array([0., 0., 1.9])
        problem = dict(operator_cores=[backend.torch.tensor(A).reshape(1, 3, 3, 1)],
                       b=tt(b), index=2)
        row = BackwardErrorEvaluator(problem)(tt(x), {})
        M, c = np.linalg.matrix_power(A, 3), np.linalg.matrix_power(A, 2)@b
        expected = np.linalg.norm(c-M@x)/(np.linalg.norm(M, "fro")*np.linalg.norm(x)+np.linalg.norm(c))
        self.assertAlmostEqual(row["backward_error"], expected, delta=1e-14)

    def test_difference_norm_retains_small_residual(self):
        rng = np.random.default_rng(12)
        base = rng.normal(size=(3, 4, 2))
        perturbation = 1e-9*rng.normal(size=base.shape)
        actual = stable_difference_norm(tt(base+perturbation), tt(base))
        expected = np.linalg.norm(perturbation)
        self.assertLess(abs(actual-expected)/expected, 3e-6)
        self.assertGreater(actual, 0)

    def test_power_budget_is_enforced(self):
        # Redundant rank-two cores force a nontrivial MPO-power allocation.
        operator = [backend.torch.ones((1, 2, 2, 2), dtype=backend.torch.float64),
                    backend.torch.ones((2, 2, 2, 1), dtype=backend.torch.float64)]
        problem = dict(operator_cores=operator, b=tt(np.ones((2, 2))), index=1)
        with self.assertRaises(MemoryError):
            BackwardErrorEvaluator(problem, {"diagnostic_power_budget_bytes": 1})

    def test_zero_system_metric_has_defined_zero_denominator(self):
        problem = dict(operator_cores=[backend.torch.zeros((1, 2, 2, 1), dtype=backend.torch.float64)],
                       b=tt(np.zeros(2)), reference=tt(np.zeros(2)), index=1)
        row = BackwardErrorEvaluator(problem)(tt(np.zeros(2)), {})
        self.assertEqual(row["backward_error"], 0.0)
        self.assertEqual(row["original_backward_error"], 0.0)
        self.assertEqual(row["relative_solution_error"], 0.0)
        self.assertTrue(math.isfinite(row["diagnostic_seconds"]))


if __name__ == "__main__":
    unittest.main()
