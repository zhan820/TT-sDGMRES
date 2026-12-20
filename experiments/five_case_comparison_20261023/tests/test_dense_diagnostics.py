"""Independent small global matrices validate matrix-free diagnostic actions."""
import itertools
import unittest
from unittest.mock import patch

from .. import backend
from .. import metrics
from ..cases import build_case

np, torch = backend.np, backend.torch


def explicit_mpo(operator):
    """Entrywise path contraction, used only for tiny independent oracles."""
    out_shape = tuple(int(h.shape[1]) for h in operator)
    in_shape = tuple(int(h.shape[2]) for h in operator)
    matrix = np.zeros((int(np.prod(out_shape)), int(np.prod(in_shape))))
    for out_flat, out_index in enumerate(itertools.product(*(range(n) for n in out_shape))):
        for in_flat, in_index in enumerate(itertools.product(*(range(n) for n in in_shape))):
            chain = np.ones((1, 1))
            for h, i, j in zip(operator, out_index, in_index):
                chain = chain @ h[:, i, j, :].numpy()
            matrix[out_flat, in_flat] = chain.item()
    return matrix


class DenseDiagnosticTests(unittest.TestCase):
    def test_generic_ranked_mpo_matches_independent_matrix(self):
        rng = np.random.default_rng(91)
        shape, ranks = (2, 3, 2), (1, 2, 3, 1)
        operator = [torch.tensor(rng.normal(size=(ranks[j], n, n, ranks[j+1])))
                    for j, n in enumerate(shape)]
        vector = torch.tensor(rng.normal(size=shape))
        actual = metrics.apply_mpo_dense(operator, vector).numpy().reshape(-1)
        expected = explicit_mpo(operator) @ vector.numpy().reshape(-1)
        np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=2e-13)

    def test_rectangular_local_modes_are_contracted_correctly(self):
        rng = np.random.default_rng(52)
        operator = [torch.tensor(rng.normal(size=(1, 2, 3, 2))),
                    torch.tensor(rng.normal(size=(2, 4, 2, 1)))]
        vector = torch.tensor(rng.normal(size=(3, 2)))
        actual = metrics.apply_mpo_dense(operator, vector)
        self.assertEqual(tuple(actual.shape), (2, 4))
        np.testing.assert_allclose(actual.numpy().reshape(-1),
                                   explicit_mpo(operator) @ vector.numpy().reshape(-1),
                                   atol=2e-13, rtol=2e-13)

    def test_vector_expansion_matches_small_dense_reference(self):
        rng = np.random.default_rng(19)
        expected = rng.normal(size=(2, 3, 4))
        vector = backend.core.ttn_from_dense(expected, eps=0.)
        np.testing.assert_allclose(metrics.dense_vector(vector).numpy(), expected, atol=3e-14)

    def test_dense_and_previous_tt_metrics_agree_for_all_five_cases(self):
        fields = ("backward_error", "original_backward_error", "transformed_residual_norm",
                  "original_residual_norm", "transformed_relative_residual",
                  "solution_norm", "relative_solution_error")
        for name in ("neumann", "coupled_diffusion", "convection_diffusion", "markov", "jordan"):
            problem = build_case(name, dict(n=4, d=3))
            candidate = problem["reference"].scaled(.97)
            dense = metrics.BackwardErrorEvaluator(problem, {"diagnostic_backend": "dense_matrix_free"})
            tt = metrics.BackwardErrorEvaluator(problem, {"diagnostic_backend": "tt"})
            dense_row, tt_row = dense(candidate, {}), tt(candidate, {})
            self.assertEqual(dense_row["diagnostic_backend"], "dense_matrix_free")
            self.assertEqual(tt_row["diagnostic_backend"], "tt")
            for field in fields:
                self.assertAlmostEqual(dense_row[field], tt_row[field], delta=2e-12,
                                       msg=f"{name}: {field}")
            # Both backends retain the same core-only Frobenius denominator.
            self.assertEqual(dense.transformed_operator_frobenius_norm,
                             tt.transformed_operator_frobenius_norm)

    def test_memory_and_dimension_limits_fall_back_without_expanding(self):
        problem = build_case("neumann", dict(n=4, d=3))
        settings = [({"diagnostic_dense_budget_bytes": 1}, "dense_memory_budget"),
                    ({"diagnostic_dense_max_entries": 1}, "dense_entry_limit"),
                    ({"diagnostic_backend": "dense_matrix_free", "diagnostic_dense_budget_bytes": 1},
                     "dense_memory_budget")]
        for config, reason in settings:
            with patch.object(metrics, "dense_vector", side_effect=AssertionError("Unsafe dense expansion")):
                evaluator = metrics.BackwardErrorEvaluator(problem, config)
                row = evaluator(problem["reference"], {})
            self.assertEqual(row["diagnostic_backend"], "tt")
            self.assertEqual(row["diagnostic_backend_selection_reason"], reason)
            self.assertEqual(evaluator.metadata["diagnostic_backend"], "tt")

    def test_candidate_expansion_has_its_own_budget_check(self):
        problem = build_case("neumann", dict(n=3, d=3))
        evaluator = metrics.BackwardErrorEvaluator(problem, {"diagnostic_dense_budget_bytes": 8192})
        self.assertEqual(evaluator.selected_backend, "dense_matrix_free")
        rng = np.random.default_rng(94)
        # Deliberately redundant TT bonds make expansion scratch larger than
        # the physical vector; the per-candidate guard must notice this.
        candidate = backend.core.TTN([torch.tensor(rng.normal(size=shape))
                                     for shape in ((1, 3, 30), (30, 3, 30), (30, 3, 1))])
        with patch.object(metrics, "dense_vector", side_effect=AssertionError("Over-budget candidate expanded")):
            row = evaluator(candidate, {})
        self.assertEqual(row["diagnostic_backend"], "tt")
        self.assertEqual(row["diagnostic_backend_selection_reason"], "dense_memory_budget")
        self.assertGreater(row["diagnostic_dense_predicted_bytes"], 8192)

    def test_default_auto_budget_covers_n12_d6_rank4_operator(self):
        # Shape-only planning: never allocate a 12^6 tensor in a unit test.
        n, d, rank = 12, 6, 4
        operator = [torch.zeros((1 if j == 0 else rank, n, n, 1 if j == d-1 else rank),
                                dtype=torch.float64) for j in range(d)]
        predicted = 6 * n**d * 8 + metrics._mpo_dense_workspace_bytes(operator)
        self.assertLessEqual(n**d, 4_000_000)
        self.assertLess(predicted, 512 * 1024**2)
        self.assertGreater(predicted, 400 * 1024**2)


if __name__ == "__main__":
    unittest.main()
