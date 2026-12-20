"""Small dense mathematical oracles; never used by the timing benchmark."""
from __future__ import annotations

import math
import unittest

from experiments.five_case_comparison_20261023.backend import core, torch, apply_mpo
from experiments.five_case_comparison_20261023.cases.neumann import build
from experiments.neumann_external_comparison_20261024.paper_sgmres_adapter import (
    solve, KhatriRaoSketch, STTASketch, _small_ls,
)


def dense_operator(problem):
    size = math.prod(problem["shape"])
    # Only the small test oracle assembles columns of the global operator.
    columns = []
    for i in range(size):
        index = i
        coordinates = []
        for n in reversed(problem["shape"]):
            coordinates.append(index % n)
            index //= n
        factors = []
        for n, coordinate in zip(problem["shape"], reversed(coordinates)):
            factor = torch.zeros((1, n, 1), dtype=torch.float64)
            factor[0, coordinate, 0] = 1.
            factors.append(factor)
        tt = core.TTN(factors)
        columns.append(apply_mpo(problem["operator_cores"], tt).dense().reshape(-1))
    return torch.stack(columns, dim=1)


class PaperSGMRESOracleTests(unittest.TestCase):
    def setUp(self):
        core.configure_tt("cpu", dtype=torch.float64)
        torch.set_num_threads(1)

    def test_krp_is_scaled_rowwise_kronecker(self):
        generator = torch.Generator().manual_seed(19)
        x = core.TTN([torch.randn((1, 3, 2), generator=generator, dtype=torch.float64),
                      torch.randn((2, 4, 2), generator=generator, dtype=torch.float64),
                      torch.randn((2, 3, 1), generator=generator, dtype=torch.float64)])
        sketch = KhatriRaoSketch(x.shape, 37, generator, x.device)
        dense = torch.stack([torch.kron(torch.kron(sketch.factors[0][i], sketch.factors[1][i]),
                                       sketch.factors[2][i]) for i in range(37)])
        self.assertTrue(torch.allclose(sketch.apply(x), dense @ x.dense().reshape(-1),
                                       rtol=1e-12, atol=1e-12))

    def test_shared_stta_weighted_recovery(self):
        generator = torch.Generator().manual_seed(71)
        shape = (4, 4, 4)
        xs = [core.TTN([torch.randn((1, 4, 2), generator=generator, dtype=torch.float64),
                        torch.randn((2, 4, 2), generator=generator, dtype=torch.float64),
                        torch.randn((2, 4, 1), generator=generator, dtype=torch.float64)]) for _ in range(2)]
        stream = STTASketch(shape, (1, 8, 8, 1), 20, generator, xs[0].device, core)
        for x in xs:
            stream.capture(x)
        state = generator.get_state().clone()
        actual = stream.recover([1.5, -.7]).dense()
        expected = 1.5 * xs[0].dense() - .7 * xs[1].dense()
        self.assertLess(float(torch.linalg.norm(actual-expected)/torch.linalg.norm(expected)), 1e-10)
        self.assertTrue(torch.equal(state, generator.get_state()))
        self.assertEqual(len(stream.samples), 2)

    def test_transformed_B_arnoldi_and_raw_images_match_dense(self):
        problem = build(n=3, d=3, reference_terms=2)
        cfg = dict(max_iterations=4, tolerance=1e-14, basis_round_tolerance=1e-14,
                   update_round_tolerance=1e-14, sketch_rows=32, stta_rank=27,
                   stta_oversampling=20, seed=71, max_seconds=100)
        candidates = []
        def observer(x, row):
            candidates.append(x.dense().reshape(-1).clone())
            row["oracle_observed"] = True
        result = solve(problem, cfg, observer)
        self.assertIsNone(result["summary"]["error"])
        A = dense_operator(problem)
        B = A @ A
        c = A @ problem["b"].dense().reshape(-1)
        generator = torch.Generator().manual_seed(cfg["seed"])
        sketch = KhatriRaoSketch(problem["shape"], cfg["sketch_rows"], generator, problem["b"].device)
        S = torch.stack([torch.kron(torch.kron(sketch.factors[0][i], sketch.factors[1][i]),
                                   sketch.factors[2][i]) for i in range(cfg["sketch_rows"])])
        v = c / torch.linalg.vector_norm(c)
        basis, images = [], []
        for i in range(cfg["max_iterations"]):
            basis.append(v)
            raw = B @ v
            images.append(S @ raw)
            matrix = torch.stack(images, dim=1)
            weights, _ = _small_ls(matrix, S @ c)
            expected_x = torch.stack(basis, dim=1) @ weights
            self.assertLess(float(torch.linalg.norm(candidates[i]-expected_x)), 2e-8)
            expected_relative = float(torch.linalg.vector_norm(matrix @ weights-S@c)
                                      / torch.linalg.vector_norm(S@c))
            self.assertAlmostEqual(result["history"][i]["ls_relative_residual"], expected_relative, places=10)
            w = raw - torch.dot(v, raw) * v
            v = w / torch.linalg.vector_norm(w)
        self.assertTrue(all(row["oracle_observed"] for row in result["history"]))
        self.assertEqual(result["summary"]["mpo_applications"], 1+2*cfg["max_iterations"])
        self.assertEqual(result["summary"]["completed_restarts"], 0)
        self.assertEqual(result["summary"]["whitening_count"], 0)
        self.assertFalse(result["summary"]["power_cache_used"])
        self.assertTrue(result["history"][-1]["reconstruction_charged_to_algorithm"])
        self.assertTrue(all(not row["reconstruction_charged_to_algorithm"] for row in result["history"][:-1]))

    def test_observer_does_not_change_solution_or_rng(self):
        problem = build(n=3, d=2)
        cfg = dict(max_iterations=4, tolerance=1e-13, basis_round_tolerance=1e-13,
                   update_round_tolerance=1e-13, sketch_rows=32, stta_rank=12, seed=61)
        baseline = solve(problem, cfg)
        observed = solve(problem, cfg, lambda x, row: {"test_norm": float(core.ttn_norm(x))})
        self.assertIsNone(baseline["summary"]["error"])
        self.assertIsNone(observed["summary"]["error"])
        self.assertTrue(torch.allclose(baseline["solution"].dense(), observed["solution"].dense(),
                                       rtol=0., atol=0.))
        self.assertEqual([r["ls_relative_residual"] for r in baseline["history"]],
                         [r["ls_relative_residual"] for r in observed["history"]])

    def test_rank_deficient_small_ls_uses_svd(self):
        column = torch.tensor([1., 2., 3.], dtype=torch.float64)
        matrix = torch.stack([column, column], dim=1)
        weights, info = _small_ls(matrix, column)
        self.assertEqual(info["ls_branch"], "rank_deficient_small_SVD_fallback")
        self.assertEqual(info["ls_rank"], 1)
        self.assertLess(float(torch.linalg.vector_norm(matrix @ weights-column)), 1e-12)


if __name__ == "__main__":
    unittest.main()
