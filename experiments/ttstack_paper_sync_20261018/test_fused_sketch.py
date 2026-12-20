"""Small dense-oracle tests for the direct operator-chain contraction.

Full tensors are deliberately used only in this tiny test module.  The
production contraction receives separate cores and has no dense fallback.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/sketch_comparison_20261018"))
sys.path.insert(0, str(ROOT / "experiments/sketch_scaling_20261018"))
from sketches import TTStackSketch, OrthogonalTTStackSketch
from bounded_sketches import BoundedTTStackSketch, BoundedOrthogonalTTStackSketch
from fused_sketch import apply_operator_chain


def random_vector(shape, ranks, generator):
    return tuple(torch.randn(ranks[k], n, ranks[k + 1], dtype=torch.float64,
                             generator=generator) / max(1, ranks[k])**0.5
                 for k, n in enumerate(shape))


def random_operator(shape, ranks, generator):
    return tuple(torch.randn(ranks[k], n, n, ranks[k + 1], dtype=torch.float64,
                             generator=generator) / n
                 for k, n in enumerate(shape))


def dense_vector(cores):
    result = cores[0][0]
    for g in cores[1:]:
        result = torch.tensordot(result, g, dims=([-1], [0]))
    return result[..., 0].reshape(-1)


def dense_operator(cores):
    result = cores[0][0]
    for g in cores[1:]:
        result = torch.tensordot(result, g, dims=([-1], [0]))
    result = result[..., 0]
    d = len(cores)
    return result.permute(*(list(range(0, 2 * d, 2)) + list(range(1, 2 * d, 2)))).reshape(
        math_product(g.shape[1] for g in cores), math_product(g.shape[2] for g in cores))


def math_product(values):
    result = 1
    for value in values:
        result *= value
    return result


def dense_sketch(sketch):
    results = []
    for block in range(sketch.blocks):
        result = sketch.cores[0][block]
        for g in sketch.cores[1:]:
            result = torch.tensordot(result, g[block], dims=([-1], [0]))
        results.append(result[..., 0].reshape(sketch.cores[0].shape[1], -1))
    return torch.cat(results, dim=0) * sketch.scale


def explicit_action(operator, vector):
    # Test-only reference: this is exactly the product-core construction
    # that the production fused algorithm must avoid.
    return tuple(torch.einsum("aijb,cjd->acibd", h, x).reshape(
        h.shape[0] * x.shape[0], h.shape[1], h.shape[3] * x.shape[2])
                 for h, x in zip(operator, vector))


class FusedSketchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def assert_close(self, actual, expected):
        self.assertEqual(actual.dtype, torch.float64)
        torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)

    def test_nonsymmetric_dense_and_product_tt_oracles_powers_zero_to_three(self):
        generator = torch.Generator().manual_seed(8401)
        shape = (2, 3, 2)
        vector = random_vector(shape, (1, 2, 3, 1), generator)
        mpo = random_operator(shape, (1, 3, 2, 1), generator)
        matrix = dense_operator(mpo)
        self.assertGreater(float(torch.linalg.vector_norm(matrix - matrix.T)), 1.0)
        for cls in (TTStackSketch, OrthogonalTTStackSketch):
            sketch = cls(shape, rows=12, seed=441, block_rank=4)
            compressed = dense_sketch(sketch)
            powered, expanded = vector, dense_vector(vector)
            for exponent in range(4):
                with self.subTest(sketch=cls.__name__, exponent=exponent):
                    actual = apply_operator_chain(sketch, mpo, SimpleNamespace(cores=vector), exponent)
                    self.assert_close(actual, compressed @ expanded)
                    self.assert_close(actual, sketch.apply(powered))
                expanded = matrix @ expanded
                powered = explicit_action(mpo, powered)

    def test_capped_orthogonal_ranks_and_forced_block_batching(self):
        generator = torch.Generator().manual_seed(334)
        shape = (2, 2, 2, 2)
        vector = random_vector(shape, (1, 2, 3, 2, 1), generator)
        mpo = random_operator(shape, (1, 2, 3, 2, 1), generator)
        for cls in (BoundedTTStackSketch, BoundedOrthogonalTTStackSketch):
            sketch = cls(shape, rows=32, seed=531, block_rank=8, max_workspace_bytes=2000)
            expected = dense_sketch(sketch) @ torch.linalg.matrix_power(dense_operator(mpo), 3) @ dense_vector(vector)
            actual = apply_operator_chain(sketch, mpo, vector, 3)
            self.assert_close(actual, expected)
            self.assertTrue(sketch.metadata["fused_last_batched"])
            self.assertTrue(all(k == 1 for k in sketch.metadata["fused_last_mode_batch_sizes"]))
            self.assertFalse(sketch.metadata["fused_last_workspace_target_met"])
            self.assertFalse(sketch.metadata["fused_assembled_product_cores"])
            self.assertFalse(sketch.metadata["fused_assembled_operator_power"])
            if cls is BoundedOrthogonalTTStackSketch:
                self.assertEqual([c.shape[-1] for c in sketch.cores], [8, 4, 2, 1])

    def test_batching_preserves_map_when_budget_is_feasible(self):
        generator = torch.Generator().manual_seed(440)
        shape = (3, 3, 3)
        vector = random_vector(shape, (1, 3, 3, 1), generator)
        mpo = random_operator(shape, (1, 2, 2, 1), generator)
        small = BoundedOrthogonalTTStackSketch(shape, 40, 88, block_rank=4,
                                              max_workspace_bytes=18000)
        large = BoundedOrthogonalTTStackSketch(shape, 40, 88, block_rank=4,
                                              max_workspace_bytes=2**24)
        self.assert_close(apply_operator_chain(small, mpo, vector, 2),
                          apply_operator_chain(large, mpo, vector, 2))
        self.assertTrue(small.metadata["fused_last_batched"])
        self.assertTrue(small.metadata["fused_last_workspace_target_met"])
        self.assertFalse(large.metadata["fused_last_batched"])

    def test_single_site_rectangular_nonsymmetric_operator(self):
        generator = torch.Generator().manual_seed(664)
        vector = (torch.randn(1, 3, 1, dtype=torch.float64, generator=generator),)
        mpo = (torch.randn(1, 5, 3, 1, dtype=torch.float64, generator=generator),)
        sketch = OrthogonalTTStackSketch((5,), rows=8, seed=77, block_rank=4)
        self.assert_close(apply_operator_chain(sketch, mpo, vector, 1),
                          dense_sketch(sketch) @ dense_operator(mpo) @ dense_vector(vector))
        with self.assertRaisesRegex(ValueError, "square"):
            apply_operator_chain(sketch, mpo, vector, 2)

    def test_noncontiguous_vector_and_operator_cores(self):
        generator = torch.Generator().manual_seed(777)
        shape = (2, 3, 2)
        vector = random_vector(shape, (1, 2, 2, 1), generator)
        mpo = random_operator(shape, (1, 2, 2, 1), generator)
        vector = tuple(g.transpose(0, 2).contiguous().transpose(0, 2) for g in vector)
        mpo = tuple(h.transpose(1, 2) for h in mpo)
        sketch = TTStackSketch(shape, 12, 222, block_rank=4)
        self.assert_close(apply_operator_chain(sketch, mpo, vector, 2),
                          dense_sketch(sketch) @ torch.linalg.matrix_power(dense_operator(mpo), 2) @ dense_vector(vector))

    def test_production_jordan_mpo_matches_action_and_dense_power(self):
        from problem_solver import setup_problem
        problem = setup_problem(3, 3, 431, family="jordan_neumann")
        vector = problem["reference"]
        mpo = problem["operator_cores"]
        dense = dense_operator(mpo)
        self.assert_close(dense @ dense_vector(vector.cores),
                          dense_vector(problem["action"](vector).cores))
        sketch = OrthogonalTTStackSketch(problem["shape"], 16, 741, block_rank=4)
        self.assert_close(apply_operator_chain(sketch, mpo, vector, 3),
                          dense_sketch(sketch) @ torch.linalg.matrix_power(dense, 3) @ dense_vector(vector.cores))

    def test_invalid_exponent_and_inconsistent_physical_size_rejected(self):
        generator = torch.Generator().manual_seed(4)
        vector = random_vector((2, 2), (1, 2, 1), generator)
        mpo = random_operator((2, 2), (1, 2, 1), generator)
        sketch = TTStackSketch((2, 2), 4, 1, block_rank=2)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            apply_operator_chain(sketch, mpo, vector, -1)
        with self.assertRaisesRegex(TypeError, "integer"):
            apply_operator_chain(sketch, mpo, vector, 1.5)
        wrong = (torch.ones(1, 3, 2, dtype=torch.float64), vector[1])
        with self.assertRaisesRegex(ValueError, "physical"):
            apply_operator_chain(sketch, mpo, wrong, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
