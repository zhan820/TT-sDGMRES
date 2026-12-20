"""Small Definition 3.4 algebra and normalization checks; no benchmarks."""
import importlib.util
import math
from pathlib import Path
import unittest
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sketches = load_module("_otts_tests_sketches", ROOT / "sketch_comparison_20261018/sketches.py")
bounded = load_module("_otts_tests_bounded", ROOT / "sketch_scaling_20261018/bounded_sketches.py")


def random_tt(shape, ranks, seed=102):
    generator = torch.Generator().manual_seed(seed)
    return SimpleNamespace(cores=[
        torch.randn(ranks[k], n, ranks[k + 1], generator=generator, dtype=torch.float64)
        for k, n in enumerate(shape)
    ])


def explicit_input(x):
    value = x.cores[0][0]
    for core in x.cores[1:]:
        value = torch.tensordot(value, core, dims=([-1], [0]))
    return value[..., 0].reshape(-1)


def explicit_matrix(sketch):
    blocks = []
    for p in range(sketch.blocks):
        value = sketch.cores[0][p]
        for core in sketch.cores[1:]:
            value = torch.tensordot(value, core[p], dims=([-1], [0]))
        blocks.append(value[..., 0].reshape(sketch.block_rank, -1))
    return torch.cat(blocks) * sketch.scale


class OrthogonalTTStackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_tiny_dense_application(self):
        for shape, ranks, block_rank in [
            ((3,), (1, 1), 3),
            ((2, 3), (1, 2, 1), 4),
            ((2, 3, 2), (1, 2, 3, 1), 4),
            ((2, 2, 2, 2), (1, 2, 3, 2, 1), 8),
        ]:
            with self.subTest(shape=shape):
                sketch = sketches.make_sketch("otts", shape, 3 * block_rank, 91, block_rank)
                x = random_tt(shape, ranks)
                torch.testing.assert_close(sketch.apply(x), explicit_matrix(sketch) @ explicit_input(x),
                                           rtol=2e-12, atol=2e-12)
                self.assertEqual(sketch.apply(x).shape, (3 * block_rank,))
                self.assertEqual(sketch.apply(x).dtype, torch.float64)

    def test_scaled_core_and_block_row_orthogonality(self):
        for shape, block_rank in [((2, 3, 2), 4), ((2, 2, 2, 2), 8), ((3,), 3)]:
            with self.subTest(shape=shape):
                sketch = sketches.make_sketch("otts", shape, 3 * block_rank, 133, block_rank)
                for k, core in enumerate(sketch.cores):
                    left, n, right = core.shape[1:]
                    matrix = core.reshape(sketch.blocks, left, n * right)
                    gram = torch.bmm(matrix, matrix.transpose(-2, -1))
                    target = torch.eye(left, dtype=torch.float64).expand(sketch.blocks, left, left)
                    target = target * (n * right / left)
                    torch.testing.assert_close(gram, target, rtol=3e-13, atol=3e-13)
                dense = explicit_matrix(sketch).reshape(sketch.blocks, block_rank, -1)
                gram = torch.bmm(dense, dense.transpose(-2, -1))
                target = torch.eye(block_rank, dtype=torch.float64).expand(
                    sketch.blocks, block_rank, block_rank) * (math.prod(shape) / sketch.rows)
                torch.testing.assert_close(gram, target, rtol=3e-13, atol=3e-13)

    def test_suffix_caps_and_exact_full_rank_isometry(self):
        sketch = sketches.make_sketch("otts_r8", (2, 2, 2, 2), 24, 89)
        self.assertEqual(sketch.ranks, (8, 8, 4, 2, 1))
        self.assertEqual([tuple(core.shape[1:]) for core in sketch.cores],
                         [(8, 2, 8), (8, 2, 4), (4, 2, 2), (2, 2, 1)])
        full = sketches.make_sketch("otts", (2, 3), 18, 77, block_rank=6)
        matrix = explicit_matrix(full)
        torch.testing.assert_close(matrix.T @ matrix, torch.eye(6, dtype=torch.float64),
                                   rtol=3e-13, atol=3e-13)
        self.assertEqual(full.storage_bytes, sum(c.numel() * 8 for c in full.cores))
        self.assertTrue(full.metadata["orthogonal_cores"])

    def test_expected_norm_monte_carlo(self):
        shape, ranks, trials = (2, 3, 2), (1, 2, 2, 1), 120
        x = random_tt(shape, ranks, seed=545)
        norm_sq = explicit_input(x).square().sum().item()
        ratios = [sketches.make_sketch("otts", shape, 32, 8000 + j, 4)
                  .apply(x).square().sum().item() / norm_sq for j in range(trials)]
        mean = sum(ratios) / trials
        standard_error = (sum((r - mean)**2 for r in ratios) / (trials - 1) / trials)**0.5
        print(f"  OTTS: E||Sx||^2/||x||^2={mean:.6f}, SE={standard_error:.6f}")
        # Scaling sanity check only; this does not certify an OSE probability.
        self.assertLess(abs(mean - 1), max(0.06, 5 * standard_error))

    def test_seed_and_private_rng(self):
        torch.manual_seed(177)
        before = torch.random.get_rng_state().clone()
        first = sketches.make_sketch("otts_r8", (2, 3, 4), 24, 99)
        second = sketches.make_sketch("otts", (2, 3, 4), 24, 99, 8)
        third = sketches.make_sketch("otts_r8", (2, 3, 4), 24, 100)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first.cores, second.cores)))
        self.assertFalse(torch.equal(first.cores[0], third.cores[0]))

    def test_bounded_equivalence_and_forced_batches(self):
        for shape, ranks, method in [
            ((3,), (1, 1), "otts_r3"),
            ((2, 3, 2), (1, 2, 3, 1), "otts_r8"),
            ((2, 2, 2, 2), (1, 3, 4, 2, 1), "otts_r8"),
        ]:
            x = random_tt(shape, ranks)
            reference = sketches.make_sketch(method, shape, 24, 88)
            for budget in [1, 64 * 1024**2]:
                with self.subTest(shape=shape, budget=budget):
                    actual = bounded.make_bounded_sketch(method, shape, 24, 88,
                                                          max_workspace_bytes=budget)
                    self.assertTrue(all(torch.equal(a, b) for a, b in zip(reference.cores, actual.cores)))
                    torch.testing.assert_close(actual.apply(x), reference.apply(x),
                                               rtol=2e-12, atol=2e-12)
                    self.assertEqual(actual.storage_bytes, reference.storage_bytes)
                    self.assertEqual(actual.metadata["last_apply_batched"], budget == 1)
                    self.assertTrue(actual.metadata["orthogonal_cores"])

    def test_validation(self):
        for factory in [sketches.make_sketch, bounded.make_bounded_sketch]:
            with self.assertRaisesRegex(ValueError, "block_rank <= ambient"):
                factory("otts_r8", (2, 3), 24, 99)
            with self.assertRaisesRegex(ValueError, "divisible"):
                factory("otts_r8", (2, 3, 4), 23, 99)
            with self.assertRaises(ValueError):
                factory("otts", (), 24, 99)


if __name__ == "__main__":
    unittest.main(verbosity=2)
