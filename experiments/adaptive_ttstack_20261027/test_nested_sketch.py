"""Tiny dense oracles for nested sketches; no experiments or benchmarks."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import unittest

import torch


HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


nested = load("_nested_tests", HERE / "nested_sketch.py")
original = load("_nested_original_tests", EXPERIMENTS / "sketch_comparison_20261018/sketches.py")
fused = load("_nested_fused_tests", EXPERIMENTS / "ttstack_paper_sync_20261018/fused_sketch.py")


def vector_cores(shape, ranks, generator):
    return tuple(torch.randn(ranks[k], n, ranks[k + 1], dtype=torch.float64,
                             generator=generator) for k, n in enumerate(shape))


def dense_vector(cores):
    result = cores[0][0]
    for core in cores[1:]:
        result = torch.tensordot(result, core, dims=([-1], [0]))
    return result[..., 0].reshape(-1)


def dense_sketch(sketch):
    blocks = []
    for p in range(sketch.blocks):
        result = sketch.cores[0][p]
        for core in sketch.cores[1:]:
            result = torch.tensordot(result, core[p], dims=([-1], [0]))
        blocks.append(result[..., 0].reshape(sketch.block_rank, -1))
    return torch.cat(blocks) * sketch.scale


def dense_operator(cores):
    result = cores[0][0]
    for core in cores[1:]:
        result = torch.tensordot(result, core, dims=([-1], [0]))
    d = len(cores)
    return result[..., 0].permute(*(list(range(0, 2*d, 2)) +
                                    list(range(1, 2*d, 2)))).reshape(
        math.prod(c.shape[1] for c in cores), math.prod(c.shape[2] for c in cores))


class NestedSketchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def assert_close(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=3e-12, atol=3e-12)

    def test_tiny_dense_oracle_and_orthogonal_blocks(self):
        generator = torch.Generator().manual_seed(1024)
        for shape, ranks, rank in [((3,), (1, 1), 3),
                                    ((2, 3, 2), (1, 2, 3, 1), 4),
                                    ((2, 2, 2, 2), (1, 2, 3, 2, 1), 8)]:
            with self.subTest(shape=shape):
                sketch = nested.NestedOrthogonalTTStack(shape, 3 * rank, 92, rank)
                x = vector_cores(shape, ranks, generator)
                dense = dense_sketch(sketch)
                self.assert_close(sketch.apply(x), dense @ dense_vector(x))
                blocks = dense.reshape(sketch.blocks, rank, -1)
                self.assert_close(blocks @ blocks.transpose(-2, -1),
                                  torch.eye(rank, dtype=torch.float64).expand(3, rank, rank)
                                  * math.prod(shape) / sketch.rows)
                self.assertEqual(sketch.storage_bytes, sum(c.numel()*8 for c in sketch.cores))
                self.assertTrue(all(c.dtype == torch.float64 and c.device.type == "cpu"
                                    for c in sketch.cores))

    def test_nested_prefix_and_staged_output_identity(self):
        shape = (2, 3, 2)
        x = vector_cores(shape, (1, 2, 3, 1), torch.Generator().manual_seed(25))
        sketch = nested.NestedOrthogonalTTStack(shape, 8, 987, 4)
        for size in (12, 28):
            old_cores = tuple(c.clone() for c in sketch.cores)
            old_output, old_p = sketch.apply(x), sketch.blocks
            added = sketch.grow(size)
            for old, new in zip(old_cores, sketch.cores):
                self.assertTrue(torch.equal(old, new[:old_p]))
            self.assertEqual(added.block_start, old_p)
            self.assertEqual(added.rows, size - 4*old_p)
            self.assert_close(sketch.apply(x), torch.cat((
                old_output * math.sqrt(old_p / sketch.blocks),
                added.apply(x) * math.sqrt(added.blocks / sketch.blocks))))
            direct = nested.NestedOrthogonalTTStack(shape, size, 987, 4)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(direct.cores, sketch.cores)))
            self.assertEqual(direct.block_seeds, sketch.block_seeds)
        self.assertEqual(len(sketch.metadata["growth_events"]), 2)

    def test_private_random_stream_and_independent_block_keys(self):
        before = torch.random.get_rng_state().clone()
        sketch = nested.NestedOrthogonalTTStack((2, 3, 2), 8, 8, 4)
        sketch.grow(20)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(len(set(sketch.block_seeds)), sketch.blocks)
        changed = nested.NestedOrthogonalTTStack((2, 3, 2), 20, 9, 4)
        self.assertFalse(torch.equal(changed.cores[0], sketch.cores[0]))

    def test_bounded_apply_preserves_same_map_after_growth(self):
        shape = (2, 2, 2, 2)
        x = vector_cores(shape, (1, 2, 3, 2, 1), torch.Generator().manual_seed(16))
        small = nested.NestedOrthogonalTTStack(shape, 16, 66, 8, max_workspace_bytes=1)
        small.grow(40)
        large = nested.NestedOrthogonalTTStack(shape, 40, 66, 8)
        self.assert_close(small.apply(x), large.apply(x))
        self.assertTrue(small.metadata["last_apply_batched"])
        self.assertFalse(small.metadata["last_apply_workspace_target_met"])
        self.assertEqual(small.ranks, (8, 8, 4, 2, 1))

    def test_gaussian_kr_identical_factors_and_original_application(self):
        shape = (2, 3, 2)
        x = vector_cores(shape, (1, 2, 3, 1), torch.Generator().manual_seed(49))
        expected = original.KhatriRaoSketch(shape, 15, 821)
        for budget in (1, 64*1024**2):
            actual = nested.GaussianKR(shape, 15, 821, budget)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(expected.factors, actual.factors)))
            self.assert_close(actual.apply(x), expected.apply(x))
            self.assert_close(actual.apply(x), dense_sketch(actual) @ dense_vector(x))
            for factor, core in zip(actual.factors, actual.cores):
                self.assertEqual(factor.data_ptr(), core.data_ptr())

    def test_gaussian_kr_growth_preserves_rows_and_fused_output(self):
        generator = torch.Generator().manual_seed(210)
        shape, bonds = (2, 3, 2), (1, 2, 2, 1)
        x = vector_cores(shape, bonds, generator)
        operator = tuple(torch.randn(bonds[k], n, n, bonds[k + 1],
                                     dtype=torch.float64, generator=generator) / n
                         for k, n in enumerate(shape))
        sketch = nested.GaussianKR(shape, 5, 77, 1)
        repeat = nested.GaussianKR(shape, 5, 77, 1)
        rng_state = torch.random.get_rng_state().clone()
        for new_rows in (9, 16):
            old_rows = sketch.rows
            old_factors = tuple(f.clone() for f in sketch.factors)
            old_plain = sketch.apply(x)
            old_fused = fused.apply_operator_chain(sketch, operator, x, 2)
            added = sketch.grow(new_rows)
            repeat.grow(new_rows)
            self.assertTrue(all(torch.equal(a, b[:old_rows])
                                for a, b in zip(old_factors, sketch.factors)))
            self.assertTrue(all(torch.equal(a, b)
                                for a, b in zip(repeat.factors, sketch.factors)))
            event = added.metadata["growth_event"]
            self.assertEqual(added.rows, new_rows - old_rows)
            self.assertEqual(added.block_start, old_rows)
            self.assert_close(sketch.apply(x), torch.cat((
                old_plain * event["old_output_scale"],
                added.apply(x) * event["added_output_scale"])))
            self.assert_close(fused.apply_operator_chain(sketch, operator, x, 2), torch.cat((
                old_fused * event["old_output_scale"],
                fused.apply_operator_chain(added, operator, x, 2)
                * event["added_output_scale"])))
            self.assert_close(sketch.apply(x), dense_sketch(sketch) @ dense_vector(x))
        self.assertTrue(torch.equal(rng_state, torch.random.get_rng_state()))
        self.assertFalse(sketch.metadata["schedule_independent"])
        self.assertEqual(len(sketch.metadata["growth_events"]), 2)
        with self.assertRaises(ValueError):
            sketch.grow(sketch.rows)

    def test_fused_operator_powers_and_new_blocks_against_dense(self):
        generator = torch.Generator().manual_seed(741)
        shape, bonds = (2, 3, 2), (1, 2, 2, 1)
        x = vector_cores(shape, bonds, generator)
        operator = tuple(torch.randn(bonds[k], n, n, bonds[k + 1],
                                     dtype=torch.float64, generator=generator) / n
                         for k, n in enumerate(shape))
        stack = nested.NestedOrthogonalTTStack(shape, 8, 28, 4, max_workspace_bytes=1)
        delta = stack.grow(16)
        matrix = dense_operator(operator)
        for sketch in (stack, delta, nested.GaussianKR(shape, 16, 28, 1)):
            powered = dense_vector(x)
            for exponent in range(4):
                self.assert_close(fused.apply_operator_chain(sketch, operator, x, exponent),
                                  dense_sketch(sketch) @ powered)
                powered = matrix @ powered
            self.assertFalse(sketch.metadata["fused_assembled_product_cores"])
            self.assertFalse(sketch.metadata["fused_assembled_operator_power"])
            self.assertTrue(sketch.metadata["fused_last_batched"])

    def test_validation_and_rejected_growth_leaves_map_unchanged(self):
        for args in [((), 8, 1, 4), ((2,), 8, 1, 4), ((2, 3), 7, 1, 4),
                     ((2, 3), 0, 1, 4), ((2, 3), 8, 1, 0)]:
            with self.assertRaises(ValueError):
                nested.NestedOrthogonalTTStack(*args)
        sketch = nested.NestedOrthogonalTTStack((2, 3), 8, 1, 4)
        cores = tuple(c.clone() for c in sketch.cores)
        for size in (4, 8, 10):
            with self.assertRaises(ValueError):
                sketch.grow(size)
        with self.assertRaises(TypeError):
            sketch.grow(12.5)
        self.assertEqual(sketch.rows, 8)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(cores, sketch.cores)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
