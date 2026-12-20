"""Small algebra/statistical tests; no long performance runs."""
import math
import unittest
from types import SimpleNamespace

import torch

from sketches import KhatriRaoSketch, TTStackSketch, make_sketch


def random_tt(shape, ranks, seed=123):
    gen = torch.Generator().manual_seed(seed)
    return SimpleNamespace(cores=[
        torch.randn(ranks[k], n, ranks[k + 1], generator=gen, dtype=torch.float64)
        for k, n in enumerate(shape)
    ])


def explicit_input(x):
    value = x.cores[0][0]
    for core in x.cores[1:]:
        value = torch.tensordot(value, core, dims=([-1], [0]))
    return value[..., 0].reshape(-1)


def explicit_matrix(sketch):
    """Tiny test-only assembly of the rows-by-ambient matrix."""
    if isinstance(sketch, KhatriRaoSketch):
        return torch.stack([
            _kronecker([factor[j] for factor in sketch.factors])
            for j in range(sketch.rows)
        ]) * sketch.scale
    blocks = []
    for p in range(sketch.blocks):
        value = sketch.cores[0][p]
        for core in sketch.cores[1:]:
            value = torch.tensordot(value, core[p], dims=([-1], [0]))
        blocks.append(value[..., 0].reshape(sketch.block_rank, -1))
    return torch.cat(blocks) * sketch.scale


def _kronecker(vectors):
    result = vectors[0]
    for vector in vectors[1:]:
        result = torch.kron(result, vector)
    return result


class SketchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_grouped_last_core_gram_and_cyclic_rows(self):
        for n, rank in [(12, 8), (5, 2), (6, 3), (4, 1)]:
            with self.subTest(n=n, rank=rank):
                length = n // math.gcd(n, rank)
                rows = 2 * length * rank
                sketch = make_sketch("btts_grouped", (n,), rows, 29, rank)
                self.assertEqual(sketch.metadata["group_size"], length)
                self.assertEqual(sketch.metadata["full_groups"], 2)
                self.assertEqual(sketch.metadata["remainder_blocks"], 0)
                self.assertTrue(sketch.metadata["grouping_active"])
                self.assertFalse(sketch.metadata["independent_blocks"])
                frames = sketch.cores[-1].reshape(2, length * rank, n)
                self.assertFalse(torch.equal(frames[0], frames[1]))
                for group in frames:
                    torch.testing.assert_close(group.T @ group / length,
                                               torch.eye(n, dtype=torch.float64),
                                               rtol=1e-13, atol=1e-13)
                    self.assertTrue(torch.equal(group, group[torch.arange(length * rank) % n]))
                matrix = explicit_matrix(sketch)
                torch.testing.assert_close(matrix.T @ matrix, torch.eye(n, dtype=torch.float64),
                                           rtol=1e-13, atol=1e-13)

    def test_grouped_independent_tail_and_explicit_contraction(self):
        shape, rank, seed = (2, 3, 12), 8, 177
        # P=8, L=3: two complete groups and two independent last cores.
        before = torch.random.get_rng_state().clone()
        sketch = make_sketch("btts_grouped_r8", shape, 64, seed)
        repeat = make_sketch("btts_grouped", shape, 64, seed, rank)
        reference = make_sketch("otts_r8", shape, 64, seed)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(sketch.metadata["method"], "btts_grouped")
        self.assertEqual(sketch.metadata["full_groups"], 2)
        self.assertEqual(sketch.metadata["remainder_blocks"], 2)
        self.assertEqual(sketch.scale, 1 / math.sqrt(8))
        self.assertEqual(sketch.storage_bytes, reference.storage_bytes)
        for actual, again in zip(sketch.cores, repeat.cores):
            self.assertTrue(torch.equal(actual, again))
        for actual, original in zip(sketch.cores[:-1], reference.cores[:-1]):
            self.assertTrue(torch.equal(actual, original))
        self.assertFalse(torch.equal(sketch.cores[-1], reference.cores[-1]))
        # Replay just the prefix and the two square draws. No discarded
        # independent batch of P last cores should precede the tail.
        rng = torch.Generator().manual_seed(seed)
        for n in shape[:-1]:
            torch.randn(8, n * rank, rank, generator=rng, dtype=torch.float64)
        torch.randn(2, 12, 12, generator=rng, dtype=torch.float64)
        samples = torch.randn(2, 12, rank, generator=rng, dtype=torch.float64)
        q, r = torch.linalg.qr(samples)
        tail = (q * r.diagonal(dim1=-2, dim2=-1).sign().unsqueeze(-2)).transpose(1, 2)
        torch.testing.assert_close(sketch.cores[-1][-2:, :, :, 0], tail * math.sqrt(12 / rank),
                                   rtol=0, atol=0)
        x = random_tt(shape, (1, 2, 3, 1))
        torch.testing.assert_close(sketch.apply(x), explicit_matrix(sketch) @ explicit_input(x),
                                   rtol=2e-12, atol=2e-12)

    def test_grouped_no_full_group_and_invalid_ranks(self):
        # Default R=4, n_d=7, P=3 < L=7.
        small = make_sketch("btts_grouped", (2, 7), 12, 99)
        old = make_sketch("otts_r4", (2, 7), 12, 99)
        self.assertFalse(small.metadata["grouping_active"])
        self.assertTrue(small.metadata["independent_blocks"])
        self.assertEqual(small.metadata["full_groups"], 0)
        self.assertEqual(small.metadata["remainder_blocks"], 3)
        for a, b in zip(small.cores, old.cores):
            self.assertTrue(torch.equal(a, b))
        for rank in (0, 7, 8):
            with self.assertRaisesRegex(ValueError, "1 <= block_rank"):
                make_sketch("btts_grouped", (2, 7), 56, 99, rank)
        with self.assertRaisesRegex(ValueError, "divisible"):
            make_sketch("btts_grouped_r4", (2, 7), 7, 99)

    def test_explicit_application(self):
        for shape, ranks in [((3,), (1, 1)), ((2, 3), (1, 2, 1)),
                             ((2, 3, 2), (1, 2, 3, 1))]:
            x = random_tt(shape, ranks)
            for method, rank in [("kr", 1), ("sequential", 12), ("ttstack", 3)]:
                with self.subTest(shape=shape, method=method):
                    sketch = make_sketch(method, shape, 12, 91, rank)
                    actual = sketch.apply(x)
                    expected = explicit_matrix(sketch) @ explicit_input(x)
                    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)
                    self.assertEqual(actual.dtype, torch.float64)
                    self.assertEqual(tuple(actual.shape), (12,))

    def test_r1_is_kr_same_factors(self):
        shape, rows = (2, 3, 4), 12
        kr = make_sketch("kr", shape, rows, 42)
        stack = make_sketch("ttstack", shape, rows, 42, 1)
        for factor, core in zip(kr.factors, stack.cores):
            self.assertTrue(torch.equal(factor, core[:, 0, :, 0]))
        x = random_tt(shape, (1, 3, 2, 1))
        torch.testing.assert_close(kr.apply(x), stack.apply(x), rtol=2e-13, atol=2e-13)

    def test_p1_is_sequential_identical(self):
        shape, rows = (3, 2, 3), 12
        sequential = make_sketch("sequential", shape, rows, 57)
        stack = make_sketch("ttstack", shape, rows, 57, rows)
        for a, b in zip(sequential.cores, stack.cores):
            self.assertTrue(torch.equal(a, b))
        x = random_tt(shape, (1, 2, 4, 1))
        self.assertTrue(torch.equal(sequential.apply(x), stack.apply(x)))

    def test_expected_isometry_monte_carlo(self):
        shape, rows, trials = (2, 3, 2), 24, 240
        x = random_tt(shape, (1, 2, 2, 1), seed=555)
        norm_sq = explicit_input(x).square().sum().item()
        for method, rank in [("kr", 1), ("sequential", rows), ("ttstack", 4)]:
            with self.subTest(method=method):
                ratios = [make_sketch(method, shape, rows, 8000 + j, rank)
                          .apply(x).square().sum().item() / norm_sq for j in range(trials)]
                mean = sum(ratios) / trials
                standard_error = (sum((r - mean) ** 2 for r in ratios)
                                  / (trials - 1) / trials) ** 0.5
                print(f"  {method}: E||Sx||^2/||x||^2={mean:.6f}, SE={standard_error:.6f}")
                # A sanity test of scaling, not a finite-sample OSE theorem.
                self.assertLess(abs(mean - 1.0), max(0.15, 5 * standard_error))

    def test_storage_and_alias(self):
        shape, rows = (2, 3, 4), 12
        for method, rank in [("kr", 1), ("sequential", rows), ("ttstack_r4", 4)]:
            sketch = make_sketch(method, shape, rows, 8)
            expected = rows * (rank * sum(shape[:-1]) + shape[-1]) * 8
            self.assertEqual(sketch.storage_bytes, expected)
            self.assertEqual(sketch.metadata["storage_bytes"], expected)
            self.assertEqual(sketch.metadata["rows"], rows)

    def test_local_rng_and_errors(self):
        torch.manual_seed(123)
        before = torch.random.get_rng_state().clone()
        make_sketch("ttstack", (2, 3), 12, 99)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        with self.assertRaises(ValueError):
            make_sketch("ttstack", (2, 3), 10, 99, 4)
        with self.assertRaises(ValueError):
            make_sketch("missing", (2, 3), 12, 99)
        sketch = make_sketch("kr", (2, 3), 12, 99)
        with self.assertRaises(TypeError):
            sketch.apply([torch.ones(1, 2, 1), torch.ones(1, 3, 1)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
