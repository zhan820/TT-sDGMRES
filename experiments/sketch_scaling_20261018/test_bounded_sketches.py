"""Tiny equivalence and memory-plan tests; no performance jobs."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from bounded_sketches import make_bounded_sketch, _original


def random_tt(shape, ranks):
    rng = torch.Generator().manual_seed(102)
    return SimpleNamespace(cores=[
        torch.randn(ranks[k], n, ranks[k + 1], generator=rng, dtype=torch.float64)
        for k, n in enumerate(shape)
    ])


class BoundedSketchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_grouped_factories_agree_across_batch_boundaries(self):
        shape, rank = (2, 3, 12), 8
        x = random_tt(shape, (1, 3, 2, 1))
        for blocks in (2, 6, 8):  # no full group, complete groups, groups with a tail
            rows = rank * blocks
            reference = _original.make_sketch("btts_grouped", shape, rows, 73, rank)
            for method, budget in [("btts_grouped_r8", 1), ("btts_grouped", 2**20)]:
                with self.subTest(blocks=blocks, method=method):
                    sketch = make_bounded_sketch(method, shape, rows, 73,
                                                 max_workspace_bytes=budget, block_rank=rank)
                    for key, value in reference.metadata.items():
                        self.assertEqual(sketch.metadata[key], value)
                    for original, bounded in zip(reference.cores, sketch.cores):
                        self.assertTrue(torch.equal(original, bounded))
                    torch.testing.assert_close(sketch.apply(x), reference.apply(x),
                                               rtol=2e-12, atol=2e-12)
                    self.assertEqual(sketch.metadata["last_apply_batched"], budget == 1)
        with self.assertRaisesRegex(ValueError, "1 <= block_rank"):
            make_bounded_sketch("btts_grouped_r8", (2, 8), 48, 73)

    def test_same_factors_and_forced_batches(self):
        for shape, ranks in [((3,), (1, 1)), ((2, 3), (1, 3, 1)),
                             ((2, 3, 4, 2), (1, 3, 5, 2, 1))]:
            x = random_tt(shape, ranks)
            for method in ["kr", "ttstack_r2", "ttstack_r4", "sequential"]:
                with self.subTest(shape=shape, method=method):
                    original = _original.make_sketch(method, shape, 24, 37)
                    bounded = make_bounded_sketch(method, shape, 24, 37, max_workspace_bytes=1)
                    first = original.factors if method == "kr" else original.cores
                    second = bounded.factors if method == "kr" else bounded.cores
                    for a, b in zip(first, second):
                        self.assertTrue(torch.equal(a, b))
                    torch.testing.assert_close(bounded.apply(x), original.apply(x), rtol=1e-12, atol=1e-12)
                    self.assertEqual(bounded.storage_bytes, original.storage_bytes)
                    self.assertFalse(bounded.metadata["last_apply_workspace_target_met"])
                    if method != "sequential":
                        self.assertTrue(bounded.metadata["last_apply_batched"])

    def test_small_inputs_use_original_apply(self):
        x = random_tt((2, 3, 2), (1, 3, 4, 1))
        for method, cls in [("kr", _original.KhatriRaoSketch),
                            ("ttstack_r4", _original.TTStackSketch)]:
            with self.subTest(method=method):
                bounded = make_bounded_sketch(method, x.cores[0].shape[1:2] + (3, 2), 24, 53)
                actual = cls.apply
                with patch.object(cls, "apply", autospec=True, side_effect=actual) as called:
                    y = bounded.apply(x)
                self.assertEqual(called.call_count, 1)
                self.assertFalse(bounded.metadata["last_apply_batched"])
                self.assertTrue(bounded.metadata["last_apply_workspace_target_met"])
                self.assertEqual(tuple(y.shape), (24,))

    def test_feasible_budget_is_respected(self):
        shape, ranks, budget = (3, 3, 3, 3), (1, 8, 9, 7, 1), 16000
        x = random_tt(shape, ranks)
        for method in ["kr", "ttstack_r2", "ttstack_r4"]:
            with self.subTest(method=method):
                bounded = make_bounded_sketch(method, shape, 96, 13, max_workspace_bytes=budget)
                reference = _original.make_sketch(method, shape, 96, 13)
                torch.testing.assert_close(bounded.apply(x), reference.apply(x), rtol=1e-12, atol=1e-12)
                self.assertTrue(bounded.metadata["last_apply_batched"])
                self.assertLessEqual(bounded.metadata["last_apply_max_temp_prediction_bytes"], budget)
                self.assertTrue(bounded.metadata["last_apply_workspace_target_met"])

    def test_validation_and_private_rng(self):
        torch.manual_seed(123)
        before = torch.random.get_rng_state().clone()
        sk = make_bounded_sketch("kr", (2, 3), 12, 63)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        with self.assertRaises(ValueError):
            make_bounded_sketch("kr", (2, 3), 12, 63, max_workspace_bytes=0)
        with self.assertRaises(ValueError):
            make_bounded_sketch("ttstack_r4", (2, 3), 13, 63)
        with self.assertRaises(ValueError):
            make_bounded_sketch("unknown", (2, 3), 12, 63)
        with self.assertRaises(TypeError):
            sk.apply([torch.ones(1, 2, 1), torch.ones(1, 3, 1)])
        with self.assertRaises(ValueError):
            sk.apply(random_tt((3, 2), (1, 2, 1)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
