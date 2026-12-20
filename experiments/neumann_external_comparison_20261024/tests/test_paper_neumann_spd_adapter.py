"""Small exact-target oracle and wrapper clock regression checks."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from experiments.five_case_comparison_20261023.backend import core, torch, apply_mpo
from experiments.five_case_comparison_20261023.cases.neumann import build
from experiments.neumann_external_comparison_20261024 import paper_neumann_spd_adapter as adapter


class PublishedNeumannSPDTests(unittest.TestCase):
    def test_spd_adaptation_has_original_drazin_target(self):
        problem = build(n=3, d=2)
        captured = {}
        def native(adapted, config, observer):
            captured.update(adapted)
            return dict(summary=dict(algorithm_seconds=.1, wall_seconds=.1, setup_seconds=.01,
                                     source_deviations=["Drazin transformed-system adaptation B=A^(a+1),c=A^a b"]),
                        history=[], solution=adapted["b"])
        with patch.object(adapter, "_solve_published", side_effect=native):
            result = adapter.solve(problem, {})
        self.assertEqual(captured["index"], 0)
        Gx = apply_mpo(captured["operator_cores"], problem["reference"]).dense()
        self.assertLess(float(torch.linalg.norm(Gx-captured["b"].dense())), 1e-12)
        self.assertEqual(problem["index"], 1)
        self.assertFalse(result["summary"]["constraint"]["reference_used"])

    def test_real_small_solve_targets_zero_mean_solution(self):
        problem = build(n=3, d=2)
        result = adapter.solve(problem, dict(max_iterations=8, tolerance=1e-10,
                    basis_round_tolerance=1e-13, update_round_tolerance=1e-13,
                    sketch_rows=32, stta_rank=12, stta_oversampling=20, seed=61))
        self.assertIsNone(result["summary"]["error"])
        self.assertLess(float(torch.linalg.norm(result["solution"].dense()-problem["reference"].dense())), 1e-8)
        self.assertLess(abs(float(core.ttn_inner(problem["constant"], result["solution"]))), 1e-10)

    def test_observer_clocks_are_offset_once_even_when_native_overwrites(self):
        problem = build(n=3, d=2)
        native_row = dict(iteration=1, algorithm_seconds=2., elapsed_seconds=2.,
                          reconstruction_seconds=.1, reconstruction_charged_to_algorithm=True)
        presented_times = []
        def observer(candidate, row):
            presented_times.append(row["algorithm_seconds"])
            row["diagnostic_metric"] = 7.
            return row
        def native(adapted, config, callback):
            callback(adapted["b"], native_row)
            self.assertEqual(native_row["algorithm_seconds"], 2.)
            self.assertEqual(native_row["elapsed_seconds"], 2.)
            self.assertEqual(native_row["diagnostic_metric"], 7.)
            # Mirrors the source adapter updating the final clock on return.
            native_row["algorithm_seconds"] = 3.
            native_row["elapsed_seconds"] = 3.
            return dict(summary=dict(algorithm_seconds=3., wall_seconds=4., setup_seconds=.2),
                        history=[native_row], solution=adapted["b"])
        with patch.object(adapter, "_solve_published", side_effect=native):
            result = adapter.solve(problem, {}, observer)
        offset = result["summary"]["neumann_reformulation_seconds"]
        self.assertGreater(offset, 0.)
        self.assertAlmostEqual(presented_times[0], 2.+offset)
        self.assertAlmostEqual(result["history"][0]["algorithm_seconds"], 3.+offset)
        self.assertAlmostEqual(result["summary"]["algorithm_seconds"], 3.+offset)
        self.assertAlmostEqual(result["summary"]["wall_seconds"], 4.+offset)
        self.assertAlmostEqual(result["summary"]["setup_seconds"], .2+offset)
        self.assertEqual(result["history"][0]["reconstruction_seconds"], .1)


if __name__ == "__main__":
    unittest.main()
