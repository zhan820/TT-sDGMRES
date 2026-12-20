"""Integration checks for the paper-aligned external sketch path."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/sketch_comparison_20261018"))
sys.path.insert(0, str(ROOT / "experiments/sketch_scaling_20261018"))
import problem_solver as solver
from bounded_sketches import make_bounded_sketch
import torch
from threadpoolctl import threadpool_limits


def explicit(x):
    value = x.cores[0][0]
    for core in x.cores[1:]:
        value = torch.tensordot(value, core, dims=([-1], [0]))
    return value[..., 0].reshape(-1)


def apply_mpo(cores, x):
    result = []
    for h, g in zip(cores, x.cores):
        result.append(torch.einsum("aijb,cjd->acibd", h, g).reshape(
            h.shape[0] * g.shape[0], h.shape[1], h.shape[3] * g.shape[2]))
    return solver.core.TTN(result)


class SolverSyncTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exposed_operator_matches_existing_action(self):
        for family in ("neumann", "jordan_neumann"):
            p = solver.setup_problem(4, 4, 105, family)
            x = p["b"]
            for _ in range(3):
                torch.testing.assert_close(explicit(apply_mpo(p["operator_cores"], x)),
                                           explicit(p["action"](x)), rtol=2e-13, atol=2e-13)
                x = p["action"](x)

    def test_fused_preserves_basis_and_sketch_ls(self):
        for family in ("neumann", "jordan_neumann"):
            p = solver.setup_problem(4, 3, 102, family)
            common = dict(maxit=7, tol=1e-25, round_eps=1e-11, window=4,
                          seed=20261018, max_seconds=60)
            for method in ("ttstack_r4", "otts_r4"):
                traces = []
                results = []
                original = solver._next_basis
                for mode in ("assembled", "fused"):
                    vectors = []
                    def record(*args, **kwargs):
                        value, wn = original(*args, **kwargs)
                        if value is not None:
                            vectors.append([g.clone() for g in value.cores])
                        return value, wn
                    with patch.object(solver, "_next_basis", side_effect=record), \
                         patch.object(solver, "diagnose", side_effect=AssertionError("No solver residual check")):
                        result = solver.solve(p, make_bounded_sketch(method, p["shape"], 32, 107),
                                              image_contraction=mode, **common)
                    traces.append(vectors)
                    results.append(result)
                self.assertEqual(len(traces[0]), len(traces[1]))
                for va, vb in zip(*traces):
                    for ga, gb in zip(va, vb):
                        torch.testing.assert_close(ga, gb, rtol=0, atol=0)
                a, b = results
                torch.testing.assert_close(explicit(a["solution"]), explicit(b["solution"]),
                                           rtol=2e-7, atol=2e-9)
                self.assertEqual(a["summary"]["iterations"], b["summary"]["iterations"])
                self.assertEqual(b["summary"]["peak_unrounded_image_rank"], 0)
                self.assertFalse(b["summary"]["operator_images_materialized"])
                self.assertEqual(b["summary"]["physical_residual_checks_in_solver"], 0)
                self.assertEqual(b["summary"]["counts"]["matvec"], p["index"] + len(traces[1]))

    def test_auto_selects_new_path_only_for_otts(self):
        p = solver.setup_problem(3, 3, 102)
        for method, expected in (("ttstack_r4", "assembled"), ("otts_r4", "fused")):
            r = solver.solve(p, make_bounded_sketch(method, p["shape"], 16, 107),
                             maxit=2, round_eps=1e-9)
            self.assertEqual(r["summary"]["image_contraction"], expected)

    def test_legacy_apply_only_sketch_and_public_entry(self):
        from paper_synced_solver import solve_paper_synced
        p = solver.setup_problem(3, 3, 102)
        reference = make_bounded_sketch("ttstack_r4", p["shape"], 16, 107)
        r = solver.solve(p, SimpleNamespace(apply=reference.apply), maxit=2, round_eps=1e-9)
        self.assertEqual(r["summary"]["image_contraction"], "assembled")
        r = solve_paper_synced(p, rows=16, block_rank=4, maxit=2, round_eps=1e-9)
        self.assertEqual(r["summary"]["image_contraction"], "fused")
        self.assertEqual(r["summary"]["external_sketch"], "orthogonal_ttstack")
        self.assertTrue(r["sketch_metadata"]["orthogonal_cores"])
        self.assertGreater(r["summary"]["total_with_setup_seconds"], r["summary"]["total_seconds"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        unittest.main(verbosity=2)
