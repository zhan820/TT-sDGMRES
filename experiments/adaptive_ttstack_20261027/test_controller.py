"""Small numerical audits of exact history backfill and four solver arms.

The tests use Neumann n=4, d=3 and temporary owned cache directories.  They
do not alter controller/solver behavior or conceal their returned errors.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.neumann_papertruncation_20261024.shared import core, add_tt, torch
from experiments.neumann_papertruncation_20261024.problem import build_problem
from experiments.neumann_papertruncation_20261024.neumann_kernels import structured_action
from experiments.neumann_backward_pair_20261026.metrics import evaluate_tt
from experiments.adaptive_ttstack_20261027.controller import OuterController
from experiments.adaptive_ttstack_20261027.solver import solve, fused_operator_chain


def problem():
    data = build_problem(4, d=3, seed=2026)
    data["action"] = lambda x: structured_action(data, x)
    data["_abnorm"] = core.norm_tt(data["action"](data["b"]))
    # The solver has no access to the manufactured reference or null vector.
    return {k: v for k, v in data.items() if k not in {"reference", "q"}}


def config(method, rank=4, **overrides):
    result = dict(sketch_method=method, rows=64, initial_rows=16,
                  block_rank=rank, rank_candidates=[rank], seed=17,
                  rank_cap=8, round_eps=1e-12, maxit=16, max_seconds=30,
                  stop_tol=1e-30, workspace_mib=64,
                  sketch_workspace_bytes=4*1024**2, oversampling=4,
                  quality_check_every=16, quality_rse_tol=1e6,
                  quality_patience=2, pilot_distortion_tol=1e6,
                  pilot_repeats=1, checkpoints=[])
    result.update(overrides)
    return result


def starting_direction(data):
    g = data["action"](data["b"])
    rounded = core.round_tt(g, 1e-12, 8)
    return g, core.scale_right(rounded, 1/core.norm_tt(rounded))


def next_direction(data, v):
    image = data["action"](v)
    coef = core.inner_tt(v, image)
    w = core.round_tt(add_tt(image, core.scale_left(v, -coef)), 1e-12, 8)
    nw = core.norm_tt(w)
    if not math.isfinite(nw) or nw <= 0:
        raise FloatingPointError(f"Unexpected test-basis breakdown: norm={nw}")
    return core.scale_right(w, 1/nw)


class ControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def check_workspace(self, phase, amount):
        self.assertLessEqual(amount, 64*1024**2, msg=f"{phase}: {amount} bytes")

    def assert_close(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=8e-12, atol=8e-13)

    def test_repeated_growth_exact_historical_columns_rhs_and_cached_cores(self):
        for method, rank in (("kr_adaptive", 4), ("otts_adaptive", 4),
                             ("otts_adaptive", 8)):
            with self.subTest(method=method, rank=rank), tempfile.TemporaryDirectory(
                    prefix="ttstack_controller_audit_") as temporary:
                data = problem()
                g, v = starting_direction(data)
                controller = OuterController(data, config(method, rank),
                                             Path(temporary)/"basis",
                                             self.check_workspace, data["action"],
                                             fused_operator_chain)
                rhs = controller.setup(g, v)
                columns, inputs = [], []
                for iteration in range(1, 13):
                    inputs.append(core.TTN(tuple(c.clone() for c in v.cores)))
                    image, rhs = controller.column(iteration, v, columns, rhs)
                    columns.append(image)
                    # Recompute every column through the complete current map;
                    # this is independent of the incremental concatenation.
                    for old, vector in zip(columns, inputs):
                        direct = fused_operator_chain(controller.sketch,
                            data["operator_cores"], vector, data["index"]+1)
                        self.assert_close(old, direct)
                    self.assert_close(rhs, controller.sketch.apply(g))
                    for filename, vector in zip(controller.files, inputs):
                        payload = torch.load(filename, map_location="cpu", weights_only=True)
                        self.assertIsInstance(payload, tuple)
                        self.assertEqual(len(payload), len(vector.cores))
                        self.assertTrue(all(torch.equal(a, b)
                                            for a, b in zip(payload, vector.cores)),
                                        "Historical cache must contain exact basis TT cores")
                    v = next_direction(data, v)
                self.assertEqual([(e["old_rows"], e["new_rows"])
                                  for e in controller.events], [(16, 32), (32, 64)])
                self.assertEqual([e["historical_columns"] for e in controller.events], [4, 8])
                self.assertEqual(controller.backfill_projection_calls, 12)
                self.assertGreater(controller.basis_bytes_read, 0)
                self.assertEqual(controller.sketch.rows, 64)
                controller.cleanup()
                self.assertTrue(all(not path.exists() for path in controller.files))

    def test_failed_pilot_rechecks_growth_and_reports_unresolved_at_cap(self):
        with tempfile.TemporaryDirectory(prefix="ttstack_pilot_audit_") as temporary:
            data = problem()
            g, v = starting_direction(data)
            cfg = config("otts_adaptive", rank_candidates=[4, 8],
                         pilot_distortion_tol=1e-14)
            controller = OuterController(data, cfg, Path(temporary)/"basis",
                                         self.check_workspace, data["action"], fused_operator_chain)
            rhs = controller.setup(g, v)
            self.assertTrue(controller.trials)
            self.assertTrue(all(not t["quality_passed"] for t in controller.trials))
            self.assertFalse(controller.selected_pilot["quality_passed"])
            self.assertEqual(controller.sketch.rows, 64)
            self.assertEqual(controller.selected_pilot["rows"], 64)
            self.assertEqual([(e["old_rows"], e["new_rows"])
                              for e in controller.events], [(16, 32), (32, 64)])
            self.assertTrue(all(e["iteration"] == 0 and e["reason"] == "pilot_quality_retry"
                                for e in controller.events))
            _, rhs = controller.column(1, v, [], rhs)
            self.assertEqual(controller.sketch.rows, 64)
            self.assertFalse(controller.selected_pilot["quality_passed"])
            self.assertEqual(len(controller.events), 2)
            self.assert_close(rhs, controller.sketch.apply(g))
            # Check the final diagnostic independently using the complete map.
            directions = [v]
            for _ in range(2):
                directions.append(next_direction(data, directions[-1]))
            images = [g]
            for vector in directions:
                images.append(data["action"](data["action"](vector)))
            norms = torch.tensor([core.norm_tt(z) for z in images], dtype=torch.float64)
            gram = torch.tensor([[core.inner_tt(a, b) for b in images] for a in images],
                                dtype=torch.float64)/(norms[:, None]*norms[None, :])
            ev, vectors = torch.linalg.eigh(gram)
            keep = ev > max(1e-10*float(ev[-1]), 1e-13)
            transform = vectors[:, keep]/torch.sqrt(ev[keep])[None, :]
            projected = torch.stack([controller.sketch.apply(z) for z in images], dim=1)
            q = (projected/norms[None, :])@transform
            eigenvalues = torch.linalg.eigvalsh(q.T@q)
            distortion = float(torch.max(torch.abs(eigenvalues-1)))
            self.assertAlmostEqual(controller.selected_pilot["distortion"], distortion, places=8)
            print("\n  Failed-pilot retry reached cap honestly:",
                  [(e["new_rows"], e["distortion"]) for e in controller.events],
                  "quality_passed=", controller.selected_pilot["quality_passed"])
            controller.cleanup()

    def test_four_solver_arms_identical_basis_prefix_and_finite_actual_eta(self):
        data = problem()
        results = {}
        with tempfile.TemporaryDirectory(prefix="ttstack_four_arm_audit_") as temporary:
            for method in ("kr_fixed", "otts_fixed", "kr_adaptive", "otts_adaptive"):
                candidate, history, summary = solve(
                    data, config(method), Path(temporary)/method/"stta", monitor=None)
                for key in ("error", "recovery_error", "audit_error", "cleanup_error",
                            "metadata_write_error"):
                    self.assertIsNone(summary.get(key), msg=f"{method}: {key}: {summary.get(key)}")
                self.assertNotIn(summary["status"], {"error", "resource_limit", "time_limit"},
                                 msg=f"{method}: {summary}")
                self.assertIsNotNone(candidate, msg=f"{method}: {summary}")
                self.assertGreater(len(history), 0)
                self.assertTrue(all(row["sketched_residual"] is not None and
                                    math.isfinite(row["sketched_residual"]) for row in history))
                metric = evaluate_tt(candidate, data)
                self.assertTrue(all(math.isfinite(float(value)) for value in metric.values()),
                                msg=f"{method}: actual metrics={metric}")
                self.assertGreaterEqual(metric["spectral_backward_error"], 0.)
                hashes = summary["adaptive_outer"]["basis_sha256"]
                self.assertEqual(len(hashes), len(history))
                results[method] = (hashes, summary, metric)
                print(f"\n  {method}: k={len(history)}, status={summary['status']}, "
                      f"eta={metric['spectral_backward_error']:.6e}, "
                      f"rows={summary['rows']}, R={summary['block_rank']}")
            reference = results["kr_fixed"][0]
            for method, (hashes, summary, metric) in results.items():
                common = min(len(reference), len(hashes))
                self.assertEqual(hashes[:common], reference[:common],
                                 msg=f"Krylov basis changed for arm {method}")
                if method.endswith("adaptive"):
                    self.assertEqual(len(summary["adaptive_outer"]["growth_events"]), 2)
                    self.assertEqual(summary["rows"], 64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
