"""Small multidimensional rank-cap integration checks, never formal runs.

Single-core test vectors have no internal TT bonds and cannot exercise a rank
cap. These tests use 4 x 4 x 4 vectors, caps 2/3, and dense/sketched oracles only
at that small size. Existing experiment output directories are never touched.
"""
from __future__ import annotations

import contextlib
import copy
import io
import tempfile
import unittest
from unittest.mock import patch

from .. import backend, solvers, hessenberg_baseline
from ..backend import core, torch, np, la, apply_mpo, make_sketch
from ..cases import build_case
from ..config import DEFAULT_SOLVER


def settings(**overrides):
    config = dict(max_iterations=4, cycle_length=2, sketch_rows=32,
                  auxiliary_rows=32, sketch_block_rank=2, seed=197,
                  tolerance=1e-14, basis_round_tolerance=1e-12,
                  update_round_tolerance=1e-12, image_round_tolerance=1e-12,
                  max_seconds=30., max_restarts=4, max_tt_rank=2,
                  white_threshold=1e10, restart_threshold=1e12,
                  rescue_after_restarts=1)
    config.update(overrides)
    return config


def small_problem():
    return build_case("neumann", dict(n=4, d=3, seed=123, reference_terms=4))


def dense(x):
    return x.dense().reshape(-1).detach().cpu().numpy()


class RecordingRounder:
    def __init__(self, delegate, kind, seed, records):
        self.delegate, self.kind, self.seed = delegate, kind, int(seed)
        self.records = records

    def __getattr__(self, name):
        return getattr(self.delegate, name)

    def _record(self, operation, vectors, output):
        self.records.append(dict(kind=self.kind, seed=self.seed,
                                 operation=operation, inputs=list(vectors),
                                 output=output, output_rank=max(output.ranks),
                                 info=copy.deepcopy(self.delegate.last_info)))
        return output

    def round(self, x, eps):
        return self._record("round", [x], self.delegate.round(x, eps))

    def sum_round(self, vectors, weights, eps):
        vectors, weights = list(vectors), list(weights)
        return self._record("sum_round", vectors,
                            self.delegate.sum_round(vectors, weights, eps))


def recording_factory(records):
    original = backend.make_rounder

    def make(kind, seed, config):
        return RecordingRounder(original(kind, seed, config), kind, seed, records)
    return make


class RankCapIntegrationTests(unittest.TestCase):
    def test_all_three_methods_cap_every_round_and_returned_iterate(self):
        problem = small_problem()
        for cap in (2, 3):
            for method in solvers.METHODS:
                with self.subTest(cap=cap, method=method):
                    records, observed_ranks = [], []

                    def observer(candidate, row):
                        observed_ranks.append(max(candidate.ranks))

                    implementation = hessenberg_baseline if method == "tt_dgmres" else solvers
                    with patch.object(implementation, "make_rounder", recording_factory(records)):
                        result = solvers.solve(problem, method, settings(max_tt_rank=cap), observer)
                    summary = result["summary"]
                    self.assertIsNone(summary["error"], summary)
                    self.assertTrue(records)
                    self.assertTrue(observed_ranks)
                    self.assertLessEqual(max(observed_ranks), cap)
                    self.assertLessEqual(max(result["solution"].ranks), cap)
                    self.assertLessEqual(summary["peak_basis_rank"], cap)
                    self.assertTrue(all(r["output_rank"] <= cap for r in records))
                    self.assertTrue(all(row["basis_rank"] <= cap for row in result["history"]))
                    self.assertEqual(summary["max_tt_rank"], cap)
                    self.assertTrue(any(r["info"]["forced_rank_cap_acceptance"] for r in records))
                    self.assertGreater(summary["rounder_stats"]["forced_rank_cap_acceptances"], 0)
                    self.assertGreater(summary["actual_update_rounding"]["calls"], 0)
                    self.assertGreater(summary["diagnostic_update_rounding"]["calls"], 0)
                    if method == "tt_dgmres":
                        self.assertIsNone(summary["image_rounder_stats"])
                        self.assertEqual(summary["least_squares"], "Arnoldi_Hessenberg_product")
                        self.assertTrue(summary["least_squares_has_Arnoldi_truncation"])
                        self.assertTrue(all(row["image_rounding_stats"] is None
                                            for row in result["history"]))

    def test_seed_compression_preserves_true_sketch_rhs_on_each_restart(self):
        # With one direction per cycle there is no next-direction generation.
        # Every basis-round call is therefore the compressed starting vector.
        problem, records = small_problem(), []
        config = settings(max_iterations=3, cycle_length=1,
                          rescue_after_restarts=99, max_tt_rank=2)
        for method in ("sketched_standard", "accelerated"):
            with self.subTest(method=method):
                records.clear()
                method_config = dict(config)
                if method == "sketched_standard":
                    method_config["max_iterations"] = 1
                with patch.object(solvers, "make_rounder", recording_factory(records)):
                    result = solvers.solve(problem, method, method_config)
                self.assertIsNone(result["summary"]["error"], result["summary"])
                seed_calls = [r for r in records
                              if r["seed"] == 197 + 307 and r["operation"] == "round"]
                self.assertEqual(len(seed_calls), len(result["history"]))
                S = make_sketch(problem["shape"], 32, 197 + 101, 2)
                for row, call in zip(result["history"], seed_calls):
                    original_g, compressed_g = call["inputs"][0], call["output"]
                    self.assertGreater(max(original_g.ranks), 2)
                    v = compressed_g.scaled(1. / float(core.ttn_norm(compressed_g)))
                    image = v
                    for _ in range(problem["index"] + 1):
                        image = apply_mpo(problem["operator_cores"], image)
                    w = S.apply(image).detach().cpu().numpy()
                    rhs = S.apply(original_g).detach().cpu().numpy()
                    wrong_rhs = S.apply(compressed_g).detach().cpu().numpy()
                    self.assertGreater(float(la.norm(rhs - wrong_rhs)), 1e-5)
                    coefficient = float(np.dot(w, rhs) / np.dot(w, w))
                    expected_residual = float(la.norm(w * coefficient - rhs))
                    self.assertAlmostEqual(row["ls_residual_norm"], expected_residual, places=10)
                    self.assertFalse(row["next_basis_generated"])
                    self.assertIsNotNone(row["seed_rounding"])
                if method == "accelerated":
                    self.assertEqual(result["summary"]["completed_restarts"], 2)
                    self.assertEqual(len(result["summary"]["seed_rounding_audits"]), 3)

    def test_requested_restart_does_not_round_an_unused_next_direction(self):
        result = solvers.solve(small_problem(), "accelerated", settings(
            max_iterations=5, cycle_length=2, max_tt_rank=2))
        self.assertIsNone(result["summary"]["error"], result["summary"])
        restart_rows = [r for r in result["history"]
                        if any(e.startswith("restart_") for e in r["events"])]
        self.assertEqual(len(restart_rows), 2)
        self.assertTrue(all(not r["next_basis_generated"] for r in restart_rows))
        self.assertTrue(result["history"][0]["next_basis_generated"])
        self.assertFalse(result["history"][-1]["next_basis_generated"])
        self.assertIn("pinv_top_q", [r["orthogonalization"] for r in result["history"]])

    def test_update_logs_keep_forced_truncation_and_tolerance_gap(self):
        for method in solvers.METHODS:
            with self.subTest(method=method):
                result = solvers.solve(small_problem(), method, settings())
                self.assertIsNone(result["summary"]["error"], result["summary"])
                histories = result["history"]
                for row in histories:
                    self.assertIn("update_rounding", row)
                    self.assertIn("tolerance_unmet_calls", row["update_rounding"]["stats"])
                groups = [result["summary"]["actual_update_rounding"],
                          result["summary"]["diagnostic_update_rounding"]]
                self.assertGreater(sum(g["forced_rank_cap_acceptances"] for g in groups), 0)
                self.assertGreater(sum(g["tolerance_unmet_calls"] for g in groups), 0)
                actual_audits = result["summary"]["actual_update_audits"]
                for key in ("calls", "rank_cap_hits", "forced_rank_cap_acceptances", "tolerance_unmet_calls"):
                    self.assertEqual(result["summary"]["actual_update_rounding"][key],
                                     sum(a["stats"].get(key, 0) for a in actual_audits))
                for row in histories:
                    info = row["update_rounding"]["last_info"]
                    if info.get("forced_rank_cap_acceptance"):
                        if method == "accelerated":
                            self.assertIs(info["empirical_tolerance_met"], False)
                            self.assertIs(info["certified_probability_bound"], False)
                        else:
                            # A local cap-trigger need not imply the GLOBAL
                            # eps budget is exceeded; only assert the recorded
                            # final criterion agrees with its discarded energy.
                            self.assertEqual(info["tolerance_met"],
                                             info["relative_error"] <= info["requested_tolerance"])

    def test_accelerated_restart_is_fused_but_final_candidate_is_sequential(self):
        problem, records = small_problem(), []
        with patch.object(solvers, "make_rounder", recording_factory(records)):
            result = solvers.solve(problem, "accelerated", settings(
                max_iterations=5, cycle_length=2, max_tt_rank=2))
        summary = result["summary"]
        self.assertIsNone(summary["error"], summary)
        self.assertEqual(summary["solution_assembly"], "sequential_TT_round")
        self.assertEqual(summary["restart_assembly"], "fused_adaptive_sum_round")
        seed0 = 197 + 401
        sequential = [r for r in records if 1 <= r["seed"] - seed0 <= 5]
        fused = [r for r in records if 1 <= r["seed"] - seed0 - 1_000_003 <= 5]
        self.assertTrue(sequential)
        self.assertEqual(len(fused), summary["completed_restarts"])
        self.assertTrue(all(r["operation"] == "sum_round" and len(r["inputs"]) == 2
                            for r in sequential))
        # Each two-step cycle restarts by one base-plus-two-directions sum.
        self.assertTrue(all(len(r["inputs"]) == 3 for r in fused))
        self.assertTrue(all(r["output_rank"] <= 2 for r in sequential + fused))
        restart_audits = [a for a in summary["actual_update_audits"] if a.get("purpose") == "restart"]
        self.assertEqual(len(restart_audits), summary["completed_restarts"])
        self.assertTrue(all(a["stats"]["calls"] == 1 for a in restart_audits))
        last_sequential = [r for r in sequential if r["seed"] == seed0 + summary["returned_iteration"]]
        np.testing.assert_array_equal(dense(result["solution"]), dense(last_sequential[-1]["output"]))

    def test_effective_cap_defaults_and_adaptive_minimum(self):
        self.assertEqual(DEFAULT_SOLVER["max_tt_rank"], 1000)
        self.assertEqual(backend.effective_rank_cap({}, "deterministic"), 1000)
        self.assertEqual(backend.effective_rank_cap({}, "adaptive"), 1000)
        for global_cap, adaptive_cap, expected in ((3, 2, 2), (2, 3, 2), (None, 2, 2)):
            with self.subTest(global_cap=global_cap, adaptive_cap=adaptive_cap):
                config = settings(max_tt_rank=global_cap, adaptive_max_rank=adaptive_cap)
                self.assertEqual(backend.make_rounder("adaptive", 91, config).max_rank, expected)
                result = solvers.solve(small_problem(), "accelerated", config)
                self.assertIsNone(result["summary"]["error"], result["summary"])
                self.assertEqual(result["summary"]["max_tt_rank"], expected)
                self.assertLessEqual(max(result["solution"].ranks), expected)
                self.assertTrue(all(r["basis_rank"] <= expected for r in result["history"]))
        self.assertEqual(backend.effective_rank_cap(dict(max_tt_rank=3, adaptive_max_rank=2),
                                                   "deterministic"), 3)

    def test_cli_default_and_explicit_rank_cap_reach_solver(self):
        from .. import run

        class StopBeforeSolve(BaseException):
            pass

        captured = []

        def stop(problem, method, config, observer=None):
            captured.append(dict(config))
            raise StopBeforeSolve()

        for extras, expected in (([], 1000), (["--max-tt-rank", "3"], 3),
                                 (["--max-tt-rank", "3", "--set", "adaptive_max_rank=2"], 3)):
            with self.subTest(extras=extras), tempfile.TemporaryDirectory(prefix="tt_rank_cap_cli_") as folder:
                argv = ["--case", "neumann", "--methods", "accelerated", "--n", "4", "--d", "3",
                        "--max-iterations", "1", "--out", folder] + extras
                with patch.object(run, "solve", side_effect=stop), contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(StopBeforeSolve):
                        run.main(argv)
                self.assertEqual(captured[-1]["max_tt_rank"], expected)
                if "--set" in extras:
                    self.assertEqual(backend.effective_rank_cap(captured[-1], "adaptive"), 2)

    def test_cap_does_not_silently_modify_a_converged_input_x0(self):
        # x0 is supplied data, not a rounding output. The sketch solvers retain
        # it when the transformed residual is zero. The paper baseline instead
        # explicitly returns the zero Drazin solution when A**a b is zero.
        problem = small_problem()
        problem["operator_cores"] = tuple(
            (torch.zeros((n, n), dtype=torch.float64) if mu == 0 else torch.eye(n, dtype=torch.float64))
            .reshape(1, n, n, 1) for mu, n in enumerate(problem["shape"]))
        problem["index"] = 1
        problem["x0"] = problem["b"]
        self.assertGreater(max(problem["x0"].ranks), 2)
        for method in solvers.METHODS:
            with self.subTest(method=method):
                result = solvers.solve(problem, method, settings())
                self.assertIsNone(result["summary"]["error"], result["summary"])
                if method == "tt_dgmres":
                    self.assertEqual(result["summary"]["status"], "zero_transformed_rhs")
                    np.testing.assert_array_equal(dense(result["solution"]), np.zeros(64))
                else:
                    self.assertEqual(result["summary"]["status"], "zero_transformed_residual")
                    np.testing.assert_array_equal(dense(result["solution"]), dense(problem["x0"]))
                self.assertIn("input x0 are not capped", result["summary"]["rank_cap_scope"])


if __name__ == "__main__":
    unittest.main()
