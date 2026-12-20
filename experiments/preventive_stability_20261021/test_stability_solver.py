"""Small independent checks of the experimental stability solver contracts."""
from __future__ import annotations
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
import stability_solver as subject  # Backend runtime must precede numpy.
sys.path.insert(0, str(subject.ROOT / "experiments/sketch_scaling_20261018"))
from bounded_sketches import make_bounded_sketch
from problems import setup_problem
import numpy as np
import scipy.linalg as la
from threadpoolctl import threadpool_limits


def dense(v):
    value = v.cores[0][0]
    for core in v.cores[1:]:
        value = subject.common.torch.tensordot(value, core, dims=([-1], [0]))
    return value[..., 0].reshape(-1).numpy()


class StabilityTests(unittest.TestCase):
    def test_omp_scaled_dictionary_and_subset_least_squares(self):
        rng = np.random.default_rng(91)
        q, _ = np.linalg.qr(rng.normal(size=(40, 8)))
        matrix = q * np.array([.1, 10, 1, 4, 2, 5, 9, .3])
        target = 5*q[:, 2]-4*q[:, 6]+3*q[:, 0]+2*q[:, 4]
        coeff, chosen, info = subject._omp_select(matrix, target, 4)
        self.assertEqual(list(chosen), [2, 6, 0, 4])
        np.testing.assert_allclose(matrix @ coeff, target, atol=1e-13)
        self.assertEqual(info['selection_rank'], 4)

    def test_preventive_switch_preserves_basis_and_one_round_per_step(self):
        result = subject.solve(self.problem, self.sketch, seed=20261018,
                               method='early_omp', auxiliary_sketch=self.aux,
                               maxit=8, tol=1e-25, check_every=1,
                               select_threshold=2, white_threshold=1e50,
                               restart_threshold=1e60)
        events = [e for e in result['events'] if e['event']=='preventive_selection_activated']
        self.assertEqual(len(events), 1)
        self.assertEqual(result['summary']['completed_restarts'], 0)
        self.assertEqual(result['summary']['counts']['round'], 7)
        self.assertEqual(len(result['cycles'][0]['basis']), 8)
        self.assertTrue(any(h['basis_policy']=='omp_top_q' for h in result['history']))
        actual = np.column_stack([subject.common._as_numpy(self.aux.apply(v))
                                  for v in result['cycles'][0]['basis']])
        np.testing.assert_allclose(actual, result['cycles'][0]['B'], atol=1e-13)

    @classmethod
    def setUpClass(cls):
        subject.common.torch.set_num_threads(1)
        cls.threads = threadpool_limits(limits=1)
        cls.problem = setup_problem(5, 3, 103, "neumann")
        cls.sketch = make_bounded_sketch("otts_r8", cls.problem["shape"], 64, 107)
        cls.aux = make_bounded_sketch("otts_r8", cls.problem["shape"], 64, 7000110)

    def test_baseline_exact_arithmetic_and_counts(self):
        a = subject.original_solver.solve(self.problem, self.sketch, seed=20261018,
                                           maxit=8, tol=1e-25)
        b = subject.solve(self.problem, self.sketch, seed=20261018,
                          maxit=8, tol=1e-25, method="ell1")
        for field in ("sketched_relative_residual", "coefficient_norm", "coefficient_l1",
                      "sigma_max", "sigma_min", "numerical_ls_rank", "next_direction_norm"):
            self.assertEqual([row.get(field) for row in a["history"]],
                             [row.get(field) for row in b["history"]])
        self.assertEqual(a["summary"]["counts"], b["summary"]["counts"])
        np.testing.assert_array_equal(dense(a["reconstructions"][0]["solution"]),
                                      dense(b["reconstructions"][0]["solution"]))

    def test_whitened_solve_against_independent_dense_solution(self):
        rng = np.random.default_rng(1234)
        b = rng.normal(size=(40, 9))
        cache = subject.IncrementalSketchQR()
        for column in b.T:
            cache.append(column)
        w, rhs = rng.normal(size=(24, 9)), rng.normal(size=24)
        y, info = subject._least_squares(w, rhs, cache)
        oracle = np.linalg.lstsq(w, rhs, rcond=None)[0]
        np.testing.assert_allclose(y, oracle, rtol=2e-13, atol=2e-13)
        self.assertEqual(info["ls_coordinates"], "implicit_whitened")
        self.assertLess(info["auxiliary_condition"], 100)

    def test_whitening_rejects_rank_loss_before_triangular_solve(self):
        cache = subject.IncrementalSketchQR()
        cache.append(np.array([1.0, 0.0, 0.0]))
        cache.append(np.array([2.0, 0.0, 0.0]))
        with patch.object(subject.la, "solve_triangular", side_effect=AssertionError("must not invert")):
            answer, info = subject._least_squares(np.eye(2), np.ones(2), cache)
        self.assertIsNone(answer)
        self.assertTrue(info["auxiliary_rank_deficient"])

    def forced(self, method="rescue", **kwargs):
        return subject.solve(self.problem, self.sketch, seed=20261018, method=method,
                             auxiliary_sketch=self.aux, maxit=18, tol=1e-25,
                             check_every=2, white_threshold=1, restart_threshold=1,
                             stagnation_window=2, stagnation_ratio=0, white_wait=2,
                             **kwargs)

    def test_restart_from_actual_rounded_iterate_and_fixed_denominator(self):
        result = self.forced()
        self.assertEqual(result["summary"]["completed_restarts"], 2)
        self.assertTrue(result["summary"]["selective_rescue_activated"])
        self.assertEqual([c["orthogonalization"] for c in result["cycles"]],
                         ["ell1", "ell1", "pinv_top_q"])
        self.assertEqual(result["summary"]["physical_residual_checks_in_solver"], 0)
        g = self.problem["b"]
        for _ in range(self.problem["index"]):
            g = self.problem["action"](g)
        denominator = la.norm(subject.common._as_numpy(self.sketch.apply(g)))
        self.assertAlmostEqual(result["summary"]["fixed_stopping_normalizer"], denominator)
        for cycle in result["cycles"][1:]:
            x = cycle["base_solution"]
            g = subject.common.core.ttn_axpy(self.problem["b"], self.problem["action"](x), -1, eps=None)
            for _ in range(self.problem["index"]):
                g = self.problem["action"](g)
            oracle = dense(g)
            oracle /= la.norm(oracle)
            np.testing.assert_allclose(dense(cycle["basis"][0]), oracle, rtol=1e-10, atol=1e-11)
            projected = la.norm(subject.common._as_numpy(self.sketch.apply(g))) / denominator
            self.assertAlmostEqual(cycle["base_sketched_relative_residual"], projected)

    def test_convergence_checked_before_condition_trigger(self):
        result = subject.solve(self.problem, self.sketch, seed=1, method="rescue",
                               auxiliary_sketch=self.aux, maxit=10, tol=1.1,
                               check_every=1, white_threshold=1, restart_threshold=1)
        self.assertEqual(result["summary"]["iteration_status"], "sketch_tolerance_met")
        self.assertEqual(result["events"], [])
        self.assertEqual(result["summary"]["iterations"], 1)

    def test_whitening_leaves_basis_unchanged(self):
        baseline = subject.solve(self.problem, self.sketch, seed=20261018, method="ell1",
                                 maxit=12, tol=1e-25)
        whiten = subject.solve(self.problem, self.sketch, seed=20261018, method="whiten",
                               auxiliary_sketch=self.aux, maxit=12, tol=1e-25,
                               check_every=2, white_threshold=1)
        self.assertEqual(whiten["summary"]["whitening_activations"], 1)
        for before, after in zip(baseline["cycles"][0]["basis"], whiten["cycles"][0]["basis"]):
            np.testing.assert_array_equal(dense(before), dense(after))

    def test_restart_initialization_failure_never_reapplies_old_correction(self):
        power = subject.common._power
        def fail_restart(problem, vector, exponent, timer):
            if vector is not problem["b"]:
                raise RuntimeError("injected restart initialization failure")
            return power(problem, vector, exponent, timer)
        with patch.object(subject.common, "_power", side_effect=fail_restart):
            result = self.forced("restart")
        self.assertEqual(result["summary"]["completed_restarts"], 1)
        self.assertEqual(result["summary"]["iteration_error_phase"], "restart_initialization")
        self.assertEqual(len(result["cycles"]), 1)
        rec = result["reconstructions"][0]
        self.assertIsNotNone(rec["solution"])
        self.assertEqual(rec["solution_source"], "last_completed_restart")
        self.assertIsNone(rec["coefficient_sketched_relative_residual"])
        self.assertEqual(rec["final_round_stats"]["calls"], 0)

    def test_early_restart_does_not_require_stagnation(self):
        result = subject.solve(self.problem, self.sketch, seed=20261018, method="restart",
                               auxiliary_sketch=self.aux, maxit=12, tol=1e-25,
                               check_every=2, restart_threshold=1,
                               stagnation_window=10, stagnation_ratio=100,
                               restart_requires_stagnation=False, max_restarts=1)
        event = next(e for e in result["events"] if e["event"]=="restart_attempt")
        self.assertEqual(event["iteration"], 2)
        self.assertEqual(event["reason"], "condition_threshold")

    def test_guard_is_bounded_and_refreshes_actual_accepted_sketch(self):
        result = subject.solve(self.problem, self.sketch, seed=20261018, method="guarded",
                               auxiliary_sketch=self.aux, maxit=18, tol=1e-25,
                               white_threshold=1e100, restart_threshold=1e100,
                               guard_innovation=.99, guard_budgets=(4,8))
        self.assertIsNone(result["summary"]["iteration_error"])
        self.assertGreater(result["summary"]["guard_triggers"], 0)
        for row in result["history"]:
            if "guard_attempts" in row:
                self.assertLessEqual(len(row["guard_attempts"]), 2)
                self.assertGreaterEqual(row["guard_innovation_after"], row["guard_innovation_before"])
        for cycle in result["cycles"]:
            if cycle["B"] is not None:
                actual = np.column_stack([subject.common._as_numpy(self.aux.apply(v))
                                          for v in cycle["basis"]])
                np.testing.assert_allclose(cycle["B"], actual, rtol=0, atol=0)

    def test_restart_qr_preserves_actual_input_without_rounding_fallback(self):
        qr = subject.common.core._ttn_compact_qr
        records = []
        def observed(vector):
            before = dense(vector)
            result = qr(vector)
            records.append((before, dense(result)))
            return result
        with patch.object(subject.common.core, "_ttn_compact_qr", side_effect=observed):
            result = self.forced("restart", restart_canonicalize=True)
        self.assertGreater(len(records), 0)
        for before, after in records:
            np.testing.assert_allclose(after, before, rtol=2e-12, atol=2e-15)
        self.assertEqual(len(records), result["summary"]["completed_restarts"])
        self.assertEqual(result["summary"]["counts"]["restart_canonical_qr"], len(records))
        self.assertEqual(result["summary"]["local_round_stats"]["deterministic_rounding_fallbacks"], 0)
        self.assertTrue(all(s["deterministic_rounding_fallbacks"]==0
                            for s in result["summary"]["restart_round_stats"]))

    def test_jordan_restart_qr_residual_identity_for_indices_two_and_three(self):
        n = 4
        lap = np.diag([1., 2., 2., 1.]) - np.diag(np.ones(n-1), 1) - np.diag(np.ones(n-1), -1)
        spatial = (np.kron(lap, np.eye(n))+np.kron(np.eye(n), lap))/8
        for index, family in ((2, "jordan_neumann"), (3, "jordan3_neumann")):
            p = setup_problem(n, 3, 109, family)
            operator = (np.kron(np.eye(index), spatial)
                        + .2*np.kron(np.diag(np.ones(index-1), 1), np.eye(n*n)))
            x = p["reference"].scaled(.9)
            residual = subject.common.core.ttn_axpy(p["b"], p["action"](x), -1, eps=None)
            g = residual
            for _ in range(index):
                g = p["action"](g)
            compact = subject.common.core._ttn_compact_qr(g)
            oracle = np.linalg.matrix_power(operator, index) @ (dense(p["b"])-operator@dense(x))
            np.testing.assert_allclose(dense(g), oracle, rtol=5e-12, atol=5e-16)
            np.testing.assert_allclose(dense(compact), oracle, rtol=5e-12, atol=5e-16)


if __name__ == "__main__":
    unittest.main()
