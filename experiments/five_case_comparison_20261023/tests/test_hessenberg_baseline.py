"""Dense-oracle verification of the manuscript's TT-DGMRES baseline."""
import math
import time
import unittest
from unittest.mock import patch

from ..backend import np, la, torch, core
from .. import hessenberg_baseline as baseline


def explicit(x):
    return x.dense().reshape(-1).numpy()


def settings(**changes):
    values = dict(max_iterations=3, tolerance=1e-14,
                  basis_round_tolerance=0., update_round_tolerance=0.,
                  max_seconds=30., seed=79)
    values.update(changes)
    return values


def one_mode_problem(a, repeated=False, x0=None):
    invertible = (2. * np.eye(7) if repeated else
                  np.diag(np.linspace(.8, 2.4, 7)))
    if a == 0:
        A = invertible
    else:
        nilpotent = np.diag(np.ones(a - 1), 1) if a > 1 else np.zeros((1, 1))
        A = la.block_diag(nilpotent, invertible)
    n = len(A)
    b = np.linspace(.3, 1.4, n)
    problem = dict(operator_cores=(torch.tensor(A).reshape(1, n, n, 1),),
        b=core.TTN([torch.tensor(b).reshape(1, n, 1)]), index=a, shape=(n,))
    if x0 is not None:
        problem["x0"] = core.TTN([torch.tensor(x0).reshape(1, n, 1)])
    return problem, A, b


def oracle(A, b, a, k, x0=None):
    x0 = np.zeros_like(b) if x0 is None else x0
    g = np.linalg.matrix_power(A, a) @ (b - A @ x0)
    columns, z = [], g.copy()
    for _ in range(k):
        columns.append(z)
        z = A @ z
    V, _ = la.qr(np.column_stack(columns), mode="economic")
    M = np.linalg.matrix_power(A, a + 1)
    y = la.lstsq(M @ V, g)[0]
    return x0 + V @ y


class HessenbergBaselineTests(unittest.TestCase):
    def test_indices_zero_one_three_match_dense_oracle_at_each_candidate(self):
        for a in (0, 1, 3):
            with self.subTest(index=a):
                problem, A, b = one_mode_problem(a)
                candidates = []
                result = baseline.solve_baseline(problem, settings(),
                    observer=lambda x, row: candidates.append(explicit(x)))
                self.assertIsNone(result["summary"]["error"])
                self.assertEqual(result["summary"]["iterations"], 3 + a)
                self.assertEqual(result["summary"]["completed_arnoldi_steps"], 3 + a)
                self.assertEqual(result["summary"]["warmup_steps_without_candidate"], a)
                self.assertEqual(result["summary"]["setup_operator_actions"], a)
                self.assertEqual(result["summary"]["history_count"], 3)
                self.assertEqual([r["iteration"] for r in result["history"]],
                                 list(range(a + 1, a + 4)))
                self.assertEqual([r["correction_dimension"] for r in result["history"]], [1, 2, 3])
                Aa = np.linalg.matrix_power(A, a)
                for k, (row, x) in enumerate(zip(result["history"], candidates), 1):
                    np.testing.assert_allclose(x, oracle(A, b, a, k), atol=3e-11, rtol=2e-11)
                    actual = la.norm(Aa @ (b - A @ x)) / la.norm(Aa @ b)
                    self.assertAlmostEqual(row["ls_relative_residual"], actual, delta=3e-12)
                np.testing.assert_allclose(explicit(result["solution"]), oracle(A, b, a, 3), atol=3e-11)

    def test_nonzero_start_matches_shifted_dense_problem(self):
        x0 = np.linspace(.01, .1, 8)
        problem, A, b = one_mode_problem(1, x0=x0)
        result = baseline.solve_baseline(problem, settings())
        self.assertIsNone(result["summary"]["error"])
        np.testing.assert_allclose(explicit(result["solution"]), oracle(A, b, 1, 3, x0), atol=3e-12)
        self.assertEqual(result["summary"]["setup_operator_actions"], 3)

    def test_multimode_tt_arnoldi_matches_dense_oracle(self):
        for a in (0, 1, 3):
            with self.subTest(index=a):
                _, left, _ = one_mode_problem(a)
                right = np.diag([1.3, 1.7])
                A = np.kron(left, right)
                shape = (len(left), 2)
                b = np.random.default_rng(91).normal(size=shape)
                problem = dict(operator_cores=(
                    torch.tensor(left).reshape(1, len(left), len(left), 1),
                    torch.tensor(right).reshape(1, 2, 2, 1)),
                    b=core.ttn_from_dense(b, eps=0.), index=a, shape=shape)
                result = baseline.solve_baseline(problem, settings())
                self.assertIsNone(result["summary"]["error"])
                self.assertEqual(result["summary"]["iterations"], 3 + a)
                np.testing.assert_allclose(explicit(result["solution"]),
                    oracle(A, b.reshape(-1), a, 3), atol=3e-11, rtol=3e-11)

    def test_invariant_subspace_breakdown_before_first_regular_candidate(self):
        problem, A, b = one_mode_problem(3, repeated=True)
        result = baseline.solve_baseline(problem, settings())
        self.assertEqual(result["summary"]["status"], "converged")
        self.assertEqual(result["summary"]["iterations"], 1)
        self.assertEqual(result["summary"]["correction_dimension"], 1)
        self.assertEqual(result["history"][0]["residual_model"], "invariant_subspace_H_power")
        self.assertIn("Arnoldi_breakdown", result["history"][0]["events"])
        expected = np.r_[np.zeros(3), b[3:] / 2.]
        np.testing.assert_allclose(explicit(result["solution"]), expected, atol=1e-14)
        self.assertFalse(result["history"][0]["next_basis_generated"])

    def test_zero_transformed_rhs_returns_zero_without_arnoldi(self):
        problem, A, _ = one_mode_problem(3)
        b = np.zeros(len(A))
        b[:3] = [1., 2., 3.]
        problem["b"] = core.TTN([torch.tensor(b).reshape(1, len(A), 1)])
        result = baseline.solve_baseline(problem, settings())
        self.assertEqual(result["summary"]["status"], "zero_transformed_rhs")
        self.assertEqual(result["summary"]["iterations"], 0)
        self.assertEqual(result["history"], [])
        np.testing.assert_array_equal(explicit(result["solution"]), np.zeros_like(b))

    def test_zero_operator_image_returns_breakdown_not_nan(self):
        # Deliberately underestimated index checks graceful unresolved breakdown.
        problem = dict(operator_cores=(torch.zeros((1, 3, 3, 1), dtype=torch.float64),),
            b=core.TTN([torch.ones((1, 3, 1), dtype=torch.float64)]), index=0, shape=(3,))
        result = baseline.solve_baseline(problem, settings())
        self.assertEqual(result["summary"]["status"], "breakdown")
        self.assertEqual(result["history"][0]["ls_relative_residual"], 1.)
        self.assertIsNone(result["summary"]["error"])
        self.assertTrue(np.isfinite(explicit(result["solution"])).all())

    def test_capped_start_uses_its_own_beta_and_reports_real_rhs_defect(self):
        n = 5
        diagonal = torch.arange(5., 0., -1., dtype=torch.float64)
        b = core.TTN([torch.eye(n, dtype=torch.float64).reshape(1, n, n),
                      torch.diag(diagonal).reshape(n, n, 1)])
        problem = dict(operator_cores=tuple(torch.eye(n, dtype=torch.float64).reshape(1, n, n, 1)
                       for _ in range(2)), b=b, index=0, shape=(n, n))
        result = baseline.solve_baseline(problem, settings(max_tt_rank=2))
        summary = result["summary"]
        self.assertIsNone(summary["error"])
        self.assertEqual(summary["status"], "converged")
        self.assertEqual(summary["initial_rhs_model"], "rank_capped_transformed_residual")
        self.assertAlmostEqual(summary["initial_true_beta"], math.sqrt(55.))
        self.assertAlmostEqual(summary["initial_model_beta"], math.sqrt(41.))
        self.assertAlmostEqual(summary["initial_rhs_truncation_error"], math.sqrt(14.))
        self.assertAlmostEqual(la.norm(explicit(b) - explicit(result["solution"])), math.sqrt(14.))
        self.assertLessEqual(max(result["solution"].ranks), 2)
        self.assertLess(result["history"][-1]["ls_relative_residual"], 1e-14)
        self.assertFalse(summary["observer_affects_stopping"])

    def test_observer_failure_and_fabricated_metrics_do_not_change_solve(self):
        problem, _, _ = one_mode_problem(1)
        clean = baseline.solve_baseline(problem, settings())
        def broken(x, row):
            raise RuntimeError("diagnostic-only failure")
        failed = baseline.solve_baseline(problem, settings(), broken)
        fake = baseline.solve_baseline(problem, settings(), lambda x, row: {"backward_error": 0.})
        for result in (failed, fake):
            self.assertEqual(result["summary"]["status"], clean["summary"]["status"])
            np.testing.assert_array_equal(explicit(result["solution"]), explicit(clean["solution"]))
        self.assertEqual(failed["summary"]["diagnostic_failures"], 3)
        self.assertTrue(all("diagnostic_error" in r for r in failed["history"]))

    def test_observer_and_nonterminal_reconstruction_time_are_excluded(self):
        problem, _, _ = one_mode_problem(1)
        def observer(x, row):
            time.sleep(.002)
        result = baseline.solve_baseline(problem, settings(), observer)
        s = result["summary"]
        self.assertGreaterEqual(s["diagnostic_seconds"], .005)
        self.assertGreater(s["diagnostic_reconstruction_seconds"], 0.)
        self.assertGreater(s["actual_update_seconds"], 0.)
        self.assertAlmostEqual(s["wall_seconds"] - s["algorithm_seconds"],
            s["diagnostic_seconds"] + s["diagnostic_reconstruction_seconds"], delta=.002)
        self.assertEqual([r["reconstruction_charged_to_algorithm"] for r in result["history"]],
                         [False, False, True])

    def test_resource_failure_returns_and_charges_previous_candidate(self):
        problem, _, _ = one_mode_problem(0)
        original = baseline.apply_mpo
        calls = 0
        def limited(*args):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise MemoryError("Synthetic third Arnoldi allocation limit")
            return original(*args)
        with patch.object(baseline, "apply_mpo", side_effect=limited):
            result = baseline.solve_baseline(problem, settings())
        self.assertEqual(result["summary"]["status"], "memory_limit")
        self.assertEqual(result["summary"]["iterations"], 2)
        self.assertEqual(result["summary"]["attempted_iterations"], 3)
        self.assertEqual(result["summary"]["returned_iteration"], 2)
        self.assertTrue(result["history"][-1]["reconstruction_charged_to_algorithm"])
        self.assertGreater(result["summary"]["actual_update_seconds"], 0.)

    def test_nonterminal_reconstruction_failures_do_not_change_iteration(self):
        problem, _, _ = one_mode_problem(0)
        clean = baseline.solve_baseline(problem, settings())
        original = baseline.make_rounder
        observed = []
        class FailedDiagnostic:
            def sum_round(self, *args):
                time.sleep(.002)
                raise MemoryError("Synthetic diagnostic reconstruction limit")
        def make(kind, seed, config):
            return FailedDiagnostic() if seed in (79 + 401 + 1, 79 + 401 + 2) else original(kind, seed, config)
        def observer(x, row):
            self.assertIsNotNone(x)
            observed.append(row["iteration"])
            return {"backward_error": 123.}
        with patch.object(baseline, "make_rounder", side_effect=make):
            result = baseline.solve_baseline(problem, settings(), observer)
        self.assertEqual(result["summary"]["status"], clean["summary"]["status"])
        self.assertIsNone(result["summary"]["error"])
        np.testing.assert_array_equal(explicit(result["solution"]), explicit(clean["solution"]))
        self.assertEqual([r["ls_relative_residual"] for r in result["history"]],
                         [r["ls_relative_residual"] for r in clean["history"]])
        self.assertEqual(observed, [3])
        self.assertEqual(result["summary"]["diagnostic_reconstruction_failures"], 2)
        self.assertGreaterEqual(result["summary"]["diagnostic_reconstruction_seconds"], .004)
        for row in result["history"][:2]:
            self.assertIn("diagnostic_reconstruction_error", row)
            self.assertIsNone(row["backward_error"])
            self.assertFalse(row["reconstruction_charged_to_algorithm"])

    def test_final_reconstruction_failure_returns_last_successful_not_last_history(self):
        problem, _, _ = one_mode_problem(0)
        first = baseline.solve_baseline(problem, settings(max_iterations=1))
        original = baseline.make_rounder
        class FailedUpdate:
            def sum_round(self, *args):
                raise MemoryError("Synthetic reconstruction failure")
        def make(kind, seed, config):
            return FailedUpdate() if seed in (79 + 401 + 2, 79 + 401 + 3) else original(kind, seed, config)
        with patch.object(baseline, "make_rounder", side_effect=make):
            result = baseline.solve_baseline(problem, settings())
        self.assertEqual(result["summary"]["status"], "memory_limit")
        self.assertEqual(result["summary"]["returned_iteration"], 1)
        self.assertEqual(result["summary"]["returned_correction_dimension"], 1)
        self.assertEqual(result["history"][-1]["iteration"], 2)
        self.assertEqual(result["summary"]["diagnostic_reconstruction_failures"], 1)
        self.assertTrue(result["history"][0]["reconstruction_charged_to_algorithm"])
        self.assertFalse(result["history"][1]["reconstruction_charged_to_algorithm"])
        np.testing.assert_array_equal(explicit(result["solution"]), explicit(first["solution"]))

    def test_time_limit_after_missing_candidate_returns_previous_success(self):
        problem, _, _ = one_mode_problem(0)
        first = baseline.solve_baseline(problem, settings(max_iterations=1))
        original_make, original_action = baseline.make_rounder, baseline.apply_mpo
        clock = [0.]
        class FailedDiagnostic:
            def sum_round(self, *args):
                clock[0] += 2.
                raise MemoryError("Synthetic diagnostic reconstruction limit")
        def make(kind, seed, config):
            return FailedDiagnostic() if seed == 79 + 401 + 2 else original_make(kind, seed, config)
        def action(*args):
            clock[0] += .1
            return original_action(*args)
        with patch.object(baseline, "make_rounder", side_effect=make), \
             patch.object(baseline, "apply_mpo", side_effect=action), \
             patch.object(baseline.time, "perf_counter", side_effect=lambda: clock[0]):
            result = baseline.solve_baseline(problem, settings(max_seconds=.15))
        self.assertEqual(result["summary"]["status"], "time_limit")
        self.assertEqual(result["summary"]["returned_iteration"], 1)
        self.assertEqual(result["history"][-1]["iteration"], 2)
        self.assertEqual(result["summary"]["diagnostic_reconstruction_failures"], 1)
        self.assertAlmostEqual(result["summary"]["diagnostic_reconstruction_seconds"], 2.)
        self.assertAlmostEqual(result["summary"]["algorithm_seconds"], .2)
        np.testing.assert_array_equal(explicit(result["solution"]), explicit(first["solution"]))


if __name__ == "__main__":
    unittest.main()
