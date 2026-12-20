"""Small dense oracles and branch tests; production paths stay in TT format."""
import time
import unittest
from unittest.mock import patch

from ..backend import core, torch, np, la, make_sketch
from ..cases import build_case
from ..solvers import solve, METHODS


def explicit_vector(x):
    return x.dense().reshape(-1).numpy()


def diagonal_problem(n=9):
    A = np.diag(np.linspace(0, 2, n))
    b = np.linspace(0.3, 1.4, n)
    return dict(operator_cores=(torch.tensor(A).reshape(1, n, n, 1),),
                b=core.TTN([torch.tensor(b).reshape(1, n, 1)]),
                index=1, shape=(n,)), A, b


def settings(**kwargs):
    result = dict(max_iterations=3, cycle_length=3, sketch_rows=24,
                  auxiliary_rows=24, sketch_block_rank=2, seed=79,
                  tolerance=1e-13, basis_round_tolerance=1e-12,
                  update_round_tolerance=1e-12, max_seconds=30)
    result.update(kwargs)
    return result


class SolverTests(unittest.TestCase):
    def test_hessenberg_objective_matches_dense_krylov_oracle(self):
        problem, A, b = diagonal_problem()
        result = solve(problem, "tt_dgmres", settings())
        self.assertIsNone(result["summary"]["error"])
        self.assertEqual(result["summary"]["iterations"], 4)
        self.assertEqual(result["summary"]["least_squares"], "Arnoldi_Hessenberg_product")
        g = A @ b
        K = np.column_stack([g, A @ g, A @ A @ g])
        V, _ = la.qr(K, mode="economic")
        y = la.lstsq(A @ A @ V, g)[0]
        oracle = V @ y
        np.testing.assert_allclose(explicit_vector(result["solution"]), oracle, atol=2e-12)
        self.assertAlmostEqual(result["history"][-1]["ls_relative_residual"],
                               la.norm(g - A @ A @ oracle)/la.norm(g), places=12)

    def test_both_sketch_methods_use_the_same_fixed_map(self):
        problem, A, b = diagonal_problem()
        config = settings(white_threshold=1e12, restart_threshold=1e14)
        g = A @ b
        K = np.column_stack([g, A @ g, A @ A @ g])
        V, _ = la.qr(K, mode="economic")
        sketch = make_sketch((len(b),), 24, 79+101, 2)
        S = np.column_stack([sketch.apply(core.TTN([
            torch.tensor(np.eye(len(b))[:, i]).reshape(1, len(b), 1)])).numpy()
            for i in range(len(b))])
        oracle = V @ la.lstsq(S @ A @ A @ V, S @ g)[0]
        for method in ("sketched_standard", "accelerated"):
            result = solve(problem, method, config)
            self.assertIsNone(result["summary"]["error"])
            np.testing.assert_allclose(explicit_vector(result["solution"]), oracle, atol=1e-11)
            self.assertEqual(result["summary"]["seeds"]["sketch"], 180)

    def test_one_step_exact_solution_skips_unused_next_basis(self):
        n = 3
        problem = dict(operator_cores=(torch.eye(n, dtype=torch.float64).reshape(1, n, n, 1),),
                       b=core.TTN([torch.arange(1., n+1, dtype=torch.float64).reshape(1, n, 1)]),
                       index=0, shape=(n,))
        class NoBasisRound:
            stats = {}
            def round(self, *args):
                raise AssertionError("An already-converged solve generated another basis vector")
            def sum_round(self, *args):
                raise AssertionError("An already-converged solve generated another basis vector")
        from .. import solvers
        original = solvers.make_rounder
        def make(kind, seed, config):
            return NoBasisRound() if seed == 79+307 else original(kind, seed, config)
        for method in ("sketched_standard", "accelerated"):
            with patch.object(solvers, "make_rounder", side_effect=make):
                result = solve(problem, method, settings())
            self.assertEqual(result["summary"]["status"], "converged", result["summary"])
            self.assertEqual(len(result["history"]), 1)

    def test_forced_whitening_restart_and_rescue(self):
        problem, _, _ = diagonal_problem()
        result = solve(problem, "accelerated", settings(
            max_iterations=5, cycle_length=3, white_threshold=1.,
            restart_threshold=1., rescue_after_restarts=2, max_restarts=5,
            tolerance=1e-30))
        self.assertIsNone(result["summary"]["error"])
        events = [item["event"] for item in result["summary"]["events"]]
        self.assertIn("whitening_on", events)
        self.assertIn("restart_condition", events)
        self.assertGreaterEqual(result["summary"]["completed_restarts"], 2)
        self.assertIn("pinv_top_q", [row["orthogonalization"] for row in result["history"]])
        self.assertEqual([row["iteration"] for row in result["history"]], list(range(1, 6)))

    def test_observer_does_not_change_adaptive_random_stream(self):
        problem = build_case("neumann", dict(n=4, d=2))
        config = settings(max_iterations=3, reuse_operator_power=False)
        first = solve(problem, "accelerated", config)
        def observer(candidate, row):
            # A few milliseconds make the exclusion observable without a
            # lengthy test. This callback never alters candidate TT cores.
            time.sleep(0.003)
            return {"test_metric": float(np.linalg.norm(explicit_vector(candidate)))}
        second = solve(problem, "accelerated", config, observer=observer)
        self.assertIsNone(first["summary"]["error"])
        self.assertIsNone(second["summary"]["error"])
        np.testing.assert_array_equal(explicit_vector(first["solution"]),
                                      explicit_vector(second["solution"]))
        self.assertEqual([r["ls_relative_residual"] for r in first["history"]],
                         [r["ls_relative_residual"] for r in second["history"]])
        summary = second["summary"]
        self.assertGreaterEqual(summary["diagnostic_seconds"], .008)
        self.assertAlmostEqual(summary["wall_seconds"] - summary["algorithm_seconds"],
                               summary["diagnostic_seconds"] + summary["diagnostic_reconstruction_seconds"],
                               delta=.002)

    def test_operator_power_cache_preserves_small_solve(self):
        problem = build_case("neumann", dict(n=4, d=2))
        # Exercise both paths independently of noisy wall-clock comparisons;
        # the strict measured criterion itself has separate unit tests.
        from .. import solvers
        with patch.object(solvers, "choose_operator_cache", return_value={"use_cache": True}):
            cached = solve(problem, "accelerated", settings())
        uncached = solve(problem, "accelerated", settings(power_cache_bytes=1))
        self.assertEqual(cached["summary"]["power_cache_status"], "exact_cached_MPO")
        self.assertEqual(uncached["summary"]["power_cache_status"], "direct_chain_budget_fallback")
        self.assertIsNone(cached["summary"]["error"])
        self.assertIsNone(uncached["summary"]["error"])
        np.testing.assert_allclose(explicit_vector(cached["solution"]),
                                   explicit_vector(uncached["solution"]), atol=2e-10)

    def test_observer_failure_is_recorded_without_stopping_solver(self):
        problem, _, _ = diagonal_problem()
        first = solve(problem, "accelerated", settings(reuse_operator_power=False))
        def observer(candidate, row):
            raise RuntimeError("Synthetic diagnostic failure")
        second = solve(problem, "accelerated", settings(reuse_operator_power=False), observer=observer)
        self.assertIsNone(second["summary"]["error"])
        self.assertEqual(first["summary"]["status"], second["summary"]["status"])
        self.assertEqual(second["summary"]["diagnostic_failures"], len(second["history"]))
        self.assertTrue(all("diagnostic_error" in row for row in second["history"]))
        np.testing.assert_array_equal(explicit_vector(first["solution"]),
                                      explicit_vector(second["solution"]))

    def test_standard_updates_are_ordered_two_term_rounds(self):
        from .. import solvers, hessenberg_baseline
        original = solvers.make_rounder
        problem = build_case("neumann", dict(n=4, d=2))
        config = settings(update_round_tolerance=1e-5)
        for method in ("tt_dgmres", "sketched_standard"):
            owner = hessenberg_baseline if method == "tt_dgmres" else solvers
            offset = problem["index"] if method == "tt_dgmres" else 0
            records = {}
            class RecordingRounder:
                def __init__(self, delegate, step):
                    self.delegate, self.step = delegate, step
                def sum_round(self, vectors, weights, eps):
                    self_outer.assertEqual(len(vectors), 2)
                    result = self.delegate.sum_round(vectors, weights, eps)
                    records.setdefault(self.step, []).append((vectors, weights, eps, result))
                    return result
            self_outer = self
            def make(kind, seed, config):
                delegate = original(kind, seed, config)
                step = seed - (79 + 401) - offset
                return RecordingRounder(delegate, step) if 1 <= step <= 3 else delegate
            with patch.object(owner, "make_rounder", side_effect=make):
                result = solve(problem, method, config)
            self.assertIsNone(result["summary"]["error"])
            self.assertEqual(result["summary"]["solution_assembly"], "sequential_TT_round")
            self.assertEqual([len(records[k]) for k in sorted(records)], [1, 2, 3])
            # Every update starts from xbase and then consumes the previous
            # rounded result, in the same basis order at consecutive steps.
            self.assertIs(records[2][0][0][1], records[3][0][0][1])
            self.assertIs(records[2][1][0][1], records[3][1][0][1])
            expected = records[3][0][0][0]
            previous = None
            for vectors, weights, eps, actual in records[3]:
                if previous is not None:
                    self.assertIs(vectors[0], previous)
                expected = core.ttn_round(core.ttn_linear_combination(
                    [expected, vectors[1]], weights), eps)
                previous = actual
            np.testing.assert_array_equal(explicit_vector(result["solution"]), explicit_vector(expected))

    def test_solution_update_budget_prevents_allocation(self):
        from .. import solvers
        original_make, original_estimate = solvers.make_rounder, solvers._formal_sum_bytes
        problem, _, _ = diagonal_problem()
        armed, update_calls = False, 0
        class CountUpdate:
            def __init__(self, delegate):
                self.delegate = delegate
            def sum_round(self, *args):
                nonlocal update_calls
                update_calls += 1
                return self.delegate.sum_round(*args)
        def make(kind, seed, config):
            nonlocal armed
            delegate = original_make(kind, seed, config)
            if seed == 79 + 401 + 2:
                armed = True
                return CountUpdate(delegate)
            return delegate
        def estimate(vectors):
            return 512 * 1024**2 + 1 if armed else original_estimate(vectors)
        with patch.object(solvers, "make_rounder", side_effect=make), \
                patch.object(solvers, "_formal_sum_bytes", side_effect=estimate):
            result = solve(problem, "sketched_standard", settings())
        self.assertEqual(result["summary"]["status"], "memory_limit")
        self.assertIn("Sequential solution TT update", result["summary"]["error"])
        self.assertEqual(update_calls, 0)
        self.assertEqual(result["summary"]["returned_iteration"], 1)

    def test_adaptive_final_solution_uses_ordered_two_term_rounds(self):
        from .. import solvers
        original = solvers.make_rounder
        problem, _, _ = diagonal_problem()
        sizes = []
        class RecordingUpdate:
            def __init__(self, delegate):
                self.delegate = delegate
            def sum_round(self, vectors, weights, eps):
                sizes.append(len(vectors))
                return self.delegate.sum_round(vectors, weights, eps)
        def make(kind, seed, config):
            delegate = original(kind, seed, config)
            return RecordingUpdate(delegate) if 1 <= seed - (79 + 401) <= 3 else delegate
        with patch.object(solvers, "make_rounder", side_effect=make):
            result = solve(problem, "accelerated", settings())
        self.assertIsNone(result["summary"]["error"])
        self.assertEqual(sizes, [2] * 6)
        self.assertEqual(result["summary"]["solution_assembly"], "sequential_TT_round")
        self.assertEqual(result["summary"]["restart_assembly"], "fused_adaptive_sum_round")

    def test_diagnostic_reconstruction_failure_does_not_prevent_fused_restart(self):
        from .. import solvers
        original = solvers.make_rounder
        problem, _, _ = diagonal_problem()
        class FailedDiagnosticUpdate:
            stats = {}
            def sum_round(self, *args):
                raise MemoryError("Injected diagnostic-only assembly failure")
        def make(kind, seed, config):
            if seed == 79 + 401 + 2:
                return FailedDiagnosticUpdate()
            return original(kind, seed, config)
        with patch.object(solvers, "make_rounder", side_effect=make):
            result = solve(problem, "accelerated", settings(
                max_iterations=3, cycle_length=2, reuse_operator_power=False))
        self.assertIsNone(result["summary"]["error"])
        self.assertEqual(result["summary"]["completed_restarts"], 1)
        self.assertEqual(result["summary"]["diagnostic_reconstruction_failures"], 1)
        self.assertIsNone(result["history"][1]["backward_error"])
        self.assertIn("diagnostic_reconstruction_error", result["history"][1])
        self.assertEqual(result["summary"]["returned_iteration"], 3)


if __name__ == "__main__":
    unittest.main()
