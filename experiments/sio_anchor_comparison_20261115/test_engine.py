"""Small independent correctness tests; no large dense tensor is formed."""
import json
import tempfile
import unittest
from pathlib import Path
from engine import (common, core, np, la, online_problem, solve,
                    make_bounded_sketch, apply_operator_chain)
from problems import make_problem, audit


def dense_fixture(problem):
    shape = problem['shape']
    vectors = [common._rank_one([np.eye(n)[:,i] for n,i in zip(shape,indices)])
               for indices in np.ndindex(shape)]
    a = np.column_stack([problem['action'](x).dense().numpy().reshape(-1)
                         for x in vectors])
    return a, vectors


def small_config(**updates):
    cfg = dict(seeds=[20261115], rank_cap=32, rows=64, orth_budget=4,
               round_eps=1e-10, tol=1e-8, maxit=24, check_every=1,
               audit_every=1, seconds=60., basis_bytes=32*1024**2)
    cfg.update(updates)
    return cfg


class EngineTests(unittest.TestCase):
    def test_fused_images_and_exact_trial_spaces(self):
        for case in ('neumann', 'nonsymmetric_mixed'):
            p = make_problem(case, 4, 2, 102)
            a, unit = dense_fixture(p)
            s = make_bounded_sketch('otts_r8', p['shape'], 64, 131)
            sm = np.column_stack([common._as_numpy(s.apply(x)) for x in unit])
            v = p['b']
            vd = v.dense().numpy().reshape(-1)
            for power in (2, 3):
                actual = common._as_numpy(apply_operator_chain(s, p['operator_cores'], v, power))
                expected = sm@np.linalg.matrix_power(a, power)@vd
                self.assertLess(la.norm(actual-expected)/la.norm(expected), 1e-12)
            # A K_m(A,b) = K_m(A,Ab), verified without using solver output.
            u = np.column_stack([np.linalg.matrix_power(a,j)@vd for j in range(5)])
            vtrial = np.column_stack([np.linalg.matrix_power(a,j+1)@vd for j in range(5)])
            self.assertLess(la.norm(a@u-vtrial), 1e-13)
            self.assertLess(la.norm(sm@a@a@vtrial-sm@a@a@a@u), 1e-13)

    def test_small_tt_solves_and_post_round_stop(self):
        for case in ('neumann', 'nonsymmetric_mixed'):
            p = make_problem(case, 4, 2, 102)
            for arm in ('plain_sio', 'anchored_sio'):
                with tempfile.TemporaryDirectory() as folder:
                    summary = solve(online_problem(p), small_config(), arm, 1, folder,
                                    audit_fn=lambda x: audit(p,x))
                    self.assertEqual(summary['status'], 'converged_transformed_residual', summary)
                    rows = [json.loads(line) for line in (Path(folder)/'history.jsonl').read_text().splitlines()]
                    self.assertLessEqual(rows[-1]['online_true_transformed_residual'], 1e-8)
                    self.assertLessEqual(rows[-1]['actual_sketched_relative_residual'], 1e-8)
                    self.assertLess(rows[-1]['drazin_relative_error'], 1e-6)
                    self.assertLess(rows[-1]['null_relative_error'], 1e-8)
                    self.assertLess(summary['max_arnoldi_relative_defect'], 1e-7)
                    self.assertEqual(summary['m7_calls'], 0)
                    if arm == 'plain_sio':
                        self.assertEqual(summary['output_rounds'], 0)
                    else:
                        self.assertEqual(summary['sum_rounds'], summary['output_rounds'])
                        self.assertLess(rows[-1]['anchor_output_relative_error'], 1e-8)

    def test_oracle_interface_and_time_limit(self):
        p = make_problem('neumann', 4, 2, 102)
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                solve(p, small_config(), 'plain_sio', 1, folder)
            summary = solve(online_problem(p), small_config(seconds=0.), 'plain_sio', 1, folder,
                            audit_fn=lambda x: audit(p,x))
            self.assertEqual(summary['status'], 'time_limit')
            self.assertEqual(summary['attempted_iterations'], 0)
            self.assertEqual(summary['last_completed_iteration'], 0)
            self.assertAlmostEqual(summary['last_metrics']['drazin_relative_error'], 1.)
            self.assertTrue((Path(folder)/'candidate_tt_cores.npz').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
