"""Small dense oracles for the restarted deterministic Drazin adapter."""
import numpy as np

from experiments.neumann_three_pc_20261029.run import preset
from experiments.neumann_three_pc_20261029.solver import FullArithmetic
from experiments.neumann_large_pc_20261029.tt_problem import build
from experiments.five_case_comparison_20261023.backend import torch
from .restarted_solver import solve


def config(**changes):
    c = preset()
    c.update(n=4, d=2, seed=3, maxit=12, restart_length=20, max_seconds=60,
             actual_check_every=0, actual_check_retry_steps=10,
             preconditioner='none', round_eps=1e-12, update_eps=1e-12)
    c.update(changes)
    return c


def dense(x):
    out = x.cores[0][0]
    for g in x.cores[1:]:
        out = torch.tensordot(out, g, dims=([-1], [0]))
    return out[..., 0].numpy().reshape(-1)


def matrix_oracle(problem, c):
    full = FullArithmetic(problem, c)
    A = np.column_stack([full.a(v) for v in np.eye(full.b.size)])
    return full, A


def dense_fixed_cycles(A, b, length, total):
    """Independent restarted Hessenberg-product DGMRES, without TT objects."""
    x = np.zeros_like(b)
    used = 0
    while used < total:
        g = A @ (b-A @ x)
        beta = np.linalg.norm(g)
        m = min(length, total-used)
        V = [g/beta]
        H = np.zeros((m+1, m))
        for j in range(1, m+1):
            w = A @ V[j-1]
            for i in range(j):
                H[i, j-1] = V[i] @ w
                w -= H[i, j-1]*V[i]
            H[j, j-1] = np.linalg.norm(w)
            if j < m:
                V.append(w/H[j, j-1])
        used += m
        if m >= 2:
            k = m-1
            B = H[:k+2, :k+1] @ H[:k+1, :k]
            rhs = np.zeros(k+2)
            rhs[0] = beta
            weights = np.linalg.lstsq(B, rhs, rcond=None)[0]
            x += np.column_stack(V[:k]) @ weights
            x -= x.mean()
    return x


def test_invariant_cycle_matches_drazin_dense_solution():
    c = config()
    p = build(c['n'], c['d'], config=c)
    full, A = matrix_oracle(p, c)
    result = solve(p, c)
    summary = result['summary']
    assert summary['actual_accuracy_target_met'], summary
    assert summary['iterations'] <= c['maxit']
    assert summary['restarting'] and not summary['stta_enabled']
    assert summary['outer_sketch'] is None
    np.testing.assert_allclose(dense(result['solution']), np.linalg.pinv(A) @ full.b,
                               atol=2e-10, rtol=2e-9)
    assert summary['final_metrics']['relative_generalized_nullspace_component'] < c['target']


def test_two_restarts_match_independent_dense_cycles_and_global_metric():
    c = config(maxit=6, restart_length=3, target=1e-20)
    p = build(c['n'], c['d'], config=c)
    full, A = matrix_oracle(p, c)
    result = solve(p, c)
    summary = result['summary']
    actual = dense(result['solution'])
    np.testing.assert_allclose(actual, dense_fixed_cycles(A, full.b, 3, 6), atol=2e-11, rtol=2e-9)
    np.testing.assert_allclose(summary['final_metrics']['backward_error'],
                               full.evaluate(actual)['backward_error'], atol=2e-13, rtol=2e-9)
    assert summary['iterations'] == 6
    assert [item['arnoldi_steps'] for item in summary['cycles']] == [3, 3]
    assert [item['correction_dimension'] for item in summary['cycles']] == [2, 2]
    assert summary['completed_restarts'] == 1
    assert not summary['actual_accuracy_target_met']
    assert [row['iteration'] for row in result['history']] == list(range(7))
    assert result['history'][0]['algorithm_seconds'] == 0.
    assert all(row['orthogonalization'] == 'full_MGS' for row in result['history'][1:])


def test_odd_budget_counts_final_lookahead_without_inventing_solution():
    c = config(maxit=7, restart_length=3, target=1e-20)
    p = build(c['n'], c['d'], config=c)
    result = solve(p, c)
    summary = result['summary']
    assert summary['iterations'] == 7
    assert summary['returned_solution_iteration'] == 6
    assert not summary['final_iteration_verified']
    assert [item['arnoldi_steps'] for item in summary['cycles']] == [3, 3, 1]
    assert result['history'][-1]['event'] == 'Arnoldi_lookahead'
    assert not result['history'][-1]['actual_error_evaluated']
