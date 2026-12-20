"""Independent dense recurrence and solution oracles for a tiny tensor problem."""
import numpy as np
import pytest

from . import accuracy_chebyshev as solver
from .test_paper_kr_solver import config, dense_problem, dense_vector


@pytest.mark.parametrize('sum_mode', ['fused', 'ordered'])
def test_first_three_directions_are_literal_chebyshev_vectors(monkeypatch, sum_mode):
    captured = []
    original = solver.StreamingSolution

    class Observed(original):
        def capture(self, value):
            captured.append(dense_vector(value).copy())
            return super().capture(value)

    monkeypatch.setattr(solver, 'StreamingSolution', Observed)
    c = config(maxit=3, round_eps=1e-13, update_eps=1e-13,
               accept_metric='transformed_relative_residual', chebyshev_sum_mode=sum_mode)
    p, a, b = dense_problem(c)
    r = solver.solve_accuracy(p, c)
    assert r['summary']['failure'] is None
    lo, hi = r['summary']['spectral_interval']
    scaled_a = (a - (hi + lo) / 2 * np.eye(a.shape[0])) / ((hi - lo) / 2)
    u0 = a @ b
    u0 /= np.linalg.norm(u0)
    expected = [u0, scaled_a @ u0]
    expected.append(2 * scaled_a @ expected[1] - expected[0])
    assert len(captured) == 3
    assert r['summary']['chebyshev_sum_mode'] == sum_mode
    assert r['summary']['statistics']['rounding']['sum_calls'] == (3 if sum_mode == 'fused' else 5)
    for actual, wanted in zip(captured, expected):
        np.testing.assert_allclose(actual, wanted, atol=8e-13, rtol=8e-13)
    # No independent unit normalization is applied after u0.
    np.testing.assert_allclose(np.linalg.norm(captured[1]), np.linalg.norm(expected[1]), atol=1e-13)


def test_three_step_solution_matches_independent_dense_kr_minimization():
    c = config(maxit=3, round_eps=1e-13, update_eps=1e-13,
               accept_metric='transformed_relative_residual')
    p, a, b = dense_problem(c)
    result = solver.solve_accuracy(p, c)
    lo, hi = result['summary']['spectral_interval']
    scaled_a = (a - (hi + lo) / 2 * np.eye(a.shape[0])) / ((hi - lo) / 2)
    u0 = a @ b
    u0 /= np.linalg.norm(u0)
    u1 = scaled_a @ u0
    u2 = 2 * scaled_a @ u1 - u0
    basis = np.column_stack([u0, u1, u2])
    sketch = solver.make_kr_sketch((3, 3), c['rows'], 1000 + c['seed'], 16 * 1024**2)
    f1, f2 = (f.numpy() for f in sketch.factors)
    s = np.einsum('si,sj->sij', f1, f2).reshape(c['rows'], -1) * sketch.scale
    y = np.linalg.lstsq(s @ a @ a @ basis, s @ a @ b, rcond=None)[0]
    expected = basis @ y
    actual = dense_vector(result['solution'])
    np.testing.assert_allclose(actual, expected, atol=3e-11, rtol=3e-11)
    rho = np.linalg.norm(a @ (b - a @ actual)) / np.linalg.norm(a @ b)
    np.testing.assert_allclose(result['summary']['final_metrics']['transformed_relative_residual'], rho,
                               atol=3e-13, rtol=3e-13)


@pytest.mark.parametrize('sum_mode', ['fused', 'ordered'])
def test_small_problem_reaches_dense_drazin_solution(sum_mode):
    c = config(maxit=8, round_eps=1e-13, update_eps=1e-13,
               accept_metric='transformed_relative_residual', chebyshev_sum_mode=sum_mode)
    p, a, b = dense_problem(c)
    result = solver.solve_accuracy(p, c)
    assert result['summary']['status'] == 'actual_target_met'
    np.testing.assert_allclose(dense_vector(result['solution']), np.linalg.pinv(a, rcond=1e-13) @ b,
                               atol=3e-10, rtol=3e-10)
    assert result['summary']['preconditioner'] == 'none'
    assert result['summary']['basis_generation'] == 'Chebyshev_three_term'
    assert result['summary']['statistics']['rounding']['max_output_rank'] <= c['rank_cap']
