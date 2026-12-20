"""Independent dense oracles for the local-window precision experiment."""
import numpy as np

from . import accuracy_solver as solver
from . import paper_kr_solver as original
from .test_paper_kr_solver import config, dense_problem, dense_vector


def test_window_one_preserves_original_numerical_trajectory():
    c = config(maxit=4, rows=16, target=1e-14, round_eps=1e-15, update_eps=1e-15)
    p, _, _ = dense_problem(c)
    old = original.solve_paper_kr(p, c)
    new = solver.solve_accuracy(p, dict(c, orth_window=1))
    assert new['summary']['failure'] is None
    for a, b in zip(old['history'], new['history']):
        assert a['model_relative_residual'] == b['model_relative_residual']
        assert a.get('arnoldi_h') == b.get('arnoldi_h')
    np.testing.assert_array_equal(dense_vector(old['solution']), dense_vector(new['solution']))
    assert new['summary']['statistics']['rounding'] == old['summary']['statistics']['rounding'] or (
        new['summary']['statistics']['rounding']['calls'] == old['summary']['statistics']['rounding']['calls'])


def test_window_two_matches_an_independent_dense_arnoldi_oracle():
    c = config(maxit=3, rows=16, target=1e-14, round_eps=1e-15, update_eps=1e-15,
               actual_check_every=1, orth_window=2)
    p, a, b = dense_problem(c)
    result = solver.solve_accuracy(p, c)
    assert result['summary']['failure'] is None
    g = a @ b
    v = g / np.linalg.norm(g)
    sketch = solver.make_kr_sketch((3, 3), c['rows'], 1000 + c['seed'], 16 * 1024**2)
    f1, f2 = (f.numpy() for f in sketch.factors)
    dense_s = np.einsum('si,sj->sij', f1, f2).reshape(c['rows'], -1) * sketch.scale
    rhs = dense_s @ g
    basis, local, images = [], [v], []
    for row in result['history'][1:]:
        basis.append(v)
        images.append(dense_s @ a @ a @ v)
        w = a @ v
        coefficients = []
        for direction in local:
            h = direction @ w
            coefficients.append(h)
            w = w - h * direction
        np.testing.assert_allclose(row['local_coefficients'], coefficients, rtol=1e-12, atol=1e-12)
        matrix = np.column_stack(images)
        weights = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
        expected = np.column_stack(basis) @ weights
        expected -= expected.mean()
        expected_rho = np.linalg.norm(a @ (b - a @ expected)) / np.linalg.norm(g)
        np.testing.assert_allclose(row['transformed_relative_residual'], expected_rho, rtol=2e-10, atol=2e-12)
        v = w / np.linalg.norm(w)
        local = (local + [v])[-2:]
    np.testing.assert_allclose(dense_vector(result['solution']), expected, rtol=2e-10, atol=2e-12)
    assert result['summary']['statistics']['rounding']['calls'] == 5
    assert result['summary']['last_diagnostics']['small_ls_condition'] > 0


def test_window_four_has_bounded_local_memory_and_actual_rho_acceptance():
    c = config(maxit=4, rows=16, orth_window=4, accept_metric='transformed_relative_residual',
               target=1e-14, round_eps=1e-15, update_eps=1e-15)
    p, a, b = dense_problem(c)
    result = solver.solve_accuracy(p, c)
    assert result['summary']['failure'] is None
    assert result['summary']['incomplete_orthogonalization_window'] == 4
    assert result['summary']['acceptance_metric'] == 'transformed_relative_residual'
    assert all(h.get('retained_tt_basis_count', 0) <= 4 for h in result['history'])
    x = dense_vector(result['solution'])
    direct = np.linalg.norm(a @ (b - a @ x)) / np.linalg.norm(a @ b)
    np.testing.assert_allclose(result['summary']['final_metrics']['transformed_relative_residual'], direct,
                               rtol=1e-10, atol=2e-13)
