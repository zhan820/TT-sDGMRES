"""Dense oracles for the new original-objective right-preconditioned path."""
import numpy as np

from . import accuracy_preconditioned as solver
from .test_paper_kr_solver import config, dense_problem, dense_vector
from experiments.five_case_comparison_20261023.backend import core, torch
from experiments.neumann_expsum_20261025.preconditioner import source_sinc_quadrature


def options(**changes):
    c = config(preconditioner='exponential_sum_right', exponential_q=8,
               preconditioner_eps=1e-12, orth_window=1,
               accept_metric='transformed_relative_residual')
    c.update(changes)
    return c


def dense_tt(x):
    # Only used by the tiny explicit oracle, never by the algorithm itself.
    u, s, vt = np.linalg.svd(np.asarray(x).reshape(3, 3), full_matrices=False)
    rank = len(s)
    return core.TTN([torch.from_numpy(u.reshape(1, 3, rank).copy()),
                     torch.from_numpy((s[:, None] * vt).reshape(rank, 3, 1).copy())])


def spectral_preconditioner(p, a):
    values, vectors = np.linalg.eigh(a)
    nodes, weights, _ = source_sinc_quadrature(
        p['metadata']['smallest_positive_eigenvalue'],
        p['metadata']['operator_spectral_norm'], 8)
    diagonal = np.zeros_like(values)
    positive = values > 1e-12
    diagonal[positive] = np.exp(-values[positive, None] * nodes[None, :]) @ weights
    return (vectors * diagonal) @ vectors.T


def test_exact_inverse_right_preconditioner_solves_in_one_step(monkeypatch):
    c = options(maxit=1, rows=16, target=1e-11, round_eps=1e-13, update_eps=1e-13)
    p, a, b = dense_problem(c)
    m = np.linalg.pinv(a, rcond=1e-13)
    monkeypatch.setattr(solver.TTArithmetic, 'm', lambda self, value: dense_tt(m @ dense_vector(value)))
    result = solver.solve_preconditioned(p, c)
    assert result['summary']['failure'] is None
    assert result['summary']['status'] == 'actual_target_met'
    assert result['summary']['iterations'] == 1
    assert result['summary']['initial_direction'] == 'A M b'
    np.testing.assert_allclose(dense_vector(result['solution']), m @ b, atol=3e-12, rtol=3e-12)


def test_actual_exponential_sum_matches_dense_columns_and_local_arnoldi():
    c = options(maxit=3, rows=16, target=1e-14, round_eps=1e-15, update_eps=1e-15,
                actual_check_every=1, orth_window=2)
    p, a, b = dense_problem(c)
    m = spectral_preconditioner(p, a)
    sketch = solver.make_kr_sketch((3, 3), c['rows'], 1000 + c['seed'], 16 * 1024**2)
    f1, f2 = (f.numpy() for f in sketch.factors)
    dense_s = np.einsum('si,sj->sij', f1, f2).reshape(c['rows'], -1) * sketch.scale
    rhs = dense_s @ a @ b
    g = a @ m @ b
    v = g / np.linalg.norm(g)
    local, zs, columns = [v], [], []
    result = solver.solve_preconditioned(p, c)
    assert result['summary']['failure'] is None
    for row in result['history'][1:]:
        z = m @ v
        zs.append(z)
        columns.append(dense_s @ a @ a @ z)
        raw = a @ z
        coeff = []
        w = raw.copy()
        for direction in local:
            h = direction @ w
            coeff.append(h)
            w = w - h * direction
        np.testing.assert_allclose(row['local_coefficients'], coeff, rtol=2e-8, atol=3e-10)
        matrix = np.column_stack(columns)
        y = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
        expected = np.column_stack(zs) @ y
        expected -= expected.mean()
        rho = np.linalg.norm(a @ (b - a @ expected)) / np.linalg.norm(a @ b)
        model = np.linalg.norm(matrix @ y - rhs) / np.linalg.norm(rhs)
        np.testing.assert_allclose(row['model_relative_residual'], model, rtol=2e-7, atol=1e-10)
        np.testing.assert_allclose(row['transformed_relative_residual'], rho, rtol=2e-7, atol=1e-10)
        v = w / np.linalg.norm(w)
        local = (local + [v])[-2:]
    np.testing.assert_allclose(dense_vector(result['solution']), expected, rtol=3e-8, atol=3e-9)
    assert result['summary']['statistics']['preconditioner']['calls'] == result['summary']['iterations'] + 1


def test_actual_preconditioner_reaches_dense_drazin_solution():
    c = options(maxit=8, rows=16)
    p, a, b = dense_problem(c)
    result = solver.solve_preconditioned(p, c)
    s = result['summary']
    assert s['failure'] is None
    assert s['actual_accuracy_target_met']
    assert s['final_metrics']['transformed_relative_residual'] <= c['target']
    np.testing.assert_allclose(dense_vector(result['solution']), np.linalg.pinv(a, rcond=1e-13) @ b,
                               rtol=2e-8, atol=2e-9)
    assert s['statistics']['preconditioner']['reference_used'] is False
    assert s['global_matrix_formed'] is False
