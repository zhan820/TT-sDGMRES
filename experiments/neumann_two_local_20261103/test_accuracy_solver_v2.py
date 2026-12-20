"""Independent checks for the optional SVD small-problem experiment."""
import numpy as np
import pytest

from . import accuracy_solver as v1
from . import accuracy_solver_v2 as v2
from .test_paper_kr_solver import config, dense_problem, dense_vector


def test_default_qr_preserves_v1_exactly():
    c = config(maxit=4, rows=16, orth_window=2, target=1e-14,
               round_eps=1e-15, update_eps=1e-15)
    p, _, _ = dense_problem(c)
    a = v1.solve_accuracy(p, c)
    b = v2.solve_accuracy(p, c)
    assert b['summary']['failure'] is None
    assert b['summary']['small_ls_svd_rcond'] is None
    for x, y in zip(a['history'], b['history']):
        assert x['model_relative_residual'] == y['model_relative_residual']
    np.testing.assert_array_equal(dense_vector(a['solution']), dense_vector(b['solution']))


def test_relative_svd_truncation_is_an_actual_regularized_solution():
    # Two orthogonal singular directions with a controlled 1e-10 scale ratio.
    matrix = np.array([[1., 0.], [0., 1e-10], [0., 0.]])
    rhs = np.array([1., 1., 0.])
    y, rank, path = v2.small_least_squares(matrix, rhs, 1e-8)
    assert rank == 1
    assert path == 'SVD_gelsd'
    np.testing.assert_allclose(y, [1., 0.], atol=1e-14)
    untruncated, rank2, _ = v2.small_least_squares(matrix, rhs, 1e-12)
    assert rank2 == 2
    np.testing.assert_allclose(untruncated, [1., 1e10], rtol=1e-14)
    assert np.linalg.norm(y) < np.linalg.norm(untruncated)
    assert np.linalg.norm(matrix @ y - rhs) > np.linalg.norm(matrix @ untruncated - rhs)


def test_svd_small_solve_records_path_and_actual_oracle():
    c = config(maxit=3, rows=16, orth_window=2, small_ls_svd_rcond=1e-12,
               target=1e-14, round_eps=1e-15, update_eps=1e-15,
               accept_metric='transformed_relative_residual')
    p, a, b = dense_problem(c)
    result = v2.solve_accuracy(p, c)
    assert result['summary']['failure'] is None
    assert result['summary']['small_ls_svd_solves'] == 3
    assert all(h.get('least_squares_path') == 'SVD_gelsd' for h in result['history'][1:])
    x = dense_vector(result['solution'])
    expected_rho = np.linalg.norm(a @ (b - a @ x)) / np.linalg.norm(a @ b)
    np.testing.assert_allclose(result['summary']['final_metrics']['transformed_relative_residual'], expected_rho,
                               atol=2e-13, rtol=1e-10)


@pytest.mark.parametrize('threshold', [-1, 1, float('inf'), True])
def test_invalid_svd_relative_threshold_is_rejected(threshold):
    with pytest.raises(ValueError):
        v2.small_least_squares(np.eye(2), np.ones(2), threshold)
