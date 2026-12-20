"""Small dense mathematical oracles for the paper-path Drazin comparator."""
import numpy as np

from . import paper_kr_solver as solver
from experiments.neumann_large_pc_20261029.tt_problem import build, Evaluator


def config(**changes):
    c = dict(d=2, rank_cap=30, target=1e-9, round_eps=1e-10,
             update_eps=1e-10, paper_eta=.1, maxit=8, max_seconds=120,
             seed=3, problem_seed=2026, preconditioner='none',
             workspace_mib=1024, basis_mib=256, sketch_workspace_mib=16,
             rows=16, stta_rank=3, stta_oversampling=4, stta_cache_mib=0,
             actual_check_every=0, actual_check_retry_steps=10,
             sketch_check_tolerance=1e-9)
    c.update(changes)
    return c


def dense_vector(x):
    value = x.cores[0].numpy()[0]
    for g in x.cores[1:]:
        value = np.tensordot(value, g.numpy(), axes=([-1], [0]))
    return value[..., 0].reshape(-1)


def dense_problem(c):
    p = build(3, 2, seed=c['problem_seed'], config=c)
    l = np.array([[1., -1., 0.], [-1., 2., -1.], [0., -1., 1.]])
    a = p['scale'] * (np.kron(l, np.eye(3)) + np.kron(np.eye(3), l))
    return p, a, dense_vector(p['b'])


def test_paper_path_reaches_dense_drazin_solution_with_spilled_samples(tmp_path):
    c = config(_stta_spill_dir=str(tmp_path / 'samples'))
    p, a, b = dense_problem(c)
    result = solver.solve_paper_kr(p, c)
    x = dense_vector(result['solution'])
    expected = np.linalg.pinv(a, rcond=1e-13) @ b
    np.testing.assert_allclose(x, expected, atol=2e-11, rtol=2e-11)
    s = result['summary']
    assert s['status'] == 'actual_target_met'
    assert s['final_metrics']['backward_error'] < c['target']
    assert s['final_metrics']['relative_generalized_nullspace_component'] < c['target']
    assert s['statistics']['rounding']['calls'] == s['iterations']
    assert s['statistics']['rounding']['single_calls'] == 0
    assert s['statistics']['rounding']['sum_calls'] == s['iterations']
    assert s['statistics']['solution_recovery']['spilled_count'] == s['iterations']
    assert s['statistics']['solution_recovery']['resident_bytes_after_close'] == 0
    assert list((tmp_path / 'samples').iterdir()) == []
    assert all(r.get('retained_tt_basis_count', 1) == 1 for r in result['history'])


def test_first_step_uses_exact_image_inner_product_and_direct_sketch():
    c = config(maxit=1)
    p, a, b = dense_problem(c)
    result = solver.solve_paper_kr(p, c)
    g = a @ b
    v = g / np.linalg.norm(g)
    sketch = solver.make_kr_sketch((3, 3), c['rows'], 1000 + c['seed'], 16*1024**2)
    f1, f2 = (f.numpy() for f in sketch.factors)
    dense_s = np.einsum('si,sj->sij', f1, f2).reshape(c['rows'], -1) * sketch.scale
    column, rhs = dense_s @ a @ a @ v, dense_s @ a @ b
    coefficient = np.dot(column, rhs) / np.dot(column, column)
    expected = coefficient * v
    np.testing.assert_allclose(dense_vector(result['solution']), expected, atol=2e-11, rtol=2e-11)
    np.testing.assert_allclose(result['history'][-1]['arnoldi_h'], v @ a @ v,
                               atol=2e-13, rtol=2e-13)
    assert result['summary']['status'] == 'iteration_limit'
    assert result['summary']['statistics']['rounding']['calls'] == 1


def test_rank_deficient_small_problem_has_explicit_qr_fallback():
    first = np.array([1., 2., 3., 4.])
    matrix = np.column_stack([first, first])
    rhs = first * 3.
    y, rank, path = solver.paper_least_squares(matrix, rhs)
    assert rank == 1
    assert path == 'rank_revealing_QR_fallback'
    np.testing.assert_allclose(matrix @ y, rhs, atol=1e-13)


def test_final_stta_cache_is_closed_before_independent_residual(monkeypatch):
    stores, evaluation_closed = [], []
    original_store = solver.StreamingSolution
    original_evaluate = Evaluator.__call__

    class TrackedStore(original_store):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            stores.append(self)

    def evaluate(self, value):
        evaluation_closed.append(stores[-1]._closed if stores else None)
        return original_evaluate(self, value)

    monkeypatch.setattr(solver, 'StreamingSolution', TrackedStore)
    monkeypatch.setattr(Evaluator, '__call__', evaluate)
    c = config(maxit=1)
    result = solver.solve_paper_kr(build(3, 2, config=c), c)
    assert result['summary']['failure'] is None
    assert evaluation_closed == [None, True]
