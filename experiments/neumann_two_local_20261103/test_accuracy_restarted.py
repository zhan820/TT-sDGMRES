"""Independent small dense oracles for global residual-restart semantics."""
import numpy as np

from .accuracy_restarted import solve_restarted, make_kr_sketch
from .test_paper_kr_solver import config, dense_problem, dense_vector


def dense_map(shape, rows, seed):
    sketch = make_kr_sketch(shape, rows, seed, 16*1024**2)
    f1, f2 = [a.numpy() for a in sketch.factors]
    return np.einsum('si,sj->sij', f1, f2).reshape(rows, -1)*sketch.scale


def dense_restarted(a, b, c):
    base = np.zeros_like(b)
    rows = []
    global_denominator = np.linalg.norm(a@b)
    for cycle in range(1, (c['maxit']+c['restart_length']-1)//c['restart_length']+1):
        g = a@(b-a@base)
        s = dense_map((3, 3), c['rows'], 1000+c['seed']+10000*(cycle-1))
        rhs = s@g
        v = g/np.linalg.norm(g)
        vectors, columns = [], []
        for local in range(1, min(c['restart_length'], c['maxit']-len(rows))+1):
            vectors.append(v)
            columns.append(s@a@a@v)
            y = np.linalg.lstsq(np.column_stack(columns), rhs, rcond=None)[0]
            candidate = base+np.column_stack(vectors)@y
            candidate -= candidate.mean()
            rho = np.linalg.norm(a@(b-a@candidate))/global_denominator
            rows.append((candidate.copy(), rho))
            raw = a@v
            w = raw-v*(v@raw)
            v = w/np.linalg.norm(w)
        base = candidate
    return base, rows


def test_two_cycles_match_dense_original_system_oracle(tmp_path):
    c = config(maxit=4, restart_length=2, target=1e-14, round_eps=1e-13,
        update_eps=1e-13, stta_rank=3, actual_check_every=1,
        accept_metric='transformed_relative_residual',
        _stta_spill_dir=str(tmp_path/'samples'))
    p, a, b = dense_problem(c)
    result = solve_restarted(p, c)
    expected, rows = dense_restarted(a, b, c)
    assert result['summary']['failure'] is None
    assert result['summary']['iterations'] == 4
    np.testing.assert_allclose(dense_vector(result['solution']), expected, atol=3e-11, rtol=3e-11)
    actual = result['history'][1:]
    assert [h['cycle'] for h in actual] == [1, 1, 2, 2]
    for h, (_, rho) in zip(actual, rows):
        np.testing.assert_allclose(h['transformed_relative_residual'], rho, atol=3e-12, rtol=3e-11)
    assert result['summary']['completed_restarts'] == 1
    assert [x['sketch_seed'] for x in result['summary']['cycles']] == [1003, 11003]
    assert all(item['closed'] for item in result['summary']['solution_recovery_cycles'])


def test_true_residual_uses_global_denominator_after_restart(tmp_path):
    c = config(maxit=5, restart_length=2, target=1e-14, round_eps=1e-13,
        update_eps=1e-13, actual_check_every=0,
        accept_metric='transformed_relative_residual',
        _stta_spill_dir=str(tmp_path/'samples'))
    p, a, b = dense_problem(c)
    result = solve_restarted(p, c)
    x = dense_vector(result['solution'])
    original_rho = np.linalg.norm(a@(b-a@x))/np.linalg.norm(a@b)
    np.testing.assert_allclose(result['summary']['final_metrics']['transformed_relative_residual'],
                               original_rho, atol=3e-12, rtol=3e-11)
    assert [h['iteration'] for h in result['history'] if h['actual_error_evaluated']] == [0, 2, 4, 5]
    assert result['summary']['final_iteration_verified']


def test_condition_trigger_shortens_cycle_without_stopping_total_budget(tmp_path):
    c = config(maxit=4, restart_length=4, target=1e-14, round_eps=1e-13,
        update_eps=1e-13, actual_check_every=0, restart_condition=1.01,
        restart_condition_min_steps=2, accept_metric='transformed_relative_residual',
        _stta_spill_dir=str(tmp_path/'samples'))
    p, _, _ = dense_problem(c)
    result = solve_restarted(p, c)
    assert result['summary']['failure'] is None
    assert result['summary']['iterations'] == 4
    cycles = result['summary']['cycles']
    assert cycles[0]['arnoldi_steps'] == 2
    assert cycles[0]['reason'] == 'condition_limit'
    assert len(cycles) == 2
