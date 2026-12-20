"""Independent small dense oracles for the controlled comparison."""
from unittest.mock import patch
import time

from experiments.restart_reuse_comparison_20261029 import controlled_solver as solver
from experiments.five_case_comparison_20261023.cases import jordan

np, torch = solver.np, solver.torch


def dense_mpo(cores):
    z = cores[0][0]
    for h in cores[1:]:
        z = torch.tensordot(z, h, dims=([-1], [0]))
    z = z[..., 0]
    axes = list(range(0, z.ndim, 2))+list(range(1, z.ndim, 2))
    return z.permute(*axes).reshape(int(np.prod([h.shape[1] for h in cores])), -1).numpy()


def settings(**kwargs):
    config = dict(max_iterations=6, cycle_length=3, max_restarts=10,
                  sketch_rows=32, auxiliary_rows=32, sketch_block_rank=2,
                  seed=79, tolerance=1e-30, basis_round_tolerance=1e-13,
                  update_round_tolerance=1e-13, max_seconds=30,
                  monitor_every=2, max_tt_rank=100, restart_threshold=1e30,
                  power_cache_probe_repeats=1)
    config.update(kwargs)
    return config


def test_exact_power_matches_dense_and_rejects_noncanonical():
    problem = jordan.build(n=4, d=3, jordan_index=2)
    A = dense_mpo(problem['operator_cores'])
    for p in (1, 2, 3, 4):
        cache = solver.exact_kronsum_power(problem['operator_cores'], p)
        np.testing.assert_allclose(dense_mpo(cache), np.linalg.matrix_power(A, p),
                                   atol=2e-14, rtol=1e-13)
        assert max(h.shape[-1] for h in cache) <= p+1
    import pytest
    bad = [h.clone() for h in problem['operator_cores']]
    bad[1][1, 0, 0, 0] = .1
    with pytest.raises(ValueError):
        solver.exact_kronsum_power(bad, 2)


def test_cached_and_chain_small_solve_agree():
    problem = jordan.build(n=4, d=3, jordan_index=2)
    with patch.object(solver, 'choose_operator_cache', return_value={'use_cache': True}):
        cached = solver.solve(problem, 'reuse_only', settings())
    plain = solver.solve(problem, 'plain', settings())
    for result in (cached, plain):
        assert result['summary']['error'] is None, result['summary']
        assert result['summary']['rounding_kind'] == 'deterministic'
        assert not result['summary']['whitening_enabled']
        assert not result['summary']['direction_rescue_enabled']
    assert cached['summary']['operator_reuse_enabled']
    assert not plain['summary']['operator_reuse_enabled']
    np.testing.assert_allclose(cached['solution'].dense().numpy(),
                               plain['solution'].dense().numpy(), atol=2e-10)


def test_restarts_ell1_without_whitening_and_observer_checkpoints():
    problem = jordan.build(n=4, d=3, jordan_index=2)
    calls = []
    result = solver.solve(problem, 'restart_only', settings(),
                          observer=lambda x, row: calls.append((row['iteration'], row['algorithm_seconds'])))
    summary = result['summary']
    assert summary['error'] is None, summary
    assert summary['completed_restarts'] == 1
    assert summary['whitening_activations'] == 0
    assert summary['power_setup_seconds'] == 0
    assert all(row.get('orthogonalization', 'ell_1') == 'ell_1' for row in result['history'])
    assert calls[0] == (0, 0.)
    assert [k for k, _ in calls] == [0, 1, 2, 3, 4, 6]
    assert summary['restart_assembly'] == 'sequential_TT_round'


def test_small_model_tolerance_cannot_override_actual_acceptance():
    problem = jordan.build(n=4, d=3, jordan_index=2)
    calls = []
    def reject(candidate, row):
        calls.append(row['iteration'])
        return {'spectral_backward_error': 1.}
    # A model tolerance >1 deliberately makes the projected stopping test true
    # immediately. The actual acceptance callback rejects every candidate.
    result = solver.solve(problem, 'restart_only', settings(tolerance=2., actual_target=1e-8),
                          acceptance_evaluator=reject)
    summary = result['summary']
    assert summary['error'] is None, summary
    assert summary['status'] == 'iteration_limit'
    assert summary['iterations'] == 6
    assert summary['completed_restarts'] == 1
    # Restart at global step3 does not buy an extra acceptance opportunity.
    assert calls == [1, 2, 4, 6]
    assert summary['acceptance_calls'] == 4
    assert summary['acceptance_reconstruction_calls'] == 4
    assert all(row.get('next_basis_generated', True) for row in result['history']
               if row['iteration'] in (1, 2, 4, 5))


def test_actual_acceptance_charges_work_and_cancels_unperformed_restart():
    problem = jordan.build(n=4, d=3, jordan_index=2)
    def accept_second(candidate, row):
        time.sleep(.003)
        return {'spectral_backward_error': 0. if row['iteration'] == 2 else 1.}
    def observer(candidate, row):
        time.sleep(.002)
    result = solver.solve(problem, 'restart_only', settings(cycle_length=2, actual_target=1e-8),
                          observer=observer, acceptance_evaluator=accept_second)
    summary = result['summary']
    final = result['history'][-1]
    assert summary['error'] is None, summary
    assert summary['status'] == 'actual_target_met'
    assert summary['returned_iteration'] == summary['iterations'] == 2
    assert summary['completed_restarts'] == 0
    assert not summary['events']
    assert not final['events']
    assert summary['acceptance_calls'] == 2
    assert summary['acceptance_seconds'] >= .005
    assert final['reconstruction_charged_to_algorithm']
    assert final['actual_target_met']
    assert final['algorithm_seconds'] >= summary['acceptance_seconds']
    assert abs((summary['wall_seconds']-summary['algorithm_seconds'])
               -(summary['diagnostic_seconds']+summary['diagnostic_reconstruction_seconds'])) < .003
    # The returned tensor is the exact accepted final-row candidate.
    assert final['rank'] == max(result['solution'].ranks)


