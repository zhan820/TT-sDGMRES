"""Small CPU correctness checks; no formal performance claims."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from solver import solve
import tt_ops as tt


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    torch.set_num_threads(2)
    old = load('scaling_solver_oracle', HERE.parent / 'storage_scaling' / 'solver.py')
    construction = load('scaling_problem_oracle', HERE.parent / 'storage_scaling' / 'problem.py')
    problem = construction.make_problem(n=4, order=3, with_full=True)
    problem['b_full'] = problem['b_dense']
    matrix = problem['A_operator'] @ torch.eye(64, dtype=torch.float64)
    denominator = torch.linalg.vector_norm(matrix @ problem['b_full'])
    config = dict(m=12, max_cycles=12, tol=1e-7, eps_basis=1e-12,
                  eps_solution=1e-12, eps_initial=1e-14,
                  sketch_rows=64, sketch_rank=4, seed=0)
    records = []
    for method in ('dgmres', 'tt_dgmres', 'tt_sdgmres_full', 'tt_sdgmres'):
        result = solve(method, problem, config)
        dense = result['solution_dense'] if method == 'dgmres' else tt.to_dense(result['solution_tt'])
        true_residual = float(torch.linalg.vector_norm(
            matrix @ (problem['b_full']-matrix @ dense))/denominator)
        assert result['converged'], (method, result['status'], true_residual)
        assert abs(true_residual-result['true_relative_residual']) < 2e-13
        if method != 'tt_sdgmres_full':
            prior = old.solve(method, problem, config)
            prior_dense = prior['solution_dense'] if method == 'dgmres' else tt.to_dense(prior['solution_tt'])
            assert result['iterations'] == prior['iterations']
            assert torch.equal(dense, prior_dense), method
        seen = []

        def callback(state):
            assert state['Hproduct'].shape[1] == state['k']
            assert len(state['basis']) == state['Hproduct'].shape[0]
            assert state['w'].shape[1] == state['k']
            seen.append((state['cycle'], state['k']))
            return {'cycle': state['cycle'], 'k': state['k']}

        instrumented = solve(method, problem, dict(config, profile=True,
                            diagnostic_callback=callback, diagnostic_steps=[1, 5, 12]))
        instrumented_dense = (instrumented['solution_dense'] if method == 'dgmres'
                              else tt.to_dense(instrumented['solution_tt']))
        assert torch.equal(dense, instrumented_dense), method
        assert len(seen) == len(instrumented['diagnostic_history']) > 0
        metrics = instrumented['metrics']
        assert metrics['diagnostic_seconds'] > 0
        assert abs(sum(metrics['profile_seconds'].values())-metrics['seconds']) < 1e-10
        assert result['metrics']['profile_seconds'] == {}
        records.append({'method': method, 'iterations': result['iterations'],
                        'true_residual_dense': true_residual,
                        'projection_count': result['metrics']['projection_count'],
                        'profile_callback_unchanged': True,
                        'callback_points': len(seen)})
    print(json.dumps({'status': 'passed', 'phase': 'CPU_small_correctness_check',
                      'N': 64, 'cases': records}, indent=2))


if __name__ == '__main__':
    main()
