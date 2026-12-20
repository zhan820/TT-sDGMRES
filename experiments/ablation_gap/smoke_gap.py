"""Small CPU identity checks for diagnostic code, not formal experiment data."""
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solver import solve
from gap_diagnostics import GapDiagnostics
from neumann_problem import make_problem as neumann
from coupled_problem import make_problem as coupled


def main():
    torch.set_num_threads(2)
    problems = [('neumann', neumann(n=4, order=3, with_full=False))]
    for a in (2, 3):
        problems.append(('coupled_a'+str(a), coupled(n=2, physical_order=2, index=a,
                                                    convection=2.0, device='cpu')))
    problems.append(('neumann_truncated', neumann(n=6, order=3, with_full=False)))
    checks = []
    for name, problem in problems:
        for method in ('tt_dgmres', 'tt_sdgmres'):
            diag = GapDiagnostics(problem)
            eps = 0.05 if name == 'neumann_truncated' else 1e-3
            config = dict(m=5, max_cycles=1, tol=1e-14, eps_basis=eps,
                          eps_solution=eps, eps_initial=eps,
                          sketch_rows=32, sketch_rank=4, seed=0,
                          diagnostic_callback=diag, diagnostic_steps=None)
            result = solve(method, problem, config)
            points = result['diagnostic_history']
            assert points, (name, method)
            assert all(p['bound_valid'] and p['local_bound_valid'] for p in points)
            assert all(p['dolgov_bound_valid'] is not False for p in points)
            assert all(p['row_pinv_bound_valid'] is not False for p in points)
            assert all(p['identity_error_norm']/p['denominator'] < 2e-10 for p in points)
            assert all(p['propagation_identity_error_norm']/p['denominator'] < 2e-10 for p in points)
            assert all(p['reduced_column_consistency_norm'] < 1e-10 for p in points)
            last = points[-1]
            if name == 'neumann_truncated':
                assert any(p['gap_above_numeric_floor'] for p in points)
                assert max(p['initial_error_norm']/p['denominator'] for p in points) > 1e-5
            assert abs(last['true_relative_residual']-result['true_relative_residual']) < 2e-10
            checks.append({'problem': name, 'method': method, 'points': len(points),
                           'max_identity_relative_error': max(p['identity_error_norm']/p['denominator'] for p in points),
                           'max_propagation_relative_error': max(p['propagation_identity_error_norm']/p['denominator'] for p in points),
                           'max_initial_relative_error': max(p['initial_error_norm']/p['denominator'] for p in points),
                           'all_bounds_valid': True,
                           'final_relative_gap': last['relative_gap'],
                           'final_effectivity': last['effectivity']})
    print(json.dumps({'status': 'passed', 'phase': 'small_CPU_correctness_check',
                      'cases': checks}, indent=2))


if __name__ == '__main__':
    main()
