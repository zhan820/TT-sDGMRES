"""Time a fixed first cycle of the existing restarted, full-MGS TT-DGMRES solver.

Run from the repository root with
python -m experiments.neumann_two_local_20261103.profile_arnoldi
"""
import os

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'

import json
import platform
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments.neumann_large_pc_20261029.tt_problem import build
from experiments.neumann_three_pc_20261029.run import preset
from experiments.neumann_three_pc_20261029.solver import TTArithmetic, core
from . import restarted_solver


def profile(problem, config):
    times = dict(projection_round=0., projection_other=0., matvec_round=0.)
    calls = dict(inner=0, sub=0, qr=0, matvec_round=0)
    clock = dict(in_sub=False, qr_start=None, after_matvec=False)
    original_qr = core._ttn_left_qr

    def traced_qr(cores):
        if clock['in_sub']:
            if clock['qr_start'] is not None:
                raise AssertionError('Expected one left QR sweep per projection.')
            calls['qr'] += 1
            clock['qr_start'] = perf_counter()
        return original_qr(cores)

    class TimedArithmetic(TTArithmetic):
        def a(self, x):
            clock['after_matvec'] = True
            return super().a(x)

        def rounded(self, x):
            if not clock['after_matvec']:
                return super().rounded(x)
            clock['after_matvec'] = False
            start = perf_counter()
            result = super().rounded(x)
            times['matvec_round'] += perf_counter() - start
            calls['matvec_round'] += 1
            return result

        def inner(self, x, y):
            # solve calls inner directly only during the MGS loop. Residual
            # evaluation and nullspace projection call inner from other frames.
            if sys._getframe(1).f_code is not restarted_solver.solve.__code__:
                return super().inner(x, y)
            start = perf_counter()
            value = super().inner(x, y)
            times['projection_other'] += perf_counter() - start
            calls['inner'] += 1
            return value

        def sub(self, x, v, h):
            # The solver assembles w-h*v and executes TT-round in one call.
            # The left QR sweep marks the boundary after assembling the sum.
            clock.update(in_sub=True, qr_start=None)
            start = perf_counter()
            value = super().sub(x, v, h)
            finish = perf_counter()
            times['projection_other'] += clock['qr_start'] - start
            times['projection_round'] += finish - clock['qr_start']
            clock['in_sub'] = False
            calls['sub'] += 1
            return value

    with ExitStack() as stack:
        stack.enter_context(patch.object(restarted_solver, 'TTArithmetic', TimedArithmetic))
        stack.enter_context(patch.object(core, '_ttn_left_qr', traced_qr))
        summary = restarted_solver.solve(problem, config)['summary']
    if summary['failure'] or summary['iterations'] != config['maxit']:
        raise RuntimeError((summary['failure'], summary['status'], summary['iterations']))
    steps = summary['arnoldi_steps']
    projections = steps * (steps + 1) // 2
    if calls != dict(inner=projections, sub=projections, qr=projections, matvec_round=steps):
        raise AssertionError(calls)
    arnoldi = summary['phase_seconds']['orthogonalization']
    total = summary['algorithm_seconds']
    times['arnoldi_other'] = arnoldi - sum(times.values())
    times['solver_other'] = total - arnoldi
    if min(times.values()) < 0 or not np.isclose(sum(times.values()), total):
        raise AssertionError(times)
    return dict(seconds=times, total_seconds=total, steps=steps, projections=projections,
                calls=calls, correction_dimension=summary['cycles'][0]['correction_dimension'],
                cycles=len(summary['cycles']), peak_basis_rank=summary['peak_basis_rank'],
                final_metrics=summary['final_metrics'], status=summary['status'])


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config = preset()
    config.update(n=12, d=6, seed=3, maxit=12, restart_length=12, max_seconds=900,
                  actual_check_every=0, actual_check_retry_steps=10, preconditioner='none',
                  round_eps=1e-8, update_eps=1e-8, target=1e-8)
    with threadpool_limits(limits=1):
        problem = build(config['n'], config['d'], seed=config['problem_seed'], config=config)
        profile(problem, dict(config, maxit=2, restart_length=2))
        runs = []
        for repeat in range(1, 4):
            run = profile(problem, config)
            runs.append(dict(repeat=repeat, **run))
            print(json.dumps(runs[-1]), flush=True)
    report = dict(
        solver='experiments.neumann_two_local_20261103.restarted_solver.solve',
        setup=dict(n=12, d=6, index=1, max_arnoldi_steps=config['maxit'],
                   max_cycles=1, x0='zero', preconditioner='none', problem_seed=config['problem_seed'],
                   round_eps=config['round_eps'], update_eps=config['update_eps'],
                   tol=config['target'], rank_cap=config['rank_cap'], warmup_arnoldi_steps=2,
                   cpu=os.environ.get('PROCESSOR_IDENTIFIER', platform.processor()),
                   system=platform.platform(), torch=torch.__version__, numpy=np.__version__,
                   torch_threads=torch.get_num_threads(), blas_threads=1),
        timing='Monotonic wall clock within solve; problem generation and warm-up excluded. '
               'Projection round starts at the left QR sweep of the assembled TT difference '
               'and ends at its return. Projection other includes inner products, guards and '
               'formal subtraction. Matvec round is the complete post-matvec compression call. '
               'Arnoldi other is the remaining time in the baseline Arnoldi timer. Solver '
               'other includes setup, normalization, small solves, iterate recovery, true '
               'residual checks and solver bookkeeping. The timed cycle is a fixed workload.',
        runs=runs)
    target = Path(__file__).with_name('arnoldi_profile.json')
    target.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
