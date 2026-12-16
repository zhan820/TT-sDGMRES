"""Restarted full-vector and TT baselines on the archived plain problem.

Place this module beside baseline_pkg/{solver,problem,tt_ops}.py from
neumann_seven.files7(True). Call baseline(p,cfg,method) with the same
engine.make_problem output used by both randomized solvers.
"""
import hashlib
import math
from pathlib import Path
import time

import torch
from baseline_pkg import tt_ops as tt
from baseline_pkg.problem import NeumannOperator


def _load_solver():
    """Keep the archived solver intact except for diagnostic sampling."""
    path = Path(__file__).resolve().parent/'baseline_pkg'/'solver.py'
    src = path.read_text(encoding='utf8')
    if hashlib.sha256(src.encode()).hexdigest() != 'e38dd1ebec06140745402576649110ca347fbd07efac5140cff5451a0c5bcc78':
        raise ValueError('Expected the monitored seven-mode solver from files7(True)')
    condition = "if trace_true and config.get('record_true_each_step',False) and not check_now:"
    assert src.count(condition) == 1
    src = src.replace(condition, condition[:-1]+' and k % 10 == 0:')
    src = src.replace('    import tt_ops as tt', '    from baseline_pkg import tt_ops as tt')
    ns = dict(__file__=str(path), __name__='baseline_pkg.sparse_measurements')
    exec(compile(src, str(path), 'exec'), ns)
    return ns['solve']


_solve = _load_solver()


@torch.inference_mode()
def baseline(p, cfg, method, smoke=False):
    """Additional probes every ten correction directions never trigger a stop."""
    if method not in ('dgmres', 'tt_dgmres', 'fast_dgmres'):
        raise ValueError(method)
    dims = tuple(p['shape'])
    device = p['b'].device
    if p['index'] != 1 or p['metadata']['family'] not in ('markov','overflow'):
        raise ValueError('Expected the archived index-one Neumann problem')
    if smoke:
        if math.prod(dims) > 10000:
            raise ValueError('Smoke test requires a small problem')
    elif (dims != (12,)*7 or p['metadata']['problem_seed'] != 20261121 or
          device.type != 'cuda' or torch.cuda.get_device_name(device) != 'NVIDIA L4'):
        raise ValueError('Formal baselines require the original 12^7 problem on L4')

    assert p['b'].dtype == torch.float64 and cfg['tol'] == 1.e-8
    opts = dict(m=40, max_cycles=4, tol=cfg['tol'], eps_initial=1.e-14,
                eps_basis=1.e-12, eps_solution=1.e-12, time_limit_seconds=1200.,
                record_checks=True, record_true_each_step=True)
    # Use the stored right-hand side and MPO directly. The stencil is
    # identical to this problem's equally weighted Neumann Kronecker sum.
    data = dict(A_mpo=p['operator_cores'], b_tt=p['b'].cores, dims=dims, index=1)
    stencil = p['A_operator']
    if method in ('dgmres','fast_dgmres'):
        data.update(A_operator=stencil, b_full=tt.to_dense(data['b_tt']))
    execute, setup = _solve, {}
    if method == 'fast_dgmres':
        from fast_dgmres import solve as execute, warm_stencil
        setup = warm_stencil(stencil, data['b_full'])
        print('STENCIL_TEST',setup,flush=True)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    out = execute(method, data, opts)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        peak_bytes = torch.cuda.max_memory_allocated(device)
    else:
        peak_bytes = 0
    stats = out['metrics']
    # Independent full-vector verification after the solver and peak reset
    # window. No dense reference or comparison vector enters the TT solver.
    start = time.perf_counter()
    b = data['b_full'] if method in ('dgmres','fast_dgmres') else tt.to_dense(data['b_tt'])
    x = out['solution'] if method in ('dgmres','fast_dgmres') else tt.to_dense(out['solution'])
    norm = torch.linalg.vector_norm
    dense_residual = float(norm(stencil @ (b - stencil @ x))/norm(stencil @ b))
    rel_error = None
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    verification = time.perf_counter()-start
    residual = out['true_relative_residual']
    if abs(dense_residual-residual) > 5.e-12 or not math.isfinite(dense_residual):
        raise ArithmeticError(('Independent residual mismatch', dense_residual, residual))
    if out['converged'] and max(dense_residual,residual) > opts['tol']:
        raise ArithmeticError('Unverified convergence')
    trace = [dict(step=t['total_arnoldi_steps'], seconds=t['seconds'],
                  residual=t['true_relative_residual'], kind=t['record_kind'],
                  cycle=t['cycle'], correction_dim=t['correction_dim'],
                  extra_residual_seconds=t['extra_residual_seconds'],
                  logging_seconds=t['logging_seconds'])
             for t in out['true_residual_history']]
    assert trace[0]['step'] == 0 and trace[0]['residual'] == 1.
    assert trace[-1]['step'] == out['iterations'] and trace[-1]['kind'] == 'solver_check'
    assert abs(trace[-1]['residual']-residual) < 1.e-13
    assert all(t['correction_dim'] in (10,20,30)
               for t in trace if t['kind']=='diagnostic')
    assert sum(t['kind']=='diagnostic' for t in trace) == stats['extra_residual_count']
    assert all(u['step']<v['step'] and u['seconds']<v['seconds']
               for u,v in zip(trace, trace[1:]))
    return dict(method=method, status=out['status'], steps=out['iterations'],
                online=out['seconds'], extra=stats['diagnostic_seconds'],
                wall=stats['total_seconds'], peak_rank=stats['max_tt_rank'],
                residual=residual, rel_error=rel_error, trace=trace,
                dense_check=dense_residual, cycles=out['cycles'],
                extra_residual_seconds=stats['extra_residual_seconds'],
                logging_seconds=stats['logging_seconds'], verification_seconds=verification,
                peak_allocated_bytes=peak_bytes, peak_basis_bytes=stats['peak_basis_bytes'],
                projection_count=stats['projection_count'], arnoldi_round_calls=stats['arnoldi_round_calls'],
                correction_directions=stats['total_correction_directions'], settings=opts,
                probe_interval=10, device=str(device), optimization=dict(**setup,**stats.get('optimized',{})))
