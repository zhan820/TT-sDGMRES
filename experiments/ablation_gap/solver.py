"""Restarted DGMRES variants for mechanism ablation and gap diagnostics.

The TT path never constructs a full vector.  It evaluates A^a (b-Ax) using
untruncated MPO products, block TT addition, and QR-based TT norms.  Rounding
is confined to the Arnoldi updates, reconstruction, and restart basis.

The reduced matrix is Hbar_(k+a) ... Hbar_k.  The sketched variant keeps
the corresponding projected columns fixed during each restart cycle.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from contextlib import contextmanager

import torch

try:
    import tt_ops as tt
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'drazin_correctness'))
    import tt_ops as tt


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


class _Profiler:
    """Exclusive synchronized wall-time buckets, enabled only in profile runs."""
    names = ('matvec', 'round_after_matvec', 'projection_dot_update',
             'round_after_projection', 'sketch_setup_apply', 'small_problem',
             'reconstruction', 'certification', 'other')

    def __init__(self, device, enabled):
        self.device, self.enabled = device, enabled
        self.seconds = {name: 0.0 for name in self.names}

    @contextmanager
    def phase(self, name):
        if not self.enabled:
            yield
            return
        _sync(self.device)
        start = time.perf_counter()
        try:
            yield
        finally:
            _sync(self.device)
            self.seconds[name] += time.perf_counter()-start


def _least_squares(matrix, rhs):
    u, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
    threshold = max(matrix.shape) * torch.finfo(matrix.dtype).eps * singular[0]
    inverse = torch.where(singular > threshold, singular.reciprocal(),
                          torch.zeros_like(singular))
    coefficient = vh.T @ (inverse * (u.T @ rhs))
    return (coefficient, torch.linalg.vector_norm(rhs-matrix@coefficient),
            float(singular[-1]), int((singular > threshold).sum()))


def _unique_storage_bytes(*objects, exclude=()):
    """Count underlying tensor arrays once, including aliases/views once."""
    def collect(value, found):
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            key = (str(value.device), storage.data_ptr())
            found[key] = storage.nbytes()
        elif isinstance(value, (tuple, list)):
            for item in value:
                collect(item, found)
        elif isinstance(value, dict):
            for item in value.values():
                collect(item, found)
    included, omitted = {}, {}
    for value in objects:
        collect(value, included)
    collect(exclude, omitted)
    return sum(size for key, size in included.items() if key not in omitted)


@torch.inference_mode()
def solve(method, problem, config=None):
    """Solve from x0=0 without a preconditioner or a range projection.

    ``problem`` provides A_mpo, b_tt, dims, index for TT methods.  Ordinary
    DGMRES additionally needs A_operator and b_full.  Returned ``solution``
    has the method's native representation; no TT result is densified.

    Optional ``time_limit_seconds`` is checked after an Arnoldi step.  A
    valid candidate is reconstructed and certified before returning a
    time_limit status, so the limit can be exceeded by the current step
    and its certification.  No limit is imposed when the option is absent.

    ``profile=True`` measures exclusive synchronized wall times and is meant
    for separate profiling runs, not the main timing comparison.
    ``diagnostic_callback(state)`` observes selected candidate iterates without
    changing their acceptance. ``diagnostic_steps`` selects within-cycle k
    values; when omitted the callback sees every solvable k. Callback inputs
    are borrowed read-only objects valid until the callback returns.
    """
    config = dict(config or {})
    method = {'DGMRES': 'dgmres', 'TT-DGMRES': 'tt_dgmres',
              'TT-sDGMRES': 'tt_sdgmres', 'TT-SDGMRES': 'tt_sdgmres'}.get(method, method)
    if method not in ('dgmres', 'tt_dgmres', 'tt_sdgmres', 'tt_sdgmres_full'):
        raise ValueError('Unknown solver method: ' + str(method))
    is_tt = method != 'dgmres'
    sketched = method in ('tt_sdgmres', 'tt_sdgmres_full')
    short_window = method == 'tt_sdgmres'
    a = int(problem['index'])
    dims = tuple(int(n) for n in problem['dims'])
    m = int(config.get('m', 40))
    cycles_limit = int(config.get('max_cycles', 20))
    window = int(config.get('window', 2))
    tol = float(config.get('tol', 1e-8))
    eps_b = float(config.get('eps_basis', 1e-12))
    eps_x = float(config.get('eps_solution', 1e-12))
    eps_initial = float(config.get('eps_initial', 1e-14))
    trace_true = bool(config.get('record_true_each_step', False))
    callback = config.get('diagnostic_callback')
    diagnostic_steps = config.get('diagnostic_steps')
    if callback is not None and not callable(callback):
        raise TypeError('diagnostic_callback must be callable.')
    if diagnostic_steps is not None:
        diagnostic_steps = {int(k) for k in diagnostic_steps}
    breakdown_tol = float(config.get('breakdown_tol', 100*torch.finfo(torch.float64).eps))
    seed = int(config.get('seed', 0))
    rank = int(config.get('sketch_rank', 16))
    rows = int(config.get('sketch_rows', 256))
    time_limit = float(config.get('time_limit_seconds', math.inf))
    if (a < 0 or not dims or min(dims) < 1 or m < 1 or cycles_limit < 1 or window < 1
            or not 0 < tol < 1 or not 0 <= eps_b < 1 or not 0 <= eps_x < 1
            or not 0 <= eps_initial < 1 or breakdown_tol < 0 or time_limit <= 0):
        raise ValueError('Invalid solver settings.')
    if sketched and (rows < m+1 or rank < 1 or rows % rank):
        raise ValueError('Require sketch rows >= m+1 and a positive rank dividing rows.')
    rhs_data = problem['b_tt'] if is_tt else problem['b_full']
    like = rhs_data[0] if is_tt else rhs_data
    operator = problem['A_mpo'] if is_tt else problem['A_operator']
    if like.dtype != torch.float64:
        raise ValueError('Storage scaling uses float64 throughout.')
    device = like.device
    profiler = _Profiler(device, bool(config.get('profile', False)))
    norm = tt.norm if is_tt else torch.linalg.vector_norm
    dot = tt.dot if is_tt else torch.dot
    scale = tt.scale if is_tt else lambda value, alpha: value*alpha
    add = tt.add if is_tt else lambda left, right, alpha=1.0: left+alpha*right
    storage = tt.storage if is_tt else lambda value: value.numel()*value.element_size()
    matvec = (lambda value: tt.matvec(operator, value)) if is_tt else lambda value: operator@value
    stats = {
        'round_calls': 0, 'arnoldi_round_calls': 0, 'restart_round_calls': 0,
        'reconstruction_round_calls': 0, 'matvec_calls': 0,
        'certification_matvec_calls': 0, 'projection_count': 0,
        'max_tt_rank': 1 if is_tt else 0, 'peak_basis_bytes': 0,
        'peak_sketch_bytes': 0, 'peak_persistent_solver_bytes': 0,
        'sketch_rows': rows if sketched else 0, 'sketch_rank': rank if sketched else 0,
        'orthogonalization': 'short_window' if short_window else 'full_MGS',
        'orthogonalization_window': window if short_window else None,
        'profile_enabled': profiler.enabled,
        'diagnostic_callback_enabled': callback is not None,
        'rounding': 'deterministic_QR_SVD' if is_tt else 'none',
        'certification': ('untruncated_MPO_TT_products_and_QR_norm' if is_tt
                          else 'matrix_free_full_vector_float64'),
        'initialization': 'untruncated_transformed_rhs_then_TT_round' if is_tt else 'full_vector',
        'small_least_squares': 'SVD_on_solver_device',
        'breakdown_events': 0, 'breakdown_tol': breakdown_tol,
        'total_correction_directions': 0, 'initial_tt_relative_error': None,
        'restart_basis_relative_errors': [], 'eps_initial': eps_initial,
        'full_vector_constructed_by_solver': not is_tt,
        'persistent_storage_scope': ('native iterate, transformed rhs/residual, Krylov basis, '
                                     'Hessenberg and reduced arrays, sketch cores; input arrays '
                                     'and transient operation workspace excluded; unique storage'),
    }
    history, model_history, true_history, diagnostic_history = [], [], [], []
    diagnostic_seconds = 0.0
    _sync(device)
    started = time.perf_counter()

    def elapsed():
        _sync(device)
        return time.perf_counter()-started-diagnostic_seconds

    def power(value, exponent):
        for _ in range(exponent):
            value = matvec(value)
            stats['certification_matvec_calls'] += 1
        return value

    def transformed(candidate):
        # No TT-round occurs in this path.
        stats['certification_matvec_calls'] += 1
        return power(add(rhs_data, matvec(candidate), -1.0), a)

    def rnd(value, eps, kind):
        if not is_tt:
            return value
        stats['round_calls'] += 1
        stats[kind+'_round_calls'] += 1
        result = tt.round_tt(value, eps)
        stats['max_tt_rank'] = max(stats['max_tt_rank'], tt.max_rank(result))
        return result

    def reconstruct(base, basis, coefficients, diagnostic=False):
        result = base
        for vector, coefficient in zip(basis, coefficients):
            result = add(result, vector, coefficient)
            if is_tt:
                result = (tt.round_tt(result, eps_x) if diagnostic
                          else rnd(result, eps_x, 'reconstruction'))
        return result

    def track_persistent(*values):
        stats['peak_persistent_solver_bytes'] = max(stats['peak_persistent_solver_bytes'],
            _unique_storage_bytes(*values, exclude=(rhs_data, operator if is_tt else ())))

    if is_tt:
        x = [like.new_zeros((1, dims[0], 1))]
        x.extend(like.new_ones((1, n, 1)) for n in dims[1:])
    else:
        x = torch.zeros_like(rhs_data)
    with profiler.phase('certification'):
        ab = power(rhs_data, a)
        denominator = float(norm(ab))
    target = tol*denominator
    total_steps, cycles, certified_steps = 0, 0, 0
    status, converged = 'cycle_limit', False
    stats['transformed_rhs_norm'] = denominator
    if denominator == 0:
        status, converged = 'zero_transformed_rhs', True
    else:
        history.append({'cycle': 0, 'arnoldi_step': 0, 'correction_dim': 0,
                        'total_arnoldi_steps': 0, 'model_relative_residual': 1.0,
                        'true_relative_residual': 1.0, 'seconds': elapsed()})
        if trace_true:
            true_history.append(dict(history[-1], record_kind='initial'))
    track_persistent(x, ab)

    for cycle in range(cycles_limit if not converged else 0):
        with profiler.phase('certification'):
            g = ab if cycle == 0 else transformed(x)
            beta = float(norm(g))
        if beta <= target:
            status, converged = 'converged', True
            break
        base = x
        q = scale(g, 1.0/beta)
        if is_tt:
            q_exact = q
            q = rnd(q_exact, eps_initial, 'restart')
            conversion = float(norm(add(q, q_exact, -1.0)))
            stats['restart_basis_relative_errors'].append(conversion)
            if stats['initial_tt_relative_error'] is None:
                stats['initial_tt_relative_error'] = conversion
            del q_exact
        basis = [q]
        stats['peak_basis_bytes'] = max(stats['peak_basis_bytes'], storage(q))
        h = like.new_zeros((m+a+1, m+a))
        sketch, projected, frozen_columns = None, [], []
        if sketched:
            with profiler.phase('sketch_setup_apply'):
                sketch = tt.OrthogonalTTStack(dims, rows, rank, seed+100003*cycle, like)
                projected.append(sketch.apply(q))
                least_rhs = beta*projected[0]
                # Use the untruncated transformed rhs, not a rounded replacement.
                model_denominator = float(torch.linalg.vector_norm(sketch.apply(ab)))
            stats['peak_sketch_bytes'] = max(stats['peak_sketch_bytes'], tt.storage(sketch.cores))
        else:
            least_rhs = None
            model_denominator = denominator
        model_target = tol*model_denominator
        last_candidate, cycle_k = base, 0
        timed_out = False
        track_persistent(x, ab, g, basis, h, projected, frozen_columns,
                         sketch.cores if sketch else (), least_rhs)

        for j0 in range(m+a):
            j = j0+1
            with profiler.phase('matvec'):
                raw = matvec(basis[j0])
            stats['matvec_calls'] += 1
            gamma = float(norm(raw))
            with profiler.phase('round_after_matvec'):
                work = rnd(raw, eps_b, 'arnoldi')
            del raw
            first = max(0, j-window) if short_window else 0
            for i in range(first, j):
                with profiler.phase('projection_dot_update'):
                    coefficient = dot(basis[i], work)
                    h[i, j0] = coefficient
                    updated = add(work, basis[i], -coefficient)
                with profiler.phase('round_after_projection'):
                    work = rnd(updated, eps_b, 'arnoldi')
                del updated
                stats['projection_count'] += 1
            hnext = float(norm(work))
            h[j, j0] = hnext
            total_steps += 1
            broken = hnext <= breakdown_tol*max(gamma, torch.finfo(torch.float64).tiny)
            if broken:
                stats['breakdown_events'] += 1
                k = min(j, m)
                with profiler.phase('small_problem'):
                    small = torch.linalg.matrix_power(h[:j, :j], a+1)[:, :k]
                    if sketched:
                        w = torch.stack(projected, dim=1) @ small
                    else:
                        w = small
                        least_rhs = like.new_zeros(j)
                        least_rhs[0] = beta
            else:
                qnew = scale(work, 1.0/hnext)
                basis.append(qnew)
                if sketched:
                    with profiler.phase('sketch_setup_apply'):
                        projected.append(sketch.apply(qnew))
                stats['peak_basis_bytes'] = max(stats['peak_basis_bytes'],
                                                 sum(storage(v) for v in basis))
                if is_tt:
                    stats['max_tt_rank'] = max(stats['max_tt_rank'], tt.max_rank(qnew))
                if j <= a:
                    if elapsed() >= time_limit:
                        timed_out = True
                        break
                    continue
                k = j-a
                with profiler.phase('small_problem'):
                    small = h[:k+1, :k]
                    for n in range(k+1, j+1):
                        small = h[:n+1, :n] @ small
                    if sketched:
                        frozen_columns.append(torch.stack(projected, dim=1) @ small[:, -1])
                        w = torch.stack(frozen_columns, dim=1)
                    else:
                        w = small
                        least_rhs = like.new_zeros(j+1)
                        least_rhs[0] = beta
            with profiler.phase('small_problem'):
                y, model_norm, sigma_min, small_rank = _least_squares(w, least_rhs)
            model_relative = float(model_norm)/model_denominator if model_denominator else math.inf
            model_history.append({'cycle': cycle+1, 'arnoldi_step': j, 'correction_dim': k,
                                  'total_arnoldi_steps': total_steps,
                                  'model_relative_residual': model_relative,
                                  'model_denominator': model_denominator,
                                  'model_absolute_residual': float(model_norm),
                                  'small_sigma_min': sigma_min, 'small_rank': small_rank,
                                  'breakdown': broken})
            model_stop = float(model_norm) <= model_target
            timed_out = elapsed() >= time_limit
            check_now = model_stop or k == m or broken or timed_out
            track_persistent(x, ab, g, basis, h, projected, frozen_columns,
                             sketch.cores if sketch else (), least_rhs, small, w, y)
            observe = callback is not None and (diagnostic_steps is None or k in diagnostic_steps)

            def emit_diagnostic(candidate):
                record = callback({
                    'method': method, 'operator': operator, 'rhs': rhs_data,
                    'cycle': cycle+1, 'total_steps': total_steps,
                    'j': j, 'arnoldi_step': j, 'k': k, 'a': a,
                    'base': base, 'g': g, 'beta': beta, 'basis': basis,
                    'H': h, 'Hproduct': small, 'y': y, 'sketch': sketch,
                    'projected': projected, 'frozen_columns': frozen_columns,
                    'candidate': candidate, 'eps_b': eps_b, 'eps_x': eps_x,
                    'eps_initial': eps_initial, 'denominator': denominator,
                    'least_rhs': least_rhs, 'w': w,
                    'model_residual': least_rhs-w@y,
                    'broken': broken, 'breakdown': broken,
                })
                if record is not None:
                    diagnostic_history.append(record)

            if (trace_true or observe) and not check_now:
                _sync(device)
                diagnostic_started = time.perf_counter()
                candidate_diag = reconstruct(base, basis[:k], y, diagnostic=True)
                if trace_true:
                    original_matvec_count = stats['certification_matvec_calls']
                    residual_diag = transformed(candidate_diag)
                    relative_diag = float(norm(residual_diag))/denominator
                    stats['certification_matvec_calls'] = original_matvec_count
                    del residual_diag
                if observe:
                    emit_diagnostic(candidate_diag)
                _sync(device)
                diagnostic_seconds += time.perf_counter()-diagnostic_started
                if trace_true:
                    true_history.append({'cycle': cycle+1, 'arnoldi_step': j, 'correction_dim': k,
                                         'total_arnoldi_steps': total_steps,
                                         'true_relative_residual': relative_diag,
                                         'seconds': elapsed(), 'record_kind': 'diagnostic'})
                del candidate_diag
            if check_now:
                with profiler.phase('reconstruction'):
                    candidate = reconstruct(base, basis[:k], y)
                with profiler.phase('certification'):
                    residual = transformed(candidate)
                    actual = float(norm(residual))
                track_persistent(x, candidate, residual, ab, g, basis, h, projected,
                                 frozen_columns, sketch.cores if sketch else (), least_rhs, w, y)
                history.append({'cycle': cycle+1, 'arnoldi_step': j, 'correction_dim': k,
                                'total_arnoldi_steps': total_steps,
                                'model_relative_residual': model_relative,
                                'model_denominator': model_denominator,
                                'true_relative_residual': actual/denominator,
                                'seconds': elapsed(), 'breakdown': broken,
                                'small_sigma_min': sigma_min})
                if trace_true:
                    true_history.append(dict(history[-1], record_kind='solver_check'))
                if observe:
                    _sync(device)
                    diagnostic_started = time.perf_counter()
                    emit_diagnostic(candidate)
                    _sync(device)
                    diagnostic_seconds += time.perf_counter()-diagnostic_started
                last_candidate, cycle_k = candidate, k
                certified_steps = total_steps
                if actual <= target:
                    status, converged = 'converged', True
                break
        x = last_candidate
        cycles = cycle+1
        stats['total_correction_directions'] += cycle_k
        if converged:
            break
        if timed_out:
            status = 'time_limit'
            break
        finite = all(bool(torch.isfinite(c).all()) for c in x) if is_tt else bool(torch.isfinite(x).all())
        if not finite:
            status = 'nonfinite_iterate'
            break

    with profiler.phase('certification'):
        final_g = transformed(x)
        final_norm = float(norm(final_g))
    relative = final_norm/denominator if denominator else 0.0
    stats['final_solution_bytes'] = storage(x)
    stats['final_tt_ranks'] = [int(c.shape[-1]) for c in x[:-1]] if is_tt else []
    stats['final_true_relative_residual'] = relative
    stats['solution_arnoldi_step'] = certified_steps
    stats['actual_device'], stats['dtype'] = str(device), str(like.dtype)
    stats['seconds'] = elapsed()
    stats['diagnostic_seconds'] = diagnostic_seconds
    stats['total_seconds'] = stats['seconds']+diagnostic_seconds
    if profiler.enabled:
        accounted = sum(value for name, value in profiler.seconds.items() if name != 'other')
        profiler.seconds['other'] = max(0.0, stats['seconds']-accounted)
        stats['profile_seconds'] = dict(profiler.seconds)
        stats['profile_total_seconds'] = sum(profiler.seconds.values())
    else:
        stats['profile_seconds'] = {}
        stats['profile_total_seconds'] = None
    return {'solution': x, 'solution_tt': x if is_tt else None,
            'solution_dense': None if is_tt else x, 'history': history,
            'model_history': model_history, 'true_residual_history': true_history,
            'diagnostic_history': diagnostic_history,
            'converged': converged, 'status': status, 'iterations': total_steps,
            'solution_arnoldi_step': certified_steps, 'cycles': cycles,
            'metrics': stats, 'true_relative_residual': relative,
            'seconds': stats['seconds']}
