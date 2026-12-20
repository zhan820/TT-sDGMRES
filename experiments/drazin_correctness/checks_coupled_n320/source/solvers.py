"""DGMRES, TT-DGMRES and fixed-sketch TT-sDGMRES correctness solvers.

Implements the manuscript's Hessenberg-product formulation, including the
closed H^(a+1) formula at Arnoldi breakdown.  No range projection, deflation,
preconditioner or adaptive tolerances are added.  Exact dense transformed
residuals are used for initialization/restart and independent certification
in this small-problem experiment.  Arnoldi TT matvecs use only MPO/TT cores.
"""
import math
import time
import torch

try:
    from . import tt_ops as tt
except ImportError:
    import tt_ops as tt


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _power_apply(a, x, exponent):
    for _ in range(exponent):
        x = a @ x
    return x


def _least_squares(w, rhs):
    # CUDA gels assumes full rank; SVD also handles numerical rank deficiency.
    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    threshold = max(w.shape) * torch.finfo(w.dtype).eps * s[0]
    inverse = torch.where(s > threshold, s.reciprocal(), torch.zeros_like(s))
    y = vh.T @ (inverse * (u.T @ rhs))
    return y, torch.linalg.vector_norm(rhs-w@y), float(s[-1]), int((s > threshold).sum())


@torch.inference_mode()
def solve(method, A_dense, A_mpo, b_dense, b_tt, index, config=None):
    config = dict(config or {})
    aliases = {'DGMRES': 'dgmres', 'TT-DGMRES': 'tt_dgmres',
               'TT-sDGMRES': 'tt_sdgmres', 'TT-SDGMRES': 'tt_sdgmres'}
    method = aliases.get(method, method)
    if method not in ('dgmres', 'tt_dgmres', 'tt_sdgmres'):
        raise ValueError('Unknown solver method: '+str(method))
    if A_dense.dtype != torch.float64 or b_dense.dtype != torch.float64:
        raise ValueError('The experiment requires real float64 arithmetic.')
    a = int(index)
    if a < 0:
        raise ValueError('Index must be nonnegative.')
    m = int(config.get('m', config.get('restart', 16)))
    cycles_limit = int(config.get('max_cycles', 20))
    window = int(config.get('window', 2))
    tol = float(config.get('tol', 1e-8))
    eps_b = float(config.get('eps_basis', 1e-12))
    eps_x = float(config.get('eps_solution', 1e-12))
    eps_initial = float(config.get('eps_initial', 0.0))
    trace_true = bool(config.get('record_true_each_step', False))
    breakdown_tol = float(config.get('breakdown_tol', 100*torch.finfo(torch.float64).eps))
    seed = int(config.get('seed', 0))
    rank = int(config.get('sketch_rank', 8))
    rows = int(config.get('sketch_rows', 128))
    if m < 1 or cycles_limit < 1 or window < 1 or tol <= 0 or eps_initial < 0:
        raise ValueError('Invalid solver settings.')
    dims = tuple(core.shape[1] for core in b_tt)
    device = b_dense.device
    is_tt, sketched = method != 'dgmres', method == 'tt_sdgmres'
    if sketched and rows < m+1:
        raise ValueError('Sketch needs at least m+1 rows.')
    stats = {'round_calls': 0, 'matvec_calls': 0, 'projection_count': 0,
             'max_tt_rank': 1, 'peak_basis_bytes': 0, 'sketch_rows': rows if sketched else 0,
             'sketch_rank': rank if sketched else 0, 'rounding': 'deterministic_QR_SVD',
             'initialization': 'dense_exact_transformed_residual_then_TT_SVD_eps0',
             'certification': 'dense_original_operator_float64',
             'small_least_squares': 'torch_SVD_on_solver_device',
             'breakdown_events': 0, 'breakdown_tol': breakdown_tol,
             'initial_tt_relative_error': None, 'total_correction_directions': 0,
             'rhs_tt_relative_error': float(torch.linalg.vector_norm(tt.to_dense(b_tt)-b_dense)
                                            / torch.linalg.vector_norm(b_dense))}
    history = []
    model_history = []
    true_residual_history = []
    diagnostic_seconds = 0.0
    if not isinstance(A_dense, torch.Tensor):
        stats['certification'] = 'matrix_free_original_operator_full_vector_float64'
        stats['initialization'] = 'matrix_free_transformed_residual_then_TT_SVD'
    stats['eps_initial'] = eps_initial
    _sync(device)
    started = time.perf_counter()
    x_dense = torch.zeros_like(b_dense)
    if is_tt and eps_initial > 0:
        x = [b_dense.new_zeros((1, dims[0], 1))]
        x.extend(b_dense.new_ones((1, n, 1)) for n in dims[1:])
    else:
        x = tt.dense_to_tt(x_dense, dims) if is_tt else x_dense
    ab = _power_apply(A_dense, b_dense, a)
    denominator = float(torch.linalg.vector_norm(ab))
    target = tol * denominator
    total_steps, cycles, status, converged = 0, 0, 'cycle_limit', False

    def elapsed():
        _sync(device)
        return time.perf_counter()-started-diagnostic_seconds

    def transformed(candidate):
        full = tt.to_dense(candidate) if is_tt else candidate
        return _power_apply(A_dense, b_dense-A_dense@full, a), full

    def rnd(value, eps):
        stats['round_calls'] += 1
        result = tt.round_tt(value, eps)
        stats['max_tt_rank'] = max(stats['max_tt_rank'], tt.max_rank(result))
        return result

    def reconstruct(base, basis, coefficients):
        candidate = base
        for vector, coefficient in zip(basis, coefficients):
            candidate = rnd(tt.add(candidate, vector, coefficient), eps_x) if is_tt else candidate+coefficient*vector
        return candidate

    if denominator == 0:
        converged, status = True, 'zero_transformed_rhs'
    else:
        history.append({'cycle': 0, 'arnoldi_step': 0, 'correction_dim': 0,
                        'total_arnoldi_steps': 0, 'model_relative_residual': 1.0,
                        'true_relative_residual': 1.0, 'seconds': elapsed()})
        if trace_true:
            true_residual_history.append(dict(history[-1], record_kind='initial'))

    for cycle in range(cycles_limit if not converged else 0):
        g_dense, x_dense = transformed(x)
        beta = float(torch.linalg.vector_norm(g_dense))
        if beta <= target:
            converged, status = True, 'converged'
            break
        base = x
        if is_tt:
            q = tt.dense_to_tt(g_dense/beta, dims, eps=eps_initial)
            conversion = float(torch.linalg.vector_norm(tt.to_dense(q)-g_dense/beta))
            if stats['initial_tt_relative_error'] is None:
                stats['initial_tt_relative_error'] = conversion
        else:
            q = g_dense/beta
        basis = [q]
        stats['peak_basis_bytes'] = max(stats['peak_basis_bytes'],
            tt.storage(q) if is_tt else q.numel()*q.element_size())
        h = b_dense.new_zeros((m+a+1, m+a))
        if sketched:
            # New independent sketch per restart; fixed throughout the cycle.
            sketch = tt.OrthogonalTTStack(dims, rows, rank, seed+100003*cycle, b_dense)
            projected = [sketch.apply(q)]
            rhs = beta * projected[0]
            model_denominator = float(torch.linalg.vector_norm(
                sketch.apply(tt.dense_to_tt(ab, dims, eps=eps_initial))))
            frozen_columns = []
        else:
            projected, rhs = None, None
            model_denominator = denominator
        model_target = tol * model_denominator
        last_candidate, last_dense, last_g = base, x_dense, g_dense
        cycle_k = 0
        for j0 in range(m+a):
            j = j0+1
            stats['matvec_calls'] += 1
            raw = tt.matvec(A_mpo, basis[j0]) if is_tt else A_dense@basis[j0]
            gamma = float(tt.norm(raw) if is_tt else torch.linalg.vector_norm(raw))
            work = rnd(raw, eps_b) if is_tt else raw
            first = max(0, j-window) if sketched else 0
            for i in range(first, j):
                coefficient = tt.dot(basis[i], work) if is_tt else torch.dot(basis[i], work)
                h[i, j0] = coefficient
                work = rnd(tt.add(work, basis[i], -coefficient), eps_b) if is_tt else work-coefficient*basis[i]
                stats['projection_count'] += 1
            hnext = float(tt.norm(work) if is_tt else torch.linalg.vector_norm(work))
            h[j, j0] = hnext
            total_steps += 1
            broken = hnext <= breakdown_tol*max(gamma, torch.finfo(torch.float64).tiny)
            if broken:
                stats['breakdown_events'] += 1
                k = min(j, m)
                small = torch.linalg.matrix_power(h[:j, :j], a+1)[:, :k]
                if sketched:
                    w = torch.stack(projected, dim=1) @ small
                    least_rhs = rhs
                else:
                    w = small
                    least_rhs = b_dense.new_zeros(j)
                    least_rhs[0] = beta
            else:
                qnew = tt.scale(work, 1/hnext) if is_tt else work/hnext
                basis.append(qnew)
                if sketched:
                    projected.append(sketch.apply(qnew))
                stats['peak_basis_bytes'] = max(stats['peak_basis_bytes'],
                    sum(tt.storage(v) for v in basis) if is_tt else sum(v.numel()*v.element_size() for v in basis))
                if is_tt:
                    stats['max_tt_rank'] = max(stats['max_tt_rank'], tt.max_rank(qnew))
                if j <= a:
                    continue
                k = j-a
                small = h[:k+1, :k]
                for n in range(k+1, j+1):
                    small = h[:n+1, :n] @ small
                if sketched:
                    frozen_columns.append(torch.stack(projected, dim=1) @ small[:, -1])
                    w = torch.stack(frozen_columns, dim=1)
                    least_rhs = rhs
                else:
                    w = small
                    least_rhs = b_dense.new_zeros(j+1)
                    least_rhs[0] = beta
            y, model_norm, sigma_min, small_rank = _least_squares(w, least_rhs)
            model_relative = float(model_norm)/model_denominator if model_denominator else math.inf
            model_history.append({'cycle': cycle+1, 'arnoldi_step': j,
                                  'correction_dim': k, 'total_arnoldi_steps': total_steps,
                                  'model_relative_residual': model_relative,
                                  'model_denominator': model_denominator,
                                  'model_absolute_residual': float(model_norm),
                                  'small_sigma_min': sigma_min, 'small_rank': small_rank,
                                  'breakdown': broken})
            model_stop = float(model_norm) <= model_target
            if trace_true and not (model_stop or k == m or broken):
                _sync(device)
                diagnostic_started = time.perf_counter()
                diagnostic_candidate = base
                for vector, coefficient in zip(basis[:k], y):
                    diagnostic_candidate = (tt.round_tt(tt.add(diagnostic_candidate, vector, coefficient), eps_x)
                                            if is_tt else diagnostic_candidate+coefficient*vector)
                diagnostic_g, diagnostic_full = transformed(diagnostic_candidate)
                diagnostic_relative = float(torch.linalg.vector_norm(diagnostic_g))/denominator
                _sync(device)
                diagnostic_seconds += time.perf_counter()-diagnostic_started
                true_residual_history.append({'cycle': cycle+1, 'arnoldi_step': j,
                    'correction_dim': k, 'total_arnoldi_steps': total_steps,
                    'true_relative_residual': diagnostic_relative,
                    'seconds': elapsed(), 'record_kind': 'diagnostic'})
                del diagnostic_candidate, diagnostic_g, diagnostic_full
            if model_stop or k == m or broken:
                candidate = reconstruct(base, basis[:k], y)
                g_candidate, dense_candidate = transformed(candidate)
                actual = float(torch.linalg.vector_norm(g_candidate))
                history.append({'cycle': cycle+1, 'arnoldi_step': j,
                                'correction_dim': k, 'total_arnoldi_steps': total_steps,
                                'model_relative_residual': model_relative,
                                'model_denominator': model_denominator,
                                'true_relative_residual': actual/denominator,
                                'seconds': elapsed(), 'breakdown': broken,
                                'small_sigma_min': sigma_min})
                if trace_true:
                    true_residual_history.append(dict(history[-1], record_kind='solver_check'))
                last_candidate, last_dense, last_g = candidate, dense_candidate, g_candidate
                cycle_k = k
                if actual <= target:
                    x, x_dense = candidate, dense_candidate
                    converged, status = True, 'converged'
                    break
                if model_stop or k == m or broken:
                    break
        cycles = cycle+1
        stats['total_correction_directions'] += cycle_k
        if converged:
            break
        x, x_dense = last_candidate, last_dense
        if not bool(torch.isfinite(x_dense).all()):
            status = 'nonfinite_iterate'
            break

    final_g, x_dense = transformed(x)
    final_norm = float(torch.linalg.vector_norm(final_g))
    relative = final_norm/denominator if denominator else 0.0
    stats['seconds'] = elapsed()
    stats['diagnostic_seconds'] = diagnostic_seconds
    stats['total_seconds'] = stats['seconds']+diagnostic_seconds
    stats['actual_device'] = str(device)
    stats['dtype'] = str(b_dense.dtype)
    stats['final_true_relative_residual'] = relative
    return {'solution_dense': x_dense, 'solution_tt': x if is_tt else None,
            'history': history, 'model_history': model_history,
            'true_residual_history': true_residual_history,
            'converged': converged, 'status': status, 'iterations': total_steps,
            'cycles': cycles, 'metrics': stats,
            'true_relative_residual': relative, 'seconds': stats['seconds']}
