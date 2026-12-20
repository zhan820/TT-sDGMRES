"""Accuracy experiment with inexact exponential-sum right preconditioning.

The local Arnoldi operator is C=A M, its initial direction is C b=A M b,
and actual solution directions are z_j=M(v_j). The sketched objective remains
||S A b-S A^2 Z y||, with x=Z y recovered from sketches of the actual z_j.
The fixed exponential sum commutes with the ideal Neumann operator and is
positive/invertible on range(A), but TT rounding makes each application an
inexact, potentially nonlinear right-preconditioner application.

Bucci--Palitta--Robol, SISC 2025, Algorithm 3.3 and Remark 3.2:
  * one fixed row-wise Gaussian Khatri--Rao map for the small least squares;
  * sketch the untruncated operator image before the true TT inner product;
  * for ell=1, directly subtract and TT-round once;
  * fixed two-sided STTA samples of the actual normalized basis, final recovery.

This is a new right-preconditioned Drazin adaptation, not a verbatim paper
algorithm. Start with A M b, grow with A M, and minimize the original-system
transformed objective ||S A b-S A^2 Z y||. Neither A nor a global vector is assembled.
"""
import math
import time
from contextlib import contextmanager

from experiments.five_case_comparison_20261023.backend import np, la
from experiments.neumann_three_pc_20261029.solver import (
    TTArithmetic, make_kr_sketch, validate_actual_check_config,
)
from experiments.neumann_three_pc_20261029.streamed_solution import StreamingSolution
from experiments.neumann_large_pc_20261029.tt_problem import (
    channels, fused_image, guard, memory_snapshot, MemoryBudgetExceeded,
)


METHOD = 'accuracy_kr_sdgmres_exponential_right'


def paper_least_squares(matrix, rhs):
    """Author's reduced-QR solve, with an explicit rank-revealing QR fallback."""
    q, r = la.qr(matrix, mode='economic', check_finite=False)
    relative_cutoff = np.finfo(float).eps * max(matrix.shape)
    threshold = relative_cutoff * float(la.norm(r, 2))
    if np.any(np.abs(np.diag(r)) <= threshold):
        y, _, rank, _ = la.lstsq(matrix, rhs, cond=relative_cutoff,
                                lapack_driver='gelsy', check_finite=False)
        path = 'rank_revealing_QR_fallback'
    else:
        y = la.solve_triangular(r, q.T @ rhs, check_finite=False)
        rank = matrix.shape[1]
        path = 'reduced_QR_triangular_solve'
    if not np.isfinite(y).all():
        raise FloatingPointError('Nonfinite paper-path least-squares coefficients')
    return y, int(rank), path


def solve_preconditioned(problem, cfg, hook=None):
    """Run the un-restarted paper path; hook receives measured progress rows."""
    c = {key: value for key, value in cfg.items() if key != '_memory_stats'}
    c.setdefault('stta_cache_mib', 64)
    c.setdefault('preconditioner', 'exponential_sum_right')
    c.setdefault('exponential_q', 8)
    c.setdefault('preconditioner_eps', 1e-11)
    c.setdefault('accept_metric', 'transformed_relative_residual')
    window = c.get('orth_window', 1)
    if type(window) is not int or window not in (1, 2, 4):
        raise ValueError('orth_window must be one of 1, 2, 4')
    accept_metric = c.get('accept_metric', 'backward_error')
    if accept_metric not in ('backward_error', 'transformed_relative_residual'):
        raise ValueError('Unsupported actual acceptance metric')
    validate_actual_check_config(c)
    if c.get('preconditioner') != 'exponential_sum_right' or problem.get('index', 1) != 1:
        raise ValueError('Require exponential_sum_right and index-one Neumann.')
    if int(c['maxit']) < 1 or int(c['rows']) < 2 * int(c['maxit']):
        raise ValueError('Require maxit >= 1 and rows >= 2*maxit.')
    if not 1 <= int(c['rank_cap']) <= 300:
        raise ValueError('Require a TT rank cap between 1 and 300.')
    begun = time.perf_counter()
    phase_seconds = {key: 0. for key in (
        'sketch_setup', 'sketch_rhs', 'sketch_columns', 'arnoldi_matvec',
        'orthogonalization', 'least_squares', 'stta_setup', 'stta_capture', 'preconditioner_apply',
        'solution_recovery', 'actual_error_evaluation', 'sample_cache_cleanup', 'diagnostics')}
    history = []
    engine = stream = sketch = None
    x = final = pending = v = None
    basis_window = []
    local_coefficients = []
    diagnostics = {}
    z_rank = None
    steps = checked_step = checks = recoveries = peak_rank = 0
    last_attempt = -1
    failure = memory_failure = None
    status = 'iteration_limit'
    ls_fallbacks = 0
    initial_rounding = False

    @contextmanager
    def phase(name):
        start = time.perf_counter()
        try:
            yield
        finally:
            phase_seconds[name] += time.perf_counter() - start

    def elapsed():
        return time.perf_counter() - begun

    def emit(row):
        row['memory'] = memory_snapshot()
        history.append(row)
        if hook:
            hook(row)

    def accepted(metrics):
        return (metrics[accept_metric] <= c['target']
                and metrics['relative_generalized_nullspace_component'] <= c['target'])

    def evaluate(value):
        nonlocal checks
        checks += 1
        with phase('actual_error_evaluation'):
            return engine.evaluate(value)

    def close_stream():
        if stream is not None and not stream._closed:
            with phase('sample_cache_cleanup'):
                stream.close()

    def recover(j, weights, terminal=False):
        nonlocal x, final, checked_step, last_attempt, recoveries, peak_rank
        last_attempt = j
        recoveries += 1
        with phase('solution_recovery'):
            candidate = stream.recover(weights, c['update_eps'])
        # At a definite stop no later Krylov direction can need these samples.
        # Release them BEFORE the independent exact-TT residual evaluation.
        # A merely suspected convergence check keeps the fixed maps/samples.
        if terminal:
            close_stream()
        with phase('solution_recovery'):
            candidate = engine._remove_solution_nullspace(candidate, 'Paper KR STTA')
        metrics = evaluate(candidate)
        # A failed validation never overwrites the last independently checked x.
        x, final, checked_step = candidate, metrics, j
        peak_rank = max(peak_rank, engine.rank(candidate))
        return dict(rank=engine.rank(candidate), actual_error_evaluated=True,
                    candidate_available=True, solution_recovered=True,
                    actual_target_met=accepted(metrics), solution_iteration=j, **metrics)

    def checkpoint(j, rank, model, ls_rank, ls_path, h, hn,
                   verification=None, event='iteration'):
        fields = {key: None for key in final}
        fields.update(rank=None, actual_error_evaluated=False,
                      candidate_available=False, solution_recovered=False,
                      actual_target_met=None, solution_iteration=None)
        if verification is not None:
            fields.update(verification)
        emit(dict(iteration=j, arnoldi_steps=j, correction_dimension=j,
                  algorithm_seconds=elapsed(), basis_rank=rank,
                  preconditioned_direction_rank=z_rank, event=event,
                  model_relative_residual=model, residual_model='direct_S_A_squared_Z',
                  ls_rank=ls_rank, least_squares_path=ls_path,
                  orthogonalization=f'ell_{window}_sequential_true_TT_MGS',
                  local_coefficients=list(local_coefficients), **diagnostics,
                  arnoldi_h=h, arnoldi_remainder_norm=hn,
                  retained_tt_basis_count=len(basis_window), stta_captures=stream.stats['captures'],
                  sketch_rows=int(c['rows']), sketch_distribution='row_wise_Gaussian_Khatri_Rao',
                  solution_recovery='STTA_of_actual_preconditioned_directions', actual_error_evaluations=checks,
                  solution_recoveries=recoveries, phase_seconds=dict(phase_seconds), **fields))

    try:
        # Deterministic TT arithmetic only; do not instantiate the old OTTS path.
        engine = TTArithmetic(problem, c, method='tt_dgmres')
        x = engine.zero
        final = evaluate(x)
        emit(dict(iteration=0, arnoldi_steps=0, correction_dimension=0,
                  algorithm_seconds=0., basis_rank=None, rank=engine.rank(x),
                  model_relative_residual=1., actual_error_evaluated=True,
                  candidate_available=True, solution_recovered=False,
                  solution_iteration=0, event='initial', **final))
        if accepted(final):
            status = 'actual_target_met'
        else:
            with phase('stta_setup'):
                stream = StreamingSolution(problem, c, seed=200000 + int(c['seed']))
            with phase('sketch_setup'):
                guard(c, 'paper row-KR map allocation', 8 * int(c['rows']) * sum(problem['shape']))
                sketch = make_kr_sketch(problem['shape'], int(c['rows']), 1000 + int(c['seed']),
                                        int(c['sketch_workspace_mib']) * 1024**2)
            # Keep the ORIGINAL A-weighted objective S A b. Its RHS and the
            # Arnoldi initial direction differ under right preconditioning.
            with phase('sketch_rhs'):
                ab = engine.a(problem['b'])
                rhs = sketch.apply(ab).numpy()
                del ab
                rhs_norm = float(la.norm(rhs))
            # C b=A M b is essential. Starting from A b would be incorrect even
            # for the ideal case M=A^D, where C is the range projector.
            with phase('preconditioner_apply'):
                mb = engine.m(problem['b'])
            with phase('sketch_rhs'):
                g = engine.a(mb)
                del mb
                if not math.isfinite(rhs_norm) or rhs_norm <= np.finfo(float).tiny:
                    raise FloatingPointError('Zero or nonfinite sketched transformed right-hand side.')
                # The initial residual is ordinarily left unrounded. Only a user
                # cap smaller than its existing rank requires this initial round.
                if engine.rank(g) > c['rank_cap']:
                    g = engine.rounded(g)
                    initial_rounding = True
                beta = engine.norm(g)
                if not math.isfinite(beta) or beta <= np.finfo(float).tiny:
                    raise FloatingPointError('Zero or nonfinite initial A M b direction.')
                v = engine.scaled(g, 1. / beta)
                del g
            peak_rank = engine.rank(v)
            basis_window = [v]
            columns = []
            every = int(c.get('actual_check_every', 0))
            retry = int(c.get('actual_check_retry_steps', 10))
            threshold = float(c.get('sketch_check_tolerance', c['target']))
            for j in range(1, int(c['maxit']) + 1):
                if elapsed() >= c['max_seconds']:
                    status = 'time_limit'
                    break
                active_bytes = sum(engine.bytes(item) for item in basis_window) + stream.storage_bytes
                if active_bytes > c['basis_mib'] * 1024**2:
                    raise MemoryBudgetExceeded(dict(
                        phase='paper KR basis and STTA samples', estimated_additional_bytes=active_bytes,
                        limit_bytes=c['basis_mib'] * 1024**2, reason='stored_basis_budget',
                        **memory_snapshot()))
                basis_rank = engine.rank(v)
                peak_rank = max(peak_rank, basis_rank)
                with phase('preconditioner_apply'):
                    z = engine.m(v)
                    z_rank = engine.rank(z)
                # Capture exactly the direction used in x=Z y, including its
                # preconditioner truncation. Never capture the unpreconditioned v.
                with phase('stta_capture'):
                    guard(c, 'Preconditioned local basis and STTA directions',
                          engine.bytes(z) + sum(engine.bytes(item) for item in basis_window)
                          + stream.storage_bytes)
                    stream.capture(z)
                # raw=C v=A z is left untruncated until sketch and TT products.
                with phase('arnoldi_matvec'):
                    raw = engine.a(z)
                del z
                steps = j
                with phase('sketch_columns'):
                    image = fused_image(sketch, raw, problem['scale'],
                                        channels(len(problem['shape']), 1), c)
                    columns.append(image.numpy())
                    matrix = np.column_stack(columns)
                    del image
                with phase('orthogonalization'):
                    # Ordered MGS on the most recent local directions. Each
                    # coefficient uses the already-updated TT remainder. For
                    # window=1 this is precisely the original one-subtraction path.
                    w = raw
                    local_coefficients = []
                    for direction in basis_window:
                        h = engine.inner(direction, w)
                        if not math.isfinite(h):
                            raise FloatingPointError('Nonfinite Arnoldi coefficient.')
                        local_coefficients.append(float(h))
                        w = engine.sub(w, direction, h)
                    del raw
                    hn = engine.norm(w)
                if not math.isfinite(hn):
                    raise FloatingPointError('Nonfinite rounded Arnoldi remainder norm.')
                breakdown = hn <= 64 * np.finfo(float).eps * max(abs(h), np.finfo(float).tiny)
                with phase('least_squares'):
                    y, ls_rank, ls_path = paper_least_squares(matrix, rhs)
                    ls_fallbacks += int(ls_path == 'rank_revealing_QR_fallback')
                    model = float(la.norm(matrix @ y - rhs)) / rhs_norm
                if not math.isfinite(model):
                    raise FloatingPointError('Nonfinite sketched residual.')
                with phase('diagnostics'):
                    singular_values = la.svdvals(matrix, check_finite=False)
                    sigma_max = float(singular_values[0])
                    sigma_min = float(singular_values[-1])
                    diagnostics = dict(
                        small_ls_sigma_max=sigma_max, small_ls_sigma_min=sigma_min,
                        small_ls_condition=sigma_max / sigma_min if sigma_min > 0 else math.inf,
                        coefficient_norm=float(la.norm(y)),
                        current_basis_norm=engine.norm(v),
                        current_basis_sketch_norm=float(la.norm(sketch.apply(v).numpy())))
                pending = (j, y.copy(), basis_rank, model, ls_rank, ls_path, h, hn)
                terminal = breakdown or j == c['maxit'] or elapsed() >= c['max_seconds']
                suspected = model <= threshold and (last_attempt < 0 or j - last_attempt >= retry)
                due = terminal or bool(every and j % every == 0) or suspected
                verification = recover(j, y, terminal=terminal) if due else None
                checkpoint(j, basis_rank, model, ls_rank, ls_path, h, hn, verification)
                if verification is not None and accepted(final):
                    status = 'actual_target_met'
                    del w
                    break
                if terminal:
                    status = 'breakdown' if breakdown else ('iteration_limit' if j == c['maxit'] else 'time_limit')
                    del w
                    break
                with phase('orthogonalization'):
                    v = engine.scaled(w, 1. / hn)
                    basis_window.append(v)
                    basis_window = basis_window[-window:]
                del w
            if pending is not None and checked_step != pending[0]:
                j, y, basis_rank, model, ls_rank, ls_path, h, hn = pending
                verification = recover(j, y, terminal=True)
                checkpoint(j, basis_rank, model, ls_rank, ls_path, h, hn, verification,
                           event='final_validation')
                if accepted(final):
                    status = 'actual_target_met'
    except (MemoryError, RuntimeError, ValueError, FloatingPointError, OSError, la.LinAlgError) as exc:
        failure = f'{type(exc).__name__}: {exc}'
        status = 'resource_limit' if isinstance(exc, MemoryError) else 'error'
        if isinstance(exc, MemoryError):
            memory_failure = getattr(exc, 'evidence', dict(reason='allocator_failure', **memory_snapshot()))
    finally:
        try:
            close_stream()
        except (MemoryError, RuntimeError, OSError) as exc:
            failure = (failure + '; ' if failure else '') + f'STTA cleanup: {type(exc).__name__}: {exc}'
            status = 'resource_limit' if isinstance(exc, MemoryError) else 'error'
    stream_stats = stream.statistics() if stream is not None else None
    if stream_stats is not None:
        stream_stats['resident_bytes_after_close'] = stream.storage_bytes
        stream_stats['closed'] = stream._closed
    numerical_rounding = engine.stats() if engine is not None else None
    if numerical_rounding is not None:
        numerical_rounding['solution_recovery'] = stream_stats
    summary = dict(
        method=METHOD, seed=int(c['seed']), status=status, failure=failure, iterations=steps,
        algorithm_seconds=elapsed(), returned_solution_iteration=checked_step,
        returned_correction_dimension=checked_step,
        final_iteration_verified=bool(final is not None and checked_step == steps),
        actual_accuracy_target_met=bool(final is not None and accepted(final)),
        final_metrics=final, peak_basis_rank=peak_rank, rank_cap=int(c['rank_cap']),
        actual_error_evaluations=checks, solution_recoveries=recoveries,
        actual_check_every=int(c.get('actual_check_every', 0)),
        actual_check_retry_steps=int(c.get('actual_check_retry_steps', 10)),
        maxit_semantics='arnoldi_steps', phase_seconds=phase_seconds,
        outer_sketch=dict(sketch.metadata) if sketch is not None else None,
        statistics=numerical_rounding, incomplete_orthogonalization_window=window,
        acceptance_metric=accept_metric, last_diagnostics=dict(diagnostics),
        stta_enabled=True, kr_adaptive_enabled=False, restarting=False,
        whitening=False, operator_reuse=False, preconditioner='exponential_sum_right',
        preconditioner_application='inexact_right; fixed_exponential_sum_with_TT_rounding',
        initial_direction='A M b', solution_directions='z_j=M_j(v_j)',
        paper_path=dict(untruncated_AMv_before_sketch=True,
                        untruncated_AMv_before_inner_product=True,
                        true_TT_inner_products=True, local_orthogonalization=f'sequential_ell_{window}_MGS_subtract_then_round',
                        local_rounds_per_Arnoldi_step=f'min(j,{window})', initial_rank_cap_round=initial_rounding,
                        final_solution_recovery='fixed_two_sided_Gaussian_TT_STTA_of_preconditioned_Z',
                        small_least_squares='reduced_QR_then_triangular_solve',
                        rank_revealing_QR_fallbacks=ls_fallbacks,
                        rounding_tolerance=float(c['round_eps']),
                        source_algorithm='Inexact exponential-sum right-preconditioned local-window Drazin accuracy experiment'),
        system='Right-preconditioned index-one DGMRES: V from inexact K(A M, A M b), min ||S A b-S A^2 Z y||, x=Z y.',
        global_matrix_formed=False,
        memory_diagnostics=dict(failure=memory_failure,
                                guard_statistics=c.get('_memory_stats', {}), final=memory_snapshot()),
        timing='Includes KR/STTA setup, operator applications, TT orthogonalization, disk sample I/O, LS, recovery, cache cleanup and actual error checks; common problem assembly excluded.')
    return dict(summary=summary, history=history, solution=x)


solve_accuracy = solve_preconditioned
solve = solve_preconditioned
