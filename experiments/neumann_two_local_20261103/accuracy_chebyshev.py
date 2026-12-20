"""Unpreconditioned sketched TT-DGMRES with a bounded Chebyshev basis.

For B=(A-c I)/s, use u_j=T_j(B)u_0, u_0=A b/||A b||. The
un-normalized three-term recurrence is kept literally; no untracked rescaling
of individual directions is introduced. Original columns S A^2 u_j and fixed
STTA samples of the same u_j define x=U y. A and the original Drazin target
are never preconditioned. Only scalar spectral bounds are used.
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
    channels, fused_image, guard, memory_snapshot, MemoryBudgetExceeded, sum_round_workspace_bytes,
)


METHOD = 'accuracy_kr_sdgmres_chebyshev'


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


def small_least_squares(matrix, rhs, svd_rcond=None):
    """Optionally regularize the LS coefficients with a truncated SVD.

    The SVD threshold is relative to the largest singular value. Discarding
    singular directions changes the computed projected solution; it is not
    whitening or an algebraically equivalent change of coordinates.
    """
    if svd_rcond is None:
        return paper_least_squares(matrix, rhs)
    if isinstance(svd_rcond, bool) or not math.isfinite(float(svd_rcond)) or not 0 <= float(svd_rcond) < 1:
        raise ValueError('small_ls_svd_rcond must be None or finite in [0,1)')
    y, _, rank, _ = la.lstsq(matrix, rhs, cond=float(svd_rcond),
                            lapack_driver='gelsd', check_finite=False)
    if not np.isfinite(y).all():
        raise FloatingPointError('Nonfinite SVD-regularized least-squares coefficients')
    return y, int(rank), 'SVD_gelsd'


def solve_accuracy(problem, cfg, hook=None):
    """Run the unpreconditioned Chebyshev-basis path with true checks."""
    c = {key: value for key, value in cfg.items() if key != '_memory_stats'}
    c.setdefault('stta_cache_mib', 64)
    sum_mode = c.get('chebyshev_sum_mode', 'fused')
    if sum_mode not in ('fused', 'ordered'):
        raise ValueError('chebyshev_sum_mode must be fused or ordered')
    svd_rcond = c.get('small_ls_svd_rcond')
    if svd_rcond is not None and (isinstance(svd_rcond, bool) or
            not math.isfinite(float(svd_rcond)) or not 0 <= float(svd_rcond) < 1):
        raise ValueError('small_ls_svd_rcond must be None or finite in [0,1)')
    if svd_rcond is not None:
        svd_rcond = float(svd_rcond)
    if not problem['metadata'].get('symmetric'):
        raise ValueError('Chebyshev basis requires this symmetric Neumann problem.')
    lower = float(problem['metadata']['smallest_positive_eigenvalue'])
    upper = float(problem['metadata']['operator_spectral_norm'])
    if not 0 < lower < upper:
        raise ValueError('Require finite positive spectral interval with nonzero width.')
    center, halfwidth = (upper + lower) / 2., (upper - lower) / 2.
    window = 2
    accept_metric = c.get('accept_metric', 'backward_error')
    if accept_metric not in ('backward_error', 'transformed_relative_residual'):
        raise ValueError('Unsupported actual acceptance metric')
    validate_actual_check_config(c)
    if c.get('preconditioner', 'none') != 'none' or problem.get('index', 1) != 1:
        raise ValueError('The paper-path comparator currently requires unpreconditioned index-one Neumann.')
    if int(c['maxit']) < 1 or int(c['rows']) < 2 * int(c['maxit']):
        raise ValueError('Require maxit >= 1 and rows >= 2*maxit.')
    if not 1 <= int(c['rank_cap']) <= 300:
        raise ValueError('Require a TT rank cap between 1 and 300.')
    begun = time.perf_counter()
    phase_seconds = {key: 0. for key in (
        'sketch_setup', 'sketch_rhs', 'sketch_columns', 'arnoldi_matvec',
        'orthogonalization', 'least_squares', 'stta_setup', 'stta_capture',
        'solution_recovery', 'actual_error_evaluation', 'sample_cache_cleanup', 'diagnostics')}
    history = []
    engine = stream = sketch = None
    x = final = pending = v = None
    basis_window = []
    previous = None
    local_coefficients = []
    diagnostics = {}
    steps = checked_step = checks = recoveries = peak_rank = 0
    last_attempt = -1
    failure = memory_failure = None
    status = 'iteration_limit'
    ls_fallbacks = svd_solves = 0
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
                  preconditioned_direction_rank=rank, event=event,
                  model_relative_residual=model, residual_model='direct_S_A_squared_V',
                  ls_rank=ls_rank, least_squares_path=ls_path,
                  orthogonalization='none_Chebyshev_three_term',
                  local_coefficients=list(local_coefficients), **diagnostics,
                  recurrence_coefficients=list(local_coefficients), chebyshev_next_norm=hn,
                  retained_tt_basis_count=len(basis_window), stta_captures=stream.stats['captures'],
                  sketch_rows=int(c['rows']), sketch_distribution='row_wise_Gaussian_Khatri_Rao',
                  solution_recovery='paper_STTA', actual_error_evaluations=checks,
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
            # The DGMRES right-hand side is S A b, with no preliminary truncation.
            with phase('sketch_rhs'):
                g = engine.a(problem['b'])
                rhs = sketch.apply(g).numpy()
                rhs_norm = float(la.norm(rhs))
                if not math.isfinite(rhs_norm) or rhs_norm <= np.finfo(float).tiny:
                    raise FloatingPointError('Zero or nonfinite sketched transformed right-hand side.')
                # The initial residual is ordinarily left unrounded. Only a user
                # cap smaller than its existing rank requires this initial round.
                if engine.rank(g) > c['rank_cap']:
                    g = engine.rounded(g)
                    initial_rounding = True
                beta = engine.norm(g)
                if not math.isfinite(beta) or beta <= np.finfo(float).tiny:
                    raise FloatingPointError('Zero or nonfinite initial A b direction.')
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
                with phase('stta_capture'):
                    stream.capture(v)
                basis_rank = engine.rank(v)
                peak_rank = max(peak_rank, basis_rank)
                # Algorithm 3.3: preserve raw A*v until both the outer sketch and
                # the true inner product have consumed it. No RTO or TT-round here.
                with phase('arnoldi_matvec'):
                    raw = engine.a(v)
                steps = j
                with phase('sketch_columns'):
                    image = fused_image(sketch, raw, problem['scale'],
                                        channels(len(problem['shape']), 1), c)
                    columns.append(image.numpy())
                    matrix = np.column_stack(columns)
                    del image
                with phase('orthogonalization'):
                    # These are the literal unnormalized T_j(B) directions.
                    # Retaining both recurrence scales avoids the common error
                    # of substituting individually normalized directions here.
                    local_coefficients = ([1. / halfwidth, -center / halfwidth]
                                          if previous is None else
                                          [2. / halfwidth, -2. * center / halfwidth, -1.])
                    if sum_mode == 'ordered':
                        # Keep only a two-term block sum live at any one time.
                        # The extra intermediate round changes the inexact
                        # recurrence, so it is an explicit experimental option.
                        centered = engine.sub(raw, v, center)
                        del raw
                        centered = engine.scaled(centered, 1. / halfwidth)
                        if previous is None:
                            w = centered
                        else:
                            guard(c, 'Chebyshev ordered second TT sum and round',
                                  sum_round_workspace_bytes([centered, previous], [2., -1.],
                                                            rank_cap=c['rank_cap']))
                            w = engine.rounder.sum_round([centered, previous], [2., -1.], c['round_eps'])
                        del centered
                    else:
                        vectors = [raw, v] if previous is None else [raw, v, previous]
                        guard(c, 'Chebyshev three-term TT sum and round',
                              sum_round_workspace_bytes(vectors, local_coefficients,
                                                        rank_cap=c['rank_cap']))
                        w = engine.rounder.sum_round(vectors, local_coefficients, c['round_eps'])
                        del vectors, raw
                    hn = engine.norm(w)
                    h = 0.  # The helper checkpoint API does not interpret this.
                if not math.isfinite(hn):
                    raise FloatingPointError('Nonfinite rounded Chebyshev direction norm.')
                breakdown = hn <= np.finfo(float).tiny
                with phase('least_squares'):
                    y, ls_rank, ls_path = small_least_squares(matrix, rhs, svd_rcond)
                    ls_fallbacks += int(ls_path == 'rank_revealing_QR_fallback')
                    svd_solves += int(ls_path == 'SVD_gelsd')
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
                    previous, v = v, w
                    basis_window = [previous, v]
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
        statistics=numerical_rounding, incomplete_orthogonalization_window=None,
        basis_generation='Chebyshev_three_term', basis_normalization='T_j((A-cI)/s)u0; ||u0||=1; no later rescaling',
        chebyshev_sum_mode=sum_mode,
        chebyshev_rounding_path=('one_fused_sum_round_per_step' if sum_mode == 'fused' else
                                'centered_two_term_round_then_scale; second_two_term_round_from_step2'),
        spectral_interval=[lower, upper], chebyshev_center=center, chebyshev_halfwidth=halfwidth,
        acceptance_metric=accept_metric, last_diagnostics=dict(diagnostics),
        small_ls_svd_rcond=svd_rcond, small_ls_svd_solves=svd_solves,
        small_ls_regularization='none' if svd_rcond is None else 'relative_singular_value_truncation', 
        stta_enabled=True, kr_adaptive_enabled=False, restarting=False,
        whitening=False, operator_reuse=False, preconditioner='none',
        paper_path=dict(untruncated_Av_before_sketch=True,
                        untruncated_Av_before_inner_product=True,
                        true_TT_inner_products=True, local_orthogonalization='none_Chebyshev_three_term',
                        local_rounds_per_Arnoldi_step=1 if sum_mode == 'fused' else '1 on first step; 2 thereafter',
                        initial_rank_cap_round=initial_rounding,
                        final_solution_recovery='fixed_two_sided_Gaussian_TT_STTA',
                        small_least_squares='reduced_QR_then_triangular_solve' if svd_rcond is None else 'SVD_gelsd',
                        rank_revealing_QR_fallbacks=ls_fallbacks,
                        rounding_tolerance=float(c['round_eps']),
                        source_algorithm='Chebyshev polynomial basis with direct KR-sketched original Drazin objective'),
        system='Index-one unpreconditioned Drazin: U_j=T_j((A-cI)/s)Ab/||Ab||, min ||SAb-SA^2Uy||, x=Uy.',
        global_matrix_formed=False,
        memory_diagnostics=dict(failure=memory_failure,
                                guard_statistics=c.get('_memory_stats', {}), final=memory_snapshot()),
        timing='Includes KR/STTA setup, operator applications, TT orthogonalization, disk sample I/O, LS, recovery, cache cleanup and actual error checks; common problem assembly excluded.')
    return dict(summary=summary, history=history, solution=x)


solve = solve_accuracy
