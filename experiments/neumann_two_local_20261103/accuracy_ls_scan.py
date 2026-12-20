"""Terminal small-LS regularization scan using the same captured Krylov samples.

The Arnoldi path uses its configured small solve unchanged. At its final step,
multiple coefficient vectors are recovered from the SAME fixed STTA samples,
then assessed with the ORIGINAL A-weighted residual. Choosing a threshold by
that residual is a diagnostic/adaptive regularization choice, not whitening.

Local true-TT MGS with optional SVD small-LS regularization.

Bucci--Palitta--Robol, SISC 2025, Algorithm 3.3 and Remark 3.2:
  * one fixed row-wise Gaussian Khatri--Rao map for the small least squares;
  * sketch the untruncated operator image before the true TT inner product;
  * for ell=1, directly subtract and TT-round once;
  * fixed two-sided STTA samples of the actual normalized basis, final recovery.

The original paper solves ordinary linear systems. Here its implementation
path is adapted to DGMRES: start with A b, grow the basis with A, and minimize
||S A b - S A^2 V y||. Neither A nor any global vector is assembled.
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


METHOD = 'accuracy_kr_sdgmres_ls_scan'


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
    """Run the un-restarted paper path; hook receives measured progress rows."""
    c = {key: value for key, value in cfg.items() if key != '_memory_stats'}
    c.setdefault('stta_cache_mib', 64)
    c.setdefault('accept_metric', 'transformed_relative_residual')
    scan_thresholds = c.get('terminal_ls_scan_rconds', [None, 1e-14, 1e-12, 1e-10, 1e-8])
    if not isinstance(scan_thresholds, (list, tuple)) or not scan_thresholds:
        raise ValueError('terminal_ls_scan_rconds must be a nonempty sequence')
    normalized = []
    for threshold in scan_thresholds:
        if threshold is not None:
            if isinstance(threshold, bool) or not math.isfinite(float(threshold)) or not 0 <= float(threshold) < 1:
                raise ValueError('LS scan thresholds must be None or finite in [0,1)')
            threshold = float(threshold)
        if threshold in normalized:
            raise ValueError('LS scan thresholds must be distinct')
        normalized.append(threshold)
    scan_thresholds = normalized
    svd_rcond = c.get('small_ls_svd_rcond')
    if svd_rcond is not None and (isinstance(svd_rcond, bool) or
            not math.isfinite(float(svd_rcond)) or not 0 <= float(svd_rcond) < 1):
        raise ValueError('small_ls_svd_rcond must be None or finite in [0,1)')
    if svd_rcond is not None:
        svd_rcond = float(svd_rcond)
    window = c.get('orth_window', 1)
    if type(window) is not int or window not in (1, 2, 4):
        raise ValueError('orth_window must be one of 1, 2, 4')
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
    local_coefficients = []
    diagnostics = {}
    steps = checked_step = checks = recoveries = peak_rank = 0
    last_attempt = -1
    failure = memory_failure = None
    status = 'iteration_limit'
    ls_fallbacks = svd_solves = 0
    initial_rounding = False
    terminal_scan = []
    selected_scan_index = None
    scan_complete = False
    scan_seconds = 0.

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
        nonlocal terminal_scan, selected_scan_index, scan_complete, scan_seconds, diagnostics
        last_attempt = j
        if not terminal:
            recoveries += 1
            with phase('solution_recovery'):
                candidate = stream.recover(weights, c['update_eps'])
                candidate = engine._remove_solution_nullspace(candidate, 'Paper KR STTA')
            metrics = evaluate(candidate)
            x, final, checked_step = candidate, metrics, j
            peak_rank = max(peak_rank, engine.rank(candidate))
            return dict(rank=engine.rank(candidate), actual_error_evaluated=True,
                        candidate_available=True, solution_recovered=True,
                        actual_target_met=accepted(metrics), solution_iteration=j, **metrics)
        # Keep one fixed STTA map pair and every captured direction until all
        # threshold candidates have been evaluated. No random calls are made.
        scan_started = time.perf_counter()
        best_value = math.inf
        best_candidate = best_metrics = best_item = None
        terminal_scan = []
        try:
            for index, threshold in enumerate(scan_thresholds):
                item = dict(index=index, iteration=j, relative_svd_cutoff=threshold,
                            regularization='original_QR' if threshold is None else 'relative_singular_value_truncation',
                            fixed_basis=True, fixed_KR_map=True, fixed_STTA_maps=True)
                candidate = None
                candidate_started = time.perf_counter()
                try:
                    with phase('least_squares'):
                        coefficients, candidate_rank, candidate_path = small_least_squares(matrix, rhs, threshold)
                        candidate_model = float(la.norm(matrix @ coefficients-rhs))/rhs_norm
                    item.update(coefficient_norm=float(la.norm(coefficients)), ls_rank=candidate_rank,
                                least_squares_path=candidate_path, model_relative_residual=candidate_model)
                    recoveries += 1
                    with phase('solution_recovery'):
                        candidate = stream.recover(coefficients, c['update_eps'])
                        candidate = engine._remove_solution_nullspace(candidate, 'LS scan STTA')
                    metrics = evaluate(candidate)
                    item.update(status='evaluated', metrics=metrics, solution_rank=engine.rank(candidate),
                                actual_accuracy_target_met=accepted(metrics))
                    # Original-system rho is the selection criterion. A candidate
                    # with excessive nullspace leakage is not a valid Drazin
                    # approximation merely because its transformed residual is low.
                    admissible = (metrics['relative_generalized_nullspace_component'] <= c['target'])
                    value = metrics['transformed_relative_residual']
                    item['admissible_zero_mode'] = admissible
                    if admissible and math.isfinite(value) and value < best_value:
                        best_value, best_candidate, best_metrics, best_item = value, candidate, metrics, item
                        selected_scan_index = index
                except (MemoryError, RuntimeError, ValueError, FloatingPointError, OSError, la.LinAlgError) as exc:
                    item.update(status='candidate_failed', failure=f'{type(exc).__name__}: {exc}')
                finally:
                    item['seconds'] = time.perf_counter()-candidate_started
                    terminal_scan.append(item)
                    del candidate
            scan_complete = True
            if best_candidate is None:
                raise FloatingPointError('Every terminal LS scan candidate failed or violated the zero-mode tolerance')
            x, final, checked_step = best_candidate, best_metrics, j
            peak_rank = max(peak_rank, engine.rank(x))
            diagnostics = dict(diagnostics, coefficient_norm=best_item['coefficient_norm'])
            return dict(rank=engine.rank(x), actual_error_evaluated=True,
                        candidate_available=True, solution_recovered=True,
                        actual_target_met=accepted(final), solution_iteration=j,
                        selected_ls_scan_index=selected_scan_index,
                        selected_relative_svd_cutoff=best_item['relative_svd_cutoff'],
                        selected_ls_rank=best_item['ls_rank'],
                        selected_ls_path=best_item['least_squares_path'],
                        selected_ls_model_relative_residual=best_item['model_relative_residual'],
                        **final)
        finally:
            # Close only after all independent checks, never after candidate 0.
            close_stream()
            scan_seconds += time.perf_counter()-scan_started

    def checkpoint(j, rank, model, ls_rank, ls_path, h, hn,
                   verification=None, event='iteration'):
        fields = {key: None for key in final}
        fields.update(rank=None, actual_error_evaluated=False,
                      candidate_available=False, solution_recovered=False,
                      actual_target_met=None, solution_iteration=None)
        if verification is not None:
            fields.update(verification)
        shown_model = fields.get('selected_ls_model_relative_residual', model)
        shown_rank = fields.get('selected_ls_rank', ls_rank)
        shown_path = fields.get('selected_ls_path', ls_path)
        if 'selected_ls_scan_index' in fields:
            fields['baseline_model_relative_residual'] = model
            fields['baseline_ls_rank'] = ls_rank
            fields['baseline_ls_path'] = ls_path
        emit(dict(iteration=j, arnoldi_steps=j, correction_dimension=j,
                  algorithm_seconds=elapsed(), basis_rank=rank,
                  preconditioned_direction_rank=rank, event=event,
                  model_relative_residual=shown_model, residual_model='direct_S_A_squared_V',
                  ls_rank=shown_rank, least_squares_path=shown_path,
                  orthogonalization=f'ell_{window}_sequential_true_TT_MGS',
                  local_coefficients=list(local_coefficients), **diagnostics,
                  arnoldi_h=h, arnoldi_remainder_norm=hn,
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
        small_ls_svd_rcond=svd_rcond, small_ls_svd_solves=svd_solves,
        terminal_ls_scan=terminal_scan, terminal_ls_scan_complete=scan_complete,
        terminal_ls_scan_seconds=scan_seconds, selected_terminal_ls_scan_index=selected_scan_index,
        terminal_ls_selection='minimum independently evaluated original-A transformed relative residual among zero-mode-admissible candidates',
        terminal_ls_selection_changes_projected_solution=True,

        small_ls_regularization='none' if svd_rcond is None else 'relative_singular_value_truncation', 
        stta_enabled=True, kr_adaptive_enabled=False, restarting=False,
        whitening=False, operator_reuse=False, preconditioner='none',
        paper_path=dict(untruncated_Av_before_sketch=True,
                        untruncated_Av_before_inner_product=True,
                        true_TT_inner_products=True, local_orthogonalization=f'sequential_ell_{window}_MGS_subtract_then_round',
                        local_rounds_per_Arnoldi_step=f'min(j,{window})', initial_rank_cap_round=initial_rounding,
                        final_solution_recovery='fixed_two_sided_Gaussian_TT_STTA',
                        small_least_squares='reduced_QR_then_triangular_solve' if svd_rcond is None else 'SVD_gelsd',
                        rank_revealing_QR_fallbacks=ls_fallbacks,
                        rounding_tolerance=float(c['round_eps']),
                        source_algorithm='Local-window accuracy experiment based on Bucci-Palitta-Robol Drazin adaptation'),
        system='Index-one DGMRES: V from K(A, A b), min ||S A b-S A^2 V y||, x=V y.',
        global_matrix_formed=False,
        memory_diagnostics=dict(failure=memory_failure,
                                guard_statistics=c.get('_memory_stats', {}), final=memory_snapshot()),
        timing='Includes KR/STTA setup, operator applications, TT orthogonalization, disk sample I/O, LS, recovery, cache cleanup and actual error checks; common problem assembly excluded.')
    return dict(summary=summary, history=history, solution=x)


solve_ls_scan = solve_accuracy
solve = solve_accuracy
