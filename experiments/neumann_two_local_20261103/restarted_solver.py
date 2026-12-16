"""Deterministic restarted TT-DGMRES for the index-one Neumann problem.

Every cycle starts from A(b-A*x_base). Full TT modified Gram--Schmidt builds
the Arnoldi relation for A, and the small DGMRES problem uses the product of
two Hessenberg sections. The first Arnoldi step is look-ahead: a cycle of m
steps has at most m-1 correction columns unless its space becomes invariant.
All cycles share one total Arnoldi-step and elapsed-time budget.
"""
import math
import time

import numpy as np
import scipy.linalg as la

from experiments.neumann_three_pc_20261029.solver import TTArithmetic, stored_basis_bytes
from experiments.neumann_large_pc_20261029.tt_problem import (
    MemoryBudgetExceeded, guard, memory_snapshot, sum_round_workspace_bytes)


METHOD = 'tt_dgmres_restarted'


def validate_config(cfg):
    if cfg.get('preconditioner', 'none') != 'none':
        raise ValueError('This restarted baseline uses no preconditioner.')
    for key in ('maxit', 'restart_length', 'rank_cap'):
        value = cfg.get(key, 20 if key == 'restart_length' else None)
        if type(value) is not int or value < 1:
            raise ValueError(key + ' must be a positive integer.')
    if cfg.get('restart_length', 20) < 2:
        raise ValueError('restart_length must allow an Arnoldi look-ahead and a correction step.')
    if not math.isfinite(float(cfg['max_seconds'])) or cfg['max_seconds'] <= 0:
        raise ValueError('max_seconds must be a finite positive number.')
    for key in ('target', 'round_eps', 'update_eps'):
        if not 0 < float(cfg[key]) < 1:
            raise ValueError(key + ' must be in (0, 1).')
    every = cfg.get('actual_check_every', 0)
    if type(every) is not int or every < 0:
        raise ValueError('actual_check_every must be a nonnegative integer.')


def solve(problem, cfg, hook=None):
    """Return x approximating A^D b, with globally numbered diagnostic rows."""
    validate_config(cfg)
    if problem.get('index') != 1 or not problem['metadata'].get('symmetric'):
        raise ValueError('This adapter is restricted to the symmetric index-one Neumann case.')
    c = {key: value for key, value in cfg.items() if key != '_memory_stats'}
    begun = time.perf_counter()
    history, cycles = [], []
    phase = {key: 0. for key in ('restart_setup', 'orthogonalization', 'least_squares',
                                'solution_recovery', 'actual_error_evaluation')}
    status, failure, memory_failure = 'iteration_limit', None, None
    engine, x, final, transformed = None, None, None, None
    steps, completed_restarts, actions, checks, recoveries = 0, 0, 0, 0, 0
    returned_step, peak_rank = 0, 1
    last_check_step = -1
    retry_steps = int(c.get('actual_check_retry_steps', 10))
    cycle_length = int(c.get('restart_length', 20))

    def elapsed():
        return time.perf_counter() - begun

    def accepted(metrics):
        return bool(metrics and metrics['backward_error'] <= c['target'] and
                    metrics['relative_generalized_nullspace_component'] <= c['target'])

    def emit(row):
        row.update(memory=memory_snapshot(), completed_restarts=completed_restarts)
        history.append(row)
        if hook:
            hook(row)

    def measure(candidate):
        nonlocal checks
        checks += 1
        started = time.perf_counter()
        evaluator = engine.evaluate
        residual = evaluator.transformed_residual(candidate)
        nr, nx = evaluator._norm(residual), evaluator._norm(candidate)
        leak = abs(engine.inner(problem['q'], candidate))
        metrics = dict(backward_error=nr/(evaluator.norm_A**2*nx+evaluator.norm_Ab),
            transformed_relative_residual=nr/evaluator.norm_Ab, transformed_residual_norm=nr,
            solution_norm=nx, generalized_nullspace_component=leak,
            relative_generalized_nullspace_component=leak/max(nx, np.finfo(float).tiny),
            diagnostic_vectors_expanded=False, global_matrix_formed=False)
        phase['actual_error_evaluation'] += time.perf_counter() - started
        return metrics, residual

    def reconstruct(base, vectors, weights):
        nonlocal recoveries
        recoveries += 1
        started = time.perf_counter()
        candidate = base
        # The original deterministic baseline accumulates terms in order,
        # truncating after each TT sum; do not replace this by a block solve.
        for vector, weight in zip(vectors, weights):
            guard(c, 'Restart TT-DGMRES solution update', sum_round_workspace_bytes(
                [candidate, vector], [1., float(weight)], rank_cap=c['rank_cap']))
            candidate = engine.update.sum_round([candidate, vector], [1., float(weight)], c['update_eps'])
        candidate = engine._remove_solution_nullspace(candidate, 'Restart TT-DGMRES')
        phase['solution_recovery'] += time.perf_counter() - started
        return candidate

    try:
        engine = TTArithmetic(problem, c, method='tt_dgmres')
        x = engine.zero
        final, transformed = measure(x)
        emit(dict(iteration=0, arnoldi_steps=0, correction_dimension=0, algorithm_seconds=0.,
            rank=engine.rank(x), basis_rank=None, cycle=0, cycle_iteration=0, event='initial',
            actual_error_evaluated=True, candidate_available=True, solution_iteration=0,
            model_relative_residual=1., actual_target_met=accepted(final), **final))
        if accepted(final):
            status = 'actual_target_met'
        cycle = 0
        while not accepted(final) and steps < c['maxit']:
            if elapsed() >= c['max_seconds']:
                status = 'time_limit'
                break
            cycle += 1
            base, start_step = x, steps
            started = time.perf_counter()
            first = engine.rounded(transformed)
            first = engine._remove_solution_nullspace(first, 'Restart initial direction')
            beta = engine.norm(first)
            if beta <= np.finfo(float).tiny:
                status = 'breakdown'
                break
            basis = [engine.scaled(first, 1/beta)]
            del first
            phase['restart_setup'] += time.perf_counter() - started
            m = min(cycle_length, c['maxit'] - steps)
            H = np.zeros((m+1, m))
            correction_dimension, cycle_model = 0, None
            terminal_breakdown = False
            pending, v = None, None
            for local in range(1, m+1):
                if elapsed() >= c['max_seconds']:
                    status = 'time_limit'
                    break
                active = stored_basis_bytes(engine, basis, [])
                if active > c['basis_mib']*1024**2:
                    raise MemoryBudgetExceeded(dict(phase='restarted deterministic basis',
                        estimated_additional_bytes=active, limit_bytes=c['basis_mib']*1024**2,
                        reason='stored_basis_budget', **memory_snapshot()))
                started = time.perf_counter()
                v = basis[local-1]
                raw = engine.a(v)
                actions += 1
                raw_norm = engine.norm(raw)
                w = engine.rounded(raw)
                del raw
                for i in range(local):
                    h = engine.inner(basis[i], w)
                    H[i, local-1] = h
                    w = engine.sub(w, basis[i], h)
                hn = engine.norm(w)
                if not math.isfinite(hn):
                    raise FloatingPointError('Nonfinite restarted Arnoldi norm.')
                H[local, local-1] = hn
                steps += 1
                peak_rank = max(peak_rank, engine.rank(v))
                breakdown = hn <= 64*np.finfo(float).eps*max(raw_norm, np.finfo(float).tiny)
                phase['orthogonalization'] += time.perf_counter() - started
                if breakdown:
                    k = local
                    matrix = H[:local, :local] @ H[:local, :local]
                    rhs = np.zeros(local)
                    rhs[0] = beta
                    model_name = 'invariant_H_squared'
                elif local == 1:
                    emit(dict(iteration=steps, arnoldi_steps=steps, correction_dimension=0,
                        algorithm_seconds=elapsed(), rank=None, basis_rank=engine.rank(v),
                        cycle=cycle, cycle_iteration=local, event='Arnoldi_lookahead',
                        actual_error_evaluated=False, candidate_available=False,
                        model_relative_residual=beta/engine.evaluate.norm_Ab,
                        orthogonalization='full_MGS', solution_recovery='ordered_deterministic_TT_SVD',
                        retained_tt_basis_count=len(basis), active_basis_bytes=active,
                        **{key: None for key in final}))
                    if local < m:
                        basis.append(engine.scaled(w, 1/hn))
                    del w
                    continue
                else:
                    k = local-1
                    matrix = H[:k+2, :k+1] @ H[:k+1, :k]
                    rhs = np.zeros(k+2)
                    rhs[0] = beta
                    model_name = 'Hessenberg_product'
                started = time.perf_counter()
                weights, _, rank, _ = la.lstsq(matrix, rhs, lapack_driver='gelsd', check_finite=False)
                phase['least_squares'] += time.perf_counter() - started
                if not np.isfinite(weights).all():
                    raise FloatingPointError('Nonfinite restarted least-squares coefficients.')
                correction_dimension = k
                cycle_model = float(la.norm(matrix @ weights-rhs))/engine.evaluate.norm_Ab
                pending = (k, weights.copy(), cycle_model, local, engine.rank(v), int(rank))
                suspected = (cycle_model <= c.get('sketch_check_tolerance', c['target']) and
                             (last_check_step < 0 or steps-last_check_step >= retry_steps))
                terminal = breakdown or local == m or elapsed() >= c['max_seconds']
                check = terminal or suspected or bool(c.get('actual_check_every', 0) and
                                                     steps % c['actual_check_every'] == 0)
                fields = {key: None for key in final}
                if check:
                    candidate = reconstruct(base, basis[:k], weights)
                    metrics, residual = measure(candidate)
                    # Commit only after successful independent validation.
                    x, final, transformed = candidate, metrics, residual
                    returned_step, last_check_step = steps, steps
                    peak_rank = max(peak_rank, engine.rank(x))
                    fields.update(metrics)
                emit(dict(iteration=steps, arnoldi_steps=steps, correction_dimension=k,
                    algorithm_seconds=elapsed(), rank=engine.rank(x) if check else None,
                    basis_rank=engine.rank(v), cycle=cycle, cycle_iteration=local,
                    event='cycle_boundary' if terminal else 'iteration',
                    actual_error_evaluated=check, candidate_available=check,
                    actual_target_met=accepted(final) if check else None,
                    solution_iteration=steps if check else None, model_relative_residual=cycle_model,
                    residual_model=model_name, ls_rank=int(rank), orthogonalization='full_MGS',
                    retained_tt_basis_count=len(basis), active_basis_bytes=active,
                    solution_recovery='ordered_deterministic_TT_SVD', **fields))
                if check and accepted(final):
                    status = 'actual_target_met'
                    del w
                    break
                if terminal:
                    terminal_breakdown = breakdown
                    del w
                    break
                basis.append(engine.scaled(w, 1/hn))
                del w
            if pending is not None and returned_step != steps:
                # The wall-time budget may expire at the top of the next
                # Arnoldi step. Recover the last completed small solve anyway;
                # this final verification belongs to the measured solver time.
                k, weights, cycle_model, local, basis_rank, ls_rank = pending
                candidate = reconstruct(base, basis[:k], weights)
                metrics, residual = measure(candidate)
                x, final, transformed = candidate, metrics, residual
                returned_step, last_check_step = steps, steps
                peak_rank = max(peak_rank, engine.rank(x))
                emit(dict(iteration=steps, arnoldi_steps=steps, correction_dimension=k,
                    algorithm_seconds=elapsed(), rank=engine.rank(x), basis_rank=basis_rank,
                    cycle=cycle, cycle_iteration=local, event='final_validation',
                    actual_error_evaluated=True, candidate_available=True,
                    actual_target_met=accepted(final), solution_iteration=steps,
                    model_relative_residual=cycle_model, residual_model='Hessenberg_product',
                    ls_rank=ls_rank, orthogonalization='full_MGS',
                    retained_tt_basis_count=len(basis),
                    solution_recovery='ordered_deterministic_TT_SVD', **metrics))
            cycles.append(dict(cycle=cycle, first_global_step=start_step+1,
                arnoldi_steps=steps-start_step, correction_dimension=correction_dimension,
                model_relative_residual=cycle_model, final_metrics=dict(final)))
            # Release the entire old basis before any new cycle is assembled.
            del basis, v
            if accepted(final):
                status = 'actual_target_met'
                break
            if elapsed() >= c['max_seconds']:
                status = 'time_limit'
                break
            if steps >= c['maxit']:
                break
            if terminal_breakdown:
                # A happy Arnoldi breakdown can still miss the actual target
                # because TT truncation perturbs the relation; restart from
                # the independently recomputed global transformed residual.
                pass
            if correction_dimension == 0:
                status = 'insufficient_arnoldi_budget'
                break
            completed_restarts += 1
    except (MemoryError, RuntimeError, ValueError, FloatingPointError, OSError) as exc:
        failure = f'{type(exc).__name__}: {exc}'
        status = 'resource_limit' if isinstance(exc, MemoryError) else 'error'
        if isinstance(exc, MemoryError):
            memory_failure = getattr(exc, 'evidence', dict(reason='allocator_failure', **memory_snapshot()))
    summary = dict(method=METHOD, seed=c.get('seed', 0), status=status, failure=failure,
        iterations=steps, arnoldi_steps=steps, algorithm_seconds=elapsed(), final_metrics=final,
        returned_solution_iteration=returned_step, final_iteration_verified=bool(final and returned_step == steps),
        actual_accuracy_target_met=accepted(final), rank_cap=c['rank_cap'], peak_tt_rank=peak_rank,
        peak_basis_rank=peak_rank, completed_restarts=completed_restarts, cycles=cycles,
        restart_length=cycle_length, maxit_semantics='arnoldi_steps',
        restart_length_semantics='Arnoldi steps including one look-ahead per non-invariant cycle; at most m-1 correction columns',
        actual_error_evaluations=checks, solution_recoveries=recoveries, A_actions=actions,
        phase_seconds=phase, statistics=engine.stats() if engine else None,
        restarting=True, whitening=False, operator_reuse=False, stta_enabled=False,
        incomplete_orthogonalization_window=None, orthogonalization='full_MGS',
        preconditioner='none', outer_sketch=None, global_matrix_formed=False,
        residual_model='Hessenberg_product', model_normalization='global ||A b||, including across restarts',
        system='A^D b; cycle starts from A(b-A x_base), minimizes ||A(b-A(x_base+V y))||',
        memory_diagnostics=dict(failure=memory_failure, final=memory_snapshot()),
        timing='Includes restart residual construction, full MGS, TT-round, ordered solution updates and global actual checks')
    return dict(history=history, summary=summary, solution=x)


# Runner-facing name, with the compact ``solve`` entry retained for direct use.
solve_restarted = solve
