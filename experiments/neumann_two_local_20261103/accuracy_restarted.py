"""Unpreconditioned residual-restarted KR TT-sDGMRES accuracy experiment.

Each cycle fixes x_base, starts from g=A(b-A*x_base), and solves the direct
sketched correction problem min ||S*g-S*A^2*V*y||.  STTA recovers the increment;
the candidate x_base+V*y is then TT-rounded and checked against the ORIGINAL
system.  In particular, the true relative residual always uses ||A*b||, not
the norm of the current cycle's right-hand side.  No full matrix is formed.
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
    sum_round_workspace_bytes,
)
from .accuracy_solver import paper_least_squares


METHOD = 'accuracy_kr_sdgmres_residual_restarted'


def solve_restarted(problem, cfg, hook=None):
    c = {k: v for k, v in cfg.items() if k != '_memory_stats'}
    c.setdefault('stta_cache_mib', 64)
    c.setdefault('orth_window', 1)
    c.setdefault('restart_length', 30)
    c.setdefault('accept_metric', 'transformed_relative_residual')
    c.setdefault('restart_condition', None)
    c.setdefault('restart_condition_min_steps', 4)
    validate_actual_check_config(c)
    for key in ('maxit', 'restart_length', 'rank_cap', 'rows'):
        if type(c.get(key)) is not int or c[key] < 1:
            raise ValueError(key + ' must be a positive integer')
    if c.get('preconditioner', 'none') != 'none' or problem.get('index', 1) != 1:
        raise ValueError('Require unpreconditioned index-one Neumann')
    if c['orth_window'] not in (1, 2, 4) or type(c['orth_window']) is not int:
        raise ValueError('orth_window must be 1, 2 or 4')
    if c['rank_cap'] > 300 or c['rows'] < 2 * min(c['maxit'], c['restart_length']):
        raise ValueError('Require rank cap <=300 and rows >= twice the cycle length')
    if c['accept_metric'] not in ('backward_error', 'transformed_relative_residual'):
        raise ValueError('Unsupported original-system acceptance metric')
    condition_limit = c['restart_condition']
    if condition_limit is not None and (isinstance(condition_limit, bool)
            or not math.isfinite(float(condition_limit)) or condition_limit <= 1):
        raise ValueError('restart_condition must be None or a finite number >1')
    if type(c['restart_condition_min_steps']) is not int or c['restart_condition_min_steps'] < 1:
        raise ValueError('restart_condition_min_steps must be a positive integer')
    if not math.isfinite(float(c['max_seconds'])) or c['max_seconds'] <= 0:
        raise ValueError('Positive finite time budget required')

    begun = time.perf_counter()
    phases = {k: 0. for k in ('restart_residual', 'stta_setup', 'sketch_setup',
        'sketch_rhs', 'stta_capture', 'arnoldi_matvec', 'sketch_columns',
        'orthogonalization', 'least_squares', 'diagnostics', 'solution_recovery',
        'actual_error_evaluation', 'sample_cache_cleanup')}
    engine = stream = None
    history, cycles, stream_statistics = [], [], []
    x = final = None
    steps = checked_step = checks = recoveries = cycle = peak_basis = 0
    failure = memory_failure = None
    status = 'iteration_limit'
    cycle_model = cycle_model_global = None
    diagnostics, last_sketch = {}, None

    @contextmanager
    def phase(name):
        started = time.perf_counter()
        try:
            yield
        finally:
            phases[name] += time.perf_counter() - started

    def elapsed():
        return time.perf_counter() - begun

    def accepted(metrics):
        return bool(metrics and metrics[c['accept_metric']] <= c['target']
                    and metrics['relative_generalized_nullspace_component'] <= c['target'])

    def emit(row):
        row.update(memory=memory_snapshot(), completed_restarts=max(0, cycle-1))
        history.append(row)
        if hook:
            hook(row)

    def evaluate(candidate):
        nonlocal checks
        checks += 1
        with phase('actual_error_evaluation'):
            return engine.evaluate(candidate)

    def close_stream():
        if stream is not None and not stream._closed:
            with phase('sample_cache_cleanup'):
                stream.close()

    def archive_stream():
        if stream is not None:
            item = stream.statistics()
            item.update(cycle=cycle, closed=stream._closed,
                        resident_bytes_after_close=stream.storage_bytes)
            stream_statistics.append(item)

    try:
        engine = TTArithmetic(problem, c, method='tt_dgmres')
        x = engine.zero
        final = evaluate(x)
        emit(dict(iteration=0, arnoldi_steps=0, cycle=0, cycle_iteration=0,
            correction_dimension=0, algorithm_seconds=0., rank=engine.rank(x),
            basis_rank=None, actual_error_evaluated=True, candidate_available=True,
            solution_iteration=0, actual_target_met=accepted(final), event='initial',
            model_relative_residual=1., cycle_model_relative_residual=1., **final))
        if accepted(final):
            status = 'actual_target_met'

        while not accepted(final) and steps < c['maxit']:
            if elapsed() >= c['max_seconds']:
                status = 'time_limit'
                break
            cycle += 1
            base = x
            first_step = steps + 1
            length = min(c['restart_length'], c['maxit'] - steps)
            # A new fixed map pair is used throughout this cycle only.
            map_seed = 1000 + int(c['seed']) + 10000 * (cycle-1)
            stta_seed = 200000 + int(c['seed']) + 10000 * (cycle-1)
            with phase('restart_residual'):
                g = engine.evaluate.transformed_residual(base)
            with phase('stta_setup'):
                stream = StreamingSolution(problem, c, seed=stta_seed)
            with phase('sketch_setup'):
                guard(c, 'restart KR allocation', 8*c['rows']*sum(problem['shape']))
                sketch = make_kr_sketch(problem['shape'], c['rows'], map_seed,
                    int(c['sketch_workspace_mib'])*1024**2)
                last_sketch = dict(sketch.metadata)
            with phase('sketch_rhs'):
                rhs = sketch.apply(g).numpy()
                rhs_norm = float(la.norm(rhs))
                if not math.isfinite(rhs_norm) or rhs_norm <= np.finfo(float).tiny:
                    raise FloatingPointError('Zero/nonfinite sketched restart residual')
                initial_cap_round = engine.rank(g) > c['rank_cap']
                if initial_cap_round:
                    g = engine.rounded(g)
                beta = engine.norm(g)
                if not math.isfinite(beta) or beta <= np.finfo(float).tiny:
                    raise FloatingPointError('Zero/nonfinite restart direction after cap round')
                v = engine.scaled(g, 1./beta)
                del g
            basis_window, columns = [v], []
            pending = None
            cycle_reason = 'length'
            starting_true_rho = final['transformed_relative_residual']

            def recover(local_step, weights, terminal=False):
                nonlocal x, final, checked_step, recoveries
                recoveries += 1
                with phase('solution_recovery'):
                    increment = stream.recover(weights, c['update_eps'])
                    guard(c, 'Restarted sketched solution update',
                        sum_round_workspace_bytes([base, increment], [1., 1.], rank_cap=c['rank_cap']))
                    candidate = engine.update.sum_round([base, increment], [1., 1.], c['update_eps'])
                    del increment
                    candidate = engine._remove_solution_nullspace(candidate, 'Restarted sketched solution')
                if terminal:
                    close_stream()
                metrics = evaluate(candidate)
                # The same original b, A and global norm_Ab are used in every cycle.
                x, final, checked_step = candidate, metrics, steps
                return dict(rank=engine.rank(candidate), actual_error_evaluated=True,
                    candidate_available=True, solution_recovered=True,
                    actual_target_met=accepted(metrics), solution_iteration=steps, **metrics)

            for local in range(1, length+1):
                if elapsed() >= c['max_seconds']:
                    status, cycle_reason = 'time_limit', 'time_limit'
                    break
                active = stream.storage_bytes + sum(engine.bytes(item) for item in basis_window)
                if active > c['basis_mib']*1024**2:
                    raise MemoryBudgetExceeded(dict(phase='restarted KR basis and STTA',
                        estimated_additional_bytes=active, limit_bytes=c['basis_mib']*1024**2,
                        reason='stored_basis_budget', **memory_snapshot()))
                with phase('stta_capture'):
                    stream.capture(v)
                basis_rank = engine.rank(v)
                peak_basis = max(peak_basis, basis_rank)
                with phase('arnoldi_matvec'):
                    raw = engine.a(v)
                steps += 1
                with phase('sketch_columns'):
                    image = fused_image(sketch, raw, problem['scale'],
                        channels(len(problem['shape']), 1), c)
                    columns.append(image.numpy())
                    matrix = np.column_stack(columns)
                    del image
                with phase('orthogonalization'):
                    w = raw
                    coeffs = []
                    for direction in basis_window:
                        h = engine.inner(direction, w)
                        if not math.isfinite(h):
                            raise FloatingPointError('Nonfinite local MGS coefficient')
                        coeffs.append(float(h))
                        w = engine.sub(w, direction, h)
                    del raw
                    hn = engine.norm(w)
                if not math.isfinite(hn):
                    raise FloatingPointError('Nonfinite local Arnoldi remainder')
                breakdown = hn <= 64*np.finfo(float).eps*max(abs(coeffs[-1]), np.finfo(float).tiny)
                with phase('least_squares'):
                    weights, ls_rank, ls_path = paper_least_squares(matrix, rhs)
                    projected_norm = float(la.norm(matrix@weights-rhs))
                    cycle_model = projected_norm/rhs_norm
                    # This is only a model, but its denominator is GLOBAL and fixed.
                    cycle_model_global = projected_norm/engine.evaluate.norm_Ab
                with phase('diagnostics'):
                    singular = la.svdvals(matrix, check_finite=False)
                    condition = float(singular[0]/singular[-1]) if singular[-1] > 0 else math.inf
                    diagnostics = dict(small_ls_condition=condition,
                        small_ls_sigma_max=float(singular[0]), small_ls_sigma_min=float(singular[-1]),
                        coefficient_norm=float(la.norm(weights)), local_coefficients=coeffs)
                condition_restart = bool(condition_limit is not None and local >= c['restart_condition_min_steps']
                                         and condition >= condition_limit)
                terminal = (breakdown or local == length or condition_restart
                            or elapsed() >= c['max_seconds'])
                if breakdown:
                    cycle_reason = 'breakdown'
                elif condition_restart:
                    cycle_reason = 'condition_limit'
                elif elapsed() >= c['max_seconds']:
                    cycle_reason = 'time_limit'
                pending = (local, weights.copy(), basis_rank, ls_rank, ls_path, dict(diagnostics))
                every = int(c.get('actual_check_every', 0))
                due = terminal or bool(every and steps % every == 0)
                verification = recover(local, weights, terminal) if due else None
                fields = {key: None for key in final}
                fields.update(rank=None, actual_error_evaluated=False, candidate_available=False,
                    solution_recovered=False, actual_target_met=None, solution_iteration=None)
                if verification:
                    fields.update(verification)
                emit(dict(iteration=steps, arnoldi_steps=steps, cycle=cycle,
                    cycle_iteration=local, correction_dimension=local, algorithm_seconds=elapsed(),
                    basis_rank=basis_rank, event='cycle_boundary' if terminal else 'iteration',
                    model_relative_residual=cycle_model_global, cycle_model_relative_residual=cycle_model,
                    residual_model='direct_S_A_squared_V; model denominator original norm_Ab',
                    ls_rank=ls_rank, least_squares_path=ls_path, **diagnostics,
                    orthogonalization=f'ell_{c["orth_window"]}_sequential_true_TT_MGS',
                    retained_tt_basis_count=len(basis_window), actual_error_evaluations=checks,
                    solution_recoveries=recoveries, sketch_seed=map_seed, stta_seed=stta_seed,
                    sketch_rows=c['rows'], solution_recovery='cycle_STTA_increment_plus_base',
                    phase_seconds=dict(phases), **fields))
                if accepted(final):
                    status, cycle_reason = 'actual_target_met', 'actual_target_met'
                    del w
                    break
                if terminal:
                    del w
                    break
                with phase('orthogonalization'):
                    v = engine.scaled(w, 1./hn)
                    basis_window.append(v)
                    basis_window = basis_window[-c['orth_window']:]
                del w

            if pending is not None and checked_step != steps:
                local, weights, basis_rank, ls_rank, ls_path, diagnostics = pending
                verification = recover(local, weights, terminal=True)
                emit(dict(iteration=steps, arnoldi_steps=steps, cycle=cycle,
                    cycle_iteration=local, correction_dimension=local, algorithm_seconds=elapsed(),
                    basis_rank=basis_rank, event='final_validation',
                    model_relative_residual=cycle_model_global, cycle_model_relative_residual=cycle_model,
                    ls_rank=ls_rank, least_squares_path=ls_path, **diagnostics,
                    sketch_seed=map_seed, stta_seed=stta_seed, **verification))
            close_stream()
            archive_stream()
            stream = None
            cycles.append(dict(cycle=cycle, first_global_step=first_step,
                arnoldi_steps=steps-first_step+1, reason=cycle_reason, sketch_seed=map_seed,
                stta_seed=stta_seed, initial_rank_cap_round=initial_cap_round,
                starting_true_rho=starting_true_rho, final_metrics=dict(final),
                cycle_model_relative_residual=cycle_model, global_model_relative_residual=cycle_model_global))
            del basis_window, v
            if accepted(final):
                status = 'actual_target_met'
                break
            if cycle_reason == 'time_limit' or elapsed() >= c['max_seconds']:
                status = 'time_limit'
                break
            if steps == first_step-1:
                status = 'breakdown'
                break

    except (MemoryError, RuntimeError, ValueError, FloatingPointError, OSError, la.LinAlgError) as exc:
        failure = f'{type(exc).__name__}: {exc}'
        status = 'resource_limit' if isinstance(exc, MemoryError) else 'error'
        if isinstance(exc, MemoryError):
            memory_failure = getattr(exc, 'evidence', dict(reason='allocator_failure', **memory_snapshot()))
    finally:
        if stream is not None:
            try:
                close_stream()
                archive_stream()
            except (MemoryError, RuntimeError, OSError) as exc:
                failure = (failure+'; ' if failure else '') + f'STTA cleanup: {exc}'
                status = 'resource_limit' if isinstance(exc, MemoryError) else 'error'
    summary = dict(method=METHOD, seed=int(c['seed']), status=status, failure=failure,
        iterations=steps, algorithm_seconds=elapsed(), returned_solution_iteration=checked_step,
        final_iteration_verified=bool(final is not None and checked_step == steps),
        actual_accuracy_target_met=accepted(final), final_metrics=final,
        rank_cap=c['rank_cap'], peak_basis_rank=peak_basis, cycles=cycles,
        completed_restarts=max(0, cycle-1), restart_length=c['restart_length'],
        restart_condition=condition_limit, restarting=True, preconditioner='none',
        incomplete_orthogonalization_window=c['orth_window'], acceptance_metric=c['accept_metric'],
        actual_error_evaluations=checks, solution_recoveries=recoveries,
        actual_check_every=int(c.get('actual_check_every', 0)), phase_seconds=phases,
        statistics=engine.stats() if engine is not None else None,
        solution_recovery_cycles=stream_statistics, outer_sketch=last_sketch,
        stta_enabled=True, whitening=False, operator_reuse=False, global_matrix_formed=False,
        last_diagnostics=diagnostics, maxit_semantics='total_Arnoldi_steps_across_cycles',
        system='Original A^D b; each cycle min ||S A(b-A*x_base)-S A^2 V y||; x=x_base+V y',
        actual_normalization='original ||A b|| in every cycle; no local-RHS normalization',
        model_note='model_relative_residual is a sketched model using original ||Ab||; only transformed_relative_residual is the actual original-system metric',
        memory_diagnostics=dict(failure=memory_failure, guard_statistics=c.get('_memory_stats', {}),
                                final=memory_snapshot()),
        timing='All restart residuals, map/STTA setup, Arnoldi, reconstruction, TT-round, true original-system checks and cache I/O included')
    return dict(summary=summary, history=history, solution=x)


solve_accuracy = solve_restarted
solve = solve_restarted
