"""Matched SIO comparison: physical versus latent anchored TT-DGMRES.

SIO here retains the existing sketch-and-select pinv rule (q=4), not a
fixed-window orthogonalization. All online images are computed from actual
stored TT cores. Oracle data is absent from the online problem interface.
"""
from __future__ import annotations
import json
import math
import time
import traceback
from pathlib import Path
from imports import (ROOT, common, core, np, la, torch, stable_norm, rounder,
                     exact_sum, make_bounded_sketch, apply_operator_chain,
                     SketchSelectOrthogonalizer)


ONLINE_KEYS = ('shape', 'b', 'action', 'operator_cores', 'index')


def online_problem(problem):
    return {key: problem[key] for key in ONLINE_KEYS}


def zero_tt(shape):
    cores = [torch.ones((1, n, 1), dtype=torch.float64) for n in shape]
    cores[0].zero_()
    return core.TTN(cores)


def solve(problem, cfg, arm, repeat, out, audit_fn=None):
    if set(problem) != set(ONLINE_KEYS):
        raise ValueError('Pass only the online problem interface, without oracle fields')
    if problem['index'] != 1:
        raise ValueError('This experiment implements and audits index one only')
    if arm not in ('plain_sio', 'anchored_sio'):
        raise ValueError(arm)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    offline_seconds = 0.
    timer = common._Timer()
    seed = cfg['seeds'][repeat-1]
    local_round = rounder(seed, cfg['rank_cap'])
    sum_round = rounder(seed+1000003, cfg['rank_cap'])
    output_round = rounder(seed+2000003, cfg['rank_cap'])
    basis, columns, history, defects, snapshots = [], [], [], [], []
    actions = fused_layers = 0
    peak_rank = peak_intermediate_rank = peak_latent_rank = 1
    max_defect = 0.
    phase, status, failure = 'setup', 'iteration_limit', None
    x = zero_tt(problem['shape'])
    latent = None
    actual_rel = actual_sketch = predicted_sketch = math.inf
    reconstruction_seconds = latent_reconstruction_seconds = output_seconds = 0.
    anchor_action_seconds = 0.
    checkpoint_count = 0
    setup_seconds = 0.

    def elapsed():
        return time.perf_counter()-started-offline_seconds

    def action(tensor):
        nonlocal actions, peak_intermediate_rank
        actions += 1
        result = problem['action'](tensor)
        peak_intermediate_rank = max(peak_intermediate_rank, max(result.ranks))
        return result

    def all_round_calls():
        return sum(r.stats['calls'] for r in (local_round, sum_round, output_round))

    def add_record(iteration, event, candidate, source=None, latent_state=None):
        nonlocal offline_seconds, checkpoint_count
        before = time.perf_counter()
        online_at_entry = before-started-offline_seconds
        try:
            metrics = {} if audit_fn is None else audit_fn(candidate)
            extra = {}
            if source is not None:
                # Diagnostic only: the output rule uses empirical KRP checks.
                extra['anchor_output_input_norm'] = stable_norm(source)
                extra['anchor_output_error_norm'] = stable_norm(
                    core.ttn_axpy(candidate, source, -1., eps=None))
                extra['anchor_output_relative_error'] = extra['anchor_output_error_norm']/max(
                    extra['anchor_output_input_norm'], 1e-300)
            checkpoint_count += 1
            row = dict(arm=arm, repeat=repeat, seed=seed, iteration=iteration, event=event,
                # These three clocks share the instant BEFORE this diagnostic.
                elapsed_online_seconds=online_at_entry, elapsed_wall_seconds=before-started,
                offline_audit_seconds=offline_seconds,
                predicted_sketched_relative_residual=predicted_sketch,
                actual_sketched_relative_residual=actual_sketch,
                online_true_transformed_residual=actual_rel,
                A_actions=actions, A_fused_layers=fused_layers,
                tt_rounds=all_round_calls(), basis_rounds=local_round.stats['calls'],
                sum_rounds=sum_round.stats['calls'], output_rounds=output_round.stats['calls'],
                m7_calls=0, projection_seconds=0., function_krylov_dimension=0,
                reconstruction_seconds=reconstruction_seconds,
                latent_reconstruction_seconds=latent_reconstruction_seconds,
                anchor_action_seconds=anchor_action_seconds,
                output_round_seconds=output_seconds,
                max_tt_rank=max(peak_rank, peak_latent_rank, max(candidate.ranks)),
                max_intermediate_rank=peak_intermediate_rank,
                max_latent_rank=peak_latent_rank,
                current_latent_rank=None if latent_state is None else max(latent_state.ranks),
                current_latent_norm=None if latent_state is None else stable_norm(latent_state),
                basis_storage_bytes=sum(v.storage*8 for v in basis),
                solution_storage_bytes=candidate.storage*8,
                max_arnoldi_relative_defect=max_defect, **metrics, **extra)
            history.append(row)
            with (out/'history.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, ensure_ascii=False)+'\n')
            snapshots.append((iteration, 'x', [g.numpy().copy() for g in candidate.cores]))
            if latent_state is not None:
                snapshots.append((iteration, 'latent', [g.numpy().copy() for g in latent_state.cores]))
            return row
        finally:
            # Include audit contractions, metric assembly, serialization and
            # both physical/latent core copies once, including failed audits.
            offline_seconds += time.perf_counter()-before

    try:
        tic = time.perf_counter()
        S = make_bounded_sketch('otts_r8', problem['shape'], cfg['rows'], seed+31,
                               max_workspace_bytes=64*1024**2)
        theta = make_bounded_sketch('otts_r8', problem['shape'], cfg['rows'], seed+59,
                                   max_workspace_bytes=64*1024**2)
        orth = SketchSelectOrthogonalizer(common, theta, budget=cfg['orth_budget'])
        g = timer.call('initial_transformed_rhs', action, problem['b'])
        gn = stable_norm(g)
        sg = common._as_numpy(S.apply(g))
        sgn = float(la.norm(sg))
        if gn <= 0 or sgn <= 0:
            raise ValueError('Zero transformed RHS requires a separate trivial-case protocol')
        predicted_sketch = actual_sketch = actual_rel = 1.
        initial_basis_input = g if arm == 'plain_sio' else problem['b']
        basis = [orth.initialize(initial_basis_input, timer)]
        peak_rank = max(basis[0].ranks)
        setup_seconds = time.perf_counter()-tic
        add_record(0, 'initial', x)
        for j in range(cfg['maxit']):
            k = j+1
            if elapsed() >= cfg['seconds']:
                status = 'time_limit'
                break
            phase = 'image_sketch'
            power = 2 if arm == 'plain_sio' else 3
            column = timer.call('image_sketch', apply_operator_chain, S,
                                problem['operator_cores'], basis[j], power)
            columns.append(common._as_numpy(column))
            fused_layers += power
            phase = 'small_least_squares'
            W = np.column_stack(columns)
            coefficients = timer.call('small_least_squares', la.lstsq, W, sg,
                                      cond=None, check_finite=False, lapack_driver='gelsd')[0]
            predicted_sketch = float(la.norm(W@coefficients-sg)/sgn)
            if not math.isfinite(predicted_sketch) or not np.all(np.isfinite(coefficients)):
                raise FloatingPointError('Nonfinite least-squares result')
            checkpoint = (k % cfg['check_every'] == 0 or predicted_sketch <= cfg['tol']
                          or k == cfg['maxit'] or elapsed() >= cfg['seconds'])
            if checkpoint:
                phase = 'reconstruction'
                tic = time.perf_counter()
                try:
                    candidate = sum_round.sum_round(basis[:k], coefficients.tolist(), cfg['round_eps'])
                finally:
                    sum_seconds = time.perf_counter()-tic
                    reconstruction_seconds += sum_seconds
                    if arm == 'anchored_sio':
                        latent_reconstruction_seconds += sum_seconds
                source = None
                if arm == 'anchored_sio':
                    latent = candidate
                    peak_latent_rank = max(peak_latent_rank, max(latent.ranks))
                    tic = time.perf_counter()
                    try:
                        source = action(latent)
                    finally:
                        dt = time.perf_counter()-tic
                        anchor_action_seconds += dt
                        reconstruction_seconds += dt
                    phase = 'anchor_output_round'
                    tic = time.perf_counter()
                    try:
                        candidate = output_round.round(source, cfg['round_eps'])
                    finally:
                        dt = time.perf_counter()-tic
                        output_seconds += dt
                        reconstruction_seconds += dt
                peak_rank = max(peak_rank, max(candidate.ranks))
                # Check the ACTUAL rounded output in both the true and sketch spaces.
                phase = 'actual_residual_check'
                tic = time.perf_counter()
                r = core.ttn_axpy(problem['b'], action(candidate), -1., eps=None)
                peak_intermediate_rank = max(peak_intermediate_rank, max(r.ranks))
                transformed = action(r)
                actual_rel = stable_norm(transformed)/gn
                actual_sketch = float(la.norm(common._as_numpy(S.apply(transformed)))/sgn)
                timer.times['actual_residual_check'] += time.perf_counter()-tic
                timer.counts['actual_residual_check'] += 1
                if not math.isfinite(actual_rel) or not math.isfinite(actual_sketch):
                    raise FloatingPointError('Nonfinite actual residual')
                x = candidate
                add_record(k, 'iterate', x, source, latent if arm == 'anchored_sio' else None)
                if actual_rel <= cfg['tol'] and actual_sketch <= cfg['tol']:
                    status = 'converged_transformed_residual'
                    break
                if elapsed() >= cfg['seconds']:
                    status = 'time_limit'
                    break
            if k == cfg['maxit']:
                break
            phase = 'basis_generation'
            av = timer.call('basis_action', action, basis[j])
            vi, wn = orth(av, basis, local_round, cfg['round_eps'], 'pure_rr', timer)
            if vi is None:
                status = 'basis_breakdown'
                break
            peak_rank = max(peak_rank, max(vi.ranks))
            if sum(v.storage*8 for v in basis)+vi.storage*8 > cfg['basis_bytes']:
                status = 'basis_storage_limit'
                break
            info = orth.steps[-1]
            if k % cfg['audit_every'] == 0:
                tic = time.perf_counter()
                f = exact_sum([av]+[basis[i] for i in info['selected_indices']]+[vi],
                    [1.]+[-c for c in info['selected_coefficients']]+[-wn])
                defect = stable_norm(f)/max(stable_norm(av), 1e-300)
                max_defect = max(max_defect, defect)
                defects.append(dict(iteration=k, relative_arnoldi_defect=defect,
                    selected_indices=info['selected_indices'],
                    relation_space='physical' if arm == 'plain_sio' else 'latent',
                    note='Actual rounded basis relation; not used as a physical LS identity.'))
                offline_seconds += time.perf_counter()-tic
            basis.append(vi)
    except Exception as exc:
        status = 'failed'
        failure = dict(phase=phase, error=repr(exc), traceback=traceback.format_exc())

    elapsed_end = elapsed()
    last = history[-1] if history else {}
    metric_names = ('drazin_relative_error', 'null_relative_error', 'null_coefficient',
                    'correct_space_relative_error', 'true_transformed_residual',
                    'transformed_backward_error', 'ordinary_backward_error')
    summary = dict(arm=arm, repeat=repeat, seed=seed, status=status,
        attempted_iterations=len(columns), last_completed_iteration=last.get('iteration',0),
        online_seconds=elapsed_end, total_wall_seconds=time.perf_counter()-started,
        offline_audit_seconds=offline_seconds, setup_seconds=setup_seconds,
        reconstruction_seconds=reconstruction_seconds,
        latent_reconstruction_seconds=latent_reconstruction_seconds,
        anchor_action_seconds=anchor_action_seconds,
        output_round_seconds=output_seconds,
        A_actions=actions, A_fused_layers=fused_layers,
        tt_rounds=all_round_calls(), basis_rounds=local_round.stats['calls'],
        sum_rounds=sum_round.stats['calls'], output_rounds=output_round.stats['calls'],
        m7_calls=0, projection_seconds=0., function_krylov_dimension=0,
        max_tt_rank=max(peak_rank, peak_latent_rank), max_intermediate_rank=peak_intermediate_rank,
        max_latent_rank=peak_latent_rank,
        max_arnoldi_relative_defect=max_defect,
        basis_storage_bytes=sum(v.storage*8 for v in basis),
        solution_storage_bytes=x.storage*8,
        local_round_stats=dict(local_round.stats), sum_round_stats=dict(sum_round.stats),
        output_round_stats=dict(output_round.stats), time_components=dict(timer.times),
        operation_counts=dict(timer.counts), checkpoints=checkpoint_count,
        last_metrics={name:last.get(name) for name in metric_names},
        last_actual_sketched_relative_residual=last.get('actual_sketched_relative_residual'),
        failure=failure, online_null_monitor=False, global_dense_allocations=False,
        resource_limit_type='soft checkpoints; an individual contraction may exceed wall budget')
    (out/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    (out/'arnoldi_audit.json').write_text(json.dumps(defects, indent=2), encoding='utf-8')
    (out/'orthogonalization.json').write_text(json.dumps(orth.steps if 'orth' in locals() else [],
        indent=2), encoding='utf-8')
    np.savez_compressed(out/'candidate_tt_cores.npz', **{
        f'k{k}_{label}_core{mu}':g for k,label,cores in snapshots for mu,g in enumerate(cores)})
    return summary
