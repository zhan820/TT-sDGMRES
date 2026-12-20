"""Triggered stability experiment, starting from the original ell=1 path.

This file deliberately leaves the original solver unchanged.  An independent
small sketch monitors the *stored, rounded* basis.  Whitening changes only the
coordinates of the direct sketched least-squares problem; it does not claim to
orthogonalize stored TT vectors.  A restart constructs its new residual from
the actual randomly rounded iterate.  No physical residual is tested for
convergence, and no deterministic rounding fallback is introduced.
"""
from __future__ import annotations

import math
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for folder in ("pure_rr_convergence_20261019", "sketch_select_orth_20261019"):
    sys.path.insert(0, str(ROOT / "experiments" / folder))
# This import must precede numpy/scipy/torch on the Windows backend.
import solver as original_solver
from orthogonalization import IncrementalSketchQR
common = original_solver.common
apply_operator_chain = original_solver.apply_operator_chain
import numpy as np
import scipy.linalg as la


def _condition(cache):
    """SVD of the small R only; never a Gram matrix or a physical TT basis."""
    singular = la.svdvals(cache.r, check_finite=False)
    cutoff = max(cache.matrix.shape) * np.finfo(float).eps
    largest, smallest = float(singular[0]), float(singular[-1])
    rank = int(np.sum(singular > cutoff * largest))
    return dict(auxiliary_condition=(largest / smallest if smallest > 0 else math.inf),
                auxiliary_numerical_rank=rank,
                auxiliary_rank_deficient=rank < len(cache.columns),
                auxiliary_sigma_max=largest, auxiliary_sigma_min=smallest,
                auxiliary_rank_cutoff=cutoff)


def _least_squares(matrix, rhs, cache=None):
    """Solve in original or implicit-whitened coordinates, with direct residual.

    C = W R^{-1} is formed by a transposed triangular solve.  Both the direct
    residual W*y-rhs and the small C*z-rhs residual are returned so their
    finite-precision disagreement remains visible in the experimental log.
    """
    if cache is None:
        y, _, rank, singular = la.lstsq(matrix, rhs, cond=None,
                                       check_finite=False, lapack_driver="gelsd")
        return y, dict(ls_coordinates="original", numerical_ls_rank=int(rank),
                       sigma_max=float(singular[0]), sigma_min=float(singular[-1]),
                       whitened_model_residual=None)
    condition = _condition(cache)
    if condition["auxiliary_rank_deficient"]:
        return None, dict(condition, ls_coordinates="whitening_rejected_rank_loss")
    r = cache.r
    transformed = la.solve_triangular(r.T, matrix.T, lower=True, check_finite=False).T
    z, _, rank, singular = la.lstsq(transformed, rhs, cond=None,
                                   check_finite=False, lapack_driver="gelsd")
    y = la.solve_triangular(r, z, check_finite=False)
    if not np.all(np.isfinite(y)):
        raise FloatingPointError("Nonfinite implicit-whitening coefficients")
    return y, dict(condition, ls_coordinates="implicit_whitened",
                   numerical_ls_rank=int(rank), sigma_max=float(singular[0]),
                   sigma_min=float(singular[-1]),
                   whitened_model_residual=float(la.norm(transformed @ z-rhs)),
                   whitened_coefficient_norm=float(la.norm(z)))


def _omp_select(matrix, target, budget):
    """OMP in the auxiliary sketch; normalized scores, subset QR/SVD solves.

    Physical TT updates occur once after this routine, never inside its loop.
    Normalize dictionary columns only for selection; return coefficients for
    the actual stored (physically normalized) TT basis.
    """
    norms = la.norm(matrix, axis=0, check_finite=False)
    eligible = norms > np.finfo(float).tiny
    residual = target.copy()
    chosen, coefficients = [], np.empty(0)
    for _ in range(min(budget, matrix.shape[1])):
        scores = np.full(matrix.shape[1], -np.inf)
        scores[eligible] = np.abs(matrix[:, eligible].T @ residual) / norms[eligible]
        if chosen:
            scores[chosen] = -np.inf
        index = int(np.argmax(scores))
        if not np.isfinite(scores[index]):
            break
        chosen.append(index)
        coefficients, _, rank, _ = la.lstsq(matrix[:, chosen], target,
                                            check_finite=False, lapack_driver="gelsd")
        residual = target-matrix[:, chosen] @ coefficients
    full = np.zeros(matrix.shape[1])
    full[chosen] = coefficients
    return full, np.asarray(chosen, dtype=int), dict(selection_algorithm="OMP",
                                                    selection_rank=int(rank) if chosen else 0)


def solve(problem, sketch, *, seed, method="ell1", auxiliary_sketch=None,
          maxit=200, tol=1e-9, round_eps=1e-11, check_every=5,
          white_threshold=1e4, restart_threshold=1e8,
          stagnation_window=10, stagnation_ratio=0.9, white_wait=10,
          max_restarts=2, fallback_budget=4, max_seconds=120.0,
          max_basis_bytes=512*1024**2, restart_requires_stagnation=True,
          guard_innovation=0.1, guard_budgets=(4, 8),
          restart_canonicalize=False, select_threshold=100.0):
    """Compare ell1, whiten, restart, whiten_restart, and rescue policies.

    rescue follows whiten_restart for its first cycle and first restart.  On
    the second restart it switches future basis generation to the paper pinv
    top-q correction, with physical TT unit normalization.  Thus old ill-
    conditioned columns are discarded before this stronger correction starts.
    The total iteration budget is global across all cycles.

    Returned cycles hold TT references solely for post-run diagnostics.  They
    are not read by solver decisions, and retaining them increases the memory
    of this diagnostic experiment beyond the active-basis byte counter.
    """
    methods = {"ell1", "whiten", "restart", "whiten_restart", "rescue", "guarded",
               "early_select", "early_omp", "select4", "omp4"}
    if method not in methods:
        raise ValueError("Unknown stability policy: " + str(method))
    if method != "ell1" and auxiliary_sketch is None:
        raise ValueError("Monitored methods need an independent auxiliary sketch")
    if min(maxit, check_every, stagnation_window, fallback_budget) < 1:
        raise ValueError("Iteration counts must be positive")
    if min(tol, round_eps, max_seconds, white_threshold, restart_threshold) <= 0:
        raise ValueError("Tolerances and thresholds must be positive")
    if not (0 < guard_innovation < 1) or not guard_budgets or any(int(q) != q or q < 1 for q in guard_budgets):
        raise ValueError("Invalid innovation guard parameters")
    if len(guard_budgets) > 2:
        raise ValueError("At most two guarded repair attempts are permitted")
    monitor = method != "ell1"
    preventive = method in {"early_select", "early_omp", "select4", "omp4"}
    allow_white = preventive or method in {"whiten", "whiten_restart", "rescue", "guarded"}
    allow_restart = preventive or method in {"restart", "whiten_restart", "rescue", "guarded"}
    if select_threshold <= 0:
        raise ValueError("Selection threshold must be positive")
    timer, tick = common._Timer(), time.perf_counter()
    local = common._make_rounder("randomized", seed)
    history, events, cycles, update_stats = [], [], [], []
    basis, columns, weights, best_weights = [], [], None, None
    cache, g, sg, sn = None, None, None, None
    xbase, base_projected = None, None
    cycle_id, completed_restarts, restart_attempts = 0, 0, 0
    cycle_first_history, white_activated = 0, None
    white_active, rescue_active = False, method in {"select4", "omp4"}
    best_projected, best_iteration = math.inf, None
    peak_rank, basis_bytes, peak_active_bytes = 0, 0, 0
    iteration_status, phase = "iteration_limit", "initialization"
    error, error_traceback, failed_restart = None, None, None
    returned_base_directly = False
    guard_triggers, guard_attempts, guard_accepts = 0, 0, 0

    def apply_aux(vector):
        return timer.call("monitor_sketch", lambda: common._as_numpy(auxiliary_sketch.apply(vector)))

    def archive(reason):
        if not basis:
            return
        cycles.append(dict(cycle=cycle_id, reason=reason,
                           first_history=cycle_first_history, last_history=len(history),
                           basis=list(basis), B=None if cache is None else cache.matrix.copy(),
                           weights=None if weights is None else weights.copy(),
                           best_weights=None if best_weights is None else best_weights.copy(),
                           best_sketched_relative_residual=best_projected,
                           best_iteration=best_iteration,
                           base_solution=xbase, base_sketched_relative_residual=base_projected,
                           orthogonalization=("omp_top_q" if method in {"early_omp", "omp4"}
                                              else "pinv_top_q") if rescue_active else "ell1",
                           whitening_activated_at=white_activated))

    def begin_cycle(transformed, precomputed_sketch=None):
        nonlocal basis, columns, cache, sg, weights, best_weights, best_projected
        nonlocal cycle_first_history, white_activated, white_active, basis_bytes
        nonlocal peak_active_bytes, peak_rank, best_iteration, base_projected
        gn = float(timer.call("norm", common.core.ttn_norm, transformed))
        sg = (timer.call("sketch", lambda: common._as_numpy(sketch.apply(transformed)))
              if precomputed_sketch is None else precomputed_sketch)
        if not math.isfinite(gn) or not np.all(np.isfinite(sg)):
            raise FloatingPointError("Invalid cycle transformed residual")
        if gn <= 0:
            raise FloatingPointError("Zero cycle transformed residual cannot initialize a basis")
        basis, columns = [transformed.scaled(1.0/gn)], []
        weights, best_weights, best_projected, best_iteration = None, None, math.inf, None
        white_active, white_activated = False, None
        cycle_first_history = len(history)
        basis_bytes = basis[0].storage * 8
        peak_active_bytes = max(peak_active_bytes, basis_bytes)
        peak_rank = max(peak_rank, max(basis[0].ranks))
        cache = IncrementalSketchQR() if monitor else None
        if monitor:
            timer.call("monitor_small", cache.append, apply_aux(basis[0]))
        base_projected = None if sn is None else float(la.norm(sg)/sn)

    def solve_current(matrix):
        nonlocal weights
        answer, information = timer.call("ls", _least_squares, matrix, sg,
                                         cache if white_active else None)
        rejected = answer is None
        if rejected:
            # Direct SVD remains meaningful as a minimum-norm small solve.
            # Never apply a triangular inverse to a rank-deficient R.
            answer, plain = timer.call("ls", _least_squares, matrix, sg, None)
            information.update(plain)
            information["whitening_rejected"] = True
        weights = answer
        projected = float(np.linalg.norm(matrix @ weights-sg)/sn)
        information.update(sketched_relative_residual=projected,
                           coefficient_norm=float(np.linalg.norm(weights)),
                           coefficient_l1=float(np.linalg.norm(weights, 1)))
        if information.get("whitened_model_residual") is not None:
            information["whitened_model_relative_residual"] = information["whitened_model_residual"]/sn
            information["whitened_direct_relative_gap"] = abs(
                information["whitened_model_relative_residual"]-projected)
        return information, rejected

    try:
        g = common._power(problem, problem["b"], problem["index"], timer)
        begin_cycle(g)
        sn = float(np.linalg.norm(sg))
        if not math.isfinite(sn) or sn <= 0:
            raise FloatingPointError("Invalid initial sketch normalization")
        base_projected = 1.0
        for total_step in range(1, int(maxit)+1):
            local_step = len(columns)+1
            phase = "operator_image_sketch"
            vi = basis[local_step-1]
            columns.append(timer.call("sketch", lambda: common._as_numpy(apply_operator_chain(
                sketch, problem["operator_cores"], vi, problem["index"]+1))))
            matrix = np.column_stack(columns)
            phase = "least_squares"
            info, rejected = solve_current(matrix)
            # The innovation test must use the span of actual independent
            # columns, never a QR completion after numerical rank is lost.
            # In guarded mode detect that state before considering repairs.
            if method == "guarded":
                guard_condition = timer.call("monitor_small", _condition, cache)
                info.update(guard_condition)
                rejected = rejected or guard_condition["auxiliary_rank_deficient"]
            entry = dict(iteration=total_step, cycle=cycle_id, cycle_iteration=local_step,
                         basis_rank=max(vi.ranks), elapsed_seconds=time.perf_counter()-tick,
                         basis_policy=("omp_top_q" if method in {"early_omp", "omp4"}
                                       else "pinv_top_q") if rescue_active else "ell1",
                         whitening_active=white_active, **info)
            history.append(entry)
            if info["sketched_relative_residual"] < best_projected:
                best_projected, best_weights, best_iteration = (
                    info["sketched_relative_residual"], weights.copy(), total_step)
            # Stop before considering any intervention on a converged iterate.
            if info["sketched_relative_residual"] <= tol:
                iteration_status = "sketch_tolerance_met"
                break
            if time.perf_counter()-tick >= max_seconds:
                iteration_status = "time_limit"
                break
            if total_step == maxit:
                break

            inspect = monitor and (local_step % check_every == 0 or rejected)
            restart_reason = None
            if inspect:
                phase = "conditioning_monitor"
                diagnostic = timer.call("monitor_small", _condition, cache)
                entry.update(diagnostic)
                if (method in {"early_select", "early_omp"} and not rescue_active
                        and diagnostic["auxiliary_condition"] >= select_threshold):
                    rescue_active = True
                    events.append(dict(event="preventive_selection_activated", iteration=total_step,
                                       cycle=cycle_id, threshold=select_threshold,
                                       selection="OMP" if method=="early_omp" else "pinv",
                                       budget=fallback_budget, **diagnostic))
                current_history = history[cycle_first_history:]
                progress = (info["sketched_relative_residual"] /
                            current_history[-1-stagnation_window]["sketched_relative_residual"]
                            if len(current_history) > stagnation_window else None)
                entry["stagnation_ratio"] = progress
                deficient = diagnostic["auxiliary_rank_deficient"]
                if allow_white and not white_active and not deficient and diagnostic["auxiliary_condition"] >= white_threshold:
                    white_active, white_activated = True, total_step
                    events.append(dict(event="whitening_activated", iteration=total_step,
                                       cycle=cycle_id, **diagnostic))
                    phase = "whitened_least_squares"
                    info, rejected = solve_current(matrix)
                    entry.update(info, whitening_active=True)
                    if info["sketched_relative_residual"] < best_projected:
                        best_projected, best_weights, best_iteration = (
                            info["sketched_relative_residual"], weights.copy(), total_step)
                    if info["sketched_relative_residual"] <= tol:
                        iteration_status = "sketch_tolerance_met"
                        break
                if deficient:
                    events.append(dict(event="auxiliary_rank_loss", iteration=total_step,
                                       cycle=cycle_id, **diagnostic))
                    if allow_restart:
                        restart_reason = "auxiliary_numerical_rank_loss"
                elif allow_restart:
                    waited = (not allow_white or (white_activated is not None and
                                                  total_step-white_activated >= white_wait))
                    progress_bad = (progress is not None and progress >= stagnation_ratio)
                    if (waited and diagnostic["auxiliary_condition"] >= restart_threshold
                            and (not restart_requires_stagnation or progress_bad)):
                        restart_reason = ("severe_condition_and_stagnation" if restart_requires_stagnation
                                          else "condition_threshold")

            if restart_reason is not None:
                if completed_restarts >= max_restarts:
                    events.append(dict(event="restart_limit", iteration=total_step,
                                       cycle=cycle_id, reason=restart_reason))
                    iteration_status = "restart_limit"
                    break
                phase = "restart_reconstruction"
                restart_attempts += 1
                update_rounder = common._make_rounder("randomized", seed+1000003+(restart_attempts-1)*104729)
                selected_basis = basis[:len(best_weights)]
                tensors = ([] if xbase is None else [xbase])+selected_basis
                coefficients = ([] if xbase is None else [1.0])+[float(y) for y in best_weights]
                record = dict(event="restart_attempt", iteration=total_step, cycle=cycle_id,
                              reason=restart_reason, selected_iteration=best_iteration,
                              selected_sketched_relative_residual=best_projected)
                events.append(record)
                try:
                    candidate = timer.call("restart_round", update_rounder.sum_round,
                                           tensors, coefficients, round_eps)
                except Exception as exc:
                    failed_restart = repr(exc)
                    record.update(success=False, error=failed_restart)
                    iteration_status = "restart_reconstruction_error"
                    error, error_traceback = failed_restart, traceback.format_exc()
                    update_stats.append(dict(update_rounder.stats))
                    break
                update_stats.append(dict(update_rounder.stats))
                # Archive before changing xbase or any cycle-local state.
                archive("restart")
                xbase = candidate
                completed_restarts += 1
                record.update(success=True)
                # Commit the new iterate before computing its residual.  An
                # initialization exception must return this candidate, never
                # add the old cycle correction to it for a second time.
                basis, columns, cache = [], [], None
                weights, best_weights = None, None
                best_projected, best_iteration = math.inf, None
                base_projected = None
                cycle_first_history = len(history)
                cycle_id += 1
                phase = "restart_initialization"
                ax = timer.call("restart_matvec", problem["action"], xbase)
                residual = timer.call("restart_residual_assembly", common.core.ttn_axpy,
                                      problem["b"], ax, -1.0, eps=None)
                g = common._power(problem, residual, problem["index"], timer)
                if restart_canonicalize:
                    # Exact TT gauge compaction: two reduced QR sweeps,
                    # without SVD, tolerance, or truncation.  This removes
                    # redundant block-core dimensions before normalization.
                    record["restart_qr_input_ranks"] = list(g.ranks)
                    g = timer.call("restart_canonical_qr", common.core._ttn_compact_qr, g)
                    record["restart_qr_output_ranks"] = list(g.ranks)
                if method == "rescue" and completed_restarts >= 2 and not rescue_active:
                    rescue_active = True
                    events.append(dict(event="selective_rescue_activated", iteration=total_step,
                                       cycle=cycle_id, budget=int(fallback_budget)))
                # This is a sketched test of a newly initialized cycle, not a
                # physical residual verification. It also permits exact zero.
                cycle_sg = timer.call("restart_sketch", lambda: common._as_numpy(sketch.apply(g)))
                cycle_projected = float(np.linalg.norm(cycle_sg)/sn)
                record["restarted_sketched_relative_residual"] = cycle_projected
                if cycle_projected <= tol:
                    basis, columns, cache, weights, best_weights = [], [], None, None, None
                    base_projected, returned_base_directly = cycle_projected, True
                    iteration_status = "sketch_tolerance_met"
                    break
                begin_cycle(g, cycle_sg)
                continue

            phase = "basis_generation"
            av = timer.call("matvec", problem["action"], vi)
            if rescue_active:
                target = apply_aux(av)
                if method in {"early_omp", "omp4"}:
                    coefficients, chosen, selection_info = timer.call(
                        "selection_small", _omp_select, cache.matrix, target, fallback_budget)
                else:
                    coefficients, selection_info = timer.call("selection_small", cache.solve, target)
                    chosen = np.argsort(-np.abs(coefficients), kind="stable")[:min(fallback_budget, len(basis))]
                w = timer.call("round", local.sum_round,
                               [av]+[basis[int(i)] for i in chosen],
                               [1.0]+[-float(coefficients[i]) for i in chosen], round_eps)
                wn = float(timer.call("norm", common.core.ttn_norm, w))
                avn = float(timer.call("norm", common.core.ttn_norm, av))
                if not math.isfinite(wn):
                    raise FloatingPointError("Nonfinite selective direction norm")
                next_v = (None if wn <= 100*np.finfo(float).eps*max(avn, np.finfo(float).tiny)
                          else w.scaled(1.0/wn))
                entry.update(selection_info, selected_indices=[int(i) for i in chosen],
                             selected_coefficients=[float(coefficients[i]) for i in chosen])
            else:
                next_v, wn = original_solver.next_basis(av, basis, local, round_eps, "pure_rr", timer)
            entry["next_direction_norm"] = wn
            if next_v is None:
                iteration_status = "basis_breakdown"
                break
            accepted_aux = None
            if method == "guarded":
                # Always start with the unmodified ell1 rounded candidate.
                # Its unit physical normalization is a harmless common scale
                # for the innovation test and both candidate repairs.
                original_candidate = next_v
                original_aux = apply_aux(original_candidate)
                def innovation(column):
                    denominator = float(la.norm(column, check_finite=False))
                    if denominator <= 0 or not math.isfinite(denominator):
                        return 0.0
                    perpendicular = column-cache.q @ (cache.q.T @ column)
                    return float(la.norm(perpendicular, check_finite=False)/denominator)
                before = timer.call("guard_small", innovation, original_aux)
                best_innovation, accepted_aux = before, original_aux
                entry.update(guard_innovation_before=before,
                             guard_innovation_after=before, guard_attempts=[],
                             guard_triggered=False, guard_repair_accepted=False)
                if before < guard_innovation:
                    guard_triggers += 1
                    entry["guard_triggered"] = True
                    full_coeff, selection_info = timer.call("guard_small", cache.solve, original_aux)
                    if selection_info["ls_rank_deficient"]:
                        # Condition monitoring above was more optimistic than
                        # the conservative small-LS rank test. Do not use an
                        # artificial Q completion to choose a repaired vector.
                        entry["guard_skipped_reason"] = "auxiliary_LS_rank_loss"
                    else:
                        for requested in guard_budgets:
                            chosen = np.argsort(-np.abs(full_coeff), kind="stable")[:min(int(requested), len(basis))]
                            guard_attempts += 1
                            repaired = timer.call("guard_round", local.sum_round,
                                                  [original_candidate]+[basis[int(i)] for i in chosen],
                                                  [1.0]+[-float(full_coeff[i]) for i in chosen], round_eps)
                            repaired_norm = float(timer.call("norm", common.core.ttn_norm, repaired))
                            attempt = dict(budget=int(requested), selected_indices=[int(i) for i in chosen],
                                           selected_coefficients=[float(full_coeff[i]) for i in chosen],
                                           physical_norm=repaired_norm, innovation=None)
                            entry["guard_attempts"].append(attempt)
                            if not math.isfinite(repaired_norm):
                                raise FloatingPointError("Nonfinite guarded direction norm")
                            if repaired_norm > 100*np.finfo(float).eps:
                                candidate = repaired.scaled(1.0/repaired_norm)
                                candidate_aux = apply_aux(candidate)
                                value = timer.call("guard_small", innovation, candidate_aux)
                                attempt["innovation"] = value
                                if value > best_innovation:
                                    next_v, accepted_aux, best_innovation = candidate, candidate_aux, value
                                    entry["guard_repair_accepted"] = True
                                    entry["guard_selected_budget"] = int(requested)
                                if best_innovation >= guard_innovation:
                                    break
                        if entry["guard_repair_accepted"]:
                            guard_accepts += 1
                        entry["guard_innovation_after"] = best_innovation
                        events.append(dict(event="innovation_guard", iteration=total_step,
                                           cycle=cycle_id, innovation_before=before,
                                           innovation_after=best_innovation,
                                           attempts=len(entry["guard_attempts"]),
                                           accepted=entry["guard_repair_accepted"]))
            if basis_bytes+next_v.storage*8 > max_basis_bytes:
                iteration_status = "basis_storage_limit"
                break
            basis.append(next_v)
            basis_bytes += next_v.storage*8
            peak_active_bytes = max(peak_active_bytes, basis_bytes)
            peak_rank = max(peak_rank, max(next_v.ranks))
            if monitor:
                timer.call("monitor_small", cache.append,
                           apply_aux(next_v) if accepted_aux is None else accepted_aux)
    except Exception as exc:
        iteration_status, error, error_traceback = "iteration_error", repr(exc), traceback.format_exc()
    iteration_seconds = time.perf_counter()-tick
    archive("termination")
    final = common._make_rounder("randomized", seed+1000003+completed_restarts*104729)
    rec_tick = time.perf_counter()
    solution, rec_error, rec_traceback = None, None, None
    solution_source, returned_projected = "current_cycle_candidate", None
    if failed_restart is not None:
        # Do not repeat a failed randomized update with a different seed and
        # silently reinterpret that retry as a successful stability method.
        solution, rec_error = xbase, failed_restart
        solution_source = "last_completed_restart" if xbase is not None else "none"
        returned_projected = base_projected if xbase is not None else None
    elif returned_base_directly:
        solution, returned_projected, solution_source = xbase, base_projected, "restarted_iterate"
    elif weights is not None:
        try:
            used = basis[:len(weights)]
            tensors = ([] if xbase is None else [xbase])+used
            coefficients = ([] if xbase is None else [1.0])+[float(y) for y in weights]
            solution = final.sum_round(tensors, coefficients, round_eps)
            returned_projected = history[-1]["sketched_relative_residual"] if history else None
        except Exception as exc:
            rec_error, rec_traceback = repr(exc), traceback.format_exc()
    elif xbase is not None:
        solution, returned_projected, solution_source = xbase, base_projected, "last_completed_restart"
    reconstruction = dict(final_mode="whole", solution=solution,
                          reconstruction_status="ok" if solution is not None else "error",
                          reconstruction_seconds=time.perf_counter()-rec_tick,
                          reconstruction_error=rec_error, reconstruction_traceback=rec_traceback,
                          final_round_stats=dict(final.stats), solution_source=solution_source,
                          coefficient_sketched_relative_residual=returned_projected)
    summary = dict(method=method, iteration_status=iteration_status, iterations=len(history),
                   sketched_relative_residual=(history[-1]["sketched_relative_residual"] if history else None),
                   iteration_seconds=iteration_seconds, iteration_error=error,
                   iteration_error_phase=phase if error else None, iteration_traceback=error_traceback,
                   timings=dict(timer.times), counts=dict(timer.counts),
                   peak_basis_rank=peak_rank, basis_bytes=basis_bytes,
                   peak_active_basis_bytes=peak_active_bytes,
                   archived_diagnostic_basis_bytes=sum(v.storage*8 for c in cycles for v in c["basis"]),
                   local_round_stats=dict(local.stats), restart_round_stats=update_stats,
                   physical_residual_checks_in_solver=0, basis_style="pure_rr",
                   maxit=maxit, tol=tol, round_eps=round_eps,
                   completed_restarts=completed_restarts, restart_attempts=restart_attempts,
                   whitening_activations=sum(e["event"]=="whitening_activated" for e in events),
                   selective_rescue_activated=rescue_active,
                   guard_triggers=guard_triggers, guard_attempts=guard_attempts,
                   guard_accepted_repairs=guard_accepts,
                   orthogonalization=(method if preventive else "ell1_then_conditional_pinv_top_q" if method=="rescue" else
                                      "ell1_with_innovation_guard" if method=="guarded" else "ell1"),
                   monitor_sketch_applies=timer.counts.get("monitor_sketch", 0),
                   fixed_stopping_normalizer=sn,
                   configuration=dict(check_every=check_every, white_threshold=white_threshold,
                                      restart_threshold=restart_threshold,
                                      stagnation_window=stagnation_window,
                                      stagnation_ratio=stagnation_ratio, white_wait=white_wait,
                                      max_restarts=max_restarts, fallback_budget=fallback_budget,
                                      restart_requires_stagnation=restart_requires_stagnation,
                                      guard_innovation=guard_innovation, guard_budgets=list(guard_budgets),
                                      restart_canonicalize=bool(restart_canonicalize),
                                      select_threshold=select_threshold),
                   diagnostic_note="Auxiliary condition is a proxy; stored basis is not changed by implicit whitening.")
    return dict(summary=summary, history=history, events=events, cycles=cycles,
                reconstructions=[reconstruction])
