"""Full-orthogonal TT-DGMRES using the Arnoldi Hessenberg-product model.

For index a>=1, k correction directions require j=k+a Arnoldi columns.
The small matrix is Hbar_(k+a) ... Hbar_k, representing A**(a+1).  An invariant-subspace
breakdown instead uses the square projected H**(a+1) and can yield a valid
one-direction solution already on the first Arnoldi step.

All arithmetic uses the same pinned float64 TT operations as the randomized
solver.  Matrix images and each MGS subtraction use ordinary TT-round.
The final update sums basis directions sequentially with ordinary TT-round;
there is no STTA, sketch, physical-residual acceptance test or growing
operator-image basis.  A failure retains the latest completed small solve.
"""
from __future__ import annotations

import gc
import math
import time

from experiments.neumann_papertruncation_20261024.shared import core, torch, np, add_tt
import scipy.linalg as la


def _bytes(x):
    return sum(g.numel()*g.element_size() for g in x.cores)


def _rank(x):
    return max(x.ranks, default=1)


def _sum_bytes(x, y):
    return 8*sum((1 if k == 0 else x.cores[k].shape[0]+y.cores[k].shape[0])*n*
                 (1 if k == x.d-1 else x.cores[k].shape[2]+y.cores[k].shape[2])
                 for k, n in enumerate(x.shape))


def hessenberg_product(H, correction_dimension, index=1):
    """Return Hbar_(k+a) ... Hbar_k of shape (k+a+1,k)."""
    k, a = int(correction_dimension), int(index)
    if k < 1 or a < 1:
        raise ValueError("Positive correction dimension and index are required")
    if H.shape[0] < k+a+1 or H.shape[1] < k+a:
        raise ValueError("Not enough Arnoldi columns for the requested power")
    result = H[:k+1, :k].copy()
    for offset in range(1, a+1):
        result = H[:k+offset+1, :k+offset] @ result
    return result


def solve(problem, config, hook=None, guard=None, monitor=None):
    """Return (candidate or None, Arnoldi history, measured summary).

    maxit is the maximum correction dimension, so at most maxit+a Arnoldi
    actions occur.  ``iterations`` counts completed Arnoldi actions, with
    correction dimension reported separately. All final reconstruction and
    hook costs are charged. Requested checkpoints reconstruct real candidates
    for the external accuracy monitor, with all observation costs included.
    """
    cfg = dict(config)
    maxit = int(cfg.get("maxit", cfg.get("max_iterations", 200)))
    eps = float(cfg.get("round_eps", 1e-10))
    update_eps = float(cfg.get("update_round_eps", eps))
    cap = min(1000, int(cfg.get("rank_cap", cfg.get("basis_cap", 30))))
    tol = float(cfg.get("stop_tol", 1e-9))
    max_seconds = float(cfg.get("max_seconds", 1800.))
    workspace = int(float(cfg.get("workspace_mib", 1536))*1024**2)
    basis_budget = int(cfg.get("max_basis_bytes", workspace))
    breakdown_relative = float(cfg.get("breakdown_relative_tolerance", 64*np.finfo(float).eps))
    checkpoints = set(int(k) for k in cfg.get("checkpoints", [1,2,4,8,16,24,32,48,64,96,128,160,200])
                      if 1 <= int(k) <= maxit)
    native_monitor_gap = max(1, int(cfg.get("native_monitor_gap", 10)))
    if min(maxit, cap, workspace, basis_budget) < 1:
        raise ValueError("Positive iteration, rank and workspace bounds required")
    if not (0 <= eps < 1 and 0 <= update_eps < 1 and 0 < tol < 1
            and math.isfinite(max_seconds) and max_seconds > 0
            and math.isfinite(breakdown_relative) and breakdown_relative >= 0):
        raise ValueError("Invalid truncation, stopping or breakdown tolerance")
    index = int(problem.get("index", cfg.get("index", 1)))
    if index < 1 or index != problem.get("index", cfg.get("index", 1)):
        raise ValueError("A positive integer Drazin index is required")
    b, action = problem["b"], problem["action"]
    operator = problem.get("operator_cores")
    if problem.get("x0") is not None and core.norm_tt(problem["x0"]) != 0:
        raise ValueError("This benchmark starts from x0=0")
    begun = time.perf_counter()
    H = np.zeros((maxit+index+1, maxit+index), dtype=np.float64)
    basis, history = [], []
    latest_weights = latest_matrix = None
    latest_k = latest_j = 0
    candidate = raw = w = g = initial = None
    setup_actions = 0
    attempted = completed = A_actions = orth_inner = rounds = image_rounds = final_rounds = 0
    peak_rank = peak_basis_bytes = 1
    beta_true = beta_model = None
    initial_rank = initial_raw_rank = None
    latest_model = None
    latest_model_kind = None
    action_seconds = rounding_seconds = small_solve_seconds = reconstruction_seconds = 0.
    status, failure, recovery_error = "iteration_limit", None, None
    monitor_seconds = checkpoint_recovery_seconds = 0.
    monitor_calls = checkpoint_recoveries = checkpoint_recovery_attempts = 0
    candidate_k = candidate_j = 0
    last_monitor_k = -native_monitor_gap
    actual_target_met = False
    candidate_model = candidate_model_kind = None

    def check(phase, amount):
        if guard is not None:
            guard(phase, int(amount))
        elif amount > workspace:
            raise MemoryError(f"{phase}: predicted additional workspace exceeds configured budget")

    def apply_a(vector):
        nonlocal A_actions, action_seconds
        amount = 8*_bytes(vector) if operator is None else 3*_bytes(vector)+8*sum(
            a.shape[0]*v.shape[0]*n*a.shape[3]*v.shape[2]
            for a, v, n in zip(operator, vector.cores, vector.shape))
        check("baseline_A_action", amount)
        at = time.perf_counter()
        answer = action(vector)
        action_seconds += time.perf_counter()-at
        A_actions += 1
        return answer

    def round_vector(vector, phase):
        nonlocal rounds, rounding_seconds, peak_rank
        check(phase, 5*_bytes(vector))
        at = time.perf_counter()
        answer = core.round_tt(vector, eps, cap)
        rounding_seconds += time.perf_counter()-at
        rounds += 1
        peak_rank = max(peak_rank, _rank(answer))
        return answer

    def subtract_round(vector, direction, coefficient):
        nonlocal rounds, rounding_seconds, peak_rank
        check("baseline_full_MGS_round", 5*_sum_bytes(vector, direction))
        at = time.perf_counter()
        answer = core.round_tt(add_tt(vector, core.scale_left(direction, -coefficient)), eps, cap)
        rounding_seconds += time.perf_counter()-at
        rounds += 1
        peak_rank = max(peak_rank, _rank(answer))
        return answer

    def emit(row):
        history.append(row)
        if hook is not None:
            hook(row)

    def recover_checkpoint(reason, final=False, cached_only=False):
        """Restore the same sequential TT update as an independently capped run.

        This touches no Arnoldi vector, Hessenberg coefficient or random
        state. Every recovery and monitor cost remains on the running clock.
        """
        nonlocal candidate, candidate_k, candidate_j, final_rounds
        nonlocal checkpoint_recovery_seconds, checkpoint_recoveries
        nonlocal checkpoint_recovery_attempts
        nonlocal monitor_calls, monitor_seconds, last_monitor_k, actual_target_met
        nonlocal candidate_model, candidate_model_kind
        if not cached_only and latest_weights is not None and (candidate is None or candidate_k != latest_k or candidate_j != latest_j):
            at = time.perf_counter()
            checkpoint_recovery_attempts += 1
            try:
                value = core.zero_tt(b.shape)
                for vector, weight in zip(basis[:latest_k], latest_weights):
                    if float(weight) == 0:
                        continue
                    check("baseline_final_update_round", 5*_sum_bytes(value, vector))
                    value = core.round_tt(add_tt(value, core.scale_left(vector, float(weight))),
                                          update_eps, cap)
                    final_rounds += 1
                candidate = value
                candidate_k, candidate_j = latest_k, latest_j
                candidate_model, candidate_model_kind = latest_model, latest_model_kind
                checkpoint_recoveries += 1
            finally:
                checkpoint_recovery_seconds += time.perf_counter()-at
        if candidate is None:
            return False
        if monitor is None:
            return False
        row = dict(iteration=candidate_j, arnoldi_steps=candidate_j,
            correction_dimension=candidate_k, returned_iteration=candidate_j,
            reason=reason, final=bool(final), model_relative_residual=candidate_model,
            residual_model=candidate_model_kind,
            elapsed_seconds=time.perf_counter()-begun,
            started_at_perf_counter=begun,
            monitor_seconds_before=monitor_seconds,
            recovery_seconds_total=checkpoint_recovery_seconds,
            completed_arnoldi_steps=completed,
            reconstruction_matches_latest_small_solve=(candidate_k==latest_k and candidate_j==latest_j))
        at = time.perf_counter()
        try:
            accepted = bool(monitor(candidate, row))
        finally:
            monitor_seconds += time.perf_counter()-at
            monitor_calls += 1
        last_monitor_k = candidate_k
        actual_target_met = accepted
        return accepted

    try:
        g = b
        for _ in range(index):
            g = apply_a(g)
            setup_actions += 1
        check("baseline_initial_norm", 4*_bytes(g))
        beta_true = core.norm_tt(g)
        if not math.isfinite(beta_true):
            raise FloatingPointError("Nonfinite initial transformed RHS")
        if beta_true == 0:
            candidate = core.zero_tt(b.shape)
            status = "zero_transformed_rhs"
        else:
            initial_raw_rank = _rank(g)
            initial = round_vector(g, "baseline_initial_round")
            beta_model = core.norm_tt(initial)
            if not math.isfinite(beta_model) or beta_model <= 0:
                raise FloatingPointError("Rounded initial direction is zero or nonfinite")
            direction = core.scale_right(initial, 1/beta_model)
            initial_rank = _rank(direction)
            basis.append(direction)
            peak_rank = initial_rank
            peak_basis_bytes = _bytes(direction)
            g = initial = direction = None
            for j in range(1, maxit+index+1):
                if time.perf_counter()-begun >= max_seconds:
                    status = "time_limit"
                    break
                attempted = j
                active_bytes = sum(_bytes(v) for v in basis)
                peak_basis_bytes = max(peak_basis_bytes, active_bytes)
                if active_bytes > basis_budget:
                    raise MemoryError("Persistent full Arnoldi TT basis exceeds configured basis budget")
                raw = apply_a(basis[j-1])
                check("baseline_image_norm", 4*_bytes(raw))
                raw_norm = core.norm_tt(raw)
                w = round_vector(raw, "baseline_image_round")
                image_rounds += 1
                raw = None
                for i in range(j):
                    coefficient = core.inner_tt(basis[i], w)
                    orth_inner += 1
                    if not math.isfinite(coefficient):
                        raise FloatingPointError("Nonfinite Arnoldi coefficient")
                    H[i, j-1] = coefficient
                    w = subtract_round(w, basis[i], coefficient)
                check("baseline_next_norm", 4*_bytes(w))
                next_norm = core.norm_tt(w)
                if not (math.isfinite(next_norm) and math.isfinite(raw_norm)):
                    raise FloatingPointError("Nonfinite Arnoldi image or orthogonal remainder")
                H[j, j-1] = next_norm
                completed = j
                breakdown = next_norm <= breakdown_relative*raw_norm
                if breakdown:
                    k = min(j, maxit)
                    projected = H[:j, :j]
                    matrix = np.linalg.matrix_power(projected, index+1)[:, :k]
                    model_kind = "invariant_subspace_H_power"
                elif j <= index:
                    next_v = core.scale_right(w, 1/next_norm)
                    if active_bytes+_bytes(next_v) > basis_budget:
                        raise MemoryError("Persistent full Arnoldi TT basis would exceed configured basis budget")
                    check("baseline_append_basis", _bytes(next_v))
                    basis.append(next_v)
                    peak_basis_bytes = max(peak_basis_bytes, active_bytes+_bytes(next_v))
                    emit(dict(iteration=j, arnoldi_steps=j, correction_dimension=0,
                        candidate_available=False, model_relative_residual=None,
                        basis_rank=_rank(basis[j-1]), active_basis_bytes=active_bytes,
                        next_norm=next_norm, orthogonalization="full_MGS",
                        elapsed_seconds=time.perf_counter()-begun,
                        A_vector_applications=A_actions,
                        orthogonalization_inner_products=orth_inner, round_calls=rounds,
                        residual_model="warmup_without_correction"))
                    w = next_v = None
                    continue
                else:
                    k = j-index
                    matrix = hessenberg_product(H, k, index)
                    model_kind = "Hessenberg_product"
                if not np.isfinite(matrix).all():
                    raise FloatingPointError("Nonfinite Hessenberg product")
                rhs = np.zeros(matrix.shape[0], dtype=np.float64)
                rhs[0] = beta_model
                at = time.perf_counter()
                weights, _, ls_rank, singular_values = la.lstsq(matrix, rhs,
                    lapack_driver="gelsd", check_finite=False)
                relative = float(la.norm(matrix@weights-rhs)/beta_true)
                small_solve_seconds += time.perf_counter()-at
                if not np.isfinite(weights).all() or not math.isfinite(relative):
                    raise FloatingPointError("Nonfinite Hessenberg-product least-squares result")
                condition = (float(singular_values[0]/singular_values[-1])
                    if len(singular_values) and singular_values[-1] > 0 else None)
                # Commit only a completed LS solve. Future failures rebuild
                # exactly this correction dimension, not a partial H column.
                latest_weights, latest_matrix = weights.copy(), matrix.copy()
                latest_k, latest_j = k, j
                latest_model, latest_model_kind = relative, model_kind
                converged = relative <= tol
                row = dict(iteration=j, arnoldi_steps=j, correction_dimension=k,
                    candidate_available=True, model_relative_residual=relative,
                    ls_relative_residual=relative, ls_rank=int(ls_rank), condition=condition,
                    basis_rank=_rank(basis[j-1]), active_basis_bytes=active_bytes,
                    next_norm=next_norm, arnoldi_breakdown=breakdown,
                    orthogonalization="full_MGS", residual_model=model_kind,
                    elapsed_seconds=time.perf_counter()-begun,
                    A_vector_applications=A_actions,
                    orthogonalization_inner_products=orth_inner, round_calls=rounds)
                emit(row)
                native_check_due = converged and k-last_monitor_k >= native_monitor_gap
                if k in checkpoints or native_check_due:
                    if recover_checkpoint("scheduled" if k in checkpoints else "native_model_tolerance"):
                        status = "actual_accuracy_target"
                        break
                if converged and monitor is None:
                    status = "native_model_tolerance_unverified"
                    break
                if breakdown:
                    status = "arnoldi_breakdown"
                    break
                if k == maxit:
                    break
                if time.perf_counter()-begun >= max_seconds:
                    status = "time_limit"
                    break
                next_v = core.scale_right(w, 1/next_norm)
                if active_bytes+_bytes(next_v) > basis_budget:
                    raise MemoryError("Persistent full Arnoldi TT basis would exceed configured basis budget")
                check("baseline_append_basis", _bytes(next_v))
                basis.append(next_v)
                peak_basis_bytes = max(peak_basis_bytes, active_bytes+_bytes(next_v))
                w = next_v = None
    except Exception as error:
        status = "resource_limit" if isinstance(error, (MemoryError, OSError)) else "error"
        failure = f"{type(error).__name__}: {error}"

    raw = w = g = initial = None
    if latest_weights is not None:
        # Last/next Arnoldi directions are not required in the update.
        basis = basis[:latest_k]
        gc.collect()
        at = time.perf_counter()
        try:
            recover_checkpoint("final_exit", final=True)
        except Exception as error:
            recovery_error = f"{type(error).__name__}: {error}"
            # A previously observed complete candidate is still a valid
            # return. Never present a partially summed update as a solution.
            if candidate is not None and monitor is not None:
                try:
                    recover_checkpoint("final_checkpoint_fallback", final=True, cached_only=True)
                except Exception:
                    pass
        reconstruction_seconds = time.perf_counter()-at
    elif candidate is not None and monitor is not None:
        try:
            recover_checkpoint("final_zero_rhs", final=True)
        except Exception as error:
            recovery_error = f"{type(error).__name__}: {error}"
    if actual_target_met:
        status = "actual_accuracy_target"
    elapsed = time.perf_counter()-begun
    summary = dict(status=status, error=failure, recovery_error=recovery_error,
        algorithm_seconds=elapsed, iterations=completed, attempted_iterations=attempted,
        iteration_kind="Arnoldi action", completed_arnoldi_steps=completed,
        returned_iteration=candidate_j if candidate is not None else 0,
        correction_dimension=latest_k,
        returned_correction_dimension=candidate_k if candidate is not None else 0,
        returned_solution=candidate is not None,
        maximum_correction_dimension=maxit, maximum_arnoldi_steps=maxit+index,
        A_vector_applications=A_actions, setup_A_actions=setup_actions,
        arnoldi_A_actions=max(0,A_actions-setup_actions), orthogonalization_inner_products=orth_inner,
        basis_round_calls=rounds, image_round_calls=image_rounds,
        final_update_round_calls=final_rounds,
        round_calls=rounds+final_rounds, action_seconds=action_seconds,
        basis_round_seconds=rounding_seconds, small_solve_seconds=small_solve_seconds,
        final_recovery_seconds=reconstruction_seconds,
        checkpoint_recovery_seconds=checkpoint_recovery_seconds,
        checkpoint_recoveries=checkpoint_recoveries, monitor_seconds=monitor_seconds,
        checkpoint_recovery_attempts=checkpoint_recovery_attempts,
        monitor_calls=monitor_calls, actual_accuracy_target_met=actual_target_met,
        checkpoints=sorted(checkpoints), native_monitor_gap=native_monitor_gap,
        returned_checkpoint_fallback=(candidate is not None and (candidate_k!=latest_k or candidate_j!=latest_j)),
        peak_basis_rank=peak_rank, peak_basis_bytes=peak_basis_bytes,
        retained_basis_directions=len(basis), final_rank=_rank(candidate) if candidate is not None else None,
        basis_cap=cap, rank_cap=cap, round_eps=eps, update_round_eps=update_eps,
        stop_tol=tol, initial_true_beta=beta_true, initial_model_beta=beta_model,
        initial_raw_rank=initial_raw_rank, initial_basis_rank=initial_rank,
        initial_rhs_model="ordinary_TT_rounded_A_power_a_b",
        latest_model_relative_residual=latest_model, latest_residual_model=latest_model_kind,
        orthogonalization="full_MGS", basis_operator="A", transformed_index=index,
        small_problem="Hbar_(k+a) ... Hbar_k y approximately beta_model*e1; invariant breakdown uses H_j^(a+1)",
        least_squares="scipy.linalg.lstsq gelsd on small Hessenberg product",
        final_recovery="sequential weighted TT basis additions, each ordinary TT-round",
        physical_residual_stopping=monitor is not None, reference_used=False,
        accuracy_monitor_external=True, native_model_tolerance_only_triggers_monitor=monitor is not None,
        reference_used_for_direction_construction=False,
        external_monitor_reference_policy="external monitor uses transformed backward error; manufactured reference is not used",
        preconditioning=False, restarting=False, whitening=False, sketching=False,
        operator_power_cache=False, STTA_used=False, dense_global_objects=False,
        persistent_basis_budget_bytes=basis_budget,
        timing="setup, full MGS, small solves, logging, every checkpoint reconstruction and accuracy monitor included")
    return candidate, history, summary
