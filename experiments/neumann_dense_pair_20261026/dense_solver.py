"""Ordinary full-vector, matrix-free DGMRES for index-one singular systems.

Every basis element and returned iterate is a complete float64 NumPy vector.
No TT arithmetic, sketch, preconditioner, restart, nullspace projection or
reference solution enters the Arnoldi or small least-squares construction.
The a=1 small model is Hbar_(k+1) Hbar_k; a happy invariant-subspace
breakdown uses H_j**2.  Accuracy monitors see actual reconstructed vectors.
"""
from __future__ import annotations

import math
import os
import time

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import numpy as np
import psutil
import scipy.linalg as la
from scipy.linalg.blas import ddot, dnrm2, daxpy, dscal
from threadpoolctl import threadpool_limits


def hessenberg_product(H, k):
    """For index a=1: Hbar_(k+1) Hbar_k, shape (k+2,k)."""
    k = int(k)
    return H[:k+2, :k+1] @ H[:k+1, :k]


def solve(problem, config, hook=None, guard=None, monitor=None):
    """Return (complete vector or None, Arnoldi rows, measured summary).

    ``maxit`` is the correction dimension, requiring up to maxit+1 Arnoldi
    actions. Basis storage grows one vector at a time. ``guard`` receives
    predicted additional bytes, never the already allocated basis storage.
    All reconstructions, monitoring and hooks remain on the running clock.
    """
    with threadpool_limits(limits=1):
        return _solve(problem, config, hook, guard, monitor)


def _solve(problem, config, hook, guard, monitor):
    cfg = dict(config)
    b = problem["b"]
    if not isinstance(b, np.ndarray) or b.ndim != 1 or b.dtype != np.float64:
        raise TypeError("Ordinary DGMRES requires a complete one-dimensional float64 NumPy RHS")
    if int(problem.get("index", 1)) != 1:
        raise ValueError("This implementation specializes DGMRES to index one")
    x0 = problem.get("x0")
    if x0 is not None and dnrm2(np.asarray(x0).reshape(-1)) != 0:
        raise ValueError("This comparison starts from x0=0")
    action = problem["action"]
    n, vector_bytes = b.size, b.nbytes
    maxit = int(cfg.get("maxit", 200))
    tol = float(cfg.get("stop_tol", 1e-9))
    max_seconds = float(cfg.get("max_seconds", 600.))
    reserve = int(cfg.get("memory_reserve_bytes", float(cfg.get("memory_reserve_mib", 512))*1024**2))
    available_at_setup = int(psutil.virtual_memory().available)
    basis_budget = int(cfg.get("max_basis_bytes", max(vector_bytes, available_at_setup-reserve)))
    reorthogonalize = bool(cfg.get("dgks_reorthogonalize", True))
    dgks_eta = float(cfg.get("dgks_eta", math.sqrt(.5)))
    breakdown_relative = float(cfg.get("breakdown_relative_tolerance", 64*np.finfo(float).eps))
    action_work_vectors = float(cfg.get("action_workspace_vectors", 4.))
    native_gap = max(1, int(cfg.get("native_monitor_gap", 10)))
    checkpoints = set(int(k) for k in cfg.get("checkpoints", [1,2,4,8,16,24,32,48,64,96,128,160,200])
                      if 1 <= int(k) <= maxit)
    if maxit < 1 or basis_budget < vector_bytes or reserve < 0:
        raise ValueError("Positive maxit and at least one vector of basis storage are required")
    if not (0 < tol < 1 and math.isfinite(max_seconds) and max_seconds > 0
            and 0 < dgks_eta < 1 and math.isfinite(breakdown_relative)
            and breakdown_relative >= 0 and math.isfinite(action_work_vectors)
            and action_work_vectors >= 1):
        raise ValueError("Invalid tolerance, DGKS criterion, action workspace or time budget")
    begun = time.perf_counter()
    H = np.zeros((maxit+2, maxit+1), dtype=np.float64)
    basis, history = [], []
    latest_weights = None
    latest_k = latest_j = 0
    latest_model = latest_model_kind = None
    candidate = None
    candidate_k = candidate_j = 0
    candidate_model = candidate_model_kind = None
    completed = attempted = A_actions = orth_inner = orth_axpy = 0
    dgks_passes = 0
    peak_basis_vectors = 0
    beta = None
    monitor_seconds = recovery_seconds = action_seconds = small_solve_seconds = 0.
    monitor_calls = recovery_attempts = recovery_successes = 0
    last_monitor_k = -native_gap
    actual_target_met = False
    status, failure, recovery_error = "iteration_limit", None, None
    w = None

    def check(phase, additional_bytes):
        additional_bytes = int(additional_bytes)
        available = int(psutil.virtual_memory().available)
        if additional_bytes > max(0, available-reserve):
            raise MemoryError(f"{phase}: additional {additional_bytes/1024**2:.1f} MiB would violate reserved {reserve/1024**2:.1f} MiB (available {available/1024**2:.1f} MiB)")
        if guard is not None:
            guard(phase, additional_bytes)

    def apply_a(x):
        nonlocal A_actions, action_seconds
        check("dense_A_action", int(action_work_vectors*vector_bytes))
        at = time.perf_counter()
        value = np.asarray(action(x))
        if value.shape != b.shape or value.dtype != np.float64:
            raise TypeError("Matrix-free action must return a matching float64 vector")
        if not value.flags.c_contiguous or not value.flags.writeable or np.may_share_memory(value, x):
            value = np.array(value, dtype=np.float64, order="C", copy=True)
        action_seconds += time.perf_counter()-at
        A_actions += 1
        return value

    def emit(row):
        history.append(row)
        if hook is not None:
            hook(row)

    def recover_checkpoint(reason, final=False, cached_only=False):
        nonlocal candidate, candidate_k, candidate_j, candidate_model, candidate_model_kind
        nonlocal monitor_seconds, monitor_calls, recovery_seconds, recovery_attempts, recovery_successes
        nonlocal last_monitor_k, actual_target_met
        if not cached_only and latest_weights is not None and (candidate is None or candidate_k != latest_k or candidate_j != latest_j):
            at = time.perf_counter()
            recovery_attempts += 1
            try:
                check("dense_checkpoint_vector", vector_bytes)
                value = np.zeros(n, dtype=np.float64)
                for vector, weight in zip(basis[:latest_k], latest_weights):
                    if weight != 0:
                        value = daxpy(vector, value, a=float(weight))
                candidate = value
                candidate_k, candidate_j = latest_k, latest_j
                candidate_model, candidate_model_kind = latest_model, latest_model_kind
                recovery_successes += 1
            finally:
                recovery_seconds += time.perf_counter()-at
        if candidate is None or monitor is None:
            return False
        row = dict(iteration=candidate_j, arnoldi_steps=candidate_j,
            correction_dimension=candidate_k, returned_iteration=candidate_j,
            completed_arnoldi_steps=completed, reason=reason, final=bool(final),
            model_relative_residual=candidate_model, residual_model=candidate_model_kind,
            elapsed_seconds=time.perf_counter()-begun, started_at_perf_counter=begun,
            monitor_seconds_before=monitor_seconds, recovery_seconds_total=recovery_seconds,
            reconstruction_matches_latest_small_solve=(candidate_k==latest_k and candidate_j==latest_j),
            representation="complete float64 NumPy vector")
        at = time.perf_counter()
        try:
            accepted = bool(monitor(candidate, row))
        finally:
            monitor_seconds += time.perf_counter()-at
            monitor_calls += 1
        last_monitor_k, actual_target_met = candidate_k, accepted
        return accepted

    try:
        initial = apply_a(b)
        beta = float(dnrm2(initial))
        if not math.isfinite(beta):
            raise FloatingPointError("Nonfinite transformed RHS norm")
        if beta == 0:
            check("dense_zero_solution", vector_bytes)
            candidate = np.zeros(n, dtype=np.float64)
            status = "zero_transformed_rhs"
        else:
            initial = dscal(1/beta, initial)
            basis.append(initial)
            peak_basis_vectors = 1
            initial = None
            for j in range(1, maxit+2):
                if time.perf_counter()-begun >= max_seconds:
                    status = "time_limit"
                    break
                attempted = j
                if len(basis)*vector_bytes > basis_budget:
                    raise MemoryError("Full-vector Arnoldi basis exceeds configured RAM basis budget")
                w = apply_a(basis[j-1])
                raw_norm = float(dnrm2(w))
                if not math.isfinite(raw_norm):
                    raise FloatingPointError("Nonfinite Arnoldi image norm")
                for i in range(j):
                    coefficient = float(ddot(basis[i], w))
                    H[i, j-1] += coefficient
                    w = daxpy(basis[i], w, a=-coefficient)
                    orth_inner += 1
                    orth_axpy += 1
                first_norm = float(dnrm2(w))
                reorth = reorthogonalize and first_norm < dgks_eta*raw_norm
                if reorth:
                    dgks_passes += 1
                    for i in range(j):
                        coefficient = float(ddot(basis[i], w))
                        H[i, j-1] += coefficient
                        w = daxpy(basis[i], w, a=-coefficient)
                        orth_inner += 1
                        orth_axpy += 1
                next_norm = float(dnrm2(w))
                if not math.isfinite(next_norm):
                    raise FloatingPointError("Nonfinite Arnoldi remainder norm")
                H[j, j-1] = next_norm
                completed = j
                breakdown = next_norm <= breakdown_relative*raw_norm
                if breakdown:
                    k = min(j, maxit)
                    matrix = (H[:j, :j] @ H[:j, :j])[:, :k]
                    model_kind = "invariant_subspace_H_squared"
                elif j == 1:
                    if (len(basis)+1)*vector_bytes > basis_budget:
                        raise MemoryError("Next complete Arnoldi vector would exceed configured RAM basis budget")
                    check("dense_append_basis", vector_bytes)
                    basis.append(dscal(1/next_norm, w))
                    peak_basis_vectors = max(peak_basis_vectors, len(basis))
                    emit(dict(iteration=j, arnoldi_steps=j, correction_dimension=0,
                        candidate_available=False, model_relative_residual=None,
                        next_norm=next_norm, raw_image_norm=raw_norm,
                        first_pass_remainder_norm=first_norm, dgks_second_pass=reorth,
                        active_basis_bytes=(len(basis)-1)*vector_bytes,
                        elapsed_seconds=time.perf_counter()-begun,
                        A_vector_applications=A_actions, orthogonalization_inner_products=orth_inner,
                        orthogonalization="full_MGS_with_DGKS" if reorthogonalize else "full_MGS"))
                    w = None
                    continue
                else:
                    k = j-1
                    matrix = hessenberg_product(H, k)
                    model_kind = "Hessenberg_product"
                rhs = np.zeros(matrix.shape[0], dtype=np.float64)
                rhs[0] = beta
                at = time.perf_counter()
                weights, _, ls_rank, singular_values = la.lstsq(matrix, rhs,
                    lapack_driver="gelsd", check_finite=False)
                relative = float(la.norm(matrix@weights-rhs)/beta)
                small_solve_seconds += time.perf_counter()-at
                if not np.isfinite(weights).all() or not math.isfinite(relative):
                    raise FloatingPointError("Nonfinite Hessenberg-product least-squares result")
                latest_weights = weights.copy()
                latest_k, latest_j = k, j
                latest_model, latest_model_kind = relative, model_kind
                condition = (float(singular_values[0]/singular_values[-1])
                    if len(singular_values) and singular_values[-1] > 0 else None)
                emit(dict(iteration=j, arnoldi_steps=j, correction_dimension=k,
                    candidate_available=True, model_relative_residual=relative,
                    ls_relative_residual=relative, ls_rank=int(ls_rank), condition=condition,
                    next_norm=next_norm, raw_image_norm=raw_norm,
                    first_pass_remainder_norm=first_norm, dgks_second_pass=reorth,
                    arnoldi_breakdown=breakdown, active_basis_bytes=len(basis)*vector_bytes,
                    elapsed_seconds=time.perf_counter()-begun,
                    A_vector_applications=A_actions, orthogonalization_inner_products=orth_inner,
                    residual_model=model_kind,
                    orthogonalization="full_MGS_with_DGKS" if reorthogonalize else "full_MGS"))
                native_due = relative <= tol and k-last_monitor_k >= native_gap
                if k in checkpoints or native_due:
                    if recover_checkpoint("scheduled" if k in checkpoints else "native_model_tolerance"):
                        status = "actual_accuracy_target"
                        break
                if relative <= tol and monitor is None:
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
                if (len(basis)+1)*vector_bytes > basis_budget:
                    raise MemoryError("Next complete Arnoldi vector would exceed configured RAM basis budget")
                check("dense_append_basis", vector_bytes)
                basis.append(dscal(1/next_norm, w))
                peak_basis_vectors = max(peak_basis_vectors, len(basis))
                w = None
    except Exception as error:
        status = "resource_limit" if isinstance(error, (MemoryError, OSError)) else "error"
        failure = f"{type(error).__name__}: {error}"

    w = None
    if latest_weights is not None:
        basis = basis[:latest_k]
        try:
            recover_checkpoint("final_exit", final=True)
        except Exception as error:
            recovery_error = f"{type(error).__name__}: {error}"
            if candidate is not None and monitor is not None:
                try:
                    recover_checkpoint("final_checkpoint_fallback", final=True, cached_only=True)
                except Exception:
                    pass
    elif candidate is not None and monitor is not None:
        try:
            recover_checkpoint("final_zero_rhs", final=True, cached_only=True)
        except Exception as error:
            recovery_error = f"{type(error).__name__}: {error}"
    if actual_target_met:
        status = "actual_accuracy_target"
    elapsed = time.perf_counter()-begun
    summary = dict(status=status, error=failure, recovery_error=recovery_error,
        algorithm_seconds=elapsed, iterations=completed, attempted_iterations=attempted,
        iteration_kind="full-vector Arnoldi action", completed_arnoldi_steps=completed,
        correction_dimension=latest_k, returned_iteration=candidate_j if candidate is not None else 0,
        returned_correction_dimension=candidate_k if candidate is not None else 0,
        maximum_correction_dimension=maxit, maximum_arnoldi_steps=maxit+1,
        returned_solution=candidate is not None,
        returned_checkpoint_fallback=(candidate is not None and (candidate_k!=latest_k or candidate_j!=latest_j)),
        actual_accuracy_target_met=actual_target_met,
        A_vector_applications=A_actions, setup_A_actions=1 if beta is not None else 0,
        arnoldi_A_actions=max(0,A_actions-1), orthogonalization_inner_products=orth_inner,
        orthogonalization_axpy_calls=orth_axpy, dgks_second_passes=dgks_passes,
        dgks_enabled=reorthogonalize, dgks_eta=dgks_eta,
        orthogonalization="full_MGS_with_DGKS" if reorthogonalize else "full_MGS",
        vector_length=n, vector_bytes=vector_bytes, vector_dtype="float64",
        peak_basis_vectors=peak_basis_vectors, peak_basis_bytes=peak_basis_vectors*vector_bytes,
        max_basis_bytes=basis_budget, memory_reserve_bytes=reserve,
        available_bytes_at_setup=available_at_setup,
        allocation_policy="list of complete contiguous vectors; no N-by-maxit preallocation or memmap",
        action_workspace_vectors=action_work_vectors,
        action_seconds=action_seconds, small_solve_seconds=small_solve_seconds,
        monitor_seconds=monitor_seconds, monitor_calls=monitor_calls,
        checkpoint_recovery_seconds=recovery_seconds, checkpoint_recovery_attempts=recovery_attempts,
        checkpoint_recoveries=recovery_successes,
        checkpoints=sorted(checkpoints), native_monitor_gap=native_gap,
        initial_true_beta=beta, latest_model_relative_residual=latest_model,
        latest_residual_model=latest_model_kind,
        stop_tol=tol, actual_monitor_external=monitor is not None,
        representation="complete dense vectors with matrix-free A action",
        matrix_explicitly_assembled=False, TT_used=False, sketching=False,
        preconditioning=False, restarting=False, whitening=False,
        index=1, starting_vector="Ab/||Ab||", initial_guess="zero complete vector",
        small_problem="Hbar_(k+1) Hbar_k y approximately beta*e1; invariant breakdown uses H_j^2",
        solution_update="sequential BLAS daxpy over complete basis vectors",
        reference_used_for_directions=False, nullspace_information_used=False,
        native_model_tolerance_only_triggers_monitor=monitor is not None,
        timing="all setup, matrix-free actions, full MGS/DGKS, small solves, checkpoint reconstruction, hooks and monitors included")
    return candidate, history, summary
