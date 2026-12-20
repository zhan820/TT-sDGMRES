"""Ordinary full-vector, matrix-free DGMRES for arbitrary positive index.

Every basis element and returned iterate is a complete float64 NumPy vector.
No TT arithmetic, sketch, preconditioner, restart, nullspace projection or
reference solution enters the Arnoldi or small least-squares construction.
The small model is Hbar_(k+a)...Hbar_k; an invariant-subspace
breakdown uses H_j**(a+1). Accuracy monitors see actual reconstructed vectors.
An optional disk-backed basis retains the same complete vectors and arithmetic;
all file writes and reads are included in the solve clock.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import tempfile
import time

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import numpy as np
import psutil
import scipy.linalg as la
from scipy.linalg.blas import ddot, dnrm2, daxpy, dscal
from threadpoolctl import threadpool_limits


def hessenberg_product(H, k, index=1):
    """Hbar_(k+a) ... Hbar_k, of shape (k+a+1,k)."""
    k, a = int(k), int(index)
    if k < 1 or a < 1 or H.shape[0] < k+a+1 or H.shape[1] < k+a:
        raise ValueError("Insufficient Hessenberg dimensions for positive k and index")
    result = H[:k+1, :k].copy()
    for offset in range(1, a+1):
        result = H[:k+offset+1, :k+offset] @ result
    return result


class _FullVectorBasis:
    """Contiguous complete vectors, in RAM or sequential private raw files.

    A disk read allocates one vector. Callers consume and release it before
    reading the next vector, so the basis never becomes an N-by-k RAM array.
    No arithmetic, compression or precision change is introduced by storage.
    """
    def __init__(self, mode, directory, vector_length, maximum_vectors,
                 max_disk_bytes=None):
        if mode not in ("ram", "disk"):
            raise ValueError("dense_basis_storage must be 'ram' or 'disk'")
        self.mode, self.n = mode, int(vector_length)
        self.items = []
        self.directory = None
        self.created_paths = []
        self.read_seconds = self.write_seconds = self.cleanup_seconds = 0.
        self.reads = self.writes = 0
        self.peak_vectors = 0
        if mode == "disk":
            if directory is None:
                raise ValueError("Disk basis requires an explicit dense_basis_directory")
            parent = Path(directory).resolve()
            parent.mkdir(parents=True, exist_ok=True)
            required = int(maximum_vectors) * self.n * 8
            if max_disk_bytes is not None and required > int(max_disk_bytes):
                raise MemoryError("Planned complete-vector basis exceeds disk storage budget")
            if required + 256*1024**2 > shutil.disk_usage(parent).free:
                raise MemoryError("Not enough disk space for full-vector Arnoldi basis")
            self.directory = Path(tempfile.mkdtemp(prefix="dgmres_basis_", dir=str(parent))).resolve()

    def __len__(self):
        return len(self.items)

    def append(self, value):
        if value.dtype != np.float64 or value.ndim != 1 or value.size != self.n:
            raise ValueError("Basis requires complete float64 vectors")
        if self.mode == "ram":
            self.items.append(value)
        else:
            at = time.perf_counter()
            path = self.directory / ("v_%06d.f64" % len(self.items))
            with path.open("xb") as stream:
                value.tofile(stream)
            self.created_paths.append(path)
            self.items.append(path)
            self.writes += 1
            self.write_seconds += time.perf_counter()-at
        self.peak_vectors = max(self.peak_vectors, len(self.items))

    def __getitem__(self, i):
        if not isinstance(i, int):
            raise TypeError("Read one complete Arnoldi vector at a time")
        if self.mode == "ram":
            return self.items[i]
        at = time.perf_counter()
        value = np.fromfile(self.items[i], dtype=np.float64)
        if value.size != self.n:
            raise OSError("Incomplete disk-backed Arnoldi vector")
        self.reads += 1
        self.read_seconds += time.perf_counter()-at
        return value

    def truncate(self, k):
        self.items = self.items[:int(k)]

    def close(self, retain=False):
        at = time.perf_counter()
        if self.mode == "disk" and not retain:
            for path in self.created_paths:
                # Only exact files created in this private directory are removed.
                if path.parent.resolve() != self.directory:
                    raise RuntimeError("Unexpected disk basis path")
                path.unlink(missing_ok=True)
            self.directory.rmdir()
        self.items.clear()
        self.cleanup_seconds = time.perf_counter()-at


def solve(problem, config, hook=None, guard=None, monitor=None):
    """Return (complete vector or None, Arnoldi rows, measured summary).

    ``maxit`` is the correction dimension, requiring up to maxit+a Arnoldi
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
    a = int(problem.get("index", cfg.get("index", 1)))
    if a < 1 or a != problem.get("index", cfg.get("index", 1)):
        raise ValueError("DGMRES requires a positive integer index")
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
    basis_mode = str(cfg.get("dense_basis_storage", "ram"))
    if maxit < 1 or (basis_mode == "ram" and basis_budget < vector_bytes) or reserve < 0:
        raise ValueError("Positive maxit and at least one vector of basis storage are required")
    if not (0 < tol < 1 and math.isfinite(max_seconds) and max_seconds > 0
            and 0 < dgks_eta < 1 and math.isfinite(breakdown_relative)
            and breakdown_relative >= 0 and math.isfinite(action_work_vectors)
            and action_work_vectors >= 1):
        raise ValueError("Invalid tolerance, DGKS criterion, action workspace or time budget")
    begun = time.perf_counter()
    H = np.zeros((maxit+a+1, maxit+a), dtype=np.float64)
    basis = _FullVectorBasis(basis_mode, cfg.get("dense_basis_directory"), n,
        maxit+a+1, cfg.get("max_disk_basis_bytes"))
    history = []
    latest_weights = None
    latest_k = latest_j = 0
    latest_model = latest_model_kind = None
    candidate = None
    candidate_k = candidate_j = 0
    candidate_model = candidate_model_kind = None
    completed = attempted = A_actions = setup_A_actions = orth_inner = orth_axpy = 0
    dgks_passes = 0
    peak_basis_vectors = 0
    beta = None
    monitor_seconds = recovery_seconds = action_seconds = small_solve_seconds = 0.
    monitor_calls = recovery_attempts = recovery_successes = 0
    last_monitor_k = -native_gap
    actual_target_met = False
    status, failure, recovery_error = "iteration_limit", None, None
    w = direction = initial = None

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
                for i, weight in enumerate(latest_weights):
                    if weight != 0:
                        if basis_mode == "disk":
                            check("dense_disk_basis_read", vector_bytes)
                        vector = basis[i]
                        value = daxpy(vector, value, a=float(weight))
                        vector = None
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
        initial = b
        for _ in range(a):
            initial = apply_a(initial)
            setup_A_actions += 1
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
            for j in range(1, maxit+a+1):
                if time.perf_counter()-begun >= max_seconds:
                    status = "time_limit"
                    break
                attempted = j
                if basis_mode == "ram" and len(basis)*vector_bytes > basis_budget:
                    raise MemoryError("Full-vector Arnoldi basis exceeds configured RAM basis budget")
                if basis_mode == "disk":
                    check("dense_disk_basis_read", vector_bytes)
                direction = basis[j-1]
                w = apply_a(direction)
                direction = None
                raw_norm = float(dnrm2(w))
                if not math.isfinite(raw_norm):
                    raise FloatingPointError("Nonfinite Arnoldi image norm")
                for i in range(j):
                    if basis_mode == "disk":
                        check("dense_disk_basis_read", vector_bytes)
                    direction = basis[i]
                    coefficient = float(ddot(direction, w))
                    H[i, j-1] += coefficient
                    w = daxpy(direction, w, a=-coefficient)
                    direction = None
                    orth_inner += 1
                    orth_axpy += 1
                first_norm = float(dnrm2(w))
                reorth = reorthogonalize and first_norm < dgks_eta*raw_norm
                if reorth:
                    dgks_passes += 1
                    for i in range(j):
                        if basis_mode == "disk":
                            check("dense_disk_basis_read", vector_bytes)
                        direction = basis[i]
                        coefficient = float(ddot(direction, w))
                        H[i, j-1] += coefficient
                        w = daxpy(direction, w, a=-coefficient)
                        direction = None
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
                    matrix = np.linalg.matrix_power(H[:j, :j], a+1)[:, :k]
                    model_kind = "invariant_subspace_H_power"
                elif j <= a:
                    if basis_mode == "ram" and (len(basis)+1)*vector_bytes > basis_budget:
                        raise MemoryError("Next complete Arnoldi vector would exceed configured RAM basis budget")
                    check("dense_append_basis", vector_bytes)
                    basis.append(dscal(1/next_norm, w))
                    peak_basis_vectors = max(peak_basis_vectors, len(basis))
                    emit(dict(iteration=j, arnoldi_steps=j, correction_dimension=0,
                        candidate_available=False, model_relative_residual=None,
                        next_norm=next_norm, raw_image_norm=raw_norm,
                        first_pass_remainder_norm=first_norm, dgks_second_pass=reorth,
                        active_basis_bytes=(1 if basis_mode == "disk" else len(basis)-1)*vector_bytes,
                        active_basis_storage_bytes=(len(basis)-1)*vector_bytes,
                        elapsed_seconds=time.perf_counter()-begun,
                        A_vector_applications=A_actions, orthogonalization_inner_products=orth_inner,
                        orthogonalization="full_MGS_with_DGKS" if reorthogonalize else "full_MGS"))
                    w = None
                    continue
                else:
                    k = j-a
                    matrix = hessenberg_product(H, k, a)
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
                    arnoldi_breakdown=breakdown,
                    active_basis_bytes=(1 if basis_mode == "disk" else len(basis))*vector_bytes,
                    active_basis_storage_bytes=len(basis)*vector_bytes,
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
                if basis_mode == "ram" and (len(basis)+1)*vector_bytes > basis_budget:
                    raise MemoryError("Next complete Arnoldi vector would exceed configured RAM basis budget")
                check("dense_append_basis", vector_bytes)
                basis.append(dscal(1/next_norm, w))
                peak_basis_vectors = max(peak_basis_vectors, len(basis))
                w = None
    except Exception as error:
        status = "resource_limit" if isinstance(error, (MemoryError, OSError)) else "error"
        failure = f"{type(error).__name__}: {error}"

    w = direction = initial = None
    if latest_weights is not None:
        basis.truncate(latest_k)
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
    basis_path = str(basis.directory) if basis.directory is not None else None
    basis.close(retain=bool(cfg.get("retain_dense_basis_files", False)))
    elapsed = time.perf_counter()-begun
    summary = dict(status=status, error=failure, recovery_error=recovery_error,
        algorithm_seconds=elapsed, iterations=completed, attempted_iterations=attempted,
        iteration_kind="full-vector Arnoldi action", completed_arnoldi_steps=completed,
        correction_dimension=latest_k, returned_iteration=candidate_j if candidate is not None else 0,
        returned_correction_dimension=candidate_k if candidate is not None else 0,
        maximum_correction_dimension=maxit, maximum_arnoldi_steps=maxit+a,
        returned_solution=candidate is not None,
        returned_checkpoint_fallback=(candidate is not None and (candidate_k!=latest_k or candidate_j!=latest_j)),
        actual_accuracy_target_met=actual_target_met,
        A_vector_applications=A_actions, setup_A_actions=setup_A_actions,
        arnoldi_A_actions=max(0,A_actions-setup_A_actions), orthogonalization_inner_products=orth_inner,
        orthogonalization_axpy_calls=orth_axpy, dgks_second_passes=dgks_passes,
        dgks_enabled=reorthogonalize, dgks_eta=dgks_eta,
        orthogonalization="full_MGS_with_DGKS" if reorthogonalize else "full_MGS",
        vector_length=n, vector_bytes=vector_bytes, vector_dtype="float64",
        peak_basis_vectors=peak_basis_vectors,
        peak_basis_bytes=(1 if basis_mode == "disk" else peak_basis_vectors)*vector_bytes,
        peak_logical_basis_bytes=peak_basis_vectors*vector_bytes,
        max_basis_bytes=basis_budget, memory_reserve_bytes=reserve,
        available_bytes_at_setup=available_at_setup,
        allocation_policy=("list of complete contiguous RAM vectors" if basis_mode == "ram" else
            "complete float64 vectors in sequential raw files; one-vector reads; no compression"),
        dense_basis_storage=basis_mode, disk_basis_directory=basis_path,
        disk_basis_retained=bool(cfg.get("retain_dense_basis_files", False)) if basis_mode == "disk" else False,
        disk_basis_reads=basis.reads, disk_basis_writes=basis.writes,
        disk_basis_read_seconds=basis.read_seconds, disk_basis_write_seconds=basis.write_seconds,
        disk_basis_cleanup_seconds=basis.cleanup_seconds,
        peak_disk_basis_bytes=peak_basis_vectors*vector_bytes if basis_mode == "disk" else 0,
        peak_resident_basis_bytes=vector_bytes if basis_mode == "disk" else peak_basis_vectors*vector_bytes,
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
        index=a, starting_vector="A^a b/||A^a b||", initial_guess="zero complete vector",
        small_problem="Hbar_(k+a)...Hbar_k y approximately beta*e1; invariant breakdown uses H_j^(a+1)",
        solution_update="sequential BLAS daxpy over complete basis vectors",
        reference_used_for_directions=False, nullspace_information_used=False,
        native_model_tolerance_only_triggers_monitor=monitor is not None,
        timing="all setup, matrix-free actions, full MGS/DGKS, small solves, checkpoint reconstruction, hooks, monitors and disk basis I/O included")
    return candidate, history, summary
