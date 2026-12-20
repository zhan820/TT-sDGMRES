"""Arbitrary-positive-index TT-sDGMRES with source TT-round and disk-backed STTA recovery.

The basis uses A, while the small problem uses S A**(a+1) V and S A**a b.  The
outer map is the existing Orthogonal TTStack; this is not ordinary sGMRES
applied to A**(a+1).  Only the latest basis vector is retained.  Fixed two-sided
STTA samples are stored on disk and combined in the original source order.

No reference solution is used in direction or coefficient construction. A
caller-provided actual-accuracy monitor can stop at real TT checkpoints; all
reconstruction and monitor costs are charged. No projection, restarting,
whitening, preconditioner, adaptive truncation, or operator-power cache is
used. Source arithmetic comes from the pinned Figure 5 Python translation.
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import shutil
import time
import uuid

from experiments.neumann_papertruncation_20261024.shared import core, STTA, Sample, add_tt, torch, np, ROOT

from experiments.sketch_scaling_20261018.bounded_sketches import make_bounded_sketch
from experiments.neumann_papertruncation_20261024 import sparse_fused as fused_sketch


DEPENDENCY_FILES = [
    "experiments/jordan_index2_comparison_20261027/sketched_solver.py",
    "experiments/neumann_papertruncation_20261024/shared.py",
    "experiments/paper_figure5_python_sourceport_20261024/source_tt.py",
    "experiments/paper_figure5_python_sourceport_20261024/source_algorithms.py",
    "experiments/sketch_scaling_20261018/bounded_sketches.py",
    "experiments/sketch_comparison_20261018/sketches.py",
    "experiments/ttstack_paper_sync_20261018/fused_sketch.py",
    "experiments/neumann_papertruncation_20261024/sparse_fused.py",
]


def _safe(value):
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _write_json(path, value):
    path.write_text(json.dumps(_safe(value), indent=2, ensure_ascii=False,
                               allow_nan=False), encoding="utf-8")


def _bytes(x):
    return sum(g.numel()*g.element_size() for g in x.cores)


def _sample_bytes(sample):
    return sum(g.numel()*g.element_size() for g in sample.psi+sample.omega)


def _rank(x):
    return max(x.ranks, default=1)


class DiskSamples:
    """Own an empty directory; delete only files created by this instance.

    An existing nonempty directory is never adopted.  Sample removal checks
    the resolved parent and the ownership token, and uses individual unlink.
    """
    def __init__(self, directory, shape, y_ranks, z_ranks):
        self.directory = Path(directory).resolve()
        if self.directory.exists():
            if not self.directory.is_dir() or any(self.directory.iterdir()):
                raise FileExistsError("STTA cache directory must be new or empty")
        else:
            self.directory.mkdir(parents=True)
        self.token = uuid.uuid4().hex
        self.marker = self.directory/"ownership.json"
        self.shape, self.y_ranks, self.z_ranks = tuple(shape), tuple(y_ranks), tuple(z_ranks)
        self.files, self.temporary = [], []
        self.bytes_written = self.bytes_read = 0
        self.sample_seconds = self.read_seconds = 0.0
        self.sample_nbytes = 0
        _write_json(self.marker, dict(token=self.token, purpose="owned TT-sDGMRES STTA samples",
            shape=shape, y_ranks=y_ranks, z_ranks=z_ranks))

    def _check_owned(self, path):
        if path.resolve().parent != self.directory:
            raise RuntimeError("Refusing cache operation outside owned directory")
        if json.loads(self.marker.read_text(encoding="utf-8"))["token"] != self.token:
            raise RuntimeError("STTA cache ownership changed")

    def capture(self, sample):
        started = time.perf_counter()
        size = _sample_bytes(sample)
        if shutil.disk_usage(self.directory).free < size+2*1024**2:
            raise OSError("Insufficient disk space for the next STTA sample")
        path = self.directory/f"sample_{len(self.files)+1:05d}.pt"
        temporary = path.with_suffix(".pt.partial")
        self._check_owned(path)
        self.temporary.append(temporary)
        torch.save(dict(psi=sample.psi, omega=sample.omega), temporary)
        temporary.replace(path)
        self.temporary.remove(temporary)
        self.files.append(path)
        self.sample_nbytes = max(self.sample_nbytes, size)
        self.bytes_written += path.stat().st_size
        self.sample_seconds += time.perf_counter()-started

    def weighted(self, weights, guard=None):
        """Same multiply/add association as STTA_sum_recovery.m:9--28."""
        if len(weights) > len(self.files) or not len(weights):
            raise ValueError("Completed samples required for all LS coefficients")
        if guard:
            guard("stta_weighted_recovery", 3*self.sample_nbytes)
        total = None
        for weight, path in zip(weights, self.files):
            self._check_owned(path)
            began = time.perf_counter()
            payload = torch.load(path, map_location="cpu", weights_only=True)
            self.bytes_read += path.stat().st_size
            self.read_seconds += time.perf_counter()-began
            coefficient = float(weight)
            if total is None:
                total = Sample([coefficient*v for v in payload["omega"]],
                               [coefficient*v for v in payload["psi"]])
            else:
                for k in range(len(total.psi)):
                    total.psi[k] = total.psi[k]+coefficient*payload["psi"][k]
                for k in range(len(total.omega)):
                    total.omega[k] = total.omega[k]+coefficient*payload["omega"][k]
            del payload
        return total

    def save_audit(self, sample, weights):
        # These two files and ownership/meta survive numerical sample cleanup.
        for name, payload in (
            ("weighted_sample.pt", dict(psi=sample.psi, omega=sample.omega,
                shape=self.shape, y_ranks=self.y_ranks, z_ranks=self.z_ranks)),
            ("weights.pt", torch.as_tensor(weights, dtype=torch.float64).clone()),
        ):
            path = self.directory/name
            self._check_owned(path)
            torch.save(payload, path)

    def cleanup(self):
        removed = 0
        for path in self.files+self.temporary:
            self._check_owned(path)
            if path.exists():
                path.unlink()
                removed += 1
        return removed


def _small_ls(columns, rhs):
    """Source zero-row-augmented thin QR; no SVD rescue or whitening."""
    matrix = torch.stack(columns, dim=1)
    k = matrix.shape[1]
    augmented = torch.cat((matrix, torch.zeros((k, k), dtype=torch.float64)), dim=0)
    q, r = torch.linalg.qr(augmented, mode="reduced")
    weights = torch.linalg.solve_triangular(r, (q[:len(rhs)].T@rhs)[:, None], upper=True)[:, 0]
    relative = float(torch.linalg.vector_norm(matrix@weights-rhs)/torch.linalg.vector_norm(rhs))
    condition = float(torch.linalg.cond(matrix))
    if not bool(torch.isfinite(weights).all()) or not math.isfinite(relative):
        raise FloatingPointError("Nonfinite source QR least-squares solution")
    return weights, relative, condition



@torch.no_grad()
def fused_operator_chain(sketch, operator_cores, x, exponent):
    """Return S A**p x using per-call exact local sparse CSR factors.

    Real CPU float64, ordinary Gaussian or orthogonal TTStack, any positive integer p.
    A sparse physical multiplication changes floating-point summation order;
    algebra and output scaling coincide with the generic dense contraction.
    """
    vector, matrices, random, exponent = fused_sketch.generic._validate(sketch, operator_cores, x, exponent)
    if exponent < 1:
        raise ValueError("Sparse physical contraction requires a positive exponent")
    blocks = int(sketch.blocks)
    budget = int(getattr(sketch, "max_workspace_bytes", 64*1024**2))
    if budget < 1:
        raise ValueError("max_workspace_bytes must be positive")
    plans = fused_sketch._plan(vector, matrices, random, blocks, exponent, budget)
    operator_transposes = []
    for h in matrices:
        # Same (out,right)->(left,in) unfolding, then CSR of its transpose.
        unfolded = h.permute(1, 3, 0, 2).reshape(h.shape[1]*h.shape[3],
                                               h.shape[0]*h.shape[2])
        operator_transposes.append(unfolded.T.contiguous().to_sparse_csr())
        del unfolded
    environment = torch.ones(blocks, *([1]*(exponent+2)), dtype=torch.float64)
    for mu in range(len(vector)-1, -1, -1):
        g, h, c, plan = vector[mu], matrices[mu], random[mu], plans[mu]
        result = torch.empty(blocks, c.shape[1], *([h.shape[0]]*exponent),
                             g.shape[0], dtype=torch.float64)
        vector_matrix = g.permute(1, 2, 0).reshape(g.shape[1]*g.shape[2], g.shape[0])
        for begin in range(0, blocks, plan["batch_size"]):
            end = min(begin+plan["batch_size"], blocks)
            result[begin:end] = fused_sketch._contract_mode(environment[begin:end], c[begin:end],
                operator_transposes[mu], vector_matrix, g.shape, h.shape, exponent)
        environment = result
        del result, vector_matrix
    output = environment.reshape(sketch.rows)*sketch.scale
    peak = max(plan["predicted_bytes"] for plan in plans)
    metadata = getattr(sketch, "metadata", None)
    if metadata is not None:
        metadata.update(
            fused_contraction="right-to-left; exact sparse physical MPO layers",
            fused_physical_kernel="torch.sparse.mm with per-call transposed CSR",
            fused_sparse_physical=True, fused_sparse_threshold=0.0,
            fused_operator_layout="(h_left, n_out, n_in, h_right)",
            fused_last_exponent=exponent, fused_assembled_product_cores=False,
            fused_assembled_operator_power=False, fused_cross_iteration_cache=False,
            fused_last_csr_conversions=len(matrices),
            fused_last_csr_nnz=[int(a._nnz()) for a in operator_transposes],
            fused_last_mode_batch_sizes=[p["batch_size"] for p in plans],
            fused_last_mode_batches=[p["batches"] for p in plans],
            fused_last_mode_temp_prediction_bytes=[p["predicted_bytes"] for p in plans],
            fused_last_max_temp_prediction_bytes=peak,
            fused_max_temp_prediction_bytes=max(peak, metadata.get("fused_max_temp_prediction_bytes", 0)),
            fused_last_batched=any(p["batches"] > 1 for p in plans),
            fused_workspace_target_bytes=budget, fused_last_workspace_target_met=peak <= budget,
            fused_workspace_prediction_scope="explicit temporaries including per-call CSR; excludes input cores and kernel-internal packing")
    return output


def solve(problem, config, cache_dir, hook=None, guard=None, monitor=None):
    """Return (TT candidate or None, completed-LS history, summary).

    hook(row) is charged to the algorithm clock.  guard(phase, bytes) may
    raise before a large allocation.  The clock includes sample writing,
    reading and final recovery/audit saving, but excludes sample cleanup.
    Failures return the latest complete LS candidate whenever recovery fits.
    The caller computes physical diagnostics after this function returns.
    """
    cfg = dict(config)
    maxit, rows = int(cfg.get("maxit", 200)), int(cfg.get("rows", 400))
    block_rank = int(cfg.get("block_rank", 8))
    cap = min(1000, int(cfg.get("rank_cap", cfg.get("basis_cap", 30))))
    tol, eps = float(cfg.get("stop_tol", 1e-9)), float(cfg.get("round_eps", 1e-10))
    seed, max_seconds = int(cfg.get("seed", 0)), float(cfg.get("max_seconds", 1800))
    workspace = int(float(cfg.get("workspace_mib", 1536))*1024**2)
    sketch_workspace = int(cfg.get("sketch_workspace_bytes", 64*1024**2))
    checkpoints = set(int(k) for k in cfg.get("checkpoints", [1,2,4,8,16,24,32,48,64,96,128,160,200])
                      if 1 <= int(k) <= maxit)
    native_monitor_gap = max(1, int(cfg.get("native_monitor_gap", 10)))
    if min(maxit, rows, block_rank, cap, workspace, sketch_workspace) < 1 or rows < maxit:
        raise ValueError("Positive sizes and rows >= maxit are required")
    if any(not math.isfinite(v) or v <= 0 for v in (tol, eps, max_seconds)):
        raise ValueError("Finite positive tolerances and time budget required")
    index = int(problem.get("index", 1))
    if index < 1 or index != problem.get("index", 1):
        raise ValueError("A positive integer Drazin index is required")
    b, A, action = problem["b"], tuple(problem["operator_cores"]), problem["action"]
    if len(b.shape) < 2:
        raise ValueError("Two-sided STTA requires at least two modes")
    if problem.get("x0") is not None and core.norm_tt(problem["x0"]) != 0:
        raise ValueError("This benchmark solver starts from zero")
    started = time.perf_counter()
    history, columns = [], []
    cache = stream = sketch = candidate = latest_weights = None
    v = u = w = g = None
    status, error, recovery_error, audit_error = "iteration_limit", None, None, None
    attempted = 0
    initial_rank = peak_rank = 1
    orth_inner_calls = local_round_calls = mpo_applications = fused_images = 0
    recovery_seconds = 0.0
    checkpoint_recovery_seconds = monitor_seconds = 0.0
    checkpoint_recoveries = checkpoint_recovery_attempts = monitor_calls = 0
    candidate_iteration = 0
    candidate_model = None
    candidate_weighted = candidate_weights = None
    last_monitor_iteration = -native_monitor_gap
    actual_target_met = False

    def check(phase, amount):
        if guard:
            guard(phase, int(amount))
        elif amount > workspace:
            raise MemoryError(f"{phase}: predicted additional allocation exceeds workspace")

    def apply_a(x):
        nonlocal mpo_applications
        amount = sum(h.shape[0]*c.shape[0]*h.shape[1]*h.shape[3]*c.shape[2]*8
                     for h, c in zip(A, x.cores))
        check("A_times_vector", amount)
        answer = action(x)
        mpo_applications += 1
        return answer

    def recover_checkpoint(reason, final=False, cached_only=False):
        """Recover the actual current TT solution using the fixed STTA maps.

        This uses fresh weighted sample arrays and never changes the basis,
        small-problem columns, cached per-direction samples or RNG state.
        All work, including an external accuracy monitor, remains timed.
        """
        nonlocal candidate, candidate_iteration, candidate_model
        nonlocal candidate_weighted, candidate_weights
        nonlocal checkpoint_recovery_seconds, checkpoint_recoveries
        nonlocal checkpoint_recovery_attempts
        nonlocal monitor_seconds, monitor_calls, last_monitor_iteration, actual_target_met
        completed = len(history)
        if not cached_only and latest_weights is not None and (candidate is None or candidate_iteration != completed):
            at = time.perf_counter()
            checkpoint_recovery_attempts += 1
            try:
                weighted = cache.weighted(latest_weights, check)
                recovered = core.stta_recover([weighted], [1.0], stream.y_ranks,
                                             stream.z_ranks, b.shape)
                check("final_round", 4*_bytes(recovered))
                value = core.round_tt(recovered, eps)
                candidate = value
                candidate_iteration = completed
                candidate_model = history[-1]["sketched_residual"] if history else None
                candidate_weighted, candidate_weights = weighted, latest_weights.clone()
                checkpoint_recoveries += 1
            finally:
                checkpoint_recovery_seconds += time.perf_counter()-at
        if candidate is None or monitor is None:
            return False
        row = dict(iteration=candidate_iteration, correction_dimension=candidate_iteration,
            returned_iteration=candidate_iteration, completed_krylov_steps=completed,
            reason=reason, final=bool(final), sketched_residual=candidate_model,
            elapsed_seconds=time.perf_counter()-started,
            started_at_perf_counter=started,
            monitor_seconds_before=monitor_seconds,
            recovery_seconds_total=checkpoint_recovery_seconds,
            reconstruction_matches_latest_small_solve=(candidate_iteration==completed))
        at = time.perf_counter()
        try:
            accepted = bool(monitor(candidate, row))
        finally:
            monitor_seconds += time.perf_counter()-at
            monitor_calls += 1
        last_monitor_iteration = candidate_iteration
        actual_target_met = accepted
        return accepted

    try:
        # Random maps are independent, deterministic streams; neither is redrawn.
        check("outer_sketch_setup", 8*rows*block_rank*sum(b.shape))
        sketch = make_bounded_sketch("otts", b.shape, rows, seed,
            block_rank=block_rank, max_workspace_bytes=sketch_workspace)
        generator = torch.Generator(device="cpu").manual_seed(seed+1)
        target = cap  # Source Figure 5 cap30 branch: target30, oversampling20.
        yr, zr = (1, *([target]*(b.d-1)), 1), (1, *([target+20]*(b.d-1)), 1)
        map_bytes = 8*sum((yr[k]*yr[k+1]+zr[k]*zr[k+1])*n for k, n in enumerate(b.shape))
        check("stta_map_setup", map_bytes)
        stream = STTA(b.shape, target, generator)
        cache = DiskSamples(cache_dir, b.shape, stream.y_ranks, stream.z_ranks)
        g = b
        for _ in range(index):
            g = apply_a(g)
        exact_norm = core.norm_tt(g)
        if exact_norm == 0:
            status, candidate = "zero_transformed_rhs", core.zero_tt(b.shape)
        else:
            # Keep the exact transformed target even though its starting basis
            # representation is rounded, as in the DGMRES error analysis.
            initial_plans = sketch._plan(tuple(g.cores))
            check("initial_transformed_sketch", max(p["predicted_bytes"] for p in initial_plans))
            rhs = sketch.apply(g)
            denominator = float(torch.linalg.vector_norm(rhs))
            if denominator <= 0 or not math.isfinite(denominator):
                raise FloatingPointError("Outer sketch annihilated the transformed RHS")
            check("initial_round", 4*_bytes(g))
            initial = core.round_tt(g, eps, cap)
            initial_norm = core.norm_tt(initial)
            if initial_norm <= 0 or not math.isfinite(initial_norm):
                raise FloatingPointError("Rounded starting direction is zero or nonfinite")
            v = core.scale_right(initial, 1/initial_norm)
            initial_rank = peak_rank = _rank(v)
            g = initial = None
            for iteration in range(1, maxit+1):
                if time.perf_counter()-started >= max_seconds:
                    status = "time_limit"
                    break
                attempted = iteration
                # Only samples of complete, normalized directions reach disk.
                estimated_sample = 8*(sum(yr[k]*n*zr[k+1] for k, n in enumerate(b.shape))
                                      +sum(yr[k+1]*zr[k+1] for k in range(b.d-1)))
                check("stta_capture", 3*estimated_sample+4*_bytes(v))
                cache.capture(stream.contract(v))
                u = apply_a(v)
                plans = fused_sketch._plan(tuple(v.cores), A, tuple(sketch.cores),
                                           int(sketch.blocks), index+1, sketch_workspace)
                check("fused_S_A_power_v", max(p["predicted_bytes"] for p in plans))
                image = fused_operator_chain(sketch, A, v, index+1)
                fused_images += 1
                # Exactly one TT inner product and one ordinary local round.
                coefficient = core.inner_tt(v, u)
                orth_inner_calls += 1
                sum_bytes = 8*sum((1 if k == 0 else u.cores[k].shape[0]+v.cores[k].shape[0])
                    *n*(1 if k == b.d-1 else u.cores[k].shape[2]+v.cores[k].shape[2])
                    for k, n in enumerate(b.shape))
                check("local_ell1_round", 4*sum_bytes)
                w = core.round_tt(add_tt(u, core.scale_left(v, -coefficient)), eps, cap)
                local_round_calls += 1
                norm_w = core.norm_tt(w)
                if not math.isfinite(norm_w):
                    raise FloatingPointError("Nonfinite next-direction norm")
                # Commit a column only after this iteration's local operations
                # complete; a failed step never replaces the previous weights.
                new_weights, relative, condition = _small_ls(columns+[image], rhs)
                columns.append(image)
                latest_weights = new_weights.clone()
                peak_rank = max(peak_rank, _rank(w))
                row = _safe(dict(iteration=iteration, sketched_residual=relative,
                    basis_rank=_rank(v), next_basis_rank=_rank(w), condition=condition,
                    condition_nonfinite=not math.isfinite(condition), next_norm=norm_w,
                    elapsed_seconds=time.perf_counter()-started, cached_directions=len(cache.files),
                    cumulative_sample_bytes=cache.bytes_written, orthogonalization="ell=1"))
                history.append(row)
                if hook:
                    hook(row)
                native_check_due = relative < tol and iteration-last_monitor_iteration >= native_monitor_gap
                if iteration in checkpoints or native_check_due:
                    if recover_checkpoint("scheduled" if iteration in checkpoints else "native_sketched_tolerance"):
                        status = "actual_accuracy_target"
                        break
                if relative < tol and monitor is None:
                    status = "native_sketched_tolerance_unverified"
                    break
                if condition > 1e50:
                    status = "condition_limit"
                    break
                if norm_w == 0:
                    status = "arnoldi_breakdown"
                    break
                if time.perf_counter()-started >= max_seconds:
                    status = "time_limit"
                    break
                if iteration < maxit:
                    v = core.scale_right(w, 1/norm_w)
                u = w = None
    except Exception as exc:
        status = "resource_limit" if isinstance(exc, (MemoryError, OSError)) else "error"
        error = f"{type(exc).__name__}: {exc}"

    # Release transient bases before attempting recovery after a resource stop.
    v = u = w = g = None
    gc.collect()
    if latest_weights is not None:
        recovery_started = time.perf_counter()
        try:
            # Defer the final accuracy observation until after final audit
            # writes, so its timestamp includes all required return work.
            saved_monitor = monitor
            monitor = None
            try:
                recover_checkpoint("final_recovery", final=True)
            finally:
                monitor = saved_monitor
        except Exception as exc:
            recovery_error = f"{type(exc).__name__}: {exc}"
        if candidate is not None and candidate_weighted is not None:
            try:
                cache.save_audit(candidate_weighted, candidate_weights)
            except Exception as exc:
                audit_error = f"{type(exc).__name__}: {exc}"
        recovery_seconds = time.perf_counter()-recovery_started
        if candidate is not None and monitor is not None:
            try:
                recover_checkpoint("final_exit", final=True, cached_only=True)
            except Exception as exc:
                if recovery_error is None:
                    recovery_error = f"{type(exc).__name__}: {exc}"
    elif candidate is not None and monitor is not None:
        try:
            recover_checkpoint("final_zero_rhs", final=True, cached_only=True)
        except Exception as exc:
            recovery_error = f"{type(exc).__name__}: {exc}"
    if actual_target_met:
        status = "actual_accuracy_target"
    elapsed = time.perf_counter()-started
    cleanup_started = time.perf_counter()
    cleanup_removed, cleanup_error = 0, None
    if cache is not None and candidate is not None and audit_error is None:
        try:
            cleanup_removed = cache.cleanup()
        except Exception as exc:
            cleanup_error = f"{type(exc).__name__}: {exc}"
    cleanup_seconds = time.perf_counter()-cleanup_started
    summary = _safe(dict(status=status, error=error, recovery_error=recovery_error,
        audit_error=audit_error, cleanup_error=cleanup_error,
        algorithm_seconds=elapsed, cleanup_seconds=cleanup_seconds,
        timing="sample write/read, all checkpoint recoveries, final audit writes and actual-accuracy monitor calls included; cache cleanup excluded",
        iterations=len(history), attempted_iterations=attempted, iteration_kind="Krylov step",
        returned_iteration=candidate_iteration if candidate is not None else 0,
        returned_correction_dimension=candidate_iteration if candidate is not None else 0,
        returned_solution=candidate is not None, initial_basis_rank=initial_rank,
        peak_basis_rank=peak_rank, final_rank=_rank(candidate) if candidate is not None else None,
        final_recovery_seconds=recovery_seconds, latest_sketched_residual=history[-1]["sketched_residual"] if history else None,
        checkpoint_recovery_seconds=checkpoint_recovery_seconds, checkpoint_recoveries=checkpoint_recoveries,
        checkpoint_recovery_attempts=checkpoint_recovery_attempts,
        monitor_seconds=monitor_seconds, monitor_calls=monitor_calls,
        actual_accuracy_target_met=actual_target_met, checkpoints=sorted(checkpoints),
        native_monitor_gap=native_monitor_gap,
        returned_checkpoint_fallback=(candidate is not None and candidate_iteration != len(history)),
        orthogonalization_inner_products=orth_inner_calls, local_round_calls=local_round_calls,
        A_vector_applications=mpo_applications, fused_A_power_sketches=fused_images, fused_operator_exponent=index+1,
        cached_directions=len(cache.files) if cache else 0,
        cache_bytes_written=cache.bytes_written if cache else 0,
        cache_bytes_read=cache.bytes_read if cache else 0,
        cache_write_seconds=cache.sample_seconds if cache else 0,
        cache_read_seconds=cache.read_seconds if cache else 0,
        removed_sample_files=cleanup_removed, cache_directory=str(Path(cache_dir).resolve()),
        basis_operator="A", transformed_index=index, small_problem="min ||S A^(a+1) V y - S A^a b||",
        outer_sketch="Orthogonal TTStack", block_rank=block_rank, rows=rows,
        sketch_workspace_bytes=sketch_workspace, workspace_mib=workspace/1024**2,
        basis_cap=cap, stta_target_rank=cap, stta_oversampling=20,
        stop_tol=tol, round_eps=eps, seed=seed, stta_seed=seed+1,
        physical_residual_stopping=monitor is not None, reference_used=False, restarting=False,
        accuracy_monitor_external=True, native_model_tolerance_only_triggers_monitor=monitor is not None,
        reference_used_for_direction_construction=False,
        external_monitor_reference_policy="external monitor uses transformed backward error; manufactured reference is not used",
        whitening=False, preconditioning=False, operator_power_cache=False,
        final_recovery="fixed two-sided STTA; source-order weighted sum from disk; ordinary TT-round",
        exact_transformed_rhs=True, initial_basis_rounded=True,
        checkpoint_timing="all recoveries and external accuracy monitor calls included; fixed sketch and STTA maps are never redrawn",
        dependency_files=DEPENDENCY_FILES,
        outer_sketch_metadata=dict(sketch.metadata) if sketch is not None else None))
    if cache is not None:
        try:
            _write_json(cache.directory/"meta.json", summary)
        except Exception as exc:
            summary["metadata_write_error"] = f"{type(exc).__name__}: {exc}"
    return candidate, history, summary
