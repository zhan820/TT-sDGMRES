"""Published enhanced TT-sGMRES, applied to the Drazin transformed system.

Bucci--Palitta--Robol, SISC 2025, DOI 10.1137/24M1694999. The main
non-whitened source path is used with ell=1, Gaussian row-wise Khatri--Rao
residual sketches, ordinary local TT-round, and cached two-sided STTA sum
recovery.  To target A^D b we solve Bx=c, B=A^(a+1), c=A^a b, from zero.
The Krylov operator here is B, not A. Every B application uses a+1 separate
MPO-vector products; neither a global matrix nor a cached MPO power is built.

Source-associated STTA recovery and Gaussian probe generation are reused
verbatim from the already audited source port. The small LS uses source QR,
with a recorded SVD fallback only when its triangular factor is numerically
rank deficient. There is no physical residual acceptance check, restart,
whitening, direction rescue, or operator-power reuse.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

from experiments.five_case_comparison_20261023.backend import (
    core, torch, np, apply_mpo, make_rounder, tt_norm,
)

ROOT = Path(__file__).resolve().parents[2]
for _source in (ROOT / "reproduce_tt_sgmres",
                ROOT / "experiments" / "sgmres_fourway_20261015"):
    if str(_source) not in sys.path:
        sys.path.insert(0, str(_source))
from tt_sgmres_pytorch import KhatriRaoSketch
from source_stta import STTASketch


def _bytes(x):
    return sum(g.numel() * g.element_size() for g in x.cores)


def _small_ls(matrix, rhs):
    """Source thin QR and triangular solve; finite precision SVD fallback."""
    q, r = torch.linalg.qr(matrix, mode="reduced")
    singular = torch.linalg.svdvals(r)
    threshold = (torch.finfo(matrix.dtype).eps * max(matrix.shape)
                 * float(singular[0]))
    rank = int(torch.count_nonzero(singular > threshold))
    condition = float(singular[0] / singular[-1]) if float(singular[-1]) else math.inf
    diagonal = torch.abs(torch.diagonal(r))
    if rank == matrix.shape[1] and bool(torch.all(diagonal > threshold)):
        weights = torch.linalg.solve_triangular(r, (q.T @ rhs)[:, None], upper=True)[:, 0]
        branch = "source_thin_QR_triangular_solve"
    else:
        u, sigma, vh = torch.linalg.svd(matrix, full_matrices=False)
        cutoff = torch.finfo(matrix.dtype).eps * max(matrix.shape) * float(sigma[0])
        keep = sigma > cutoff
        safe = torch.where(keep, sigma, torch.ones_like(sigma))
        weights = vh.T @ torch.where(keep, (u.T @ rhs) / safe, torch.zeros_like(sigma))
        branch = "rank_deficient_small_SVD_fallback"
    return weights, dict(ls_rank=rank, ls_condition=condition, ls_branch=branch)


def solve(problem, config=None, observer=None):
    """Return summary/history/TT solution; observer is diagnostic-only.

    Mid-iteration STTA candidate construction and observer time are excluded
    from algorithm_seconds. The returned iterate's actual STTA reconstruction
    and ordinary final TT-round are charged. Diagnostics use existing fixed
    maps, perform no new random draws, and cannot affect the iteration.
    """
    cfg = {} if config is None else dict(config)
    maxit = int(cfg.get("max_iterations", 60))
    tol = float(cfg.get("tolerance", 1e-8))
    eps = float(cfg.get("basis_round_tolerance", 1e-10))
    update_eps = float(cfg.get("update_round_tolerance", eps))
    rows = int(cfg.get("sketch_rows", 128))
    seed = int(cfg.get("seed", 20261023))
    target = int(cfg.get("stta_rank", 50))
    oversampling = int(cfg.get("stta_oversampling", 20))
    budget = int(cfg.get("max_basis_bytes", 512 * 1024**2))
    max_seconds = float(cfg.get("max_seconds", 300))
    if min(maxit, rows, target, budget) < 1 or oversampling < 0 or rows < maxit:
        raise ValueError("Positive budgets/ranks and sketch_rows >= max_iterations are required")
    if any(not math.isfinite(v) or v <= 0 for v in (tol, eps, update_eps, max_seconds)):
        raise ValueError("Tolerances and time budget must be finite and positive")
    b = problem["b"]
    shape = tuple(problem.get("shape", b.shape))
    a = int(problem["index"])
    if a < 0 or a != problem["index"]:
        raise ValueError("Drazin index must be a nonnegative integer")
    if len(shape) < 2:
        raise ValueError("STTA needs at least two modes")
    if problem.get("x0") is not None and float(tt_norm(problem["x0"])) != 0:
        raise ValueError("This transformed-system comparison starts from zero")
    A = tuple(problem["operator_cores"])
    zero = core.TTN([torch.zeros((1, n, 1), dtype=b.dtype, device=b.device)
                     if mu == 0 else torch.ones((1, n, 1), dtype=b.dtype, device=b.device)
                     for mu, n in enumerate(shape)])
    started = time.perf_counter()
    excluded = 0.
    history = []
    status, error = "iteration_limit", None
    rounder = make_rounder("deterministic", seed, cfg)
    update_rounder = make_rounder("deterministic", seed, cfg)
    solution = zero
    returned_iteration = 0
    attempted = 0
    peak_rank = 1
    peak_basis_bytes = 0
    diagnostics_seconds = reconstruction_seconds = actual_update_seconds = 0.
    diagnostic_failures = diagnostic_reconstruction_failures = 0
    mpo_applications = 0
    latest_candidate = None
    latest_candidate_seconds = 0.
    latest_candidate_charged = False
    latest_weights = None
    sav = []
    stta = None
    sketch = None
    setup_seconds = 0.

    def seconds():
        return time.perf_counter() - started - excluded

    def action(x, exponent):
        nonlocal mpo_applications
        for _ in range(exponent):
            predicted = sum(h.shape[0] * g.shape[0] * h.shape[1] *
                            h.shape[3] * g.shape[2] * g.element_size()
                            for h, g in zip(A, x.cores))
            if predicted > budget:
                raise MemoryError("Untruncated B action exceeds core workspace budget")
            x = apply_mpo(A, x)
            mpo_applications += 1
        return x

    def reconstruct(weights):
        # This is genuinely shared-map STTA recovery, not sequential TT sum.
        return update_rounder.round(stta.recover(weights), update_eps)

    def observe(candidate, row):
        nonlocal excluded, diagnostics_seconds, diagnostic_failures
        if observer is None:
            return
        began = time.perf_counter()
        try:
            metrics = observer(candidate, row)
            if metrics:
                row.update(metrics)
        except Exception as exc:
            diagnostic_failures += 1
            row["diagnostic_error"] = f"{type(exc).__name__}: {exc}"
        finally:
            elapsed = time.perf_counter() - began
            excluded += elapsed
            diagnostics_seconds += elapsed

    try:
        # The author rounds the starting residual; for x0=0 this is c=A^a b.
        c = action(b, a)
        initial = rounder.round(c, eps)
        beta = float(tt_norm(initial))
        if not math.isfinite(beta):
            raise FloatingPointError("Nonfinite initial transformed RHS")
        if beta == 0:
            status = "zero_transformed_rhs"
        else:
            generator = torch.Generator(device=b.device).manual_seed(seed)
            sketch = KhatriRaoSketch(shape, rows, generator, b.device)
            target_ranks = (1, *((target,) * (len(shape) - 1)), 1)
            stta = STTASketch(shape, target_ranks, oversampling, generator, b.device, core)
            rhs = sketch.apply(initial)
            denominator = float(torch.linalg.vector_norm(rhs))
            if not math.isfinite(denominator) or denominator <= 0:
                raise FloatingPointError("Khatri--Rao sketch annihilated transformed RHS")
            v = initial.scaled(1. / beta)
            stta.capture(v)
            peak_rank = max(v.ranks)
            setup_seconds = seconds()
            for iteration in range(1, maxit + 1):
                if seconds() >= max_seconds:
                    status = "time_limit"
                    break
                attempted = iteration
                peak_basis_bytes = max(peak_basis_bytes, _bytes(v))
                if _bytes(v) + sketch.storage_bytes + stta.storage_bytes > budget:
                    raise MemoryError("Active TT basis plus persistent sketches exceed storage budget")
                raw = action(v, a + 1)
                sav.append(sketch.apply(raw))  # Must precede TT-round.
                coefficient = float(core.ttn_inner(v, raw))
                # ell=1 source local correction: one explicit sum + ordinary round.
                local_bytes = sum((1 if k == 0 else raw.cores[k].shape[0]+v.cores[k].shape[0])
                                  * n * (1 if k == len(shape)-1 else raw.cores[k].shape[2]+v.cores[k].shape[2])
                                  * raw.cores[k].element_size() for k, n in enumerate(shape))
                if local_bytes > budget:
                    raise MemoryError("Explicit local ell=1 TT sum exceeds workspace budget")
                w = rounder.sum_round([raw, v], [1., -coefficient], eps)
                norm_w = float(tt_norm(w))
                norm_raw = float(tt_norm(raw))
                if not math.isfinite(norm_w) or not math.isfinite(norm_raw):
                    raise FloatingPointError("Nonfinite local Arnoldi norm")
                breakdown = norm_w <= float(cfg.get("breakdown_rtol", 1e-14)) * norm_raw
                matrix = torch.stack(sav, dim=1)
                latest_weights, ls_info = _small_ls(matrix, rhs)
                relative = float(torch.linalg.vector_norm(matrix @ latest_weights - rhs)) / denominator
                if not math.isfinite(relative) or not bool(torch.isfinite(latest_weights).all()):
                    raise FloatingPointError("Nonfinite small least-squares solution")
                peak_rank = max(peak_rank, max(w.ranks))
                terminal = relative <= tol or breakdown or iteration == maxit or seconds() >= max_seconds
                if relative <= tol:
                    status = "sketched_tolerance"
                elif breakdown:
                    status = "arnoldi_breakdown"
                elif seconds() >= max_seconds:
                    status = "time_limit"
                row = dict(iteration=iteration, inner_iteration=iteration, cycle=0,
                           basis_rank=max(v.ranks), next_basis_rank=max(w.ranks),
                           basis_size=1, basis_storage_bytes=_bytes(v),
                           ls_relative_residual=relative, sketched_relative_residual=relative,
                           projected_relative_residual=relative, **ls_info,
                           sketch_storage_bytes=sketch.storage_bytes + stta.storage_bytes,
                           mpo_applications=mpo_applications, orthogonalization_directions=1,
                           restarted=False, whitened=False, power_cache_used=False,
                           reconstruction_charged_to_algorithm=terminal)
                began = time.perf_counter()
                candidate = None
                try:
                    candidate = reconstruct(latest_weights)
                    latest_candidate_seconds = time.perf_counter() - began
                    latest_candidate = candidate
                    latest_candidate_charged = terminal
                    reconstruction_seconds += latest_candidate_seconds
                    if terminal:
                        actual_update_seconds += latest_candidate_seconds
                    else:
                        excluded += latest_candidate_seconds
                    row.update(rank=max(candidate.ranks), reconstruction_seconds=latest_candidate_seconds)
                except Exception as exc:
                    elapsed = time.perf_counter() - began
                    if terminal:
                        raise
                    excluded += elapsed
                    reconstruction_seconds += elapsed
                    diagnostic_reconstruction_failures += 1
                    row["diagnostic_reconstruction_error"] = f"{type(exc).__name__}: {exc}"
                    row["reconstruction_seconds"] = elapsed
                row["algorithm_seconds"] = seconds()
                row["elapsed_seconds"] = row["algorithm_seconds"]
                if candidate is not None:
                    observe(candidate, row)
                    returned_iteration = iteration
                history.append(row)
                if terminal:
                    break
                v = w.scaled(1. / norm_w)
                stta.capture(v)
                del raw, w, candidate
            if latest_weights is not None:
                if latest_candidate is None or returned_iteration != len(history):
                    began = time.perf_counter()
                    latest_candidate = reconstruct(latest_weights)
                    charged = time.perf_counter() - began
                    actual_update_seconds += charged
                    returned_iteration = len(history)
                    history[-1].update(reconstruction_seconds=charged, reconstruction_charged_to_algorithm=True,
                                       rank=max(latest_candidate.ranks))
                    observe(latest_candidate, history[-1])
                elif not latest_candidate_charged:
                    # A budget may be reached between iterations: the returned
                    # candidate reconstruction is part of the actual solve.
                    excluded -= latest_candidate_seconds
                    actual_update_seconds += latest_candidate_seconds
                    history[-1]["reconstruction_charged_to_algorithm"] = True
                solution = latest_candidate
                history[-1]["algorithm_seconds"] = seconds()
                history[-1]["elapsed_seconds"] = history[-1]["algorithm_seconds"]
    except Exception as exc:
        status = "memory_limit" if isinstance(exc, MemoryError) else "error"
        error = f"{type(exc).__name__}: {exc}"
        if latest_candidate is not None:
            solution = latest_candidate
            if not latest_candidate_charged:
                excluded -= latest_candidate_seconds
                actual_update_seconds += latest_candidate_seconds
                if history:
                    history[-1]["reconstruction_charged_to_algorithm"] = True

    summary = dict(method="paper_sgmres", status=status, error=error,
                   algorithm_seconds=seconds(), wall_seconds=time.perf_counter()-started,
                   iterations=len(history), attempted_iterations=attempted,
                   returned_iteration=returned_iteration, peak_basis_rank=int(peak_rank),
                   final_rank=int(max(solution.ranks)), peak_basis_storage_bytes=peak_basis_bytes,
                   actual_update_seconds=actual_update_seconds, setup_seconds=setup_seconds,
                   diagnostic_seconds=diagnostics_seconds, reconstruction_seconds=reconstruction_seconds,
                   diagnostic_failures=diagnostic_failures,
                   diagnostic_reconstruction_failures=diagnostic_reconstruction_failures,
                   rounder_stats=dict(rounder.stats), update_rounder_stats=dict(update_rounder.stats),
                   mpo_applications=mpo_applications, sketch_rows=rows,
                   stta_target_rank=target, stta_oversampling=oversampling,
                   completed_restarts=0, whitening_count=0, power_cache_used=False,
                   source_doi="10.1137/24M1694999",
                   source_commit="5a895b75682b375479012e719c159b649fa242e5",
                   reference_used=False, explicit_global_matrix=False,
                   reformulation=f"B=A^{a+1}, c=A^{a} b, zero initial guess; Krylov operator B",
                   outer_sketch="Gaussian row-wise Khatri--Rao, factors scaled s^(-1/(2*d))",
                   local_orthogonalization="ell=1, explicit TT sum and deterministic TT-round",
                   final_update="fixed-map STTA cached weighted sum recovery, then deterministic TT-round",
                   source_deviations=["Drazin transformed-system adaptation B=A^(a+1),c=A^a b",
                       "maximum_iterations enforced exactly (MATLAB source allows maxit+1)",
                       "common user rank cap and core-memory/time budgets",
                       "small SVD fallback when source QR factor is numerically rank deficient",
                       "independent offline diagnostic candidates; no residual acceptance recheck"])
    if history:
        summary["ls_relative_residual"] = history[-1]["ls_relative_residual"]
        summary["ls_svd_fallback_count"] = sum(row["ls_branch"] == "rank_deficient_small_SVD_fallback" for row in history)
    return dict(summary=summary, history=history, solution=solution)
