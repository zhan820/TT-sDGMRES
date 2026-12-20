"""Experimental TT-sDGMRES with selectable incomplete orthogonalization.

The original comparison solver is left unchanged.  Operator-image sketches
always use the unrounded A**(a+1) v.  Only basis generation is varied here.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/sketch_comparison_20261018"))
import problem_solver as common
from orthogonalization import SelectedFusedOrthogonalizer

np, scipy, core = common.np, common.scipy, common.core
setup_problem, diagnose = common.setup_problem, common.diagnose


def solve(problem, sketch, maxit=160, tol=1e-9, round_eps=1e-11,
          window=4, seed=20261018, rounding="randomized", max_seconds=180.0,
          max_basis_bytes=None, orthogonalization="selected_fused",
          selector_sketch=None, recent=2, older=2):
    """Unrestarted, x0=0; the sketched LS residual alone tests convergence.

    ``sequential`` reproduces the original window MGS. ``fixed_fused`` uses
    the same recent window and a fused ICWY update. ``selected_fused`` keeps
    recent directions and selects additional older ones by a separate sketch.
    Sketch construction is timed by the experiment runner; all sketching,
    selection, Gram caching and final reconstruction are timed here.
    """
    maxit, window = int(maxit), int(window)
    if maxit < 1 or window < 1 or tol <= 0 or round_eps <= 0 or max_seconds <= 0:
        raise ValueError("Iteration counts and tolerances must be positive.")
    if orthogonalization not in ("sequential", "fixed_fused", "selected_fused"):
        raise ValueError("Unknown orthogonalization method.")
    if int(recent) + int(older) != window:
        raise ValueError("The recent+older direction budget must equal window.")
    if orthogonalization == "selected_fused" and selector_sketch is sketch:
        raise ValueError("The selection sketch must be separate from the outer sketch.")
    tick, timer = time.perf_counter(), common._Timer()
    local_rounder = common._make_rounder(rounding, seed)
    final_rounder = common._make_rounder(rounding, int(seed) + 1000003)
    orth = None
    if orthogonalization != "sequential":
        orth = SelectedFusedOrthogonalizer(
            core, selector_sketch, recent=recent, older=older, mode=orthogonalization)
    g = common._power(problem, problem["b"], problem["index"], timer)
    gn = timer.call("norm", core.ttn_norm, g)
    if not math.isfinite(gn) or gn == 0:
        raise ValueError("A**a*b must have a finite positive norm.")
    sg = timer.call("sketch", lambda: common._as_numpy(sketch.apply(g)))
    sgn = float(np.linalg.norm(sg))
    if not np.isfinite(sgn) or sgn == 0:
        raise ValueError("The initial residual has a zero or invalid sketch.")
    basis, columns, history = [g.scaled(1.0 / gn)], [], []
    if orth is not None:
        orth.register(basis[0], timer)
    basis_bytes = basis[0].storage * 8
    status, weights = "iteration_limit", None
    peak_rank, peak_image_rank = max(basis[0].ranks, default=1), 1
    for j in range(maxit):
        av = common._power(problem, basis[j], 1, timer)
        image = common._power(problem, av, problem["index"], timer)
        peak_image_rank = max(peak_image_rank, max(image.ranks, default=1))
        columns.append(timer.call("sketch", lambda: common._as_numpy(sketch.apply(image))))
        del image
        matrix = np.column_stack(columns)
        weights = timer.call("ls", lambda: scipy.linalg.lstsq(
            matrix, sg, cond=None, check_finite=False, lapack_driver="gelsd")[0])
        projected = float(np.linalg.norm(matrix @ weights - sg) / sgn)
        history.append(dict(iteration=j + 1, sketched_relative_residual=projected,
                            basis_max_rank=max(basis[j].ranks, default=1),
                            coefficient_norm=float(np.linalg.norm(weights)),
                            elapsed_seconds=time.perf_counter() - tick))
        if projected <= tol:
            status = "sketch_tolerance_met"
            break
        if time.perf_counter() - tick >= max_seconds:
            status = "time_limit"
            break
        if j + 1 == maxit:
            break
        if orth is None:
            vi, wn = common._next_basis(av, basis, local_rounder, round_eps, window, timer)
            info = dict(selected_indices=list(range(max(0, len(basis) - window), len(basis))))
        else:
            vi, wn, info = orth.next_basis(av, basis, local_rounder, round_eps, timer)
        history[-1].update(next_direction_norm=wn, orthogonalization=info)
        if vi is None:
            status = "basis_breakdown"
            break
        if max_basis_bytes is not None and basis_bytes + vi.storage * 8 > max_basis_bytes:
            status = "basis_storage_limit"
            break
        basis.append(vi)
        basis_bytes += vi.storage * 8
        peak_rank = max(peak_rank, max(vi.ranks, default=1))
        if orth is not None:
            orth.register(vi, timer)
    rec_tick = time.perf_counter()
    solution = problem["b"].scaled(0.0)
    for vi, yi in zip(basis, weights):
        solution = final_rounder.sum_round([solution, vi], [1.0, float(yi)], round_eps)
    timer.times["reconstruction"] += time.perf_counter() - rec_tick
    timer.counts["reconstruction"] += 1
    elapsed = time.perf_counter() - tick
    keys = ("sketch", "round", "matvec", "ls", "reconstruction", "inner", "norm",
            "orth_sketch", "selection", "orth_solve")
    summary = dict(
        status=status, iterations=len(history), total_seconds=elapsed,
        solver_seconds=elapsed, sketched_relative_residual=history[-1]["sketched_relative_residual"],
        timings={key: float(timer.times.get(key, 0.0)) for key in keys},
        counts=dict(timer.counts), rounding=rounding, round_seed=int(seed),
        maxit=maxit, tol=float(tol), round_eps=float(round_eps), window=window,
        max_basis_bytes=max_basis_bytes, orthogonalization=orthogonalization,
        recent=int(recent), older=int(older), peak_basis_rank=peak_rank,
        peak_unrounded_image_rank=peak_image_rank, solution_ranks=list(solution.ranks),
        basis_storage_bytes=sum(v.storage * 8 for v in basis),
        round_stats=dict(local_rounder.stats), final_round_stats=dict(final_rounder.stats),
        orthogonalization_stats=dict(orth.stats) if orth is not None else {},
        physical_residual_checks_in_solver=0,
        timing_note="Excludes sketch construction and post-run diagnostics; includes auxiliary sketching, selection, Gram updates and reconstruction.",
    )
    return dict(solution=solution, history=history, summary=summary)
