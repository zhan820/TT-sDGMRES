"""Pure-RR compression strategy in the current sketched TT-DGMRES framework.

No STTA, no physical-residual checks in the iteration, no deterministic
rounding fallback. A basis is generated once; requested final reconstructions
use independent copies of the same initial final-rounding RNG state.
"""
from __future__ import annotations

import math
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for folder in ("sketch_comparison_20261018", "ttstack_paper_sync_20261018"):
    sys.path.insert(0, str(ROOT / "experiments" / folder))
import problem_solver as common
from fused_sketch import apply_operator_chain
import numpy as np
import scipy.linalg


def next_basis(av, basis, rounder, eps, style, timer):
    if style == "two_round":
        return common._next_basis(av, basis, rounder, eps, 1, timer)
    if style != "pure_rr":
        raise ValueError(style)
    # The old RR compression path: project unrounded Av, then one sum-round.
    h = float(timer.call("inner", common.core.ttn_inner, basis[-1], av))
    w = timer.call("round", rounder.sum_round, [av, basis[-1]], [1.0, -h], eps)
    wn = float(timer.call("norm", common.core.ttn_norm, w))
    scale = max(float(timer.call("norm", common.core.ttn_norm, av)), np.finfo(float).tiny)
    if not math.isfinite(wn):
        raise FloatingPointError("Nonfinite candidate norm")
    if wn <= 100 * np.finfo(float).eps * scale:
        return None, wn
    return w.scaled(1.0 / wn), wn


def solve(problem, sketch, *, seed, maxit=240, tol=1e-9, round_eps=1e-11,
          basis_style="pure_rr", final_modes=("whole",), max_seconds=180.0,
          max_basis_bytes=512*1024**2, orthogonalizer=None):
    """Solve with the original local correction or an explicit basis strategy.

    An optional strategy initializes and normalizes the first stored vector
    through initialize(g, timer), then implements the next_basis interface.
    The outer image sketches and stopping criterion do not use its sketches.
    """
    if basis_style not in ("pure_rr", "two_round") or any(m not in ("whole", "sequential") for m in final_modes):
        raise ValueError("Unknown algorithm variant")
    timer = common._Timer()
    tick = time.perf_counter()
    local = common._make_rounder("randomized", seed)
    history, basis, weights = [], [], None
    iteration_status, phase, error, error_traceback = "iteration_limit", "initialization", None, None
    peak_rank, basis_bytes = 0, 0
    try:
        g = common._power(problem, problem["b"], problem["index"], timer)
        gn = float(timer.call("norm", common.core.ttn_norm, g))
        sg = timer.call("sketch", lambda: common._as_numpy(sketch.apply(g)))
        sn = float(np.linalg.norm(sg))
        if min(gn, sn) <= 0 or not math.isfinite(gn + sn):
            raise FloatingPointError("Invalid initial transformed residual")
        initial = (g.scaled(1.0 / gn) if orthogonalizer is None
                   else orthogonalizer.initialize(g, timer))
        basis = [initial]
        peak_rank, basis_bytes = max(basis[0].ranks), basis[0].storage * 8
        columns = []
        for j in range(maxit):
            phase = "operator_image_sketch"
            columns.append(timer.call("sketch", lambda: common._as_numpy(apply_operator_chain(
                sketch, problem["operator_cores"], basis[j], problem["index"] + 1))))
            matrix = np.column_stack(columns)
            phase = "least_squares"
            answer = timer.call("ls", scipy.linalg.lstsq, matrix, sg, cond=None,
                                check_finite=False, lapack_driver="gelsd")
            weights, _, rank, singular = answer
            projected = float(np.linalg.norm(matrix @ weights - sg) / sn)
            history.append(dict(iteration=j+1, sketched_relative_residual=projected,
                                coefficient_norm=float(np.linalg.norm(weights)),
                                coefficient_l1=float(np.linalg.norm(weights, 1)),
                                numerical_ls_rank=int(rank),
                                sigma_max=float(singular[0]), sigma_min=float(singular[-1]),
                                basis_rank=max(basis[j].ranks),
                                elapsed_seconds=time.perf_counter()-tick))
            if projected <= tol:
                iteration_status = "sketch_tolerance_met"
                break
            if time.perf_counter()-tick >= max_seconds:
                iteration_status = "time_limit"
                break
            if j+1 == maxit:
                break
            phase = "basis_generation"
            av = timer.call("matvec", problem["action"], basis[j])
            extension = next_basis if orthogonalizer is None else orthogonalizer
            vi, wn = extension(av, basis, local, round_eps, basis_style, timer)
            history[-1]["next_direction_norm"] = wn
            if vi is None:
                iteration_status = "basis_breakdown"
                break
            if basis_bytes + vi.storage*8 > max_basis_bytes:
                iteration_status = "basis_storage_limit"
                break
            basis.append(vi)
            basis_bytes += vi.storage*8
            peak_rank = max(peak_rank, max(vi.ranks))
    except Exception as exc:
        iteration_status, error, error_traceback = "iteration_error", repr(exc), traceback.format_exc()
    iteration_seconds = time.perf_counter()-tick
    outputs = []
    for final_mode in final_modes:
        final = common._make_rounder("randomized", seed+1000003)
        rec_started = time.perf_counter()
        solution, rec_error, rec_traceback = None, None, None
        if weights is not None:
            try:
                used = basis[:len(weights)]
                if final_mode == "whole":
                    solution = final.sum_round(used, [float(y) for y in weights], round_eps)
                else:
                    solution = problem["b"].scaled(0.0)
                    for vi, yi in zip(used, weights):
                        solution = final.sum_round([solution, vi], [1.0, float(yi)], round_eps)
            except Exception as exc:
                solution, rec_error, rec_traceback = None, repr(exc), traceback.format_exc()
        rec_seconds = time.perf_counter()-rec_started
        outputs.append(dict(final_mode=final_mode,
                            reconstruction_status="ok" if solution is not None else "error",
                            reconstruction_seconds=rec_seconds, reconstruction_error=rec_error,
                            reconstruction_traceback=rec_traceback,
                            final_round_stats=dict(final.stats), solution=solution))
    summary = dict(iteration_status=iteration_status, iterations=len(history),
                   sketched_relative_residual=history[-1]["sketched_relative_residual"] if history else None,
                   iteration_seconds=iteration_seconds, iteration_error=error,
                   iteration_error_phase=phase if error else None, iteration_traceback=error_traceback,
                   timings=dict(timer.times), counts=dict(timer.counts),
                   peak_basis_rank=peak_rank, basis_bytes=basis_bytes,
                   local_round_stats=dict(local.stats), physical_residual_checks_in_solver=0,
                   basis_style=basis_style, maxit=maxit, tol=tol, round_eps=round_eps,
                   orthogonalization=("ell1" if orthogonalizer is None else
                                      type(orthogonalizer).__name__))
    return dict(summary=summary, history=history, reconstructions=outputs)
