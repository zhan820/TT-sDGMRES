"""TT-sDGMRES with the selected sketch-and-select pinv basis strategy.

Reference: Guettel and Simunec, SISC 46(4), 2024,
https://doi.org/10.1137/23M1588007 .
The TT adaptation uses independent orthogonal TTStack basis sketches and
one original adaptive Khatri-Rao sum-round per selected correction.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for folder in ("pure_rr_convergence_20261019", "sketch_scaling_20261018"):
    sys.path.insert(0, str(ROOT / "experiments" / folder))
import solver as original_solver
from bounded_sketches import make_bounded_sketch
from orthogonalization import SketchSelectOrthogonalizer


def solve(problem, outer_sketch, *, seed, selection_budget=4,
          auxiliary_seed=7000110, auxiliary_rows=480, maxit=200,
          tol=1e-9, round_eps=1e-11, max_seconds=120.0,
          max_basis_bytes=512*1024**2):
    """Return the solution/diagnostics with pinv selection enabled by default.

    auxiliary_rows > maxit is a dimension check, not an OSE probability
    guarantee for TTStack or for an adaptively generated TT search space.
    The orthogonalizer object is retained for post-run experiments only.
    """
    if auxiliary_rows <= maxit:
        raise ValueError("The auxiliary sketch must have more rows than maxit")
    started = time.perf_counter()
    auxiliary = make_bounded_sketch(
        "otts_r8", problem["shape"], auxiliary_rows, auxiliary_seed,
        max_workspace_bytes=256*1024**2)
    orthogonalizer = SketchSelectOrthogonalizer(
        original_solver.common, auxiliary, budget=selection_budget)
    setup_seconds = time.perf_counter() - started
    result = original_solver.solve(
        problem, outer_sketch, seed=seed, maxit=maxit, tol=tol,
        round_eps=round_eps, basis_style="pure_rr", final_modes=("whole",),
        max_seconds=max_seconds, max_basis_bytes=max_basis_bytes,
        orthogonalizer=orthogonalizer)
    result.update(auxiliary_setup_seconds=setup_seconds,
                  auxiliary_seed=int(auxiliary_seed),
                  auxiliary_rows=int(auxiliary_rows),
                  selection_budget=int(selection_budget),
                  orthogonalizer=orthogonalizer)
    return result
