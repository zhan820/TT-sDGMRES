"""Entry point for OTTS + direct operator-chain TT-sDGMRES.

The original Gaussian/assembled benchmark remains selectable for reproduction.
This entry point selects both requested paper-aligned changes by default.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for directory in ("sketch_comparison_20261018", "sketch_scaling_20261018"):
    path = str(ROOT / "experiments" / directory)
    if path not in sys.path:
        sys.path.insert(0, path)
from bounded_sketches import make_bounded_sketch
from problem_solver import solve


def solve_paper_synced(problem, rows=384, block_rank=8, sketch_seed=107,
                      max_workspace_bytes=256 * 1024**2, **solver_settings):
    """Solve using OTTS externally and unchanged KRP adaptive TT rounding.

    ``problem`` must contain a TT right-hand side, ``action`` and
    ``operator_cores`` with layout (left, out, in, right). The existing
    ``setup_problem`` constructs both singular Neumann and index-two
    Jordan-Neumann test problems in this format. Inner controls default to
    the previous formal comparison (tol 1e-9, round_eps 1e-11, window 4).
    No physical-residual verification is inserted into the iteration.
    """
    settings = dict(maxit=160, tol=1e-9, round_eps=1e-11, window=4,
                    seed=20261018, rounding="randomized", max_seconds=180.0,
                    max_basis_bytes=512 * 1024**2)
    settings.update(solver_settings)
    if settings.get("image_contraction", "fused") != "fused":
        raise ValueError("Use problem_solver.solve for assembled-image control runs.")
    settings["image_contraction"] = "fused"
    tick = time.perf_counter()
    sketch = make_bounded_sketch(f"otts_r{int(block_rank)}", problem["shape"],
                                 rows, sketch_seed, max_workspace_bytes=max_workspace_bytes)
    setup = time.perf_counter() - tick
    result = solve(problem, sketch, **settings)
    result["summary"].update(sketch_setup_seconds=setup,
                             total_with_setup_seconds=setup + result["summary"]["total_seconds"],
                             external_sketch="orthogonal_ttstack",
                             external_sketch_seed=int(sketch_seed))
    result["sketch_metadata"] = dict(sketch.metadata)
    return result
