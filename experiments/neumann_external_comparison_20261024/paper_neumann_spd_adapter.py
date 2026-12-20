"""Published TT-sGMRES on the exact zero-mean Neumann SPD formulation.

This is the main external baseline for a symmetric index-one Neumann matrix:
G=A+q q^T, f=b-q(q^T b), with normalized constant null vector q. The unique
solution Gx=f is A^D b. Unlike the auxiliary B=A^2,c=Ab adaptation, this
formulation does not square the nonzero Neumann spectrum. Its construction is
included in every reported algorithm clock. Numerical TT-sGMRES mechanics are
reused unchanged from paper_sgmres_adapter (KRP, ell=1, ordinary local round,
fixed-map STTA final recovery).
"""
from __future__ import annotations

import time

from .common import make_neumann_spd
from .paper_sgmres_adapter import solve as _solve_published


_ROW_CLOCKS = ("algorithm_seconds", "elapsed_seconds", "candidate_available_seconds")


def solve(problem, config=None, observer=None):
    """Same solve API, charging the exact Neumann reformulation once.

    The wrapped observer receives an offset copy so native timing cannot be
    corrupted when the numerical solver updates its final row. Diagnostic
    fields are merged back without copying offset clocks to native history.
    """
    began = time.perf_counter()
    operator, rhs, constraint = make_neumann_spd(problem)
    adapted = dict(problem)
    adapted.update(operator_cores=operator, b=rhs, index=0)
    # ``reference`` is neither accessed nor passed to a numerical operation.
    setup_seconds = time.perf_counter() - began

    def offset_observer(candidate, native_row):
        presented = dict(native_row)
        for key in _ROW_CLOCKS:
            if presented.get(key) is not None:
                presented[key] = float(presented[key]) + setup_seconds
        metrics = observer(candidate, presented)
        if metrics:
            presented.update(metrics)
        for key, value in presented.items():
            if key not in _ROW_CLOCKS:
                native_row[key] = value

    result = _solve_published(adapted, config, offset_observer if observer is not None else None)
    summary = result["summary"]
    summary["native_system_description"] = summary.get("reformulation")
    summary["method"] = "paper_sgmres_neumann_spd"
    summary["reformulation"] = "G=A+q*q^T; f=b-q*(q^T*b); zero initial guess"
    summary["constraint"] = constraint
    summary["neumann_reformulation_seconds"] = setup_seconds
    summary["neumann_reformulation_charged_to_algorithm"] = True
    summary["comparison_role"] = "main published TT-sGMRES baseline on the same SPD formulation as AMEn/MALS"
    summary["auxiliary_comparison"] = "The earlier A^2*x=A*b adaptation is retained separately, not used as the primary baseline"
    for key in ("algorithm_seconds", "wall_seconds", "setup_seconds"):
        if summary.get(key) is not None:
            summary[key] = float(summary[key]) + setup_seconds
    summary["source_deviations"] = [
        "exact zero-mean Neumann formulation G=A+q*q^T, f=b-q*(q^T*b), with construction charged",
        *[item for item in summary.get("source_deviations", [])
          if not item.startswith("Drazin transformed-system adaptation")],
    ]
    for row in result["history"]:
        for key in _ROW_CLOCKS:
            if row.get(key) is not None:
                row[key] = float(row[key]) + setup_seconds
    return result
