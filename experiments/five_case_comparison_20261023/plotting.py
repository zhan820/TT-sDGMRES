"""Two single-panel convergence figures per case, with reproducible data rules.

Question: how does transformed backward error change with iteration and with
algorithm time for the three solvers? No convergence or speed claim is assumed
before reading observations. Diagnostic time is excluded by the runner.
Python/matplotlib quantitative comparison; editable PDF and 300-dpi PNG.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


METHODS = {
    "tt_dgmres": ("TT-DGMRES", "#4D4D4D", "-", "o"),
    "sketched_standard": ("Sketched TT-DGMRES", "#0072B2", "--", "s"),
    "accelerated": ("Accelerated TT-sDGMRES", "#D55E00", "-.", "^"),
    "ell1_standard": ("Sketched, ell=1 + standard TT-round", "#0072B2", "--", "s"),
    "ell1_adaptive": ("Sketched, ell=1 + adaptive round", "#D55E00", "-.", "^"),
}
SUCCESS_STATUSES = {"converged", "sketch_tolerance_met", "tolerance_met",
                    "transformed_tolerance_met", "residual_tolerance_met",
                    "zero_transformed_rhs", "zero_transformed_residual"}


def _status(record):
    summary = record.get("summary", {})
    value = summary.get("iteration_status", summary.get("status", ""))
    return str(value or "")


def _coordinates(history, kind):
    xs, ys = [], []
    counts = dict(total_rows=len(history), nonfinite_rows=0, zero_rows=0)
    for row in history:
        x = row.get("iteration") if kind == "iteration" else row.get(
            "algorithm_seconds", row.get("elapsed_seconds", row.get("solver_seconds")))
        y = row.get("backward_error")
        if x is None or y is None or not math.isfinite(float(x)) or not math.isfinite(float(y)):
            counts["nonfinite_rows"] += 1
            xs.append(float("nan")); ys.append(float("nan"))
            continue
        x, y = float(x), float(y)
        if x < 0 or y < 0:
            raise ValueError("Iterations, times and backward errors must be nonnegative")
        counts["zero_rows"] += int(y == 0)
        xs.append(x); ys.append(y)
    finite_x = [x for x in xs if math.isfinite(x)]
    if any(b < a for a, b in zip(finite_x, finite_x[1:])):
        raise ValueError(f"History {kind} coordinates are not monotone")
    return np.asarray(xs), np.asarray(ys), counts


def _record_alignment(fig, stem):
    """Run the available skill auditor; single-axis geometry needs no matching."""
    script_dir = Path(__file__).resolve().parents[1]
    if script_dir.is_dir():
        sys.path.insert(0, str(script_dir))
        try:
            from audit_panel_alignment import require_matplotlib_panel_alignment
            require_matplotlib_panel_alignment(fig, json_out=str(stem)+".alignment.json",
                tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
            return
        finally:
            sys.path.remove(str(script_dir))
    Path(str(stem)+".alignment.json").write_text(json.dumps({
        "status": "NOT APPLICABLE", "reason": "Exactly one plotting axis"}, indent=2), encoding="utf-8")


def plot_case(records, out_dir, case_name):
    """Return PNG/PDF/QA paths for error-versus-iteration and error-versus-time.

    Every finite observation is plotted. Nonfinite gaps remain gaps. Exact
    zeros are shown by downward triangles at a disclosed plotting boundary,
    rather than being silently replaced by small nonzero observations.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = list(records)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(case_name)).strip("_") or "case"
    paths = {}
    with plt.rc_context({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 11,
        "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "pdf.fonttype": 42, "svg.fonttype": "none",
        "legend.frameon": False, "savefig.dpi": 300,
    }):
        for kind in ("iteration", "time"):
            fig, ax = plt.subplots(figsize=(7.2, 5.0))
            fig.subplots_adjust(left=0.13, right=0.97, bottom=0.30, top=0.89)
            entries = [(rec, *_coordinates(rec.get("history", []), kind)) for rec in records]
            positive = [float(y) for _, _, yy, _ in entries for y in yy if np.isfinite(y) and y > 0]
            floor = max(np.finfo(float).tiny, min(positive) * 0.1) if positive else 1e-16
            any_zero = False
            marked_return = False
            notes = dict(case=str(case_name), abscissa=kind,
                iteration_definition="actual Arnoldi/basis-generation actions; ordinary TT-DGMRES j=k+a",
                ordinate="transformed Frobenius-scaled normwise backward error",
                time_definition="algorithm time, excluding offline diagnostic evaluation",
                zero_rule="downward triangles at disclosed lower plotting boundary",
                zero_plot_boundary=floor, series=[])
            for ordinal, (record, xx, yy, counts) in enumerate(entries):
                method = record.get("method", "unknown")
                label, color, linestyle, marker = METHODS.get(method,
                    (str(method), "#777777", "-", "o"))
                status = _status(record)
                if status and status not in SUCCESS_STATUSES:
                    label += " [" + status.replace("_", " ") + "]"
                zero = np.isfinite(yy) & (yy == 0) & np.isfinite(xx)
                visible = yy.copy()
                visible[zero] = np.nan
                ax.plot(xx, visible, color=color, linestyle=linestyle, marker=marker,
                    markersize=3.1, markevery=max(1, len(xx)//12), linewidth=1.6,
                    label=label, zorder=3+ordinal)
                if zero.any():
                    any_zero = True
                    ax.scatter(xx[zero], np.full(zero.sum(), floor), marker="v", s=25,
                               facecolors="none", edgecolors=color, zorder=7)
                if status and status not in SUCCESS_STATUSES:
                    valid = np.where(np.isfinite(xx) & np.isfinite(yy) & (yy > 0))[0]
                    if len(valid):
                        last = valid[-1]
                        ax.plot(xx[last], yy[last], marker="x", color=color,
                                markersize=6, markeredgewidth=1.3, linestyle="none", zorder=8)
                terminal = record.get("terminal", {})
                terminal_x = terminal.get("iteration" if kind == "iteration" else "algorithm_seconds")
                terminal_y = terminal.get("backward_error")
                if (terminal_x is not None and terminal_y is not None
                        and math.isfinite(float(terminal_x)) and math.isfinite(float(terminal_y))
                        and terminal_y > 0):
                    valid = np.where(np.isfinite(xx) & np.isfinite(yy))[0]
                    differs = (not len(valid) or terminal.get("returned_iteration") != terminal.get("iteration")
                               or not np.isclose(terminal_y, yy[valid[-1]], rtol=1e-9, atol=0))
                    if kind == "time" and len(valid):
                        differs = differs or not np.isclose(terminal_x, xx[valid[-1]], rtol=1e-5, atol=1e-5)
                    if differs:
                        ax.plot(terminal_x, terminal_y, marker="D", markersize=5,
                                markerfacecolor="none", markeredgecolor=color,
                                linestyle="none", zorder=9)
                        marked_return = True
                notes["series"].append(dict(method=method, status=status, **counts))
            ax.set_yscale("log", nonpositive="mask")
            if any_zero:
                upper = max(positive) * 2 if positive else 1.0
                ax.set_ylim(floor * 0.6, upper)
            ax.set_xlabel("Arnoldi / basis-generation step" if kind == "iteration" else "Algorithm time (s)")
            ax.set_ylabel("Transformed backward error (Frobenius-scaled)")
            ax.set_title(str(case_name).replace("_", " "), loc="left", pad=12)
            ax.grid(axis="y", which="major", color="#DDDDDD", linewidth=0.6, zorder=0)
            ax.margins(x=0.025)
            if kind == "iteration":
                ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
            fig.legend(*ax.get_legend_handles_labels(), loc="lower left",
                       bbox_to_anchor=(0.12, 0.045), ncol=1, handlelength=3.2,
                       labelspacing=0.6, borderaxespad=0)
            if any_zero:
                fig.text(0.13, 0.015, f"Downward triangles: exact zero; displayed at {floor:.1e}.", fontsize=7.5)
            elif marked_return:
                fig.text(0.13, 0.015, "Hollow diamonds: actual returned solution.", fontsize=7.5)
            notes["actual_return_marker"] = "hollow diamond" if marked_return else None
            fig.canvas.draw()
            stem = out_dir / f"{safe_name}_backward_error_vs_{kind}"
            _record_alignment(fig, stem)
            fig.savefig(str(stem)+".pdf", metadata={"Title": f"{case_name}: transformed backward error versus {kind}"})
            fig.savefig(str(stem)+".svg")
            fig.savefig(str(stem)+".png", dpi=300)
            plt.close(fig)
            notes_path = Path(str(stem)+".plot-notes.json")
            notes_path.write_text(json.dumps(notes, indent=2, ensure_ascii=False), encoding="utf-8")
            paths[kind] = dict(png=str(stem)+".png", pdf=str(stem)+".pdf", svg=str(stem)+".svg", notes=str(notes_path))
    return paths
