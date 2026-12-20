"""Source-preserving five-method plots for the zero-mean Neumann comparison.

Figure contract: compare actual Drazin backward error at the cost of obtaining
each candidate, without assuming a winner. The time panel is the principal
quantitative comparison; Krylov steps and ALS sweeps remain separate because
their work units differ. All raw observations are retained in recorded order.
The three single-axis figures use editable text, 300-dpi previews, a 7-pt text
floor, and the selected Python backend. No smoothing, sorting, envelope or
interpolation is applied. The plotting source adapts the existing local style.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

STYLE = {
    "ours": ("#D55E00", "-", "^"),
    "paper_sgmres": ("#0072B2", "--", "s"),
    "amen": ("#009E73", "-.", "o"),
    "mals": ("#CC79A7", ":", "D"),
    "tt_dgmres": ("#4D4D4D", "-", "v"),
}
NULLSPACE_TOLERANCE = 1e-8


def candidate_available_seconds(row):
    """Time to this candidate, excluding earlier unused diagnostic recoveries."""
    value = row.get("algorithm_seconds")
    if value is None:
        return None
    value = float(value)
    if row.get("reconstruction_charged_to_algorithm") is False:
        recovery = row.get("reconstruction_seconds")
        if recovery is None:
            raise ValueError("Uncharged candidate reconstruction has no recorded cost")
        recovery = float(recovery)
        if not math.isfinite(recovery) or recovery < 0:
            raise ValueError("Invalid candidate reconstruction cost")
        value += recovery
    return value


def _alignment(fig, stem):
    scripts = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(scripts))
    try:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(
            fig, json_out=str(stem) + ".alignment.json",
            tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True,
        )
    finally:
        sys.path.remove(str(scripts))


def _finite(value):
    return value is not None and math.isfinite(float(value))


def _abscissa(row, kind, terminal=False):
    if kind == "time":
        # The actual returned-solution clock already contains final recovery.
        return row.get("algorithm_seconds") if terminal else candidate_available_seconds(row)
    if kind == "algorithm_time":
        return row.get("algorithm_seconds")
    return row.get("iteration")


def _ineligible(row):
    value = row.get("relative_nullspace_component")
    return _finite(value) and float(value) > NULLSPACE_TOLERANCE


def plot_comparison(records, directory, include_algorithm_time=False):
    """Export the principal time plot and the two distinct work-count plots.

    ``label`` is read from each record, so the system used by a literature
    method cannot silently acquire an outdated label from a configuration.
    Missing error values create gaps. Exact zeros use explicitly disclosed
    downward boundary markers rather than an artificial positive error.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    specs = [
        ("time", set(STYLE), "Candidate-available time (s; logarithmic scale)"),
        ("krylov_steps", {"ours", "paper_sgmres", "tt_dgmres"}, "Krylov / Arnoldi step"),
        ("als_sweeps", {"amen", "mals"}, "Solver sweep (native implementation count)"),
    ]
    if include_algorithm_time:
        specs.append(("algorithm_time", set(STYLE), "Algorithm trajectory time (s; logarithmic scale)"))
    context = {
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 11,
        "legend.fontsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42,
        "svg.fonttype": "none", "legend.frameon": False,
    }
    with plt.rc_context(context):
        for kind, wanted, xlabel in specs:
            selected = [r for r in records if r["method"] in wanted]
            if not selected:
                continue
            timed = kind in {"time", "algorithm_time"}
            fig, ax = plt.subplots(figsize=(7.2, 5.8))
            # Single-column legends stay outside the data rectangle.
            bottom = .35 if timed else .30
            fig.subplots_adjust(left=.13, right=.97, bottom=bottom, top=.90)
            notes = {
                "question": "What does it cost to obtain the same original transformed backward error?",
                "metric": "norm(A*b-A^2*x)/(norm(A^2,'fro')*norm(x)+norm(A*b))",
                "abscissa": kind,
                "source": "results.json",
                "history_order": "unchanged observation order",
                "smoothing": False, "interpolation": False,
                "sorting": False, "monotonic_envelope": False,
                "nullspace_constraint": {
                    "metric": "relative_nullspace_component", "maximum": NULLSPACE_TOLERANCE,
                    "role": "offline comparison eligibility only; no solver acceptance recheck",
                    "rendering": "cross overlay on all finite ineligible raw observations",
                },
                "series": [],
            }
            if kind == "time":
                notes["time_definition"] = (
                    "algorithm_seconds plus this candidate's reconstruction_seconds only when "
                    "reconstruction_charged_to_algorithm is false; terminal time is its actual "
                    "algorithm_seconds. Independent per-step candidate recovery excludes earlier "
                    "unused diagnostic recoveries and all error-evaluation time. Nonmonotone "
                    "availability times are connected in recorded iteration order without correction."
                )
            positives = [
                float(h["backward_error"])
                for r in selected for h in [*r["history"], r.get("terminal", {})]
                if _finite(h.get("backward_error")) and float(h["backward_error"]) > 0
            ]
            floor = max(np.finfo(float).tiny, min(positives) * .1) if positives else 1e-16
            any_zero = False
            for ordinal, record in enumerate(selected):
                method, history = record["method"], record["history"]
                xs, ys, invalid = [], [], []
                missing = 0
                for row in history:
                    x, y = _abscissa(row, kind), row.get("backward_error")
                    invalid.append(_ineligible(row))
                    if not _finite(x) or not _finite(y):
                        xs.append(float("nan")); ys.append(float("nan")); missing += 1
                        continue
                    x, y = float(x), float(y)
                    if x < 0 or y < 0 or (timed and x == 0):
                        raise ValueError("Times must be positive; errors and counts nonnegative")
                    xs.append(x); ys.append(y)
                xx, yy = np.asarray(xs), np.asarray(ys)
                valid_x = np.isfinite(xx)
                backwards = np.flatnonzero(np.diff(xx[valid_x]) < 0)
                if kind != "time" and len(backwards):
                    raise ValueError("Unexpected nonmonotone native count or algorithm clock")
                color, linestyle, marker = STYLE[method]
                label = record.get("label", method)
                zero = np.isfinite(yy) & (yy == 0) & valid_x
                visible = yy.copy(); visible[zero] = np.nan
                ax.plot(
                    xx, visible, color=color, linestyle=linestyle, marker=marker,
                    markevery=max(1, len(xx)//12), markersize=3.2,
                    linewidth=1.5, label=label, zorder=3 + ordinal,
                )
                if zero.any():
                    any_zero = True
                    ax.scatter(xx[zero], np.full(int(zero.sum()), floor), marker="v",
                               facecolors="none", edgecolors=color, s=24, zorder=10)
                ineligible = np.asarray(invalid) & valid_x & np.isfinite(yy) & (yy > 0)
                if ineligible.any():
                    ax.scatter(xx[ineligible], yy[ineligible], marker="x", color=color,
                               s=27, linewidths=.9, zorder=11)
                terminal = record.get("terminal", {})
                tx, ty = _abscissa(terminal, kind, terminal=True), terminal.get("backward_error")
                if _finite(tx) and _finite(ty) and float(tx) >= 0 and float(ty) > 0:
                    if not timed or float(tx) > 0:
                        ax.plot(float(tx), float(ty), marker="D", markersize=5.2, linestyle="none",
                                markerfacecolor="none", markeredgecolor=color, zorder=12)
                notes["series"].append({
                    "method": method, "label": label, "total_rows": len(history),
                    "missing_rows": missing, "zero_rows": int(zero.sum()),
                    "native_status": record["summary"].get("status", "unknown"),
                    "ineligible_raw_rows": [i for i, flag in enumerate(invalid) if flag],
                    "backtracking_segments_in_finite_sequence": [int(i) for i in backwards],
                    "x_values": xs, "backward_errors": ys,
                    "terminal": {"x": tx, "backward_error": ty, "ineligible": _ineligible(terminal)},
                })
            ax.set_yscale("log", nonpositive="mask")
            if timed:
                ax.set_xscale("log")
            else:
                ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Transformed backward error (Frobenius-scaled)")
            title = "Neumann: error versus candidate cost" if kind == "time" else (
                "Neumann: algorithm trajectory" if kind == "algorithm_time" else
                "Neumann: " + kind.replace("_", " ")
            )
            ax.set_title(title, loc="left", pad=12)
            ax.grid(axis="y", which="major", color="#DDDDDD", linewidth=.6, zorder=0)
            ax.margins(x=.05)
            fig.legend(*ax.get_legend_handles_labels(), loc="lower left",
                       bbox_to_anchor=(.13, .08), ncol=1, handlelength=3.,
                       labelspacing=.50, borderaxespad=0)
            footer = "Hollow diamonds: returned solutions. Crosses: nullspace component > 10⁻⁸ (offline)."
            if kind == "time":
                footer += "\nIndependent per-step recovery excludes earlier unused recoveries and error evaluation."
            elif kind == "algorithm_time":
                footer += "\nIntermediate diagnostic recovery and error evaluation are excluded."
            if any_zero:
                notes["zero_boundary_caption"] = f"Exact-zero errors are downward triangles at {floor:.1e}."
                footer += f"\nExact zeros: downward triangles at {floor:.1e}."
            fig.text(.13, .020, footer, fontsize=7, linespacing=1.4)
            fig.canvas.draw()
            stem = directory / ("neumann_backward_error_vs_" + kind)
            _alignment(fig, stem)
            fig.savefig(str(stem) + ".pdf")
            fig.savefig(str(stem) + ".svg")
            fig.savefig(str(stem) + ".png", dpi=300)
            plt.close(fig)
            notes["zero_plot_boundary"] = floor
            Path(str(stem) + ".plot-notes.json").write_text(
                json.dumps(notes, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            paths[kind] = str(stem) + ".png"
    return paths
