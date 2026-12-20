"""Python quantitative comparison with no assumed winner or discarded observations.

Primary question: time to obtain a given actual Drazin backward error.
All five methods share the time panel. Krylov steps and ALS sweeps have separate
panels because they measure different work. Editable PDF/SVG, 300-dpi preview,
single-axis geometry, 5-pt glyph floor, no interpolation or curve smoothing.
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

from .config import LABELS

STYLE = {"ours": ("#D55E00", "-", "^"), "paper_sgmres": ("#0072B2", "--", "s"),
         "amen": ("#009E73", "-.", "o"), "mals": ("#CC79A7", ":", "D"),
         "tt_dgmres": ("#4D4D4D", "-", "x")}


def _alignment(fig, stem):
    scripts = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(scripts))
    try:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, json_out=str(stem)+".alignment.json",
            tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    finally:
        sys.path.remove(str(scripts))


def plot_comparison(records, directory):
    directory = Path(directory)
    paths = {}
    specs = (("time", set(STYLE), "Algorithm time (s; logarithmic scale)"),
             ("krylov_steps", {"ours", "paper_sgmres", "tt_dgmres"}, "Krylov / Arnoldi step"),
             ("als_sweeps", {"amen", "mals"}, "Solver sweep (native implementation count)"))
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 11,
        "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False}):
        for kind, wanted, xlabel in specs:
            selected = [r for r in records if r["method"] in wanted]
            if not selected:
                continue
            fig, ax = plt.subplots(figsize=(7.2, 5.3))
            bottom = .36 if kind == "time" else .28
            fig.subplots_adjust(left=.13, right=.97, bottom=bottom, top=.90)
            notes = dict(question="How quickly does each method reduce the same original transformed backward error?",
                         metric="norm(A*b-A^2*x)/(norm(A^2,'fro')*norm(x)+norm(A*b))",
                         abscissa=kind, source="results.json", smoothing=False, series=[])
            positives = [h["backward_error"] for r in selected for h in r["history"]
                         if h.get("backward_error") is not None and math.isfinite(h["backward_error"]) and h["backward_error"] > 0]
            floor = max(np.finfo(float).tiny, min(positives)*.1) if positives else 1e-16
            any_zero = False
            for ordinal, r in enumerate(selected):
                method, history = r["method"], r["history"]
                xs, ys = [], []
                missing = 0
                for h in history:
                    x = h.get("algorithm_seconds" if kind == "time" else "iteration")
                    y = h.get("backward_error")
                    if x is None or y is None or not math.isfinite(float(x)) or not math.isfinite(float(y)):
                        xs.append(float("nan")); ys.append(float("nan")); missing += 1
                    else:
                        if x < 0 or y < 0 or (kind == "time" and x == 0):
                            raise ValueError("Time must be positive and errors/steps nonnegative")
                        xs.append(float(x)); ys.append(float(y))
                xx, yy = np.asarray(xs), np.asarray(ys)
                finite_x = xx[np.isfinite(xx)]
                if np.any(np.diff(finite_x) < 0):
                    raise ValueError("Nonmonotone recorded abscissa")
                color, linestyle, marker = STYLE[method]
                status = r["summary"].get("status", "unknown")
                label = LABELS[method] + " [" + status.replace("_", " ") + "]"
                zero = np.isfinite(yy) & (yy == 0) & np.isfinite(xx)
                visible = yy.copy(); visible[zero] = np.nan
                ax.plot(xx, visible, color=color, linestyle=linestyle, marker=marker,
                        markevery=max(1, len(xx)//12), markersize=3.2,
                        linewidth=1.5, label=label, zorder=3+ordinal)
                if zero.any():
                    any_zero = True
                    ax.scatter(xx[zero], np.full(int(zero.sum()), floor), marker="v",
                               facecolors="none", edgecolors=color, s=24, zorder=10)
                terminal = r.get("terminal", {})
                tx = terminal.get("algorithm_seconds" if kind == "time" else "iteration")
                ty = terminal.get("backward_error")
                if tx is not None and ty is not None and tx > 0 and ty > 0 and math.isfinite(ty):
                    ax.plot(tx, ty, marker="D", markersize=5, linestyle="none",
                            markerfacecolor="none", markeredgecolor=color, zorder=12)
                notes["series"].append(dict(method=method, total_rows=len(history), missing_rows=missing,
                                            zero_rows=int(zero.sum()), status=status))
            ax.set_yscale("log", nonpositive="mask")
            if kind == "time":
                ax.set_xscale("log")
            else:
                ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Transformed backward error (Frobenius-scaled)")
            ax.set_title("Neumann: five-method comparison" if kind == "time" else "Neumann: "+kind.replace("_", " "), loc="left", pad=12)
            ax.grid(axis="y", which="major", color="#DDDDDD", linewidth=.6, zorder=0)
            ax.margins(x=.05)
            fig.legend(*ax.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(.12,.035),
                       ncol=1, handlelength=3., labelspacing=.55, borderaxespad=0)
            footer = "Hollow diamonds: actual returned solutions; diagnostic time excluded."
            if any_zero:
                footer += f" Zero errors shown at {floor:.1e}."
            fig.text(.13,.012,footer,fontsize=7)
            fig.canvas.draw()
            stem = directory / ("neumann_backward_error_vs_"+kind)
            _alignment(fig,stem)
            fig.savefig(str(stem)+".pdf")
            fig.savefig(str(stem)+".svg")
            fig.savefig(str(stem)+".png",dpi=300)
            plt.close(fig)
            notes["zero_plot_boundary"] = floor
            Path(str(stem)+".plot-notes.json").write_text(json.dumps(notes,indent=2),encoding="utf-8")
            paths[kind] = str(stem)+".png"
    return paths
