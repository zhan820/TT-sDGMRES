"""Plot stored Neumann residuals without rerunning or altering any solver.

Figure contract: compare observed accuracy at its recorded cost, without
conflating a Frobenius-scaled backward error with relative residual. Candidate
availability is an independent stopping-cost estimate, so it is shown only as
scatter. Native algorithm clocks are chronological and may be connected.
Python/matplotlib is the established backend. Source and every raw observation
are preserved, with editable PDF/SVG and 300-dpi previews. This adapts the local
fair_plotting.py style; no smoothing, envelope, sorting, or interpolation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from .fair_plotting import _alignment, candidate_available_seconds


STYLES = {
    "ours": ("#D55E00", "-", "^", "Our TT-sDGMRES"),
    "paper_sgmres": ("#0072B2", "--", "s", "Enhanced TT-sGMRES (zero-mean)"),
    "amen": ("#009E73", "-.", "o", "AMEn (zero-mean)"),
    "mals": ("#CC79A7", ":", "D", "MALS / DMRG (zero-mean)"),
    "tt_dgmres": ("#4D4D4D", "-", "v", "TT-DGMRES"),
}


def _dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render(directory):
    directory = Path(directory).resolve()
    source = directory / "results.json"
    original_hash = _hash(source)
    records = json.loads(source.read_text(encoding="utf-8"))
    out = directory / "residual_review"
    out.mkdir(exist_ok=True)
    all_methods = set(STYLES)
    specifications = [
        ("residual_vs_candidate_time", "transformed_relative_residual", "candidate", all_methods),
        ("residual_vs_algorithm_time", "transformed_relative_residual", "algorithm", all_methods),
        ("residual_vs_krylov_steps", "transformed_relative_residual", "krylov", {"ours", "paper_sgmres", "tt_dgmres"}),
        ("residual_vs_als_sweeps", "transformed_relative_residual", "sweeps", {"amen", "mals"}),
        ("solution_error_vs_algorithm_time", "relative_solution_error", "algorithm", all_methods),
    ]
    context = {
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 11,
        "legend.fontsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42,
        "svg.fonttype": "none", "legend.frameon": False,
    }
    outputs = []
    with plt.rc_context(context):
        for name, metric, clock, wanted in specifications:
            timed = clock in {"candidate", "algorithm"}
            fig, ax = plt.subplots(figsize=(7.2, 5.8))
            fig.subplots_adjust(left=.13, right=.97, bottom=.35 if timed else .30, top=.90)
            notes = {
                "source": str(source), "source_sha256": original_hash,
                "metric": metric,
                "metric_definition": "||Ab-A^2 x||_2 / ||Ab||_2" if metric == "transformed_relative_residual" else "||x-x_D||_2 / ||x_D||_2",
                "nullspace_caveat": "Aq=0: transformed residual cannot measure constant-mode solution error; the separate solution-error plot detects it. No raw observations are removed.",
                "clock": clock, "smoothing": False, "sorting": False,
                "interpolation": False, "monotonic_envelope": False,
                "connection": "none; independent candidate availability is not a cumulative clock" if clock == "candidate" else "recorded observation order",
                "time_definition": "algorithm_seconds plus current uncharged reconstruction only; preceding unused diagnostic reconstructions and error evaluation excluded" if clock == "candidate" else "algorithm_seconds; intermediate diagnostic reconstruction and error evaluation excluded",
                "series": [],
            }
            for record in records:
                method = record["method"]
                if method not in wanted:
                    continue
                color, linestyle, marker, label = STYLES[method]
                xs, ys = [], []
                for row in record["history"]:
                    x = candidate_available_seconds(row) if clock == "candidate" else row["algorithm_seconds"] if timed else row["iteration"]
                    y = row[metric]
                    if not math.isfinite(x) or not math.isfinite(y) or y <= 0 or (timed and x <= 0):
                        raise ValueError("Invalid recorded logarithmic-axis coordinate")
                    xs.append(x); ys.append(y)
                if clock != "candidate" and any(b < a for a, b in zip(xs, xs[1:])):
                    raise ValueError("Nonmonotone native clock/count")
                if clock == "candidate":
                    ax.scatter(xs, ys, color=color, marker=marker, s=14, alpha=.85,
                               linewidths=.5, label=label, zorder=3)
                else:
                    ax.plot(xs, ys, color=color, linestyle=linestyle, marker=marker,
                            markersize=2.5, linewidth=1.3, label=label, zorder=3)
                terminal = record["terminal"]
                tx = terminal["algorithm_seconds"] if timed else terminal["iteration"]
                ty = terminal[metric]
                ax.plot(tx, ty, marker="D", markersize=6, linestyle="none",
                        markerfacecolor="none", markeredgecolor=color,
                        markeredgewidth=1.2, zorder=10)
                notes["series"].append({"method": method, "label": label,
                    "raw_rows": len(xs), "x": xs, "y": ys,
                    "terminal": {"x": tx, "y": ty},
                    "original_label": record["label"],
                    "native_status": record["summary"]["status"]})
            ax.axhline(1e-8, color="#999999", linestyle="--", linewidth=.9, zorder=1)
            ax.set_yscale("log")
            if timed:
                ax.set_xscale("log")
            else:
                ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
            ax.set_xlabel({"candidate": "Independent candidate cost (s)",
                "algorithm": "Algorithm time (s)", "krylov": "Krylov / Arnoldi step",
                "sweeps": "Completed solver sweeps"}[clock])
            ax.set_ylabel("Transformed relative residual" if metric == "transformed_relative_residual" else "Relative solution error")
            ax.set_title("Neumann: " + ("candidate cost and residual" if clock == "candidate" else
                "solution accuracy" if metric == "relative_solution_error" else
                "relative residual"), loc="left", pad=12)
            ax.grid(axis="y", which="major", color="#DDDDDD", linewidth=.6, zorder=0)
            ax.margins(x=.05)
            fig.legend(*ax.get_legend_handles_labels(), loc="lower left",
                       bbox_to_anchor=(.13, .08), ncol=1, handlelength=3.,
                       labelspacing=.50, borderaxespad=0)
            footer = "Dashed line: 10⁻⁸ reference. Hollow diamonds: actual returned solutions."
            if clock == "candidate":
                footer += "\nEach point includes its recovery; earlier unused recoveries and diagnostics are excluded."
            elif timed:
                footer += "\nIntermediate diagnostic recovery and error evaluation are excluded from time."
            else:
                footer += "\nAll saved observations are shown; Krylov steps and ALS sweeps are separate work units."
            fig.text(.13, .020, footer, fontsize=7, linespacing=1.4)
            fig.canvas.draw()
            stem = out / ("neumann_" + name)
            _alignment(fig, stem)
            fig.savefig(str(stem) + ".pdf")
            fig.savefig(str(stem) + ".svg")
            fig.savefig(str(stem) + ".png", dpi=300)
            plt.close(fig)
            _dump(str(stem) + ".notes.json", notes)
            outputs.append(stem)
    if _hash(source) != original_hash:
        raise RuntimeError("Raw data changed during plotting")
    thresholds = []
    for threshold in (1e-4, 1e-6, 1e-8):
        for record in records:
            hit = next((row for row in record["history"]
                        if row["transformed_relative_residual"] <= threshold
                        and row["relative_nullspace_component"] <= 1e-8), None)
            thresholds.append({"relative_residual_threshold": threshold,
                "method": record["method"], "first_saved_step": hit["iteration"] if hit else None,
                "candidate_available_seconds": candidate_available_seconds(hit) if hit else None,
                "actual_transformed_relative_residual": hit["transformed_relative_residual"] if hit else None,
                "relative_nullspace_component": hit["relative_nullspace_component"] if hit else None,
                "offline_nullspace_eligibility_tolerance": 1e-8,
                "solver_acceptance_unchanged": True})
    with (out / "residual_thresholds.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(thresholds[0]))
        writer.writeheader(); writer.writerows(thresholds)
    shutil.copy2(__file__, out / "residual_plotting.py")
    _dump(out / "provenance.json", {"raw_results_sha256": original_hash,
        "source_sha256": _hash(__file__), "no_solver_reruns": True,
        "original_results_unchanged": True, "plots": [str(p)+".png" for p in outputs]})
    audit(outputs, out)
    return out


def audit(stems, out):
    scripts = Path(__file__).resolve().parents[1]
    qa = out / "figure_qa"
    qa.mkdir(exist_ok=True)
    jobs = [("source_preflight", [str(scripts / "validate_figure.py"), __file__, "--json"])]
    for stem in stems:
        jobs += [(stem.name + ".fonts", [str(scripts / "audit_pdf_text.py"), str(stem)+".pdf", "--min-pt", "5", "--json"]),
                 (stem.name + ".collisions", [str(scripts / "audit_figure_collisions.py"), str(stem)+".pdf", "--json"])]
    reports = []
    for name, arguments in jobs:
        result = subprocess.run([sys.executable, *arguments], capture_output=True, text=True,
                                encoding="utf-8", errors="strict",
                                env={**os.environ, "PYTHONUTF8": "1"})
        (qa / (name + ".json")).write_text(result.stdout, encoding="utf-8")
        reports.append({"check": name, "exit_code": result.returncode, "stderr": result.stderr})
    _dump(qa / "summary.json", reports)
    failures = [r for r in reports if r["exit_code"] != 0]
    if failures:
        raise RuntimeError("Inspect and fix figure QA: " + repr(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    print(render(parser.parse_args().directory))
