#!/usr/bin/env python3
"""Actual transformed backward error for DGMRES, TT-DGMRES and TT-sDGMRES.

Read a completed three-method comparison. Acceptance uses eta_D alone;
no known solution or relative-solution-error condition enters these figures.
Never render or launch QA before the timed numerical runs have completed.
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
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter, MaxNLocator
import numpy as np

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment

METRIC = "spectral_backward_error"
METHODS = {
    "dgmres": ("DGMRES", "#222222", "o", "-"),
    "tt_dgmres": ("TT-DGMRES", "#cc6b12", "s", "-."),
    "sdgmres": (r"TT-sDGMRES, $\ell=1$", "#1656b8", "^", "--"),
}
XAXES = {
    "iteration": ("iterations", r"Iteration $k$"),
    "wall_seconds": ("time", "Time (s)"),
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_data(run):
    manifest = read(run/"manifest.json")
    completion = read(run/"completed.json")
    if completion.get("completed") is not True:
        raise ValueError("Wait for all timed numerical solves to complete before rendering")
    if manifest.get("primary_metrics") != [METRIC]:
        raise ValueError("This figure set requires backward-error-only acceptance")
    if set(manifest.get("methods", [])) != set(METHODS):
        raise ValueError("Comparison manifest must explicitly identify all three methods")
    target = float(manifest["target"])
    if not 0 < target < 1:
        raise ValueError("Require the explicit common backward-error target")
    raw_summary, raw_points = read(run/"summary.json"), read(run/"trajectory.json")
    summaries = raw_summary if isinstance(raw_summary, list) else raw_summary["summary"]
    points = raw_points if isinstance(raw_points, list) else raw_points["trajectory"]
    summary_by_method = {}
    for summary in summaries:
        method = summary["method"]
        if method not in METHODS or method in summary_by_method:
            raise ValueError("Unexpected or duplicate method summary")
        eta = (summary.get("metrics") or {}).get(METRIC)
        target_met = finite_number(eta) and 0 <= eta <= target
        if finite_number(eta) and eta < 0:
            raise ValueError("Norm-based actual backward error cannot be negative")
        if summary.get("target_met") is not target_met:
            raise ValueError("Summary acceptance disagrees with actual backward error")
        summary_by_method[method] = dict(summary, calculated_target_met=target_met)
    if set(summary_by_method) != set(METHODS):
        raise ValueError("Require DGMRES, ordinary TT-DGMRES and TT-sDGMRES summaries")
    grouped = {method: [] for method in METHODS}
    checked = []
    for sequence, row in enumerate(points):
        method = row["method"]
        if method not in METHODS:
            raise ValueError("Only the three explicitly attributed methods may enter these figures")
        k, elapsed, eta = row["iteration"], row["wall_seconds"], row.get(METRIC)
        if not isinstance(k, int) or isinstance(k, bool) or k < 0:
            raise ValueError("Iteration must be the actual nonnegative correction dimension")
        if row.get("correction_dimension") is not None and row["correction_dimension"] != k:
            raise ValueError("Checkpoint iteration differs from its returned correction dimension")
        if not finite_number(elapsed) or elapsed < 0:
            raise ValueError("Use actual nonnegative cumulative wall time")
        if not finite_number(eta) or eta <= 0:
            raise ValueError("Log axes require a measured positive error; never add a pseudocount")
        target_met = eta <= target
        if row.get("target_met") is not target_met or row.get("backward_target_met") is not target_met:
            raise ValueError("Checkpoint flags disagree with actual backward-error-only acceptance")
        previous = grouped[method][-1] if grouped[method] else None
        if previous and (k < previous["iteration"] or elapsed < previous["wall_seconds"]):
            raise ValueError("A continuous solve must have nondecreasing counts and time")
        item = dict(row, source_sequence=sequence)
        grouped[method].append(item)
        checked.append(item)
    if not checked:
        raise ValueError("No usable actual monitored checkpoints; do not fabricate error coordinates")
    for method, subset in grouped.items():
        summary = summary_by_method[method]
        # Ordinary DGMRES may perform a look-ahead Arnoldi action. The shared
        # abscissa is its actual returned correction dimension, not raw actions.
        returned_source = "returned_correction_dimension"
        returned = summary.get(returned_source)
        if returned is None:
            returned_source = "last_actual_checkpoint"
            returned = subset[-1]["iteration"] if subset else 0
        if not isinstance(returned, int) or isinstance(returned, bool) or returned < 0:
            raise ValueError("Invalid returned correction dimension")
        summary["returned_correction_count"] = returned
        summary["returned_correction_count_source"] = returned_source
        if not subset:
            if summary["calculated_target_met"]:
                raise ValueError("An accepted result requires an actual supporting checkpoint")
            continue
        if summary.get("returned_solution") is True and subset[-1]["iteration"] != returned:
            raise ValueError("Final checkpoint differs from the returned correction dimension")
        elapsed = summary.get("algorithm_seconds")
        if finite_number(elapsed) and subset[-1]["wall_seconds"] > elapsed+max(.05, abs(elapsed)*1e-3):
            raise ValueError("Checkpoint time exceeds the recorded complete solve time")
    hashes = {name: sha(run/name) for name in ("manifest.json", "summary.json", "trajectory.json", "completed.json")}
    snapshots = {}
    for relative, expected in manifest.get("source_sha256", {}).items():
        path = run/"source_snapshot"/relative
        if not path.is_file() or sha(path) != expected:
            raise ValueError("Missing or changed numerical snapshot: "+relative)
        snapshots[relative] = expected
    if completion.get("sources_unchanged") is False:
        raise ValueError("Numerical implementation changed during the measured run")
    return manifest, target, checked, grouped, summary_by_method, dict(
        source_sha256=hashes, execution_snapshot_sha256=snapshots, completion=completion)


def configure_style():
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8, "axes.labelsize": 8,
        "axes.titlesize": 8.2, "xtick.labelsize": 7.8, "ytick.labelsize": 7.8,
        "legend.fontsize": 7.8, "mathtext.fontset": "dejavusans",
        "axes.linewidth": .65, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": .6, "ytick.major.width": .6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def marker_indices(length):
    if length <= 14:
        return list(range(length))
    return sorted({0, length-1, *np.linspace(0, length-1, 14, dtype=int).tolist()})


def legend_handles():
    return [Line2D([], [], color=color, linestyle=line, linewidth=1.05,
        marker=marker, markersize=3.6, markerfacecolor="white", markeredgewidth=.8, label=label)
        for label, color, marker, line in METHODS.values()]


def draw_axis(ax, xkey, grouped, target, summaries):
    ax.set_yscale("log", base=10)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    ax.yaxis.set_minor_formatter(NullFormatter())
    if xkey == "wall_seconds":
        ax.set_xscale("log", base=10)
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
        ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, min_n_ticks=2))
    ax.grid(True, which="major", axis="y", color="#dddddd", linewidth=.45)
    ax.set_axisbelow(True)
    observations, horizontal = [], []
    for method, (_, color, marker, line) in METHODS.items():
        rows = grouped[method]
        if not rows:
            continue
        xs, ys = [row[xkey] for row in rows], [row[METRIC] for row in rows]
        observations.extend(ys)
        horizontal.extend(xs)
        ax.plot(xs, ys, color=color, linestyle=line, linewidth=1.05,
            marker=marker, markersize=3.4, markerfacecolor="white", markeredgewidth=.8,
            markevery=marker_indices(len(rows)), zorder=3)
        if rows[-1]["target_met"]:
            ax.plot(xs[-1], ys[-1], color=color, marker=marker, markersize=4,
                markerfacecolor=color, markeredgewidth=.8, linestyle="none", zorder=4)
        elif summaries[method].get("status") == "resource_limit":
            ax.plot(xs[-1], ys[-1], color=color, marker="x", markersize=5,
                markeredgewidth=1, linestyle="none", zorder=4)
        if xkey == "iteration" and not rows[-1]["target_met"]:
            status = summaries[method].get("status")
            if status == "resource_limit":
                ax.annotate("RAM limit", xy=(xs[-1], ys[-1]), xytext=(5, -10),
                    textcoords="offset points", ha="left", va="top", fontsize=7, color=color)
            elif status == "iteration_limit":
                ax.annotate("%d-step limit"%rows[-1]["iteration"], xy=(xs[-1], ys[-1]), xytext=(-4, -1),
                    textcoords="offset points", ha="right", va="top", fontsize=7, color=color)
            elif status == "time_limit":
                ax.annotate("Time limit", xy=(xs[-1], ys[-1]), xytext=(-4, -10),
                    textcoords="offset points", ha="right", va="top", fontsize=7, color=color)
    values = observations+[target]
    low, high = min(values), max(values)
    ax.set_ylim(min(10**math.floor(math.log10(low)), low/1.3),
        max(10**math.ceil(math.log10(high)), high*1.3))
    left, right = min(horizontal), max(horizontal)
    span = max(right-left, right*.05, 1 if xkey=="iteration" else .01)
    if xkey == "wall_seconds":
        if left <= 0:
            raise ValueError("Actual positive wall times are required for the logarithmic time axis")
        ax.set_xlim(left/1.25, right*1.2)
    else:
        ax.set_xlim(left-span*.035, right+span*.055)
    ax.axhline(target, color="#8a8a8a", linestyle=(0, (3, 2)), linewidth=.7, zorder=2)
    ax.set_xlabel("Time (s, log scale)" if xkey == "wall_seconds" else XAXES[xkey][1], labelpad=3)
    ax.set_ylabel(r"Backward error $\eta_D$", labelpad=3)


def export(fig, path):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=str(path)+".alignment.json",
        overlay_svg=str(path)+".alignment.svg", tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    fig.savefig(str(path)+".pdf")
    fig.savefig(str(path)+".svg")
    fig.savefig(str(path)+".png", dpi=600)
    fig.savefig(str(path)+".preview.png", dpi=300)
    plt.close(fig)


def render(manifest, target, grouped, summaries, output):
    stems = []
    meta = r"Neumann: $n=%d$, $d=%d$"%(manifest["n"], manifest["d"])
    for xkey, (xstem, _) in XAXES.items():
        stem = "backward_error_vs_"+xstem
        fig, ax = plt.subplots(figsize=(3.503937008, 2.755905512))  # 89 x 70 mm.
        fig.subplots_adjust(left=.205, right=.965, bottom=.185, top=.77)
        draw_axis(ax, xkey, grouped, target, summaries)
        fig.text(.58, .975, meta, fontsize=8.2, ha="center", va="top")
        fig.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(.52, .91),
            ncol=3, frameon=False, handlelength=1.5, handletextpad=.5,
            columnspacing=1.0, fontsize=7.2)
        export(fig, output/stem)
        stems.append(stem)
    fig = plt.figure(figsize=(7.204724409, 3.031496063))  # 183 x 77 mm.
    gs = fig.add_gridspec(1, 2, left=.09, right=.975, bottom=.20, top=.76, wspace=.28)
    for index, xkey in enumerate(XAXES):
        ax = fig.add_subplot(gs[0, index])
        draw_axis(ax, xkey, grouped, target, summaries)
        ax.text(-.13, 1.035, "(%s)"%"ab"[index], transform=ax.transAxes,
            fontsize=8.5, fontweight="bold", ha="left", va="bottom")
    fig.text(.54, .975, meta, fontsize=9, ha="center", va="top")
    fig.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(.54, .91),
        ncol=3, frameon=False, handlelength=2.2, columnspacing=1.6)
    export(fig, output/"backward_error_overview")
    return stems+["backward_error_overview"]


def export_tables(points, summaries, output):
    first = ["method", "iteration", "wall_seconds", METRIC, "target_met", "backward_target_met",
        "transformed_relative_residual", "constrained_relative_residual"]
    extra = sorted(set().union(*(row.keys() for row in points))-set(first))
    with (output/"measured_trajectory.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=first+extra)
        writer.writeheader()
        for row in points:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                for key, value in row.items()})
    flat = [{**{key: value for key, value in summaries[m].items() if key!="metrics"},
        **(summaries[m].get("metrics") or {})} for m in METHODS]
    first = ["method", "status", "returned_correction_count", "completed_arnoldi_steps", "iterations",
        "representation_setup_seconds", "algorithm_seconds", METRIC, "target_met", "calculated_target_met"]
    extra = sorted(set().union(*(row.keys() for row in flat))-set(first))
    with (output/"measured_endpoints.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=first+extra)
        writer.writeheader()
        for row in flat:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                for key, value in row.items()})


def run_qa(stems, output):
    qa = output/"figure_qa"
    qa.mkdir(exist_ok=True)
    commands = [("source", [sys.executable, str(SKILL/"validate_figure.py"), str(Path(__file__).resolve()), "--json"])]
    for stem in stems:
        commands += [
            (stem+"_fonts", [sys.executable, str(SKILL/"audit_pdf_text.py"), str(output/(stem+".pdf")), "--min-pt", "5", "--json"]),
            (stem+"_collisions", [sys.executable, str(SKILL/"audit_figure_collisions.py"), str(output/(stem+".pdf")),
                "--json-out", str(qa/(stem+"_collision_details.json")), "--json"]),
        ]
    results = {}
    for name, command in commands:
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", env=dict(os.environ, PYTHONUTF8="1"))
        (qa/(name+".stdout.txt")).write_text(result.stdout, encoding="utf-8")
        (qa/(name+".stderr.txt")).write_text(result.stderr, encoding="utf-8")
        results[name] = dict(returncode=result.returncode, command=command)
    write(qa/"commands.json", results)
    if any(row["returncode"] for row in results.values()):
        raise RuntimeError("Source, font or collision QA requires attention")


def make_readme(run, manifest, target, summaries):
    outcome = []
    for method in METHODS:
        s = summaries[method]
        outcome.append("| %s | %s | %s | %s | %s | %s | %s |"%(method, s.get("status"),
            s["returned_correction_count"], s.get("representation_setup_seconds"), s.get("algorithm_seconds"),
            (s.get("metrics") or {}).get(METRIC), s["calculated_target_met"]))
    return """# Actual transformed backward-error comparison

Source run: `%s`. Neumann n=%s, d=%s, N=%s.
The sole stopping and evaluation target is eta_D <= %s for all three methods, with

    eta_D = ||A(b-Ax)||_2 / (||A||_2^2 ||x||_2 + ||Ab||_2).

This is a backward-accuracy requirement. It is not a relative solution-error
guarantee; no known Drazin solution is required to define this metric or
stop the algorithms. The plotted actual transformed residual is distinct
from a sketched or Hessenberg residual estimate. No relative-solution-error
criterion is added to the acceptance flags or endpoint markers.

| method | status | returned correction count | representation setup/s | monitored solve/s | eta_D | target met |
|---|---|---:|---:|---:|---:|---|
%s

Ordinary DGMRES explicitly stores full length-N vectors and an Arnoldi basis,
applies A matrix-free, and performs no TT truncation. Ordinary TT-DGMRES uses
TT cores and full orthogonalization. TT-sDGMRES uses TT cores and ell=1
incomplete orthogonalization. No global N-by-N matrix is assembled.
These are distinct representation/arithmetic models. Only the three explicitly
attributed method trajectories enter this figure set; no AMEn, DCA or
preconditioned result is used. If the comparison combines separately executed
methods on identical inputs, their source runs remain recorded in the run
manifest/provenance. The curves retain the original per-method clocks and
continuous histories; they are not described as one joint timed execution.

Every point is an actual recovered and evaluated checkpoint in one continuous
solve for each method. Iteration k is the returned correction-space dimension;
ordinary DGMRES's additional Arnoldi look-ahead, if present, is not a returned
solution correction. Raw Arnoldi counts remain in the endpoint CSV. Equal k
need not mean equal work or storage.

Time is actual cumulative wall_seconds after representation preparation.
All preceding monitoring, reconstruction, residual evaluation and checkpoint
saving work remains in this solve clock. Its checkpoint timestamp precedes
its own JSON/log emission; earlier logging is retained. Complete endpoint
algorithm_seconds also includes return overhead. The full-vector final curve
timestamp is updated after solve return; TT checkpoint timestamp policies are
recorded per source run, including any final log/audit/cleanup after the last
checkpoint. The table therefore uses complete algorithm_seconds for all three
methods rather than substituting their final plotted timestamps.
Representation setup is
reported separately, not silently included in the solve-time curve.
No reference-solution-error evaluation is used in this new backward-only run.

All recorded observations, including repeated final checkpoints, starting
errors and unmet targets, remain in the CSV and plotted polylines. No points
are smoothed, interpolated, jittered or replaced. Markers can be spaced for
legibility while the line uses every point. A filled terminal marker means
the actual eta_D target is met. An unmet resource exit has an additional cross
and label; a resource_limit status is not mathematical nonconvergence. An
unmet iteration-budget endpoint is labeled explicitly. An earlier unusable
failure has no invented logarithmic coordinate. No equal-accuracy speedup is
reported when either method fails the common target.

The time horizontal axis uses a logarithmic scale so the complete ordinary-TT
run and the shorter successful runs remain readable together; no times are
changed, offset or removed. The iteration horizontal axis remains linear.
The two standalone figures are 89 x 70 mm; the 1x2 overview is 183 x 77 mm.
Exports include editable PDF/SVG, PNG at 600 dpi and preview at 300 dpi. The
overview passes a strict 1.5 pt rendered panel-alignment gate. Final PDFs
receive 5 pt glyph-floor and collision audits, followed by visual inspection.
Source-file hashes, numerical snapshots, CSV tables and QA logs are retained.
Each setting is one measured run, without inferred statistical uncertainty.
"""%(run, manifest["n"], manifest["d"], manifest.get("N", manifest["n"]**manifest["d"]), target, "\n".join(outcome))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    manifest, target, points, grouped, summaries, sources = load_data(run)
    output = (args.output or run/"figures").resolve()
    output.mkdir(parents=True, exist_ok=True)
    export_tables(points, summaries, output)
    configure_style()
    stems = render(manifest, target, grouped, summaries, output)
    source = Path(__file__).resolve()
    shutil.copyfile(source, output/source.name)
    write(output/"provenance.json", dict(kind="continuous_monitored_backward_only_three_method_comparison",
        run=str(run), source=sources, source_manifest=manifest,
        plot_source=str(source), plot_source_sha256=sha(source),
        point_count=len(points), points_per_method={m: len(grouped[m]) for m in METHODS},
        primary_metrics=[METRIC], target=target, relative_solution_error_required=False,
        known_reference_solution_required=False, continuous_run_per_method=True,
        independent_capped_runs=False, representation_setup_excluded_from_solve_clock=True,
        time_field="wall_seconds", all_monitor_recovery_evaluation_costs_retained=True,
        time_axis_scale="log10", iteration_axis_scale="linear",
        all_checkpoints_used=True, display_markers_spaced_only=True,
        initial_overshoots_and_unconverged_endpoints_retained=True,
        smoothing=False, synthetic_points=False, author_measurements_used=False,
        baseline="full-vector DGMRES; no TT truncation; explicit global vectors; matrix-free A",
        ordinary_tt="TT-DGMRES; full orthogonalization; tensor-train arithmetic",
        randomized="TT-sDGMRES; ell=1; tensor-train arithmetic"))
    (output/"README.md").write_text(make_readme(run, manifest, target, summaries), encoding="utf-8")
    run_qa(stems, output)
    print(json.dumps(dict(output=str(output), checkpoints=len(points), figures=stems), ensure_ascii=False))


if __name__ == "__main__":
    main()
