#!/usr/bin/env python3
"""Plot the actual Neumann AMEn / TT-sDGMRES runs after all solves finish.

Figure contract: compare local elapsed solve time at the common constrained
residual target, with separate Drazin-error and residual checks. Four compact
single-axis quantitative line figures use Python/matplotlib only. All measured
attempts remain in CSV. Missing solutions break curves, never create timings.
No interpolation, smoothing, resampling, or substituted author measurements.
Exports: editable PDF/SVG, 600 dpi PNG, 300 dpi preview, source CSV and hashes.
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
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
import numpy as np

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment

METHODS = {
    "sdgmres": (r"TT-sDGMRES, $\ell=1$", "#0000ff", "^"),
    "amen": ("AMEn", "#000000", "D"),
}
TARGET = 1e-8
METRICS = {
    "constrained_relative_residual": (r"Constrained residual $\rho_G$", "||Gx-f||_2 / ||f||_2"),
    "actual_relative_drazin_error": (r"Drazin relative error $e_D$", "||x-x_D||_2 / ||x_D||_2"),
    "transformed_relative_residual": (r"Transformed residual $\rho_D$", "||Ab-A^2x||_2 / ||Ab||_2"),
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_run(run):
    # A complete run is required so plotting does not compete with solve timing.
    completed = load_json(run / "completed.json")
    if completed.get("completed") is False or completed.get("sources_unchanged") is False:
        raise ValueError("The run is incomplete or its execution sources changed")
    manifest = load_json(run / "manifest.json")
    if set(manifest["methods"]) != set(METHODS):
        raise ValueError("Expected exactly sdgmres and amen")
    expected = [(n, method) for n in manifest["grid"] for method in manifest["methods"]]
    raw = load_json(run / "summary.json")
    seen, source_hashes = {}, {}
    for item in raw:
        key = (item["n"], item["method"])
        if key in seen or key not in expected:
            raise ValueError("Duplicate or unexpected run: %r" % (key,))
        source = run / ("n%d_%s.json" % key)
        if load_json(source)["summary"] != item:
            raise ValueError("Individual record and summary disagree: " + source.name)
        source_hashes[source.name] = digest(source)
        if item["d"] != manifest["d"]:
            raise ValueError("Inconsistent tensor order")
        elapsed = item.get("algorithm_seconds")
        if not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("Invalid measured algorithm time")
        returned = item.get("returned_solution") is True
        resource_exit = item["status"] in {"resource_limit", "memory_limit", "resource_exit"}
        if returned:
            for metric in METRICS:
                value = item.get(metric)
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                    raise ValueError("A log figure requires positive measured %s; do not replace zero with a fabricated floor" % metric)
            for metric in ("relative_nullspace_component", "original_relative_residual"):
                value = item.get(metric)
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError("Invalid measured " + metric)
            if item["target_met"] is not (item["constrained_relative_residual"] <= TARGET):
                raise ValueError("target_met must refer to rho_G, not rho_D")
            if item["solution_target_met"] is not (item["actual_relative_drazin_error"] <= TARGET):
                raise ValueError("solution_target_met disagrees with e_D")
            solution = run / ("n%d_%s_solution.pt" % key)
            if not solution.is_file():
                raise ValueError("Missing returned solution file: " + solution.name)
            source_hashes[solution.name] = digest(solution)
        else:
            if item.get("target_met") not in (None, False):
                raise ValueError("A missing solution cannot be accepted as converged")
        plot_eligible = returned and not resource_exit
        seen[key] = dict(item, plot_eligible=plot_eligible,
                         plot_note="returned solution" if plot_eligible else "omitted; no successful returned solve",
                         source_record=source.name)
    missing = [key for key in expected if key not in seen]
    if missing:
        raise RuntimeError("Run is incomplete: %r" % missing)
    for name in ("manifest.json", "summary.json", "completed.json"):
        source_hashes[name] = digest(run / name)
    log = run.parent / (run.name + ".log")
    if log.is_file():
        source_hashes["../" + log.name] = digest(log)
    snapshots = {}
    snapshot = run / "source_snapshot"
    if snapshot.is_dir():
        for source in sorted(snapshot.rglob("*.py")):
            snapshots[str(source.relative_to(snapshot)).replace("\\", "/")] = digest(source)
    for name, expected_hash in manifest.get("source_sha256", {}).items():
        candidates = [value for path, value in snapshots.items()
                      if path == name or Path(path).name == Path(name).name]
        if expected_hash not in candidates:
            raise ValueError("Execution snapshot not found or changed: " + name)
    return manifest, [seen[key] for key in expected], source_hashes, snapshots, completed


def configure_style():
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8.5, "axes.labelsize": 9,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
        "mathtext.fontset": "dejavusans", "axes.linewidth": 0.65,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def new_axis(grid, ylabel):
    # 100 x 82 mm, with a compact two-method legend and one short status key.
    fig, ax = plt.subplots(figsize=(3.937007874, 3.228346457))
    fig.subplots_adjust(left=0.215, right=0.965, bottom=0.26, top=0.79)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=10)
    ax.set_xlim(min(grid) / 1.16, max(grid) * 1.16)
    ax.xaxis.set_major_locator(FixedLocator(grid))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: "%d" % value))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    ax.grid(True, which="major", color="#cccccc", linewidth=0.45)
    ax.grid(True, which="minor", axis="y", color="#e7e7e7", linewidth=0.3)
    ax.set_axisbelow(True)
    ax.set_xlabel(r"$n$", labelpad=4)
    ax.set_ylabel(ylabel, labelpad=5)
    handles = [Line2D([], [], color=color, marker=marker, markersize=4.6,
                      linewidth=1, label=label) for label, color, marker in METHODS.values()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.205, 0.985),
               borderaxespad=0, frameon=False, handlelength=2.2, labelspacing=0.45)
    return fig, ax


def export(fig, path):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=str(path) + ".alignment.json", strict=True)
    fig.savefig(str(path) + ".pdf")
    fig.savefig(str(path) + ".svg")
    fig.savefig(str(path) + ".png", dpi=600)
    fig.savefig(str(path) + ".preview.png", dpi=300)
    plt.close(fig)


def render(manifest, rows, output):
    grid = manifest["grid"]
    lookup = {(row["n"], row["method"]): row for row in rows}
    specifications = [
        ("time_vs_n", "algorithm_seconds", "Recorded time (s)", False),
        ("drazin_error_vs_n", "actual_relative_drazin_error", METRICS["actual_relative_drazin_error"][0], True),
        ("constrained_residual_vs_n", "constrained_relative_residual", METRICS["constrained_relative_residual"][0], True),
        ("transformed_residual_vs_n", "transformed_relative_residual", METRICS["transformed_relative_residual"][0], True),
    ]
    for stem, metric, ylabel, reference_line in specifications:
        fig, ax = new_axis(grid, ylabel)
        measured = []
        for method, (_, color, marker) in METHODS.items():
            ys = [lookup[n, method][metric] if lookup[n, method]["plot_eligible"] else np.nan for n in grid]
            ax.plot(grid, ys, color=color, linewidth=1, zorder=2)
            for n in grid:
                row = lookup[n, method]
                if not row["plot_eligible"]:
                    continue
                value = row[metric]
                measured.append(value)
                ax.plot(n, value, marker=marker, color=color,
                        markerfacecolor=color if row["target_met"] else "white",
                        markersize=5.4 if method == "sdgmres" else 4.3,
                        markeredgewidth=0.9, linestyle="none", zorder=3)
        if not measured:
            raise ValueError("No returned solution available for the requested figures")
        limits = measured + ([TARGET] if reference_line else [])
        top = max(10 ** math.ceil(math.log10(max(limits))), max(limits) * 1.25)
        if reference_line:
            top = max(top, TARGET * 1.5)
            ax.axhline(TARGET, color="#666666", linestyle=(0, (4, 3)), linewidth=0.8, zorder=1.5)
        bottom = min(10 ** math.floor(math.log10(min(limits))), min(limits) / 1.2)
        if reference_line:
            bottom = min(bottom, TARGET * 0.3)
        ax.set_ylim(bottom, top)
        fig.text(0.065, 0.085, r"Filled: $\rho_G\leq10^{-8}$; open: above target", fontsize=8)
        note = (r"Dashed: $10^{-8}$ reference for the plotted metric" if reference_line
                else "Recorded times include unconverged returns")
        fig.text(0.065, 0.025, note, fontsize=7.8)
        export(fig, output / stem)
    return [item[0] for item in specifications]


def export_csv(rows, output):
    first = ["n", "d", "method", "status", "returned_solution", "target_met", "solution_target_met",
             "algorithm_seconds", "constrained_relative_residual", "transformed_relative_residual",
             "actual_relative_drazin_error", "relative_nullspace_component", "original_relative_residual",
             "iterations", "iteration_kind", "final_rank", "diagnostic_seconds", "plot_eligible", "plot_note", "source_record"]
    extra = sorted(set().union(*(row.keys() for row in rows)) - set(first))
    with (output / "measured_results.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=first + extra)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})


def run_qa(stems, output):
    qa = output / "figure_qa"
    qa.mkdir(exist_ok=True)
    calls = [("source", [sys.executable, str(SKILL / "validate_figure.py"), str(Path(__file__).resolve()), "--json"])]
    for stem in stems:
        calls.extend([
            (stem + "_fonts", [sys.executable, str(SKILL / "audit_pdf_text.py"), str(output / (stem + ".pdf")), "--min-pt", "5", "--json"]),
            (stem + "_collisions", [sys.executable, str(SKILL / "audit_figure_collisions.py"), str(output / (stem + ".pdf")),
                                    "--json-out", str(qa / (stem + "_collision_details.json")), "--json"]),
        ])
    results = {}
    for name, command in calls:
        process = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                                 env=dict(os.environ, PYTHONUTF8="1"))
        (qa / (name + ".stdout.txt")).write_text(process.stdout, encoding="utf-8")
        (qa / (name + ".stderr.txt")).write_text(process.stderr, encoding="utf-8")
        results[name] = {"returncode": process.returncode, "command": command}
    save_json(qa / "commands.json", results)
    failed = [name for name, result in results.items() if result["returncode"]]
    if failed:
        raise RuntimeError("Rendered figure QA requires attention: " + ", ".join(failed))


def make_readme(manifest, rows, run):
    returned = sum(row["returned_solution"] is True for row in rows)
    passed = sum(row["target_met"] is True for row in rows)
    solution_passed = sum(row["solution_target_met"] is True for row in rows)
    outcomes = []
    for method in METHODS:
        subset = [row for row in rows if row["method"] == method]
        outcomes.append("* %s: %d/%d meet rho_G<=1e-8; %d/%d meet e_D<=1e-8; native statuses: %s."
                        % (method, sum(row["target_met"] is True for row in subset), len(subset),
                           sum(row["solution_target_met"] is True for row in subset), len(subset),
                           ", ".join(sorted({row["status"] for row in subset}))))
    outcome_text = "\n".join(outcomes)
    return f"""# Neumann: actual local AMEn and TT-sDGMRES comparison

Source run: `{run}`. Grid = {manifest['grid']}, d = {manifest['d']}.
All {len(rows)} attempted runs are preserved in the CSV; {returned} returned
solutions, of which {passed} satisfy the common constrained-residual target.
Only {solution_passed} of the {len(rows)} endpoints satisfy e_D<=1e-8.

{outcome_text}

The open TT-sDGMRES points are recorded time spent until an unsuccessful stop,
not measured time to the common accuracy. A time-limit stop with an actual
returned candidate remains visible with its actual metrics and open symbol.
Residual-qualified AMEn points do not imply Drazin solution error below 1e-8.

## Methods and target

TT-sDGMRES uses ell=1, the recorded TTStack outer sketch, ordinary TT-round
with rank cap 30, and STTA for final recovery. AMEn uses the recorded source
fallback implementation on G=A+q q^T, f=b-q(q^T b), with ||q||=1 and Aq=0.
These methods target the same zero-mean Drazin solution x_D. The manifest and
saved execution sources are authoritative for all run settings.

The common acceptance metric is rho_G=||Gx-f||_2/||f||_2 <= 1e-8.
It is not the transformed residual rho_D=||Ab-A^2x||_2/||Ab||_2.
The separate Drazin error is e_D=||x-x_D||_2/||x_D||_2. The CSV also records
|q^T x|/||x||, because rho_D alone cannot detect a spurious nullspace component.
The original residual ||b-Ax||/||b|| is retained in the CSV, but is not used as
a Drazin-convergence criterion for an incompatible original right-hand side.

## Reading the four figures

* `time_vs_n`: actual native-stop algorithm time; no-return/resource-exit
  attempts are omitted from the plot and retained in the CSV with their status.
* `drazin_error_vs_n`: actual relative error against the known Drazin reference.
* `constrained_residual_vs_n`: the common residual rho_G used for acceptance.
* `transformed_residual_vs_n`: diagnostic rho_D, not an alternative label for rho_G.

Across all four plots, filled symbols mean rho_G<=1e-8 and open symbols mean
rho_G>1e-8. Grey dashed lines on the three accuracy plots mark 1e-8; only the
rho_G line defines the common residual acceptance test. The separate e_D
threshold is recorded by `solution_target_met`. Thus a filled runtime marker
does not by itself guarantee e_D<=1e-8. Time ratios must not be described as
equal-Drazin-accuracy speedups unless the corresponding actual errors support it.

Missing solutions break curves, and no line bridges a missing grid point.
All returned observations are plotted at their recorded values. No smoothing,
interpolation, statistical error bars, author timings, or substituted endpoints
are used. Krylov iterations and AMEn sweeps are different units; both appear in
the CSV with `iteration_kind` and are never combined on a common step axis.

Timing follows the runner's `algorithm_seconds`, including its necessary
preparation and final recovery. Offline diagnostic time is reported separately.
Reference solutions are used only for diagnostic evaluation, not by the plotter
or as an input to either numerical solve. This is one local run per setting,
not a statistical claim about runtime or robustness.

## Provenance and figure checks

`measured_results.csv` preserves all measured fields. `provenance.json` records
input, returned solution, execution snapshot, and plotting-source SHA-256 values.
No input data or solver files are modified. Figures are 100 x 82 mm standalone
single-axis line plots. Editable PDF/SVG and 600 dpi PNG are supplied, with
300 dpi previews. Alignment auditing is N/A for single-axis figures. The
5 pt rendered-font floor and PDF collision audits are run on every final figure;
their results are in `figure_qa/`. Final direct visual review is additionally
required and recorded separately. Generic source-preflight warnings about
100 mm width and absent TIFF are intentional: PDF/SVG are the vector masters,
and no particular journal submission-size contract was requested.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    output = (args.output or run / "figures").resolve()
    manifest, rows, sources, snapshots, completed = load_run(run)
    output.mkdir(parents=True, exist_ok=True)
    export_csv(rows, output)
    configure_style()
    stems = render(manifest, rows, output)
    source = Path(__file__).resolve()
    shutil.copyfile(source, output / source.name)
    save_json(output / "provenance.json", {
        "kind": "actual_local_neumann_solver_measurements", "input_run": str(run),
        "author_data_used": False, "plotter_runs_solvers": False,
        "target": TARGET, "common_target_metric": "constrained_relative_residual",
        "metric_definitions": {key: value[1] for key, value in METRICS.items()},
        "source_sha256": sources, "execution_snapshot_sha256": snapshots,
        "plot_source": str(source), "plot_source_sha256": digest(source),
        "manifest": manifest, "completed": completed, "row_count": len(rows),
        "marker_fill": "constrained residual rho_G target on every figure",
        "missing_point_policy": "No solution or resource exit omitted from plots, retained in CSV; break lines",
        "repeat_count_per_setting": 1, "smoothing": False, "interpolation": False,
    })
    (output / "README.md").write_text(make_readme(manifest, rows, run), encoding="utf-8")
    run_qa(stems, output)
    print(json.dumps({"output": str(output), "records": len(rows), "figures": stems}, ensure_ascii=False))


if __name__ == "__main__":
    main()
