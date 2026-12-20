#!/usr/bin/env python3
"""Plot actual TT-DCA versus TT-sDGMRES Neumann measurements.

Figure contract: do the recorded runtime and common residual jointly support
a benefit from the DCA configuration? Three separate single-axis
quantitative figures show actual stop time, rho_G and Drazin error. All attempts survive in
CSV. Open points are unconverged returns, not equal-accuracy solution times.
No smoothing, interpolation, substituted timings, or author data are used.
Python/matplotlib only; 100 x 90 mm, editable PDF/SVG and PNG previews.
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

TARGET = 1e-8
SERIES = {
    "unpreconditioned": (r"TT-sDGMRES, $\ell=1$", "#0000ff", "^"),
    "dca": ("TT-DCA", "#000000", "D"),
    "preconditioned": (r"Exponential TT-sDGMRES (20/40)", "#c65a00", "o"),
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_run(run, role):
    completed = load_json(run/"completed.json")
    if completed.get("completed") is not True or completed.get("sources_unchanged") is not True:
        raise ValueError("Plot only completed runs with unchanged execution sources: "+str(run))
    manifest = load_json(run/"manifest.json")
    raw = load_json(run/"summary.json")
    expected = {(n, method) for n in manifest["grid"] for method in manifest["methods"]}
    seen, rows, hashes = set(), [], {}
    for entry in raw:
        key = entry["n"], entry["method"]
        if key in seen or key not in expected:
            raise ValueError("Duplicate or unexpected measured record")
        seen.add(key)
        record = run/("n%d_%s.json" % key)
        if load_json(record)["summary"] != entry:
            raise ValueError("Individual record differs from run summary")
        hashes[record.name] = digest(record)
        seconds = entry.get("algorithm_seconds")
        if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("A measured positive runtime is required; never invent failure time")
        returned = entry.get("returned_solution") is True
        rho = entry.get("constrained_relative_residual")
        if returned:
            for metric in ("constrained_relative_residual", "actual_relative_drazin_error"):
                value = entry.get(metric)
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                    raise ValueError("Log figure requires actual positive returned "+metric)
            if entry.get("target_met") is not (rho <= TARGET):
                raise ValueError("Target flag must refer to actual constrained residual rho_G")
            solution = run/("n%d_%s_solution.pt" % key)
            if not solution.is_file():
                raise ValueError("Missing claimed returned solution")
            hashes[solution.name] = digest(solution)
        elif entry.get("target_met") is True:
            raise ValueError("A missing solution cannot satisfy the residual target")
        if role == "baseline":
            series = None if entry["method"] == "amen" else "unpreconditioned"
        elif role == "new":
            if entry["method"] != "dca":
                raise ValueError("New formal run must contain the new solver alone")
            series = "dca"
        elif role == "preconditioned":
            if entry["method"] != "sdgmres":
                raise ValueError("Supplementary preconditioned run must contain sdgmres alone")
            series = "preconditioned"
        else:
            series = None
        resource_exit = entry.get("status") in {"resource_limit", "resource_exit", "memory_limit"}
        rows.append(dict(entry, dataset_role=role, plot_series=series,
                         resource_exit=resource_exit,
                         source_run=str(run), source_record=record.name,
                         plot_runtime=True if series else False,
                         plot_residual=returned if series else False,
                         plot_note=("context/pilot; excluded from requested curves, retained in CSV" if not series else
                                    "resource exit: runtime cross; returned residual is open X" if resource_exit and returned else
                                    "returned endpoint" if returned else
                                    "runtime cross; no residual coordinate; attempt retained")))
    if seen != expected:
        raise ValueError("Not all planned attempts have completed")
    snapshots = {}
    for relative, expected_hash in manifest.get("source_sha256", {}).items():
        source = run/"source_snapshot"/relative
        if not source.is_file() or digest(source) != expected_hash:
            raise ValueError("Execution snapshot missing or changed: "+relative)
        snapshots[relative] = expected_hash
    for filename in ("manifest.json", "summary.json", "completed.json"):
        hashes[filename] = digest(run/filename)
    for n in manifest["grid"]:
        filename = "n%d_problem.json" % n
        hashes[filename] = digest(run/filename)
    return manifest, rows, dict(run=str(run), source_sha256=hashes,
                               execution_snapshot_sha256=snapshots)


def configure_style():
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8.5, "axes.labelsize": 9,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
        "mathtext.fontset": "dejavusans", "axes.linewidth": .65,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.width": .6, "ytick.major.width": .6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def render(grid, rows, output):
    main = [row for row in rows if row["plot_series"]]
    lookup = {(row["n"], row["plot_series"]): row for row in main}
    active_series = {key:value for key,value in SERIES.items()
                     if any(row["plot_series"] == key for row in main)}
    if len(lookup) != len(grid)*len(active_series):
        raise ValueError("Expected one observed attempt per n and included method")
    stems = []
    for stem, metric, ylabel in [
        ("time_vs_n", "algorithm_seconds", "Recorded time (s)"),
        ("constrained_residual_vs_n", "constrained_relative_residual", r"Constrained residual $\rho_G$"),
        ("drazin_error_vs_n", "actual_relative_drazin_error", r"Drazin relative error $e_D$"),
    ]:
        fig, ax = plt.subplots(figsize=(100/25.4, 90/25.4))
        fig.subplots_adjust(left=.215, right=.965, bottom=.265,
                            top=.80 if len(active_series)==2 else .765)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=10)
        ax.set_xlim(min(grid)/1.16, max(grid)*1.16)
        ax.xaxis.set_major_locator(FixedLocator(grid))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: "%d" % value))
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        ax.grid(True, which="major", color="#cccccc", linewidth=.45)
        ax.grid(True, which="minor", axis="y", color="#e7e7e7", linewidth=.3)
        ax.set_axisbelow(True)
        ax.set_xlabel(r"$n$", labelpad=4)
        ax.set_ylabel(ylabel, labelpad=5)
        handles = [Line2D([], [], color=color, marker=marker, markersize=4.6,
                          linewidth=1, label=label) for label, color, marker in active_series.values()]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.205,.985),
                   borderaxespad=0, frameon=False, handlelength=2.2, labelspacing=.45)
        observed = []
        for series, (_, color, marker) in active_series.items():
            # A no-solution attempt breaks the line; it is never bridged.
            ys = [lookup[n, series].get(metric) if lookup[n, series]["returned_solution"]
                  and not lookup[n, series]["resource_exit"] else np.nan for n in grid]
            ax.plot(grid, ys, color=color, linewidth=1, zorder=2)
            for n in grid:
                row = lookup[n, series]
                if row["resource_exit"] or not row["returned_solution"]:
                    if metric == "algorithm_seconds":
                        actual = row[metric]
                        ax.plot(n, actual, color=color, marker="x", markersize=5.6,
                                markeredgewidth=1.2, linestyle="none", zorder=4)
                        observed.append(actual)
                        continue
                    if not row["returned_solution"]:
                        continue
                value = row[metric]
                observed.append(value)
                ax.plot(n, value, marker="X" if row["resource_exit"] else marker, color=color,
                        markerfacecolor=color if row["target_met"] else "white",
                        markersize=5.2,
                        markeredgewidth=.9, linestyle="none", zorder=3)
        if not observed:
            raise ValueError("No observed positive coordinates for requested plot")
        reference = metric != "algorithm_seconds"
        limits = observed+([TARGET] if reference else [])
        bottom = min(10**math.floor(math.log10(min(limits))), min(limits)/1.25)
        top = max(10**math.ceil(math.log10(max(limits))), max(limits)*1.25)
        if reference:
            bottom = min(bottom, TARGET*.3)
            ax.axhline(TARGET, color="#666666", linestyle=(0,(4,3)), linewidth=.8, zorder=1.5)
        ax.set_ylim(bottom, top)
        fig.text(.065,.12,r"Filled: $\rho_G\leq10^{-8}$; open: above target",fontsize=8)
        note = (r"Cross: resource exit; time includes setup" if not reference else
                r"Open X: candidate returned at resource exit")
        fig.text(.065,.065,note,fontsize=7.8)
        last_note = ("Recorded endpoints; one run per setting" if not reference else
                     "Dashed: metric reference; missing attempts in CSV")
        fig.text(.065,.015,last_note,fontsize=7.8)
        fig.canvas.draw()
        path = output/stem
        require_matplotlib_panel_alignment(fig,json_out=str(path)+".alignment.json",strict=True)
        fig.savefig(str(path)+".pdf")
        fig.savefig(str(path)+".svg")
        fig.savefig(str(path)+".png",dpi=600)
        fig.savefig(str(path)+".preview.png",dpi=300)
        plt.close(fig)
        stems.append(stem)
    return stems


def export_csv(rows, output):
    first = ["dataset_role","plot_series","n","d","method","status","returned_solution",
             "target_met","algorithm_seconds","preconditioner_setup_seconds",
             "solve_excluding_preconditioner_setup_seconds","constrained_relative_residual",
             "transformed_relative_residual","actual_relative_drazin_error","iterations",
             "final_rank","plot_runtime","plot_residual","plot_note","source_run","source_record"]
    extra = sorted(set().union(*(row.keys() for row in rows))-set(first))
    with (output/"measured_results.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream,fieldnames=first+extra)
        writer.writeheader()
        for row in rows:
            writer.writerow({key:json.dumps(value,ensure_ascii=False) if isinstance(value,(dict,list)) else value
                             for key,value in row.items()})


def run_qa(stems, output):
    qa = output/"figure_qa"
    qa.mkdir(exist_ok=True)
    calls = [("source",[sys.executable,str(SKILL/"validate_figure.py"),str(Path(__file__).resolve()),"--json"])]
    for stem in stems:
        calls.extend([
            (stem+"_fonts",[sys.executable,str(SKILL/"audit_pdf_text.py"),str(output/(stem+".pdf")),"--min-pt","5","--json"]),
            (stem+"_collisions",[sys.executable,str(SKILL/"audit_figure_collisions.py"),str(output/(stem+".pdf")),
                                "--json-out",str(qa/(stem+"_collision_details.json")),"--json"]),
        ])
    results = {}
    for name,command in calls:
        process = subprocess.run(command,capture_output=True,text=True,encoding="utf-8",
                                 env=dict(os.environ,PYTHONUTF8="1"))
        (qa/(name+".stdout.txt")).write_text(process.stdout,encoding="utf-8")
        (qa/(name+".stderr.txt")).write_text(process.stderr,encoding="utf-8")
        results[name] = dict(returncode=process.returncode,command=command)
    save_json(qa/"commands.json",results)
    failed = [name for name,result in results.items() if result["returncode"]]
    if failed:
        raise RuntimeError("Rendered figure QA requires attention: "+", ".join(failed))


def make_readme(rows, baseline, new, pilots, preconditioned):
    main = [r for r in rows if r["plot_series"]]
    outcomes = []
    for series in SERIES:
        subset = [r for r in main if r["plot_series"] == series]
        if not subset:
            continue
        outcomes.append("- %s: %d/%d returned; %d/%d meet rho_G<=1e-8; statuses: %s."
                        % (series,sum(r["returned_solution"] is True for r in subset),len(subset),
                           sum(r["target_met"] is True for r in subset),len(subset),
                           ", ".join(sorted({r["status"] for r in subset}))))
    return """# Measured Neumann TT-DCA comparison

The runtime, constrained-residual, and Drazin-error figures jointly assess
the observed DCA and TT-sDGMRES runs. All coordinates come from actual
local runs. They are recorded stop times/endpoints, not guaranteed times to
the same accuracy. This is one run per setting, with no statistical error bars.

Baseline: `%s`.
New TT-DCA run: `%s`.
Pilot runs retained only in CSV: `%s`.
Optional previous preconditioned run: `%s`.

%s

## Methods, metrics, and interpretation

The requested comparison is previous unpreconditioned TT-sDGMRES
(ell=1, maxit=200, sketch rows=400) versus the new TT implementation of
Sidi--Kanevsky Drazin-Chebyshev Acceleration (DCA, Algorithm 4.1, index1).
AMEn records are kept as source context in CSV but excluded from all curves.
If explicitly supplied, the previous exponential-preconditioned solver is a
third, separately labeled supplementary curve; it is not confused with the
unpreconditioned method. All included methods use identical recorded
Neumann A,b digests and target the same Drazin solution. DCA acts on the
original inconsistent A,b with x0=0. It does not use a known-nullspace
projection, SPD reformulation, sketch, or growing Arnoldi basis.

DCA uses the analytic positive spectral interval of the path-Neumann
operator. Every increment expression and solution update uses ordinary
source TT-round at the configured tolerance/cap. Its paper's untruncated
convergence theory is not asserted for the rank-limited TT implementation.
DCA checks the actual A-transformed residual at its configured interval;
TT-sDGMRES stops on a sketched A-transformed residual. These internal stop
rules differ; actual post-solve rho_G acceptance is common. Work per DCA
update and per Krylov step differs, so iteration counts are not equal work.

Common acceptance is rho_G=||(A+qq^T)x-(b-q(q^Tb))||_2/||b-q(q^Tb)||_2<=1e-8.
Filled symbols mean this target is met, and open symbols mean an actual
returned endpoint remains above it. The dashed residual line marks the target.
This does not assert that the Drazin solution error is also below 1e-8; the
CSV separately records that error, transformed residual, and null component.
The rho_G and reference-error diagnostics are computed after the solve and
never feed native stopping. On the error figure the dashed 1e-8 line is an
error reference only; marker fill still refers to rho_G, not solution error.

All runtime coordinates are actual algorithm_seconds. DCA includes every
recurrence action, TT-round, native convergence check and log write;
TT-sDGMRES includes its sketches, sample I/O and final reconstruction.
An optional preconditioned curve includes setup/applications. The
common problem assembly and offline diagnostics are excluded. A runtime cross
marks a resource-exit attempt, at its actual recorded time, whether or not a
partial candidate was returned. It is not a completed solve time. On the
residual figure, a returned resource-exit candidate is shown with an open X.
Missing solutions have no invented residual coordinate
and break lines; their full attempts, status and measured time remain in CSV.
No failed attempts are silently deleted. Unconverged baseline times must not
be described as equal-accuracy speedups against converged new times.

## Figure and source contract

The three standalone figures use Python/matplotlib, Arial, 100 x 90 mm, vector
PDF/SVG masters, 600 dpi PNGs and 300 dpi previews. Editable text is retained.
Source CSV includes every main/pilot attempt; provenance records manifests,
per-run/solution hashes, input digests, execution snapshots and plot source.
No data smoothing, interpolation, resampling, author measurements, or invented
timings are used. Single-axis alignment is N/A; font floor and collision
audits are run for each final PDF. Final visual review is separately recorded.
The generic source auditor's journal-width/TIFF warnings are intentional:
no specific journal submission dimensions were requested, and PDF/SVG are
the vector masters. Preserve the original run directories and numeric data.
""" % (baseline,new,", ".join(map(str,pilots)),preconditioned,"\n".join(outcomes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_run",type=Path)
    parser.add_argument("baseline_run",type=Path)
    parser.add_argument("--pilot",type=Path,action="append",default=[])
    parser.add_argument("--preconditioned-run",type=Path)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    new,baseline = args.new_run.resolve(),args.baseline_run.resolve()
    output = (args.output or new/"figures").resolve()
    bm,br,bp = load_run(baseline,"baseline")
    nm,nr,npv = load_run(new,"new")
    if bm["grid"] != nm["grid"] or bm["d"] != nm["d"]:
        raise ValueError("New and baseline grid/order must match")
    for n in nm["grid"]:
        old_input = load_json(baseline/("n%d_problem.json" % n))["input_sha256"]
        new_input = load_json(new/("n%d_problem.json" % n))["input_sha256"]
        if old_input != new_input:
            raise ValueError("New and baseline problem inputs differ at n=%d" % n)
    rows,provenance = br+nr,[bp,npv]
    if args.preconditioned_run:
        pref = args.preconditioned_run.resolve()
        pm,pr,pp = load_run(pref,"preconditioned")
        if pm["grid"] != nm["grid"] or pm["d"] != nm["d"]:
            raise ValueError("Supplementary preconditioned grid/order differs")
        for n in nm["grid"]:
            if load_json(pref/("n%d_problem.json" % n))["input_sha256"] != load_json(new/("n%d_problem.json" % n))["input_sha256"]:
                raise ValueError("Supplementary preconditioned inputs differ")
        rows.extend(pr)
        provenance.append(pp)
    for pilot in args.pilot:
        _,pr,pp = load_run(pilot.resolve(),"pilot")
        rows.extend(pr)
        provenance.append(pp)
    output.mkdir(parents=True,exist_ok=True)
    export_csv(rows,output)
    configure_style()
    stems = render(nm["grid"],rows,output)
    source = Path(__file__).resolve()
    shutil.copyfile(source,output/source.name)
    save_json(output/"provenance.json",dict(kind="actual_local_neumann_DCA_measurements",
        runs=provenance,plot_source=str(source),plot_source_sha256=digest(source),
        row_count=len(rows),plotted_row_count=sum(bool(r["plot_series"]) for r in rows),target=TARGET,
        common_target_metric="constrained_relative_residual",author_data_used=False,
        plotter_runs_solvers=False,interpolation=False,smoothing=False,
        repeat_count_per_setting=1,marker_fill="rho_G<=1e-8",
        missing_solution_policy="all resource exits: runtime cross; returned resource candidate: open X residual; missing residual absent; CSV preserved",
        context_AMEn_excluded_from_curves=True,
        supplementary_preconditioned_included=bool(args.preconditioned_run),
        timing="actual algorithm_seconds; recurrence/native checks or sketches/recovery included; shared assembly and final diagnostics excluded"))
    (output/"README.md").write_text(make_readme(rows,baseline,new,args.pilot,args.preconditioned_run),encoding="utf-8")
    run_qa(stems,output)
    print(json.dumps(dict(output=str(output),rows=len(rows),figures=stems),ensure_ascii=False))


if __name__ == "__main__":
    main()
