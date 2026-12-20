#!/usr/bin/env python3
"""Plot actual co-run Neumann TT-DCA / TT-DGMRES / TT-sDGMRES data.

Figure contract: compare recorded runtime together with attained residual and
Drazin error. Three standalone quantitative axes, Python/matplotlib only,
100x90 mm, vector PDF/SVG and PNG previews. All measured attempts stay in CSV.
Unconverged or interrupted times are not equal-accuracy solution times.
No solver runs, smoothing, synthetic timings or author measurements occur.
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
METHODS = {
    "dca": ("TT-DCA", "#00836d", "D"),
    "tt_dgmres": ("TT-DGMRES, full orthogonalization", "#555555", "s"),
    "sdgmres": (r"TT-sDGMRES, $\ell=1$", "#0000ff", "^"),
}
INTERRUPTED = {"resource_limit", "resource_exit", "memory_limit", "error", "time_limit"}
METRICS = {
    "constrained_relative_residual": ("constrained_residual_vs_n", r"Constrained residual $\rho_G$"),
    "actual_relative_drazin_error": ("drazin_error_vs_n", r"Drazin relative error $e_D$"),
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_run(run, requested_grid=None, allow_partial=False):
    manifest = load_json(run/"manifest.json")
    if set(manifest["methods"]) != set(METHODS):
        raise ValueError("Expected only dca, tt_dgmres and sdgmres in this co-run")
    complete_path = run/"completed.json"
    completion = load_json(complete_path) if complete_path.is_file() else {}
    fully_completed = completion.get("completed") is True
    if not fully_completed and not allow_partial:
        raise ValueError("Run incomplete: wait for all solves, or explicitly select a completed partial grid")
    if completion.get("sources_unchanged") is False:
        raise ValueError("Execution sources changed during the run")
    raw = load_json(run/"summary.json")
    expected = {(n, method) for n in manifest["grid"] for method in METHODS}
    seen, rows, hashes = set(), [], {}
    for entry in raw:
        key = entry["n"], entry["method"]
        if key in seen or key not in expected:
            raise ValueError("Duplicate or unexpected completed attempt: "+str(key))
        seen.add(key)
        if entry.get("d") != manifest["d"]:
            raise ValueError("Recorded tensor order differs from run manifest")
        record = run/("n%d_%s.json" % key)
        if load_json(record)["summary"] != entry:
            raise ValueError("Individual record differs from cumulative summary")
        hashes[record.name] = digest(record)
        if entry.get("input_problem_unchanged") is False:
            raise ValueError("A solver mutated the shared input problem")
        elapsed = entry.get("algorithm_seconds")
        if not isinstance(elapsed, (int,float)) or not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("Require actual positive measured elapsed time")
        returned = entry.get("returned_solution") is True
        if returned:
            for metric in METRICS:
                value = entry.get(metric)
                if not isinstance(value,(int,float)) or not math.isfinite(value) or value <= 0:
                    raise ValueError("Require positive actual value for logarithmic "+metric)
            if entry.get("target_met") is not (entry["constrained_relative_residual"] <= TARGET):
                raise ValueError("Common acceptance must refer to rho_G")
            if entry.get("solution_target_met") is not (entry["actual_relative_drazin_error"] <= TARGET):
                raise ValueError("Solution-error acceptance flag disagrees with data")
            solution = run/("n%d_%s_solution.pt" % key)
            if not solution.is_file():
                raise ValueError("Missing claimed returned solution file")
            hashes[solution.name] = digest(solution)
        elif entry.get("target_met") is True:
            raise ValueError("No returned solution can be accepted")
        rows.append(dict(entry, source_record=record.name, source_run=str(run),
                         interrupted=entry.get("status") in INTERRUPTED))
    fully_observed = [n for n in manifest["grid"] if all((n,m) in seen for m in METHODS)]
    if fully_completed and seen != expected:
        raise ValueError("Completed run is missing planned attempts")
    if requested_grid:
        grid = list(requested_grid)
        if len(set(grid)) != len(grid) or any(n not in fully_observed for n in grid):
            raise ValueError("Each requested n must have all three completed attempts")
    elif fully_completed:
        if seen != expected:
            raise ValueError("Completed run is missing planned attempts")
        grid = list(manifest["grid"])
    else:
        grid = fully_observed
    if not grid:
        raise ValueError("No grid point has all three completed attempts yet")
    grid.sort()
    for row in rows:
        row["included_grid"] = row["n"] in grid
        row["plot_note"] = ("outside selected complete grid; retained in CSV" if not row["included_grid"] else
                            "interrupted endpoint; actual time/candidate retained" if row["interrupted"] else
                            "returned endpoint" if row["returned_solution"] else
                            "no solution; time cross only; no fabricated residual")
    snapshots = {}
    for relative, expected_hash in manifest.get("source_sha256",{}).items():
        source = run/"source_snapshot"/relative
        if not source.is_file() or digest(source) != expected_hash:
            raise ValueError("Execution snapshot missing or changed: "+relative)
        snapshots[relative] = expected_hash
    for filename in ("manifest.json","summary.json"):
        hashes[filename] = digest(run/filename)
    if complete_path.is_file():
        hashes[complete_path.name] = digest(complete_path)
    for n in {r["n"] for r in rows}:
        filename = "n%d_problem.json" % n
        hashes[filename] = digest(run/filename)
    provenance = dict(run=str(run), source_sha256=hashes,
        execution_snapshot_sha256=snapshots, completion=completion,
        complete_run=fully_completed, selected_grid=grid,
        partial_grid_policy="only n with all three completed attempts; all other observations retained in CSV")
    return manifest, grid, rows, provenance


def configure_style():
    plt.rcParams.update({
        "font.family":"Arial", "font.size":8.5, "axes.labelsize":9,
        "xtick.labelsize":8.5, "ytick.labelsize":8.5, "legend.fontsize":8.5,
        "mathtext.fontset":"dejavusans", "axes.linewidth":.65,
        "xtick.direction":"in", "ytick.direction":"in",
        "xtick.major.width":.6, "ytick.major.width":.6,
        "pdf.fonttype":42, "ps.fonttype":42, "svg.fonttype":"none",
        "figure.facecolor":"white", "savefig.facecolor":"white",
    })


def render(grid, rows, output, dimension):
    selected = [r for r in rows if r["included_grid"]]
    lookup = {(r["n"],r["method"]):r for r in selected}
    if len(lookup) != len(grid)*len(METHODS):
        raise ValueError("Need exactly three completed attempts at each plotted n")
    stems = []
    figures = [("algorithm_seconds","time_vs_n","Recorded time (s)"),
               *[(key,*value) for key,value in METRICS.items()]]
    for metric, stem, ylabel in figures:
        fig,ax = plt.subplots(figsize=(100/25.4,90/25.4))
        fig.subplots_adjust(left=.215,right=.965,bottom=.265,top=.765)
        ax.set_xscale("log",base=2)
        ax.set_yscale("log",base=10)
        ax.set_xlim(min(grid)/1.16,max(grid)*1.16)
        ax.xaxis.set_major_locator(FixedLocator(grid))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value,pos:"%d"%value))
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.yaxis.set_minor_locator(LogLocator(base=10,subs=np.arange(2,10)))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(True,which="major",color="#cccccc",linewidth=.45)
        ax.grid(True,which="minor",axis="y",color="#e7e7e7",linewidth=.3)
        ax.set_axisbelow(True)
        ax.set_xlabel(r"$n$",labelpad=4)
        ax.set_ylabel(ylabel,labelpad=5)
        handles = [Line2D([],[],color=color,marker=marker,markersize=4.6,
                         linewidth=1,label=label) for label,color,marker in METHODS.values()]
        fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.205,.985),
                   borderaxespad=0,frameon=False,handlelength=2.2,labelspacing=.45)
        observed = []
        for method,(_,color,marker) in METHODS.items():
            values = [lookup[n,method].get(metric) if lookup[n,method]["returned_solution"]
                      and not lookup[n,method]["interrupted"] else np.nan for n in grid]
            ax.plot(grid,values,color=color,linewidth=1.15 if method=="sdgmres" else 1,zorder=2)
            for n in grid:
                row = lookup[n,method]
                if metric == "algorithm_seconds" and (row["interrupted"] or not row["returned_solution"]):
                    value = row[metric]
                    ax.plot(n,value,color=color,marker="x",markersize=5.6,
                            markeredgewidth=1.2,linestyle="none",zorder=4)
                elif not row["returned_solution"]:
                    continue
                else:
                    value = row[metric]
                    ax.plot(n,value,marker="X" if row["interrupted"] else marker,
                            color=color,markerfacecolor=color if row["target_met"] else "white",
                            markersize=5.2,markeredgewidth=.9,linestyle="none",zorder=3)
                observed.append(value)
        if not observed:
            raise ValueError("No positive measured coordinates for "+metric)
        reference = metric != "algorithm_seconds"
        limits = observed+([TARGET] if reference else [])
        lower = min(10**math.floor(math.log10(min(limits))),min(limits)/1.25)
        upper = max(10**math.ceil(math.log10(max(limits))),max(limits)*1.25)
        if reference:
            lower = min(lower,TARGET*.3)
            ax.axhline(TARGET,color="#666666",linestyle=(0,(4,3)),linewidth=.8,zorder=1.5)
        ax.set_ylim(lower,upper)
        fig.text(.065,.12,r"Filled: $\rho_G\leq10^{-8}$; open: above target",fontsize=8)
        fig.text(.065,.065,"Cross: interrupted/failed recorded endpoint" if not reference else
                 "Open X: candidate returned at interruption",fontsize=7.8)
        fig.text(.065,.015,"One run per setting; N = n^%d"%dimension if not reference else
                 "Dashed: metric reference; missing attempts in CSV",fontsize=7.8)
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


def export_csv(rows,path):
    first = ["n","d","method","status","returned_solution","target_met","algorithm_seconds",
             "constrained_relative_residual","transformed_relative_residual","actual_relative_drazin_error",
             "iterations","final_rank","included_grid","interrupted","plot_note","source_record"]
    extra = sorted(set().union(*(r.keys() for r in rows))-set(first))
    with path.open("w",newline="",encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream,fieldnames=first+extra)
        writer.writeheader()
        for row in rows:
            writer.writerow({key:json.dumps(value,ensure_ascii=False) if isinstance(value,(dict,list)) else value
                             for key,value in row.items()})


def run_qa(stems,output):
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
        raise RuntimeError("Rendered figure QA needs attention: "+", ".join(failed))


def make_readme(run,manifest,grid,rows,provenance):
    outcomes = []
    for method in METHODS:
        data = [r for r in rows if r["method"]==method and r["included_grid"]]
        outcomes.append("- %s: %d/%d returned; %d/%d meet rho_G<=1e-8; statuses: %s." %
            (method,sum(r["returned_solution"] is True for r in data),len(data),
             sum(r["target_met"] is True for r in data),len(data),
             ", ".join(sorted({r["status"] for r in data}))))
    return """# Actual Neumann three-method comparison

The scientific question is whether TT-DCA, ordinary fully orthogonal
TT-DGMRES, or randomized ell=1 TT-sDGMRES offers a better measured
time/attained-accuracy outcome on the same original singular inconsistent
Neumann A,b. All coordinates are actual local solves from one co-run.
No AMEn, projected SPD reformulation or preconditioner is included.

Run: `%s`.
Selected complete grid: `%s`; tensor order: `%s`.
Full run complete: `%s`.

%s

Every completed attempt remains in measured_results.csv. In explicit partial
mode, only n for which all three attempts completed are plotted; observations
from other n remain in CSV. Missing solutions have actual recorded stop times
but no invented residual/error coordinate, and break curves. No failed attempt
is silently dropped. A cross marks a resource/time/error interruption; if a
candidate was returned its measured residual/error is shown as open X.

## Metrics and interpretation

Common post-solve acceptance is
rho_G=||(A+qq^T)x-(b-q(q^Tb))||_2/||b-q(q^Tb)||_2<=1e-8.
Filled markers meet this target; open markers do not. The exact manufactured
Drazin target is used only by post-solve error diagnostics. On the Drazin-error
figure, the dashed 1e-8 line is an error reference; marker fill still refers
to rho_G, not to the error. These are distinct measurements.

Native stopping rules differ: DCA uses an actual A-transformed residual at
its configured checks; ordinary TT-DGMRES uses its Hessenberg-product small
problem; TT-sDGMRES uses a sketched transformed residual. All native checks,
TT operations, sketching and final reconstruction are charged to the actual
algorithm_seconds. Shared problem assembly and final independent diagnostics
are excluded. Per-method numerical details and budgets are in manifest.json.
One DCA update and one Arnoldi step do not represent equal work. Timing
endpoints above the common target must not be reported as equal-accuracy
speedups. Each setting has one run, with no uncertainty/error bars inferred.

DCA and the two Krylov algorithms require different TT adaptations; source
truncation tolerances and rank caps are recorded rather than treated as a
proof of equal accumulated error. The untruncated DCA/DGMRES theories
are not automatically asserted for compressed TT iterations.

## Figure contract and sources

Three standalone quantitative figures use Python/matplotlib only, Arial,
100x90 mm, editable vector PDF/SVG, 600-dpi PNG and 300-dpi previews. No
smoothing, synthetic timing, substituted author data, or fabricated missing
points are used. Single-axis alignment is N/A. Final PDF glyph-floor and
collision audits are mandatory, followed by visual inspection. CSV contains
all completed source rows; provenance hashes manifests, records, saved
solutions, source snapshots and plotting source. Final visual review is
recorded separately. PDF/SVG are masters; no specific journal TIFF/width
contract was requested.
""" % (run,grid,manifest["d"],provenance["complete_run"],"\n".join(outcomes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--grid",type=int,nargs="+")
    parser.add_argument("--allow-partial",action="store_true")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    manifest,grid,rows,provenance = read_run(run,args.grid,args.allow_partial)
    output = (args.output or run/"figures").resolve()
    output.mkdir(parents=True,exist_ok=True)
    export_csv(rows,output/"measured_results.csv")
    configure_style()
    stems = render(grid,rows,output,manifest["d"])
    source = Path(__file__).resolve()
    shutil.copyfile(source,output/source.name)
    save_json(output/"provenance.json",dict(kind="actual_local_Neumann_three_method_comparison",
        run=provenance,plot_source=str(source),plot_source_sha256=digest(source),
        all_completed_rows=len(rows),plotted_rows=sum(r["included_grid"] for r in rows),
        selected_grid=grid,methods=list(METHODS),target=TARGET,
        common_target_metric="constrained_relative_residual",marker_fill="rho_G<=1e-8",
        author_measurements_used=False,plotter_runs_solvers=False,
        repeat_count_per_setting=1,smoothing=False,interpolation=False,
        missing_policy="recorded time cross only; actual returned candidates retained; no missing coordinate invented"))
    (output/"README.md").write_text(make_readme(run,manifest,grid,rows,provenance),encoding="utf-8")
    run_qa(stems,output)
    print(json.dumps(dict(output=str(output),rows=len(rows),grid=grid,figures=stems),ensure_ascii=False))


if __name__ == "__main__":
    main()
