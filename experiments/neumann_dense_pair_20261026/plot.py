#!/usr/bin/env python3
"""Publication figures for full-vector DGMRES versus TT-sDGMRES.

Evidence contract: show both actual transformed backward error and actual
Drazin relative error against correction count and cumulative wall time.
Every point belongs to one continuously monitored solve per method; all
monitoring, recovery and evaluation costs remain in the measured clock.
No observations, early overshoots or unconverged endpoints are cropped.
Python/matplotlib only; editable vector masters, previews and source tables.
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
from matplotlib.ticker import LogLocator,NullFormatter,MaxNLocator
import numpy as np

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment

METHODS = {
    "dgmres": ("DGMRES", "#222222", "o", "-"),
    "sdgmres": (r"TT-sDGMRES, $\ell=1$", "#1656b8", "^", "--"),
}
METRICS = {
    "spectral_backward_error": ("backward_error",r"Backward error $\eta_D$"),
    "actual_relative_drazin_error": ("solution_error",r"Relative error $e_D$"),
}
XAXES = {
    "iteration": ("iterations",r"Iteration $k$"),
    "wall_seconds": ("time","Time (s)"),
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite_number(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def load_data(run):
    manifest = read(run/"manifest.json")
    completion_path = run/"completed.json"
    completion = read(completion_path) if completion_path.is_file() else None
    if not completion or completion.get("completed") is not True:
        raise ValueError("Wait for both measured solves to finish before rendering or running figure QA")
    target = float(manifest["target"])
    if not 0 < target < 1:
        raise ValueError("Require the explicit common accuracy target from the run manifest")
    raw_summary = read(run/"summary.json")
    raw_points = read(run/"trajectory.json")
    summaries = raw_summary if isinstance(raw_summary,list) else raw_summary["summary"]
    points = raw_points if isinstance(raw_points,list) else raw_points["trajectory"]
    summary_by_method = {}
    for summary in summaries:
        method = summary["method"]
        if method not in METHODS or method in summary_by_method:
            raise ValueError("Unexpected or duplicate method summary")
        measured = summary.get("metrics") or {}
        present = all(finite_number(measured.get(metric)) for metric in METRICS)
        both = present and all(measured[metric] <= target for metric in METRICS)
        if present and any(measured[metric] < 0 for metric in METRICS):
            raise ValueError("Actual norm-based endpoint errors cannot be negative")
        if summary.get("both_targets_met") is not None and summary["both_targets_met"] is not both:
            raise ValueError("Method summary disagrees with actual two-target acceptance")
        summary_by_method[method] = dict(summary,calculated_both_targets_met=both)
    if set(summary_by_method) != set(METHODS):
        raise ValueError("Wait for both ordinary and randomized method summaries")
    grouped = {method:[] for method in METHODS}
    checked = []
    for sequence,row in enumerate(points):
        method = row["method"]
        if method not in METHODS:
            raise ValueError("Only full-vector DGMRES and randomized TT-sDGMRES may enter these figures")
        k,time = row["iteration"],row["wall_seconds"]
        if not isinstance(k,int) or isinstance(k,bool) or k < 0:
            raise ValueError("Iteration must be an actual nonnegative correction count")
        if row.get("correction_dimension") is not None and row["correction_dimension"] != k:
            raise ValueError("Checkpoint iteration differs from its actual correction dimension")
        if not finite_number(time) or time < 0:
            raise ValueError("Use actual nonnegative cumulative wall time")
        for metric in METRICS:
            value = row.get(metric)
            if not finite_number(value) or value <= 0:
                raise ValueError("Logarithmic error axes require measured positive "+metric+"; never add a pseudocount")
        both = all(row[metric] <= target for metric in METRICS)
        if row.get("both_targets_met") is not both:
            raise ValueError("Checkpoint acceptance differs from its two actual error values")
        previous = grouped[method][-1] if grouped[method] else None
        if previous and (k < previous["iteration"] or time < previous["wall_seconds"]):
            raise ValueError("A continuous monitored solve must have nondecreasing counts and time")
        item = dict(row,source_sequence=sequence,eta_target_met=row["spectral_backward_error"]<=target,
                    solution_error_target_met=row["actual_relative_drazin_error"]<=target)
        grouped[method].append(item)
        checked.append(item)
    if not checked:
        raise ValueError("No actual monitored checkpoints were recorded")
    for method,subset in grouped.items():
        summary = summary_by_method[method]
        # Full DGMRES reports raw Arnoldi actions in `iterations`, including
        # its look-ahead. The returned correction dimension is the shared k
        # used on these axes and in the endpoint table.
        returned_key = "returned_correction_dimension"
        returned_count = summary.get(returned_key)
        if returned_count is None:
            returned_key = "returned_iteration" if method=="sdgmres" else "last_actual_checkpoint"
            returned_count = summary.get("returned_iteration") if method=="sdgmres" else None
        if returned_count is None:
            returned_key = "last_actual_checkpoint"
            returned_count = subset[-1]["iteration"] if subset else 0
        if not isinstance(returned_count,int) or isinstance(returned_count,bool) or returned_count < 0:
            raise ValueError("Returned correction dimension must be a nonnegative actual count")
        summary["returned_correction_count"] = returned_count
        summary["returned_correction_count_source"] = returned_key
        if not subset:
            if summary.get("calculated_both_targets_met"):
                raise ValueError("An accepted result has no actual checkpoint to support a curve")
            continue
        if summary.get("returned_solution") is True and subset[-1]["iteration"] != returned_count:
            raise ValueError("Final monitored correction count does not match the actually returned solution")
        elapsed = summary.get("algorithm_seconds")
        if finite_number(elapsed) and subset[-1]["wall_seconds"] > elapsed+max(.05,abs(elapsed)*1e-3):
            raise ValueError("Checkpoint time exceeds the method's recorded complete wall time")
    hashes = {name:sha(run/name) for name in ("manifest.json","summary.json","trajectory.json")}
    snapshots = {}
    for relative,expected in manifest.get("source_sha256",{}).items():
        path = run/"source_snapshot"/relative
        if not path.is_file() or sha(path) != expected:
            raise ValueError("Numerical source snapshot is missing or changed: "+relative)
        snapshots[relative] = expected
    if completion and completion.get("sources_unchanged") is False:
        raise ValueError("Numerical implementation changed during these runs")
    if completion:
        hashes["completed.json"] = sha(run/"completed.json")
    return manifest,target,checked,grouped,summary_by_method,dict(
        source_sha256=hashes,execution_snapshot_sha256=snapshots,completion=completion)


def configure_style():
    plt.rcParams.update({
        "font.family":"Arial","font.size":8,"axes.labelsize":8,
        "axes.titlesize":8.2,"xtick.labelsize":7.8,"ytick.labelsize":7.8,
        "legend.fontsize":7.8,"mathtext.fontset":"dejavusans",
        "axes.linewidth":.65,"axes.spines.top":False,"axes.spines.right":False,
        "xtick.direction":"out","ytick.direction":"out",
        "xtick.major.width":.6,"ytick.major.width":.6,
        "pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none",
        "figure.facecolor":"white","savefig.facecolor":"white",
    })


def marker_indices(length):
    if length <= 14:
        return list(range(length))
    return sorted({0,length-1,*np.linspace(0,length-1,14,dtype=int).tolist()})


def draw_axis(ax,metric,xkey,grouped,target,summaries,legend=False):
    ax.set_yscale("log",base=10)
    ax.yaxis.set_major_locator(LogLocator(base=10,numticks=6))
    ax.yaxis.set_minor_locator(LogLocator(base=10,subs=np.arange(2,10)))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=xkey=="iteration",min_n_ticks=2))
    ax.grid(True,which="major",axis="y",color="#dddddd",linewidth=.45)
    ax.set_axisbelow(True)
    observations = []
    horizontal = []
    for method,(_,color,marker,linestyle) in METHODS.items():
        rows = grouped[method]
        if not rows:
            continue
        xs,ys = [row[xkey] for row in rows],[row[metric] for row in rows]
        observations.extend(ys)
        horizontal.extend(xs)
        ax.plot(xs,ys,color=color,linestyle=linestyle,linewidth=1.05,
            marker=marker,markersize=3.4,markerfacecolor="white",markeredgewidth=.8,
            markevery=marker_indices(len(rows)),zorder=3)
        # A filled terminal marker is used only if BOTH requested metrics
        # meet the target at this actual monitored checkpoint.
        if rows[-1]["both_targets_met"]:
            ax.plot(xs[-1],ys[-1],color=color,marker=marker,markersize=4,
                markerfacecolor=color,markeredgewidth=.8,linestyle="none",zorder=4)
        elif summaries[method].get("status") == "resource_limit":
            ax.plot(xs[-1],ys[-1],color=color,marker="x",markersize=5,
                markeredgewidth=1,linestyle="none",zorder=4)
        if metric == "actual_relative_drazin_error" and xkey == "iteration":
            status = summaries[method].get("status")
            if status == "resource_limit":
                ax.annotate("RAM limit",xy=(xs[-1],ys[-1]),xytext=(5,-10),
                    textcoords="offset points",ha="left",va="top",fontsize=7,
                    color=color)
            elif status == "iteration_limit" and not rows[-1]["both_targets_met"]:
                ax.annotate("%d-step limit"%rows[-1]["iteration"],xy=(xs[-1],ys[-1]),xytext=(-4,-1),
                    textcoords="offset points",ha="right",va="top",fontsize=7,
                    color=color)
    if not observations:
        raise ValueError("No actual checkpoint values for "+metric)
    if min(observations) <= 0:
        raise ValueError("No invented logarithmic floor is permitted")
    yvalues = observations+[target]
    low,high = min(yvalues),max(yvalues)
    low_limit = min(10**math.floor(math.log10(low)),low/1.3)
    high_limit = max(10**math.ceil(math.log10(high)),high*1.3)
    ax.set_ylim(low_limit,high_limit)
    left,right = min(horizontal),max(horizontal)
    span = max(right-left,right*.05,1 if xkey=="iteration" else .01)
    ax.set_xlim(left-span*.035,right+span*.055)
    ax.axhline(target,color="#8a8a8a",linestyle=(0,(3,2)),linewidth=.7,zorder=2)
    ax.set_xlabel(XAXES[xkey][1],labelpad=3)
    ax.set_ylabel(METRICS[metric][1],labelpad=3)
    if legend:
        ax.legend(handles=legend_handles(),loc="best",frameon=False,handlelength=2.4,
            borderaxespad=.3,labelspacing=.35)


def legend_handles():
    return [Line2D([],[],color=color,linestyle=linestyle,linewidth=1.05,
            marker=marker,markersize=3.6,markerfacecolor="white",markeredgewidth=.8,label=label)
            for label,color,marker,linestyle in METHODS.values()]


def export(fig,path):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=str(path)+".alignment.json",
        overlay_svg=str(path)+".alignment.svg",tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    fig.savefig(str(path)+".pdf")
    fig.savefig(str(path)+".svg")
    fig.savefig(str(path)+".png",dpi=600)
    fig.savefig(str(path)+".preview.png",dpi=300)
    plt.close(fig)


def render(manifest,target,grouped,summaries,output):
    stems = []
    for metric,(metric_stem,_) in METRICS.items():
        for xkey,(xstem,_) in XAXES.items():
            stem = metric_stem+"_vs_"+xstem
            # Standalone 89 x 70 mm journal-column figure.
            fig,ax = plt.subplots(figsize=(3.503937008,2.755905512))
            fig.subplots_adjust(left=.205,right=.965,bottom=.185,top=.77)
            draw_axis(ax,metric,xkey,grouped,target,summaries,legend=False)
            fig.text(.58,.975,r"Neumann: $n=%d$, $d=%d$"%(manifest["n"],manifest["d"]),
                fontsize=8.2,ha="center",va="top")
            fig.legend(handles=legend_handles(),loc="upper center",bbox_to_anchor=(.58,.91),
                ncol=2,frameon=False,handlelength=2.2,columnspacing=1.4,fontsize=7.8)
            export(fig,output/stem)
            stems.append(stem)
    # A double-column overview: equal-size plot rectangles and measured
    # panel alignment are required before exporting this 2x2 grid.
    fig = plt.figure(figsize=(7.204724409,5.590551181))  # 183 x 142 mm.
    gs = fig.add_gridspec(2,2,left=.105,right=.975,bottom=.095,top=.855,wspace=.32,hspace=.42)
    for index,(metric,xkey) in enumerate([
        ("spectral_backward_error","iteration"),("spectral_backward_error","wall_seconds"),
        ("actual_relative_drazin_error","iteration"),("actual_relative_drazin_error","wall_seconds"),
    ]):
        ax = fig.add_subplot(gs[index//2,index%2])
        draw_axis(ax,metric,xkey,grouped,target,summaries)
        ax.text(-.13,1.035,"(%s)"%"abcd"[index],transform=ax.transAxes,
            fontsize=8.5,fontweight="bold",ha="left",va="bottom")
    fig.text(.54,.975,r"Neumann: $n=%d$, $d=%d$"%(manifest["n"],manifest["d"]),
        fontsize=9,ha="center",va="top")
    fig.legend(handles=legend_handles(),loc="upper center",bbox_to_anchor=(.54,.935),
        ncol=2,frameon=False,handlelength=2.7,columnspacing=2)
    export(fig,output/"accuracy_overview")
    stems.append("accuracy_overview")
    return stems


def export_tables(points,summaries,output):
    first = ["method","iteration","wall_seconds","spectral_backward_error",
        "actual_relative_drazin_error","both_targets_met","eta_target_met",
        "solution_error_target_met","transformed_relative_residual","constrained_relative_residual"]
    extra = sorted(set().union(*(row.keys() for row in points))-set(first))
    with (output/"measured_trajectory.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream,fieldnames=first+extra)
        writer.writeheader()
        for row in points:
            writer.writerow({key:json.dumps(value,ensure_ascii=False) if isinstance(value,(dict,list)) else value
                for key,value in row.items()})
    flat = []
    for method in METHODS:
        summary = summaries[method]
        flat.append({**{key:value for key,value in summary.items() if key!="metrics"},
                     **(summary.get("metrics") or {})})
    keys = ["method","status","returned_correction_count","completed_arnoldi_steps","iterations",
            "representation_setup_seconds","algorithm_seconds","spectral_backward_error",
            "actual_relative_drazin_error","calculated_both_targets_met"]
    extra = sorted(set().union(*(row.keys() for row in flat))-set(keys))
    with (output/"measured_endpoints.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream,fieldnames=keys+extra)
        writer.writeheader()
        for row in flat:
            writer.writerow({key:json.dumps(value,ensure_ascii=False) if isinstance(value,(dict,list)) else value
                for key,value in row.items()})


def run_qa(stems,output):
    qa = output/"figure_qa"
    qa.mkdir(exist_ok=True)
    commands = [("source",[sys.executable,str(SKILL/"validate_figure.py"),str(Path(__file__).resolve()),"--json"])]
    for stem in stems:
        commands += [
            (stem+"_fonts",[sys.executable,str(SKILL/"audit_pdf_text.py"),str(output/(stem+".pdf")),"--min-pt","5","--json"]),
            (stem+"_collisions",[sys.executable,str(SKILL/"audit_figure_collisions.py"),str(output/(stem+".pdf")),
                "--json-out",str(qa/(stem+"_collision_details.json")),"--json"]),
        ]
    results = {}
    for name,command in commands:
        result = subprocess.run(command,capture_output=True,text=True,encoding="utf-8",
            env=dict(os.environ,PYTHONUTF8="1"))
        (qa/(name+".stdout.txt")).write_text(result.stdout,encoding="utf-8")
        (qa/(name+".stderr.txt")).write_text(result.stderr,encoding="utf-8")
        results[name] = dict(returncode=result.returncode,command=command)
    write(qa/"commands.json",results)
    if any(row["returncode"] for row in results.values()):
        raise RuntimeError("Final source, font or collision QA needs attention")


def make_readme(run,manifest,target,grouped,summaries):
    outcome = []
    for method in METHODS:
        s = summaries[method]
        m = s.get("metrics") or {}
        outcome.append("| %s | %s | %s | %s | %s | %s | %s | %s |"%(method,s.get("status"),
            s.get("returned_correction_count"),s.get("representation_setup_seconds"),
            s.get("algorithm_seconds"),m.get("spectral_backward_error"),
            m.get("actual_relative_drazin_error"),s["calculated_both_targets_met"]))
    return """# Monitored Neumann full-vector DGMRES versus TT-sDGMRES

These figures compare ordinary full-vector DGMRES and randomized ell=1
TT-sDGMRES on the same original Neumann problem. The DGMRES baseline does
not use a TT representation or TT truncation: it explicitly stores global
length-N vectors and an Arnoldi basis. Its action of A is matrix-free; no
global N-by-N matrix is assembled. TT-sDGMRES stores TT cores and applies
the operator through the tensor structure. These distinct storage and
arithmetic models are intentional and must not be described as two TT
variants. Every plotted point
is an actual recovered and evaluated iterate in a single continuous solve
for that method. This is not a collection of independent capped solves.
No AMEn, DCA or preconditioner data enters this figure set.

Source run: `%s`.
Problem: n=%s, d=%s, N=%s. Common targets: eta_D<=%s AND e_D<=%s.

| method | status | returned correction count | representation setup/s | monitored solve/s | eta_D | e_D | both met |
|---|---|---:|---:|---:|---:|---:|---|
%s

The actual transformed backward error is
eta_D=||A(b-Ax)||_2/(||A||_2^2 ||x||_2+||Ab||_2).
The actual Drazin relative solution error is e_D=||x-x_D||_2/||x_D||_2.
These are two distinct metrics; each has its own dashed %s target line.
They are not native Hessenberg, sketched or local residual estimates.
Raw numerical values and native residual diagnostics remain in the source
tables and run files. No metric is replaced by a more favorable definition.

Iteration k is the returned correction-space dimension for both methods.
Ordinary DGMRES may require an additional Arnoldi look-ahead to form its
Hessenberg-product small problem. Its full-vector orthogonalization is
recorded in the manifest, including any DGKS selective reorthogonalization;
the plotted method is labeled DGMRES. Detailed operator-call counts and
basis storage remain in the numerical metadata. Equal correction counts
need not imply equal work or equal memory requirements.

The time axis starts after method-specific input representation preparation
and uses measured cumulative wall_seconds. Representation setup is excluded
from this solve-time axis and reported separately in the table/CSV; it must
be added explicitly if discussing end-to-end preparation plus solution.
The solve clock retains ALL earlier
monitoring, actual recovery and metric-evaluation work in that continuous
solve. Its clock is not reduced by observer costs, and reconstruction is
not appended only to the final point. This is an explicitly monitored
time-to-accuracy experiment; timings include the error monitor's access to
the manufactured reference. The numerical search directions do not thereby
use the reference unless the numerical runner states otherwise.

The timestamp is taken after that checkpoint's actual metric evaluation
and returned-vector or TT-core saving, before its own JSON/log emission. Prior logging is in
the cumulative clock; the complete endpoint algorithm_seconds also includes
return overhead. Duplicate final checkpoints at the same k are deliberately
preserved: if a final recovery/re-evaluation costs additional time, the time
curve shows that actual additional work. Identical duplicate points on the
iteration axis may overlap naturally; no artificial jitter or deletion is
applied. The endpoint correction count is taken from the actually returned
solution, while raw Arnoldi actions are separately retained in the CSV.

All recorded checkpoints, large starting errors, oscillations and
unconverged endpoints remain in CSV and in the curves. Straight segments
join measured checkpoints only; no smoothed curve or invented intermediate
observations are added. Display markers may be spaced for readability, but
the line still uses every recorded checkpoint. A filled terminal marker
means BOTH actual targets hold at that monitored point; open markers alone
do not assert convergence. A method that failed before a usable checkpoint
has no fabricated logarithmic error coordinate. The endpoint CSV preserves
both methods' outcome and failure status. A time difference above target
must not be reported as an equal-accuracy speedup. A resource_limit status
means a memory or resource guard halted the implementation; it is not a
demonstration of mathematical nonconvergence of DGMRES. Such a returned
endpoint is marked by an x; the solution-error versus iteration panel also
labels its RAM limit. An unmet iteration-budget endpoint is labeled with
its actual step limit. Each setting is one
measurement, without inferred statistical uncertainty.

The four standalone figures are89x70mm and the2x2overview is183x142mm,
using Python/matplotlib and Arial. Plot interiors contain only measured
curves, compact method labels, axes, the problem identifier and target lines.
Detailed caveats belong in this caption/README rather than large in-figure
footnotes. Editable PDF/SVG masters,600-dpi PNG,300-dpi preview, complete CSV,
plot source and source-file hashes are preserved. The2x2plot-area rectangles
are measured by the strict1.5pt alignment gate before export. Every final
PDF receives a5pt glyph-floor audit and a rendered collision check, followed
by visual inspection. No author measurements or synthetic data is used.
"""%(run,manifest["n"],manifest["d"],manifest.get("N",manifest["n"]**manifest["d"]),
       target,target,"\n".join(outcome),target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    manifest,target,points,grouped,summaries,provenance = load_data(run)
    output = (args.output or run/"figures").resolve()
    output.mkdir(parents=True,exist_ok=True)
    export_tables(points,summaries,output)
    configure_style()
    stems = render(manifest,target,grouped,summaries,output)
    source = Path(__file__).resolve()
    shutil.copyfile(source,output/source.name)
    write(output/"provenance.json",dict(kind="continuous_monitored_full_vector_vs_TT_accuracy",
        run=str(run),source=provenance,plot_source=str(source),plot_source_sha256=sha(source),
        point_count=len(points),points_per_method={m:len(grouped[m]) for m in METHODS},
        target=target,both_actual_metrics_required=True,
        baseline_method="full-vector DGMRES; no TT truncation; explicit length-N vectors; matrix-free A",
        randomized_method="TT-sDGMRES with ell=1; tensor-train arithmetic",
        continuous_run_per_method=True,independent_capped_runs=False,
        representation_setup_excluded_from_solve_clock=True,
        time_field="wall_seconds",all_monitor_recovery_evaluation_costs_retained=True,
        all_checkpoints_used=True,display_markers_spaced_only=True,
        initial_overshoots_and_unconverged_endpoints_retained=True,
        smoothing=False,synthetic_points=False,author_measurements_used=False))
    (output/"README.md").write_text(make_readme(run,manifest,target,grouped,summaries),encoding="utf-8")
    run_qa(stems,output)
    print(json.dumps(dict(output=str(output),checkpoints=len(points),figures=stems),ensure_ascii=False))


if __name__ == "__main__":
    main()
