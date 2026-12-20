#!/usr/bin/env python3
"""Plot actual common backward error from independent capped TT solves.

Evidence contract: compare attained backward error against native update
count and measured time, with no mixing of native residual definitions.
Every point is an independent actual budget-limited solve, including final
reconstruction; it is not an interpolated point from one continuous run.
Python/matplotlib only; vector PDF/SVG, PNG previews, all-record CSV and QA.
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

ROOT = Path(__file__).resolve().parents[2]
SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment

METHODS = {
    "dca": ("TT-DCA", "#00836d", "D"),
    "tt_dgmres": ("TT-DGMRES, full orthogonalization", "#555555", "s"),
    "sdgmres": (r"TT-sDGMRES, $\ell=1$", "#0000ff", "^"),
}
INTERRUPTED = {"resource_limit","resource_exit","memory_limit","error","time_limit"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_source(value,trajectory):
    value = Path(value)
    candidates = [value] if value.is_absolute() else [ROOT/value,trajectory/value,value]
    for path in candidates:
        if path.exists():
            return path.resolve()
    raise FileNotFoundError("Missing trajectory source: "+str(value))


def load_trajectory(directory,allow_partial=False):
    metadata = read(directory/"trajectory.json")
    completion_path = directory/"completed.json"
    completion = read(completion_path) if completion_path.is_file() else {}
    complete = completion.get("completed") is True
    if not complete and not allow_partial:
        raise ValueError("Trajectory incomplete; wait or explicitly allow completed partial observations")
    methods = metadata.get("methods",[])
    if not methods or not set(methods).issubset(METHODS):
        raise ValueError("Unsupported or empty method selection")
    payload = read(directory/"records.json")
    records = payload if isinstance(payload,list) else payload["records"]
    expected = {(job["method"],job["requested_cap"]) for job in metadata["jobs"]}
    target = float(metadata["acceptance_threshold"])
    if metadata["acceptance_metric"] != "constrained_relative_residual":
        raise ValueError("Common marker acceptance must refer to actual rho_G")
    seen,rows,source_hashes,snapshots = set(),[],{},{}
    inputs = set()
    for record in records:
        key = record["method"],record["requested_cap"]
        if key in seen or key not in expected:
            raise ValueError("Duplicate/unexpected capped solve: "+str(key))
        seen.add(key)
        if record["n"] != metadata["n"] or record["d"] != metadata["d"]:
            raise ValueError("Trajectory mixes different problem dimensions")
        if record.get("input_problem_unchanged") is False:
            raise ValueError("A capped solve mutated the shared input")
        inputs.add(record["input_sha256"])
        count = record.get("native_update_count")
        if not isinstance(count,int) or not 0 <= count <= record["requested_cap"]:
            raise ValueError("Native count must be an actual completed count, not a requested budget")
        elapsed = record.get("algorithm_seconds")
        if not isinstance(elapsed,(int,float)) or not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("Actual measured start-to-return time required")
        returned = record.get("returned_solution") is True
        if returned:
            for metric in ("spectral_backward_error","constrained_relative_residual","actual_relative_drazin_error"):
                value = record.get(metric)
                if not isinstance(value,(int,float)) or not math.isfinite(value) or value <= 0:
                    raise ValueError("Log plot requires actual positive "+metric)
            if record.get("target_met") is not (record["constrained_relative_residual"] <= target):
                raise ValueError("Recorded acceptance disagrees with common actual residual")
        elif record.get("target_met") is True:
            raise ValueError("No returned solution cannot meet common acceptance")
        child = resolve_source(record["source_run"],directory)
        source_record = resolve_source(record["source_record"],directory)
        child_completion = read(child/"completed.json")
        if not child_completion.get("completed") or not child_completion.get("sources_unchanged"):
            raise ValueError("A trajectory child is incomplete or changed its execution sources")
        numerical = read(source_record)["summary"]
        if any(key not in record or record[key] != value for key,value in numerical.items()):
            raise ValueError("Trajectory record differs from its numerical child summary")
        source_hashes[str(source_record)] = sha(source_record)
        input_record = child/("n%d_problem.json" % record["n"])
        if read(input_record)["input_sha256"] != record["input_sha256"]:
            raise ValueError("Child input digest differs from its trajectory record")
        source_hashes[str(input_record)] = sha(input_record)
        child_manifest = read(child/"manifest.json")
        for name in ("manifest.json","completed.json","summary.json"):
            source_hashes[str(child/name)] = sha(child/name)
        for relative,expected_hash in child_manifest.get("source_sha256",{}).items():
            snapshot = child/"source_snapshot"/relative
            if not snapshot.is_file() or sha(snapshot) != expected_hash:
                raise ValueError("Missing or changed child execution snapshot: "+relative)
            snapshots[str(snapshot)] = expected_hash
        if returned:
            saved = child/("n%d_%s_solution.pt"%(record["n"],record["method"]))
            if not saved.is_file():
                raise ValueError("Returned trajectory candidate has no saved TT cores")
            source_hashes[str(saved)] = sha(saved)
        interrupted = record.get("status") in INTERRUPTED
        rows.append(dict(record,interrupted=interrupted,
            plot_note="interrupted returned candidate" if interrupted and returned else
                      "no returned error; only an axis status cross" if not returned else
                      "actual returned candidate from independent capped solve"))
    if not rows or len(inputs) != 1:
        raise ValueError("Require at least one observation and exactly one fixed input problem")
    if complete and seen != expected:
        raise ValueError("Completed trajectory is missing planned capped solves")
    for name in ("trajectory.json","records.json"):
        source_hashes[str(directory/name)] = sha(directory/name)
    if completion_path.is_file():
        source_hashes[str(completion_path)] = sha(completion_path)
    rows.sort(key=lambda r:(methods.index(r["method"]),r["requested_cap"]))
    return metadata,rows,dict(complete=complete,completion=completion,
        observed=len(rows),planned=len(expected),input_sha256=next(iter(inputs)),
        source_sha256=source_hashes,execution_snapshot_sha256=snapshots)


def configure_style():
    plt.rcParams.update({"font.family":"Arial","font.size":8.5,"axes.labelsize":9,
        "xtick.labelsize":8.5,"ytick.labelsize":8.5,"legend.fontsize":8.5,
        "mathtext.fontset":"dejavusans","axes.linewidth":.65,
        "xtick.direction":"in","ytick.direction":"in",
        "xtick.major.width":.6,"ytick.major.width":.6,
        "pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none",
        "figure.facecolor":"white","savefig.facecolor":"white"})


def export_csv(rows,path):
    first = ["method","requested_cap","native_update_count","native_update_kind","arnoldi_steps",
             "algorithm_seconds","spectral_backward_error","constrained_relative_residual",
             "actual_relative_drazin_error","status","target_met","returned_solution",
             "interrupted","plot_note","source_run","source_record","input_sha256"]
    extra = sorted(set().union(*(r.keys() for r in rows))-set(first))
    with path.open("w",newline="",encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream,fieldnames=first+extra)
        writer.writeheader()
        for row in rows:
            writer.writerow({key:json.dumps(value,ensure_ascii=False) if isinstance(value,(dict,list)) else value
                             for key,value in row.items()})


def render(metadata,rows,output,extra_accuracy=False):
    methods = {key:value for key,value in METHODS.items() if key in metadata["methods"]}
    plots = [
        ("backward_error_vs_iterations","native_update_count","Native iteration count",
         "spectral_backward_error",r"Backward error $\eta_D$",metadata.get("backward_error_threshold")),
        ("backward_error_vs_time","algorithm_seconds","Recorded time (s)",
         "spectral_backward_error",r"Backward error $\eta_D$",metadata.get("backward_error_threshold")),
    ]
    if extra_accuracy:
        plots += [
            ("constrained_residual_vs_time","algorithm_seconds","Recorded time (s)",
             "constrained_relative_residual",r"Constrained residual $\rho_G$",metadata["acceptance_threshold"]),
            ("drazin_error_vs_time","algorithm_seconds","Recorded time (s)",
             "actual_relative_drazin_error",r"Drazin relative error $e_D$",None),
        ]
    stems = []
    for stem,xkey,xlabel,metric,ylabel,reference in plots:
        fig,ax = plt.subplots(figsize=(100/25.4,90/25.4))
        fig.subplots_adjust(left=.215,right=.965,bottom=.265,
                            top=.765 if len(methods)==3 else .80)
        ax.set_yscale("log",base=10)
        ax.yaxis.set_major_locator(LogLocator(base=10,numticks=6))
        ax.yaxis.set_minor_locator(LogLocator(base=10,subs=np.arange(2,10)))
        ax.yaxis.set_minor_formatter(NullFormatter())
        if xkey == "native_update_count":
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True,min_n_ticks=2))
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=2))
        ax.grid(True,which="major",color="#cccccc",linewidth=.45)
        ax.set_axisbelow(True)
        ax.set_xlabel(xlabel,labelpad=4)
        ax.set_ylabel(ylabel,labelpad=5)
        handles = [Line2D([],[],color=color,marker=marker,markersize=4.6,
            linewidth=1,label=label) for label,color,marker in methods.values()]
        fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.205,.985),
            borderaxespad=0,frameon=False,handlelength=2.2,labelspacing=.45)
        observed = []
        for method,(_,color,marker) in methods.items():
            subset = [r for r in rows if r["method"]==method]
            # Lines indicate measured budget endpoints, not interpolated
            # single-run history. Interruptions deliberately break lines.
            xs = [r[xkey] for r in subset]
            ys = [r.get(metric) if r["returned_solution"] and not r["interrupted"] else np.nan for r in subset]
            ax.plot(xs,ys,color=color,linewidth=1.15 if method=="sdgmres" else 1,zorder=2)
            for row in subset:
                x = row[xkey]
                if not row["returned_solution"]:
                    # The y=0 axes-fraction cross is a status rug, explicitly
                    # not an invented error coordinate on the logarithmic y.
                    ax.plot(x,0,transform=ax.get_xaxis_transform(),color=color,
                        marker="x",markersize=5.2,markeredgewidth=1.1,
                        linestyle="none",clip_on=False,zorder=5)
                    continue
                value = row[metric]
                observed.append(value)
                ax.plot(x,value,color=color,marker="X" if row["interrupted"] else marker,
                    markerfacecolor=color if row["target_met"] else "white",markersize=5.1,
                    markeredgewidth=.9,linestyle="none",zorder=3)
        if not observed:
            raise ValueError("No returned actual error to plot; failures remain in CSV")
        values = observed+([float(reference)] if reference is not None else [])
        lower = min(10**math.floor(math.log10(min(values))),min(values)/1.25)
        upper = max(10**math.ceil(math.log10(max(values))),max(values)*1.25)
        ax.set_ylim(lower,upper)
        if reference is not None:
            ax.axhline(reference,color="#666666",linestyle=(0,(4,3)),linewidth=.8,zorder=1.5)
        all_x = [r[xkey] for r in rows]
        ax.set_xlim(0,max(1e-9,max(all_x))*1.06)
        fig.text(.065,.12,r"Independent runs; filled: $\rho_G\leq10^{-8}$",fontsize=8)
        fig.text(.065,.065,"X: interrupted; axis x: no returned error",fontsize=7.8)
        fig.text(.065,.015,"Native counts have different work per method" if xkey=="native_update_count" else
            "Time includes final reconstruction in each run",fontsize=7.8)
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
        run = subprocess.run(command,capture_output=True,text=True,encoding="utf-8",
            env=dict(os.environ,PYTHONUTF8="1"))
        (qa/(name+".stdout.txt")).write_text(run.stdout,encoding="utf-8")
        (qa/(name+".stderr.txt")).write_text(run.stderr,encoding="utf-8")
        results[name] = dict(returncode=run.returncode,command=command)
    write(qa/"commands.json",results)
    if any(v["returncode"] for v in results.values()):
        raise RuntimeError("Rendered figure source/font/collision QA requires attention")


def make_readme(directory,metadata,rows,provenance):
    return """# Actual independent-budget backward-error curves

Each point is a separate real capped solve of the same Neumann A,b, with a
fixed random seed and a fixed outer sketch size across caps. Points are not
interpolated observer samples from one continuous run. Lines only connect
measured budget endpoints to help compare the configurations. All completed
attempts, including failures and missing candidates, remain in CSV.

Problem: n=%s per mode, d=%s. Source trajectory: `%s`.
Observed/planned capped runs: %s/%s. Complete trajectory: %s.

The two primary figures have the same measured vertical metric:
eta_D=||A(b-Ax)||_2/(||A||_2^2 ||x||_2+||Ab||_2).
This is the spectral-norm backward error of the transformed equation
A²x=Ab for this index-one symmetric Neumann system. It is not the native
Hessenberg residual of TT-DGMRES, the sketched residual of TT-sDGMRES, or
the raw inconsistent residual ||b-Ax||/||b||. Those are not substituted or
mixed on this axis. No eta_D threshold line is drawn unless the trajectory
metadata supplies one. In particular the rho_G threshold is not silently
reused as an eta_D threshold.

The horizontal coordinate is either actual native_update_count or actual
algorithm_seconds. Native counts mean DCA solution updates and Krylov
correction dimensions; Arnoldi step counts are separately recorded in CSV.
They do not represent equal arithmetic work. Every time includes that
run's final reconstruction, TT work, native convergence checks and required
solver setup. Shared problem assembly and independent post-return metrics
are excluded according to the numerical runner. Early exits are retained;
requested_cap is never substituted for actual completed count.

Marker fill refers to the common actual acceptance
rho_G=||(A+qq^T)x-(b-q(q^Tb))||/||b-q(q^Tb)||<=%s.
This is separate from eta_D and from actual Drazin relative solution error.
The Drazin reference is used only after return. An open X denotes an
interrupted candidate with an actual measured error. A small x on the
horizontal axis is a status rug for a failed solve with no returned error;
it is not a logarithmic error coordinate. Such an attempt breaks lines.
No failure is assigned a fabricated y value. Multiple requested caps can
produce the same actual stopping count; those independent runs are kept.

Every setting is one run, without statistical error bars. A smaller elapsed
time above target is not an equal-accuracy speedup. The scientific question
is whether the joint time/accuracy outcome improves, not whether native
stopping flags or differently scaled native residuals agree.

Figures use Python/matplotlib, Arial, 100x90 mm; editable PDF/SVG masters,
600-dpi PNG and 300-dpi preview. CSV includes all completed rows; provenance
hashes trajectory metadata, records, child summaries, returned TT cores and
execution snapshots. Font floor and PDF collision audits run on every final
export, followed by visual inspection. Single-axis alignment is N/A. No
author measurements, synthetic timings, smoothing or invented missing points
are used. If produced from an incomplete collection, mark the figures as
partial until every planned numerical run is finished.
""" % (metadata["n"],metadata["d"],directory,provenance["observed"],
       provenance["planned"],provenance["complete"],metadata["acceptance_threshold"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory",type=Path)
    parser.add_argument("--allow-partial",action="store_true")
    parser.add_argument("--extra-accuracy",action="store_true")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    directory = args.trajectory.resolve()
    metadata,rows,provenance = load_trajectory(directory,args.allow_partial)
    output = (args.output or directory/"figures").resolve()
    output.mkdir(parents=True,exist_ok=True)
    export_csv(rows,output/"measured_trajectory.csv")
    configure_style()
    stems = render(metadata,rows,output,args.extra_accuracy)
    source = Path(__file__).resolve()
    shutil.copyfile(source,output/source.name)
    write(output/"provenance.json",dict(kind="actual_independent_budget_backward_error_curves",
        trajectory=provenance,plot_source=str(source),plot_source_sha256=sha(source),
        eta_definition=metadata["backward_error_definition"],eta_threshold=metadata.get("backward_error_threshold"),
        acceptance_metric=metadata["acceptance_metric"],acceptance_threshold=metadata["acceptance_threshold"],
        plotted_points_are_independent_runs=True,final_reconstruction_in_timing=True,
        native_axis="actual native_update_count, not requested budget; method workloads differ",
        single_continuous_solver_trace=False,interpolation=False,smoothing=False,
        author_measurements_used=False,plotter_runs_solvers=False))
    (output/"README.md").write_text(make_readme(directory,metadata,rows,provenance),encoding="utf-8")
    run_qa(stems,output)
    print(json.dumps(dict(output=str(output),rows=len(rows),figures=stems),ensure_ascii=False))


if __name__ == "__main__":
    main()
