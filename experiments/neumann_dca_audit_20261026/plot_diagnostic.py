#!/usr/bin/env python3
"""Plot the real n16,d3 DCA diagnostic without changing the error metric.

Two separate quantitative axes show the original transformed backward error
and the transformed relative residual. Every observation is an independently
capped actual run. These diagnostic curves are not a formal performance
comparison, and no native sketched/Hessenberg residual is substituted.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.neumann_three_method_comparison_20261026 import plot_trajectory as helpers

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator,NullFormatter,MaxNLocator
import numpy as np

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment


def render(metadata,rows,output):
    stems = []
    for stem,metric,label in [
        ("backward_error_vs_iterations","spectral_backward_error",r"Backward error $\eta_D$"),
        ("transformed_residual_vs_iterations","transformed_relative_residual",r"Transformed residual $\rho_D$"),
    ]:
        # 100 x 90 mm at final export size.
        fig,ax = plt.subplots(figsize=(3.937007874,3.543307087))
        fig.subplots_adjust(left=.215,right=.965,bottom=.25,top=.88)
        ax.set_yscale("log",base=10)
        ax.yaxis.set_major_locator(LogLocator(base=10,numticks=7))
        ax.yaxis.set_minor_locator(LogLocator(base=10,subs=np.arange(2,10)))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7,integer=True))
        ax.grid(True,which="major",color="#cccccc",linewidth=.45)
        ax.set_axisbelow(True)
        ax.set_xlabel("DCA update count",labelpad=4)
        ax.set_ylabel(label,labelpad=5)
        fig.text(.205,.96,"TT-DCA diagnostic: n = %d, d = %d"%(metadata["n"],metadata["d"]),fontsize=9)
        color = "#00836d"
        xs = [r["native_update_count"] for r in rows]
        ys = [r.get(metric) if r["returned_solution"] and not r["interrupted"] else np.nan for r in rows]
        ax.plot(xs,ys,color=color,linewidth=1.1,zorder=2)
        observed = []
        for row in rows:
            x = row["native_update_count"]
            if not row["returned_solution"]:
                ax.plot(x,0,transform=ax.get_xaxis_transform(),color=color,marker="x",
                    markersize=5.2,markeredgewidth=1.1,linestyle="none",clip_on=False,zorder=5)
                continue
            value = row[metric]
            if not isinstance(value,(int,float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("No positive measured value for "+metric)
            observed.append(value)
            ax.plot(x,value,color=color,marker="X" if row["interrupted"] else "D",
                markerfacecolor=color if row["target_met"] else "white",
                markersize=4.6,markeredgewidth=.9,linestyle="none",zorder=3)
        if not observed:
            raise ValueError("No returned DCA diagnostic value to plot")
        reference = None
        if metric == "transformed_relative_residual":
            native_tolerances = {r["native_stop_tol"] for r in rows}
            if len(native_tolerances) != 1:
                raise ValueError("DCA runs used different native tolerance values")
            reference = next(iter(native_tolerances))
            ax.axhline(reference,color="#666666",linestyle=(0,(4,3)),linewidth=.8,zorder=1.5)
        values = observed+([reference] if reference is not None else [])
        if min(values) <= 0:
            raise ValueError("Logarithmic axes require positive observed values")
        ax.set_ylim(min(10**math.floor(math.log10(min(values))),min(values)/1.25),
                    max(10**math.ceil(math.log10(max(values))),max(values)*1.25))
        ax.set_xlim(-max(xs)*.03,max(xs)*1.08)
        fig.text(.065,.12,"Independent capped runs; diagnostic only",fontsize=8)
        fig.text(.065,.065,r"Filled: $\rho_G\leq10^{-8}$; original $\eta_D$ definition" if reference is None else
            r"Filled: $\rho_G\leq10^{-8}$; dashed: native tolerance",fontsize=7.8)
        fig.text(.065,.015,"No smoothing or substituted residuals",fontsize=7.8)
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
        completed = subprocess.run(command,capture_output=True,text=True,encoding="utf-8",
            env=dict(os.environ,PYTHONUTF8="1"))
        (qa/(name+".stdout.txt")).write_text(completed.stdout,encoding="utf-8")
        (qa/(name+".stderr.txt")).write_text(completed.stderr,encoding="utf-8")
        results[name] = dict(returncode=completed.returncode,command=command)
    helpers.write(qa/"commands.json",results)
    if any(v["returncode"] for v in results.values()):
        raise RuntimeError("DCA diagnostic figure QA needs attention")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory",type=Path)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    directory = args.trajectory.resolve()
    metadata,rows,provenance = helpers.load_trajectory(directory)
    if metadata["methods"] != ["dca"] or any(r["method"] != "dca" for r in rows):
        raise ValueError("This is the independent DCA-only diagnostic")
    rows.sort(key=lambda r:r["requested_cap"])
    output = (args.output or directory/"figures").resolve()
    output.mkdir(parents=True,exist_ok=True)
    helpers.export_csv(rows,output/"measured_diagnostic.csv")
    helpers.configure_style()
    # Explicit here as well as in the imported style, so the source preflight
    # can verify editable text without executing another module.
    plt.rcParams.update({"svg.fonttype":"none","pdf.fonttype":42,"ps.fonttype":42})
    stems = render(metadata,rows,output)
    source = Path(__file__).resolve()
    dependency = Path(helpers.__file__).resolve()
    shutil.copyfile(source,output/source.name)
    shutil.copyfile(dependency,output/"plot_trajectory_dependency.py")
    helpers.write(output/"provenance.json",dict(kind="DCA_diagnostic_only",
        trajectory=provenance,n=metadata["n"],d=metadata["d"],
        plot_source=str(source),plot_source_sha256=helpers.sha(source),
        loader_dependency=str(dependency),loader_dependency_sha256=helpers.sha(dependency),
        original_eta_definition=metadata["backward_error_definition"],metric_changed=False,
        residual_definition="rho_D=||A(b-Ax)||/||Ab||, independently measured after return",
        every_point_is_independent_capped_solve=True,formal_performance_comparison=False,
        smoothing=False,synthetic_points=False,author_measurements_used=False))
    readme = """# DCA diagnostic: actual n=16,d=3 capped solves

These two figures diagnose the early flat-looking DCA curve. They are not a
formal large-scale performance result. Every point is one of the original
independent capped runs; no data is fabricated or selected to force descent.
All recorded attempts remain in measured_diagnostic.csv.

The first vertical metric is unchanged:
eta_D=||A(b-Ax)||/(||A||_2^2 ||x||+||Ab||).
The second is the separately labeled true transformed relative residual:
rho_D=||A(b-Ax)||/||Ab||. Its fixed denominator exposes residual-size change
that the changing ||x|| term in eta_D can mask during an early overshoot.
It is not substituted for eta_D on the first figure. The dashed rho_D line
is the native DCA tolerance; no rho_G threshold is reused as eta_D tolerance.

Marker fill uses the original common rho_G<=1e-8 acceptance. It does not
assert that eta_D or the reference solution error has the same threshold.
An open X is an actual returned interrupted candidate; an axis status x has
no error coordinate if no candidate was returned. No failed point is given
a fabricated error. The reference solution and rho_G are post-return metrics.

Python/matplotlib, Arial, 100x90 mm, editable PDF/SVG, 600-dpi PNG and 300-dpi
previews. Every source record, input digest, saved candidate and numerical
snapshot is checked by the shared loader. Source CSV, plot source/dependency,
provenance, final PDF font/collision audits and visual review are preserved.
Each figure has one axis, so multi-panel alignment is not applicable. No
author data, smoothing, fitted curve or single-run interpolated trajectory
is used. The traces connect only actual measured capped-run endpoints.
"""
    (output/"README.md").write_text(readme,encoding="utf-8")
    run_qa(stems,output)
    print(json.dumps(dict(output=str(output),rows=len(rows),figures=stems),ensure_ascii=False))


if __name__ == "__main__":
    main()
