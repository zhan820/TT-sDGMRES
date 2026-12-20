"""Plot observed conditioning and convergence without aggregating across restarts.

Figure contract: compare whether conditional interventions reduce the condition
of the stored, column-normalized TT basis while retaining convergence. Top-row
physical-basis diagnostics answer the first question; bottom-row direct sketch
residuals answer the second. Columns are distinct spectral stress cases. This
quantitative grid uses all selected random-seed runs as raw trajectories, with
no interpolation, confidence intervals, smoothing, or extrapolation. Missing
diagnostics are missing, never zero. Each cycle is drawn separately.

The figure is an experiment report, not a claim of journal submission readiness.
The script exports editable PDF/SVG, a PNG preview, source CSV, provenance and
caption. Geometry, text-size and PDF collision audits run on the final export.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SKILL = Path(__file__).resolve().parents[1]
CASE_LABELS = {"N8x4": "Neumann, 8 × 8 × 8 × 8",
               "J2_10x4": "Jordan-2, 2 × 10 × 10 × 10",
               "J3_8x4": "Jordan-3, 3 × 8 × 8 × 8"}
METHODS = {
    "ell1": ("ℓ = 1", "#555555", "-"),
    "whiten": ("Triggered whitening", "#507AA6", "--"),
    "restart": ("Triggered restart", "#B97739", "-."),
    "whiten_restart": ("Early restart + whitening", "#8669A3", "--"),
    "rescue": ("Adaptive fallback", "#277E72", "-"),
    "guarded": ("ℓ = 1 + selective repair", "#277E72", "-"),
}


def positive_or_nan(value):
    if value is None:
        return math.nan
    number = float(value)
    return number if number > 0 and math.isfinite(number) else math.nan


def read_records(paths, methods=None, cases=None, seeds=None):
    records, excluded, seen = [], [], {}
    for path in paths:
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            record = json.loads(line)
            key = (record["case"]["name"], record["sketch_seed"], record["method"])
            if key in seen:
                raise ValueError(f"Duplicate case/seed/method {key} in supplied datasets; choose one experiment stage")
            seen[key] = (str(path.resolve()), line_number)
            reason = ("method filter" if methods and key[2] not in methods else
                      "case filter" if cases and key[0] not in cases else
                      "seed filter" if seeds and key[1] not in seeds else None)
            if reason:
                excluded.append(dict(case=key[0], seed=key[1], method=key[2], reason=reason))
            else:
                records.append(record)
    if not records:
        raise ValueError("No observations remain after explicit filters")
    return records, excluded, len(seen)


def series_rows(record):
    """Preserve cycle membership and exact measured coordinates in source CSV."""
    common = dict(case=record["case"]["name"], seed=record["sketch_seed"], method=record["method"])
    for cycle in record.get("cycles", []):
        offset = cycle["first_history"]
        for point in cycle.get("physical_basis_history", []):
            yield dict(common, metric="physical_normalized_basis_condition_2", cycle=cycle["cycle"],
                       iteration=offset + point["k"], value=point.get("condition_2"),
                       precision_floor_warning=point.get("near_precision_floor", False))
    for point in record.get("history", []):
        yield dict(common, metric="direct_sketched_relative_residual", cycle=point["cycle"],
                   iteration=point["iteration"], value=point.get("sketched_relative_residual"),
                   precision_floor_warning=False)


def audit(script, arguments, destination):
    result = subprocess.run([sys.executable, "-X", "utf8", str(script), *map(str, arguments)],
                            capture_output=True, text=True, encoding="utf-8")
    destination.write_text(result.stdout + result.stderr, encoding="utf-8")
    return result.returncode


def plot(records, output, method_order, case_order, skill, title=None):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import LogLocator, MaxNLocator, NullLocator
    sys.path.insert(0, str(skill / "scripts"))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7,
                         "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False})
    # Equal plot areas: 183 mm width, 142 mm height, without tight-crop resizing.
    fig, axes = plt.subplots(2, len(case_order), figsize=(183/25.4, 142/25.4),
                             squeeze=False, sharey="row")
    fig.subplots_adjust(left=.105, right=.985, bottom=.10, top=.86 if len(method_order)<=3 else .79,
                        wspace=.18, hspace=.32)
    handles, labels = [], []
    for m in method_order:
        label, color, line = METHODS.get(m, (m.replace("_", " "), "#277E72", "-"))
        handles.append(Line2D([], [], color=color, ls=line, lw=1.4)); labels.append(label)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.53, .96),
               ncol=2 if len(method_order) > 3 else len(method_order),
               handlelength=2.7, columnspacing=1.7, labelspacing=.7)
    if title:
        fig.suptitle(title, y=.997, fontsize=9)
    source_rows = []
    panel_ids = []
    maxiter = max(r["summary"].get("maxit", r["summary"]["iterations"]) for r in records)
    for col, case in enumerate(case_order):
        chosen = [r for r in records if r["case"]["name"] == case]
        seeds = {r["sketch_seed"] for r in chosen}
        alpha = .64 if len(seeds) > 1 else .93
        for method in method_order:
            label, color, line = METHODS.get(method, (method, "#277E72", "-"))
            for record in sorted((r for r in chosen if r["method"] == method), key=lambda r:r["sketch_seed"]):
                source_rows.extend(series_rows(record))
                for cycle in record.get("cycles", []):
                    points = cycle.get("physical_basis_history", [])
                    xx = [cycle["first_history"] + p["k"] for p in points]
                    yy = [positive_or_nan(p.get("condition_2")) for p in points]
                    axes[0,col].plot(xx, yy, color=color, ls=line, lw=1.1, alpha=alpha)
                    if len(record.get("cycles", [])) > 1 and xx:
                        axes[0,col].plot(xx[0], yy[0], marker="o", ms=2.5,
                                         mec=color, mfc="white", mew=.6, alpha=alpha)
                for cycle_id in sorted({p["cycle"] for p in record.get("history", [])}):
                    points = [p for p in record["history"] if p["cycle"] == cycle_id]
                    xx = [p["iteration"] for p in points]
                    yy = [positive_or_nan(p.get("sketched_relative_residual")) for p in points]
                    axes[1,col].plot(xx, yy, color=color, ls=line, lw=1.1, alpha=alpha)
                last = record.get("history", [])[-1:]
                if last:
                    rec = record.get("reconstructions", [{}])[0]
                    ok = (record["summary"]["iteration_status"] == "sketch_tolerance_met"
                          and rec.get("reconstruction_status") == "ok")
                    axes[1,col].plot(last[0]["iteration"], positive_or_nan(last[0].get("sketched_relative_residual")),
                                     marker="o" if ok else "x", ms=3.1, mec=color,
                                     mfc="white", mew=.7, alpha=alpha)
        axes[0,col].set_title(CASE_LABELS.get(case, case), pad=10)
        axes[1,col].axhline(1e-9, color="#BBBBBB", lw=.65, ls=(0,(2,3)), zorder=0)
        for row in range(2):
            ax=axes[row,col]
            ax.set_yscale("log"); ax.set_xlim(0,maxiter)
            ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=5))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.grid(axis="y", color="#ECECEC", linewidth=.6)
            label=chr(ord("a")+row*len(case_order)+col)
            ax.set_label(label)
            ax.text(-.14, 1.04, label, transform=ax.transAxes, fontweight="bold", fontsize=9,
                    ha="left", va="bottom")
            if row == 1:
                ax.set_xlabel("Cumulative iterations")
    axes[0,0].set_ylabel("Normalized basis condition")
    axes[1,0].set_ylabel("Relative sketched residual")
    conditions=[positive_or_nan(r["value"]) for r in source_rows if r["metric"]=="physical_normalized_basis_condition_2"]
    conditions=[r for r in conditions if math.isfinite(r)]
    axes[0,0].set_ylim(.7, max(1e18,max(conditions)*2) if conditions else 1e18)
    residuals=[positive_or_nan(r["value"]) for r in source_rows if r["metric"]=="direct_sketched_relative_residual"]
    residuals=[r for r in residuals if math.isfinite(r)]
    axes[1,0].set_ylim(min(1e-10,min(residuals)/2) if residuals else 1e-10,
                       max(1.3,max(residuals)*1.2) if residuals else 1.3)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=str(output)+".alignment.json",
                                      overlay_svg=str(output)+".alignment.svg", tolerance_pt=1.5,
                                      gutter_tolerance_pt=1.5, strict=True,
                                      panel_ids=[chr(ord("a")+i) for i in range(len(axes.flat))])
    fig.savefig(str(output)+".pdf")
    fig.savefig(str(output)+".svg")
    fig.savefig(str(output)+".png", dpi=300)
    plt.close(fig)
    with Path(str(output)+".source.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(source_rows[0]))
        writer.writeheader(); writer.writerows(source_rows)
    return source_rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--skill-dir", type=Path, default=DEFAULT_SKILL)
    parser.add_argument("--title")
    args=parser.parse_args()
    records,excluded,total=read_records(args.data,args.methods,args.cases,args.seeds)
    present_methods={r["method"] for r in records}
    present_cases={r["case"]["name"] for r in records}
    methods=args.methods or ([m for m in METHODS if m in present_methods]+sorted(present_methods-set(METHODS)))
    cases=args.cases or ([c for c in CASE_LABELS if c in present_cases]+sorted(present_cases-set(CASE_LABELS)))
    output=args.output_prefix.resolve(); output.parent.mkdir(parents=True,exist_ok=True)
    source_code=audit(args.skill_dir/"scripts/validate_figure.py",[Path(__file__),"--json"],
                      Path(str(output)+".source-audit.json"))
    if source_code:
        raise RuntimeError("Plot source preflight failed; inspect source-audit output")
    rows=plot(records,output,methods,cases,args.skill_dir,args.title)
    text_code=audit(args.skill_dir/"scripts/audit_pdf_text.py",[str(output)+".pdf","--min-pt","5","--json"],
                    Path(str(output)+".text-audit.json"))
    collision_code=audit(args.skill_dir/"scripts/audit_figure_collisions.py",
                         [str(output)+".pdf","--json-out",str(output)+".collision-audit.json",
                          "--overlay-pdf",str(output)+".collision-audit.pdf"],
                         Path(str(output)+".collision-audit.txt"))
    manifest=dict(question="Do conditional interventions reduce stored TT basis ill-conditioning while retaining convergence?",
                  backend="python/matplotlib", archetype="quantitative grid", dimensions_mm=[183,142],
                  source_files=[dict(path=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in args.data],
                  input_runs=total,plotted_runs=len(records),excluded_runs=excluded,
                  cases=cases,methods=methods,seeds=sorted({r["sketch_seed"] for r in records}),
                  summary="Raw individual-seed curves; no aggregate or uncertainty interval",
                  missing_value_policy="Nonpositive, absent and nonfinite log coordinates are gaps, never zero",
                  missing_log_coordinates=sum(not math.isfinite(positive_or_nan(r["value"])) for r in rows),
                  cycle_policy="Each restart cycle is a separate line segment; no interpolation across cycles",
                  condition_definition="Post-run QR/SVD of physical TT columns individually normalized to Euclidean norm one",
                  condition_limit="Values near or above inverse machine precision are estimates, not certified digits",
                  residual_definition="Direct small-matrix sketched transformed residual, divided by fixed initial denominator",
                  endpoint_symbols="Markers identify recorded endpoints, not certified actual-residual convergence. Cross: sketched tolerance or TT return was not obtained; open circle: both were obtained.",
                  audits=dict(source_exit=source_code,text_exit=text_code,collision_exit=collision_code),
                  visual_qa="Pending final-size manual inspection; automatic audits do not establish visual quality")
    Path(str(output)+".provenance.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    caption=("Basis conditioning and convergence under triggered stabilization. "
             "Top row: 2-norm condition number of the stored TT basis after column normalization, computed after each run. "
             "Bottom row: direct sketched relative transformed residual used by the solver. "
             f"All {len(records)} selected runs are shown as individual curves; seeds: {manifest['seeds']}. "
             "Colours and line patterns identify methods. Restart cycles are separate segments, with a small open marker "
             "at the beginning of each conditioning segment. The dashed grey line marks 10⁻⁹. "
             "Markers identify recorded run endpoints and do not certify actual-residual convergence. "
             "Open circles denote both the sketched tolerance and successful TT reconstruction; crosses denote other outcomes. "
             "Failed runs are included through their final recorded iteration. Missing or invalid values are gaps, not zeros. "
             "Condition estimates near inverse machine precision should be interpreted qualitatively. "
             "Implicit whitening changes solve coordinates, not the stored TT vectors. No actual-residual checks were added "
             "to the solver. Timing and actual-residual diagnostics are reported separately. ")
    if "rescue" in methods:
        caption+=("Adaptive fallback starts with ℓ = 1 and switches persistently to pinv top-4 selection "
                  "after two completed restarts. ")
    if any(m in methods for m in ("whiten_restart","rescue")):
        configurations=[r["summary"].get("configuration",{}) for r in records if r["method"]!="ell1"]
        if configurations and all(c==configurations[0] for c in configurations):
            cfg=configurations[0]
            caption+=(f"Shared intervention parameters: condition inspection every {cfg.get('check_every')} iteration(s), "
                      f"whitening threshold {cfg.get('white_threshold')}, "
                      f"hard restart threshold {cfg.get('hard_restart_threshold',cfg.get('restart_threshold'))}, "
                      f"maximum {cfg.get('max_restarts')} restarts; total budget "
                      f"{max(r['summary']['maxit'] for r in records)} iterations. ")
    caption+="\n"
    Path(str(output)+".caption.txt").write_text(caption,encoding="utf-8")
    if text_code or collision_code:
        raise RuntimeError("Rendered figure QA requires attention; inspect text/collision audits before delivery")
    print(json.dumps(dict(output_prefix=str(output),runs=len(records),automatic_checks="passed",
                          visual_qa="pending"),ensure_ascii=False))


if __name__ == "__main__":
    main()
