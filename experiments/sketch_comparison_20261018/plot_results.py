"""Plot measured sketch cost, residual-space geometry, and solver cost.

Figure contract: determine whether increased TT coupling pays for its cost
in the measured TT-sDGMRES problems.  No speedup or accuracy ordering is
presumed.  Panel a isolates contraction cost; b measures a fixed residual
space; c tests end-to-end consequences.  Quantitative grid, equal axes.

All centers are seed medians and intervals are seed IQRs; no significance
tests are implied.  All solver observations, including inaccurate runs and
exceptions, remain visible.  Extra R=2/R=16 and other s/case combinations
remain in the source benchmark files and are outside the prespecified main
figure.  Raw benchmark files are never modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "output/experiments/sketch_comparison_20261018"
DEFAULT_SKILL = Path(__file__).resolve().parents[1]
METHODS = ("kr", "ttstack_r4", "ttstack_r8", "sequential")
LABELS = {"kr": "Khatri–Rao", "ttstack_r4": "TTStack R=4",
          "ttstack_r8": "TTStack R=8", "sequential": "Gaussian TT"}
COLORS = {"kr": "#4B5563", "ttstack_r4": "#0072B2",
          "ttstack_r8": "#009E73", "sequential": "#CC79A7"}
MARKERS = {"kr": "o", "ttstack_r4": "s", "ttstack_r8": "D", "sequential": "^"}


def read_jsonl(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    keys = [row["key"] for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Duplicate benchmark keys in {path.name}")
    return rows


def configure_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.1, "lines.markersize": 3.5,
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def quantiles(values):
    a = np.asarray(values, dtype=float)
    if len(a) == 0 or not np.isfinite(a).all():
        raise ValueError("Cannot summarize an empty or nonfinite sample")
    return np.quantile(a, [0.25, 0.5, 0.75])


def plain_log_ticks(ax):
    """Log geometry with full-size decimal glyphs, no tiny math exponents."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=15))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="y", which="major", color="#E5E7EB", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def add_source(source, panel, row, metric, value, **extra):
    source.append(dict(panel=panel, key=row["key"], case=row.get("case", ""),
                       n=row.get("n", ""), d=row.get("d", ""), rank=row.get("rank", ""),
                       rows=row["rows"], method=row["method"], seed=row["seed"],
                       metric=metric, value=value, status=row.get("status", ""),
                       accuracy_met=row.get("accuracy_met", ""), **extra))


def checked_values(group, field, expected_seeds, context):
    observed = {r["seed"] for r in group}
    if observed != set(expected_seeds) or len(group) != len(expected_seeds):
        raise ValueError(f"Incomplete/mismatched seeds for {context}: {sorted(observed)}")
    errors = [r["key"] for r in group if field not in r]
    if errors:
        raise ValueError(f"Missing metric {field}: {errors}; errors must be reported before plotting")
    values = np.asarray([r[field] for r in sorted(group, key=lambda r: r["seed"])], float)
    if not np.isfinite(values).all() or not (values > 0).all():
        raise ValueError(f"Nonpositive/nonfinite metric in {context}")
    return values


def panel_micro(ax, data, seeds, source, main_rows):
    selected = [r for r in data if r["rows"] == main_rows and r["method"] in METHODS]
    shapes = sorted({(r["n"], r["d"], r["rank"]) for r in selected})
    if len(shapes) != 3:
        raise ValueError(f"Expected the three prespecified TT sizes, found {shapes}")
    offsets = np.linspace(-0.23, 0.23, len(METHODS))
    for method, offset in zip(METHODS, offsets):
        centers, lower, upper = [], [], []
        for i, shape in enumerate(shapes):
            group = [r for r in selected if r["method"] == method
                     and (r["n"], r["d"], r["rank"]) == shape]
            values = checked_values(group, "apply_seconds", seeds, f"micro {shape} {method}") * 1000
            q1, median, q3 = quantiles(values)
            centers.append(median); lower.append(q1); upper.append(q3)
            for row in group:
                add_source(source, "a", row, "apply_ms", row["apply_seconds"] * 1000)
        x = np.arange(len(shapes)) + offset
        ax.errorbar(x, centers, yerr=[np.array(centers)-lower, np.array(upper)-centers],
                    fmt=MARKERS[method]+"-", color=COLORS[method], capsize=2,
                    markeredgewidth=0.5, zorder=3)
    ax.set_xticks(range(len(shapes)), [f"{n} × {d} × {r}" for n, d, r in shapes])
    ax.set_xlim(-0.5, len(shapes)-0.5)
    ax.set_xlabel("Input TT (n × d × χ)")
    ax.set_ylabel("Application time (ms)")
    ax.set_title(f"Sketch application, s={main_rows}", pad=12)
    plain_log_ticks(ax)
    return dict(input_rows=len(data), selected_rows=len(selected), shapes=shapes,
                exclusion=f"Main panel uses s={main_rows} and the four prespecified main methods.")


def panel_geometry(ax, data, seeds, source):
    selected = [r for r in data if r["case"] == "N10x4" and r["method"] in METHODS]
    sizes = [64, 128, 256]
    for method in METHODS:
        centers, lower, upper = [], [], []
        for rows in sizes:
            group = [r for r in selected if r["method"] == method and r["rows"] == rows]
            values = checked_values(group, "delta", seeds, f"geometry N10x4 {rows} {method}")
            q1, median, q3 = quantiles(values)
            centers.append(median); lower.append(q1); upper.append(q3)
            for row in group:
                add_source(source, "b", row, "residual_space_delta", row["delta"],
                           retained_rank=row.get("retained_rank", ""))
        x = np.arange(len(sizes))
        ax.fill_between(x, lower, upper, color=COLORS[method], alpha=0.12, linewidth=0)
        ax.plot(x, centers, MARKERS[method]+"-", color=COLORS[method],
                markeredgewidth=0.5, zorder=3)
    ax.axhline(0.5, color="#9CA3AF", linestyle=(0, (3, 2)), linewidth=0.8, zorder=1)
    ax.set_xticks(range(len(sizes)), [str(s) for s in sizes])
    ax.set_xlim(-0.15, len(sizes)-0.85)
    ax.set_xlabel("Sketch rows, s")
    ax.set_ylabel("Residual-space distortion, δ")
    ax.set_title("Fixed residual space: N10x4", pad=12)
    plain_log_ticks(ax)
    return dict(input_rows=len(data), selected_rows=len(selected), case="N10x4",
                metric="max(abs(sigma(SQ)^2-1)) on the retained frozen space",
                reference_line=0.5,
                exclusion="Main panel uses N10x4 and the four prespecified main methods; other data remain available.")


def panel_solver(ax, data, seeds, cases, source, main_rows):
    selected = [r for r in data if r["rows"] == main_rows and r["method"] in METHODS]
    present = {r["case"] for r in selected}
    order = [c["name"] for c in cases if c["name"] in present]
    order.extend(sorted(present-set(order)))
    if len(order) != 3:
        raise ValueError(f"Expected three solver cases, found {order}")
    offsets = np.linspace(-0.27, 0.27, len(METHODS))
    jitters = {seed: j for seed, j in zip(sorted(seeds), np.linspace(-0.035, 0.035, len(seeds)))}
    inaccurate, errors = [], []
    for method, offset in zip(METHODS, offsets):
        for i, case in enumerate(order):
            group = [r for r in selected if r["case"] == case and r["method"] == method]
            observed = {r["seed"] for r in group}
            if observed != set(seeds) or len(group) != len(seeds):
                raise ValueError(f"Incomplete solver seeds for {case} {method}: {observed}")
            values = []
            for row in sorted(group, key=lambda r: r["seed"]):
                is_error = row.get("status") == "error"
                value = row.get("total_seconds", row.get("failed_wall_seconds"))
                if value is None or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"Cannot display failed run time: {row['key']}")
                values.append(value)
                good = bool(row.get("accuracy_met", False)) and not is_error
                marker = "o" if good else ("^" if is_error else "x")
                ax.scatter(i+offset+jitters[row["seed"]], value, s=12 if good else 20,
                           marker=marker, color=COLORS[method], alpha=0.7,
                           linewidths=0.75, zorder=4)
                if is_error:
                    errors.append(row["key"])
                elif not good:
                    inaccurate.append(row["key"])
                add_source(source, "c", row,
                           "failed_wall_seconds" if is_error else "setup_plus_solve_seconds", value,
                           solver_status=row.get("summary", {}).get("status", ""))
            q1, median, q3 = quantiles(values)
            ax.plot([i+offset, i+offset], [q1, q3], color=COLORS[method], linewidth=2.2, zorder=3)
            ax.plot([i+offset-0.055, i+offset+0.055], [median, median],
                    color=COLORS[method], linewidth=1.8, zorder=5)
    ax.set_xticks(range(len(order)), order)
    ax.set_xlim(-0.55, len(order)-0.45)
    ax.set_xlabel("Singular-system case")
    ax.set_ylabel("Setup + solver time (s)")
    ax.set_title(f"TT-sDGMRES, s={main_rows}", pad=12)
    plain_log_ticks(ax)
    return dict(input_rows=len(data), selected_rows=len(selected), cases=order,
                inaccurate_keys=inaccurate, error_keys=errors,
                exception_timing="Errors, if any, use elapsed wall time to exception and are marked by triangles.",
                exclusion=f"All runs of the four prespecified methods at s={main_rows} are retained, regardless of accuracy.")


def run_audit(script, args):
    result = subprocess.run([sys.executable, "-X", "utf8", str(script), *map(str, args)],
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    if result.returncode:
        raise RuntimeError(f"Figure QA failed ({script.name}, exit {result.returncode})")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="Directory containing benchmark JSON/JSONL results")
    parser.add_argument("--skill", type=Path, default=DEFAULT_SKILL)
    args = parser.parse_args()
    out = args.out.resolve()
    inputs = {name: out/(name+ext) for name, ext in
              [("summary", ".json"), ("micro", ".jsonl"), ("geometry", ".jsonl"), ("solver", ".jsonl")]}
    summary = json.loads(inputs["summary"].read_text(encoding="utf-8"))
    for name in ("micro", "geometry", "solver"):
        if name not in summary:
            raise ValueError(f"Summary missing {name}")
    data = {name: read_jsonl(inputs[name]) for name in ("micro", "geometry", "solver")}
    protocol_path = out/"protocol_final.json"
    if not protocol_path.exists():
        protocol_path = out/"protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    main_rows = int(protocol.get("main_rows", 256))
    seeds = protocol["seeds"]
    if len(seeds) != 5:
        raise ValueError("The main figure requires the five prespecified held-out seeds")
    scripts = args.skill/"scripts"
    sys.path.insert(0, str(scripts))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    configure_style()
    # Exact export dimensions: 183 mm wide; no bbox-tight rescaling.
    fig, axes = plt.subplots(1, 3, figsize=(183/25.4, 86/25.4))
    fig.subplots_adjust(left=0.080, right=0.988, bottom=0.235, top=0.785, wspace=0.53)
    source = []
    audit = {
        "a": panel_micro(axes[0], data["micro"], seeds, source, main_rows),
        "b": panel_geometry(axes[1], data["geometry"], seeds, source),
        "c": panel_solver(axes[2], data["solver"], seeds, protocol["cases"], source, main_rows),
    }
    for label, ax in zip("abc", axes):
        ax.annotate(label, xy=(0, 1), xycoords="axes fraction", xytext=(-25, 12),
                    textcoords="offset points", ha="left", va="bottom", fontsize=9,
                    fontweight="bold", annotation_clip=False)
    method_handles = [Line2D([], [], color=COLORS[m], marker=MARKERS[m],
                             label=LABELS[m], linewidth=1.1, markersize=3.5) for m in METHODS]
    fig.legend(handles=method_handles, loc="upper center", bbox_to_anchor=(0.5, 0.985),
               ncol=4, columnspacing=1.6, handlelength=1.7, frameon=False)
    fig.text(0.5, 0.105, "Five outer-sketch seeds; center: median; interval: IQR.",
             ha="center", fontsize=7)
    fig.text(0.5, 0.064, "Panel c: raw times; compare paired seed-wise time ratios in the report.",
             ha="center", fontsize=7)
    failures = len(audit["c"]["inaccurate_keys"])
    exceptions = len(audit["c"]["error_keys"])
    if failures == 0 and exceptions == 0:
        note = f"All {audit['c']['selected_rows']} solver runs met the accuracy criterion."
    else:
        note = "Panel c: × accuracy criterion not met"
        if exceptions:
            note += "; △ run error"
        note += f" ({failures} inaccurate, {exceptions} errors)."
    fig.text(0.5, 0.023, note, ha="center", fontsize=7)
    stem = out/"comparison"
    fig.canvas.draw()
    alignment = require_matplotlib_panel_alignment(
        fig, json_out=stem.with_suffix(".alignment.json"),
        overlay_svg=stem.with_suffix(".alignment.svg"),
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, require_panel_labels=True, strict=True,
    )
    for ext in ("pdf", "svg", "png"):
        fig.savefig(stem.with_suffix("."+ext), dpi=400, facecolor="white")
    plt.close(fig)

    fields = list(dict.fromkeys(k for row in source for k in row))
    with (out/"figure_source_data.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader(); writer.writerows(source)
    manifest = dict(
        figure_question="Do Gaussian TT and TTStack sketches reduce measured TT-sDGMRES time compared with Khatri–Rao?",
        conclusion="Must be assessed from measured cost, distortion, and accuracy together; no ordering assumed.",
        archetype="quantitative grid", primary_endpoint="setup_plus_solve_seconds",
        panel_roles={"a": "isolated contraction cost", "b": "fixed-space geometry control",
                     "c": "end-to-end cost including inaccurate outcomes"},
        input_sha256={name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in inputs.items()},
        main_methods=list(METHODS), main_rows=main_rows, seeds=seeds, panels=audit,
        protocol=protocol_path.name,
        spread="IQR across five independent outer-sketch seeds", center="median",
        points="Panel c shows all five observed seed times", tests="none",
        accuracy_criterion=protocol.get("solve_accuracy_evaluation"),
        timing_exclusion="Problem construction and post-run diagnostics excluded; sketch setup included in c.",
        paired_comparison="Panel c shows raw times; speed comparisons must use the paired seed-wise time ratios in the accompanying report, not ratios of marginal medians.",
        geometry_reference="Dashed line in b: delta=0.5; delta is an empirical distortion, not a probability bound.",
        alignment=alignment.get("verdict", alignment.get("status", "recorded")),
        visual_review="Required by the caller after rendering: inspect every panel and the assembled figure at final size.",
    )
    (out/"figure_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    # Fresh source, glyph-size, and PDF collision audits after every render.
    run_audit(scripts/"validate_figure.py", [Path(__file__)])
    run_audit(scripts/"audit_pdf_text.py", [stem.with_suffix(".pdf"), "--min-pt", "7"])
    run_audit(scripts/"audit_figure_collisions.py", [stem.with_suffix(".pdf"),
              "--json-out", stem.with_suffix(".collision-audit.json"),
              "--overlay-pdf", stem.with_suffix(".collision-audit.pdf")])
    print(f"Saved measured-data figure: {stem.name}.pdf / .svg / .png")


if __name__ == "__main__":
    main()
