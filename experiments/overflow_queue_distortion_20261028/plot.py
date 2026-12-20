"""Publication-size view of measured, fixed-subspace sketch distortion.

The figure uses every saved sketch seed.  It neither runs the solver nor
interpolates missing points.  Pale curves are individual seeds; saturated
curves and bands show the median and interquartile range.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from typing import Optional

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SKILL_SCRIPTS = Path(__file__).resolve().parents[1]
if SKILL_SCRIPTS.is_dir() and str(SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment

STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans", "font.size": 9.0,
    "axes.labelsize": 9.6, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "legend.fontsize": 8.6,
    "axes.linewidth": .75, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "figure.facecolor": "white", "savefig.facecolor": "white",
}
METHODS = {
    "kr": ("Gaussian KR", "#3D4148", "o", "-"),
    "otts_R8": ("Orthogonal TTStack, $R=8$", "#2267A5", "s", "--"),
}


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plot(run_root: Path, output: Optional[Path] = None):
    root = Path(run_root).resolve()
    config, provenance = _read(root / "config.json"), _read(root / "provenance.json")
    if provenance["status"] not in {"complete", "guarded_resource_stop"}:
        raise ValueError("The run has no documented completion status")
    if config["row_sizes"] != [400] or config["methods"] != list(METHODS):
        raise ValueError("This figure requires the predeclared 400-row KR/R8 comparison")
    rows = []
    with (root / "distortion.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        for raw in csv.DictReader(stream):
            rows.append(dict(seed=int(raw["seed"]), method=raw["method"],
                k=int(raw["k"]), sketch_rows=int(raw["rows"]),
                epsilon=float(raw["epsilon"]),
                lambda_min=float(raw["minimum_squared_singular"]),
                effective_dimension=int(raw["effective_dimension"]),
                full_dimension=int(raw["full_dimension"])))
    seeds = list(config["seeds"])
    available = list(provenance["available_checkpoints"])
    expected = {(seed, method, k) for seed in seeds for method in METHODS for k in available}
    actual = [(r["seed"], r["method"], r["k"]) for r in rows]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("The original seed-method-checkpoint grid is incomplete or duplicated")
    if any(r["sketch_rows"] != 400 or r["epsilon"] <= 0 or r["lambda_min"] < 0
           for r in rows):
        raise ValueError("Unexpected sketch rows or invalid positive log data")
    # A rank-deficient exact Gram only defines distortion on its retained
    # numerical span.  Preserve all raw points; show only full-rank checkpoints
    # in the main panel and document the deterministic exclusion rule.
    excluded = [k for k in available if any(
        r["k"] == k and r["effective_dimension"] != r["full_dimension"] for r in rows)]
    checkpoints = [k for k in available if k not in excluded]
    if len(checkpoints) < 2:
        raise ValueError("At least two full-rank checkpoints are needed for this figure")
    index = {(r["seed"], r["method"], r["k"]): r for r in rows}
    out = Path(output).resolve() if output else root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.05, 3.10))
        xs = np.array(checkpoints, dtype=float)
        for method, (label, color, marker, linestyle) in METHODS.items():
            for ax, field in zip(axes, ("epsilon", "lambda_min")):
                values = np.array([[index[(seed, method, k)][field] for k in checkpoints]
                                   for seed in seeds], dtype=float)
                for series in values:
                    ax.plot(xs, series, color=color, lw=.55, alpha=.19, zorder=1)
                median = np.median(values, axis=0)
                q25, q75 = np.quantile(values, [.25, .75], axis=0)
                ax.fill_between(xs, q25, q75, color=color, alpha=.17, linewidth=0, zorder=2)
                ax.plot(xs, median, linestyle=linestyle, color=color, lw=1.8,
                        marker=marker, markersize=4.5, markerfacecolor="white",
                        markeredgewidth=1.1, label=label, zorder=3)
        axes[0].set_yscale("log")
        axes[0].axhline(1, color="#888888", ls=(0, (3, 2)), lw=.85, zorder=0)
        axes[0].set_ylabel(r"Subspace distortion $\varepsilon_k$")
        axes[1].set_ylabel(r"Smallest squared singular value")
        axes[1].set_ylim(0, 1.15)
        for ax, letter in zip(axes, "ab"):
            ax.set_xticks(checkpoints)
            ax.set_xlim(min(checkpoints)-.45, max(checkpoints)+.45)
            ax.set_xlabel(r"Krylov iteration $k$")
            ax.grid(axis="y", which="major", lw=.35, alpha=.20)
            ax.annotate("(%s)" % letter, xy=(0, 1), xycoords="axes fraction",
                        xytext=(0, 7), textcoords="offset points", ha="left",
                        va="bottom", fontsize=9.8, fontweight="bold")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
                   bbox_to_anchor=(.5, .99), ncol=2, frameon=False, handlelength=2.5)
        fig.subplots_adjust(left=.10, right=.985, bottom=.19, top=.78, wspace=.30)
        note = (r"Overflow queues $%d^%d$; $s=400$; %d seeds. "
                "Median/IQR; thin: seeds." % (config["n"], config["d"], len(seeds)))
        if excluded:
            note += " k=%s omitted: rank-deficient Gram." % ",".join(map(str, excluded))
        fig.text(.10, .036, note,
                 color="#555555", fontsize=7.2)
        require_matplotlib_panel_alignment(fig,
            json_out=out / "subspace_distortion.alignment.json",
            tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
        fig.savefig(out / "subspace_distortion.pdf")
        fig.savefig(out / "subspace_distortion.svg")
        fig.savefig(out / "subspace_distortion.png", dpi=600)
        plt.close(fig)
    (out / "caption.txt").write_text(
        "Six overflow queues with 12 states each. Gaussian Khatri-Rao (KR) "
        "and orthogonal TTStack (R=8) are compared at the same sketch dimension "
        "s=400 on the identical fixed span Z_k=[Ab,A^2v_1,...,A^2v_k]. "
        "The true Gram matrix uses untruncated TT contractions. "
        "%d independently seeded sketches per method; bold lines show "
        "medians, bands interquartile ranges, pale lines individual seeds. "
        "The dashed horizontal line in (a) marks epsilon=1. "
        "All %d directions at the last plotted k=%d were numerically retained. "
        "Checkpoints omitted from the main figure for rank-deficient exact Gram: %s; raw data are retained. "
        "Run status: %s; the requested maximum k was %d. "
        "This is empirical fixed-subspace fidelity, not an OSE proof or a solver speed claim.\n"
        % (len(seeds), checkpoints[-1]+1, checkpoints[-1],
           excluded, provenance["status"], config["max_k"]),
        encoding="utf-8")
    (out / "figure_manifest.json").write_text(json.dumps(dict(
        source_data=str(root / "distortion.csv"),
        source_sha256={name:_sha(root / name) for name in
                       ("distortion.csv", "config.json", "provenance.json")},
        methods=list(METHODS), sketch_rows=400, sketch_seeds=len(seeds),
        checkpoints=checkpoints, excluded_checkpoints=excluded,
        exclusion_reason="Exact Gram numerically rank deficient; raw measurements retained",
        all_plotted_directions_retained=True,
        run_status=provenance["status"], requested_max_k=config["max_k"],
        completed_k=provenance["completed_k"],
        aggregation="median and empirical 25/75 percentiles; every seed shown",
        interpretation="empirical fixed-subspace geometry, not an OSE proof"),
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(plot(args.run_root, args.output))
