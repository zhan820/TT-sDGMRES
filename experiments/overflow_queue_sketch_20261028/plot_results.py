"""Plot measured overflow-queueing sketch comparisons; never run a solver.

The primary metric is ||A(b-Ax)||_2 / ||Ab||_2 with A=-Q and index one.
The saved backward_error_upper_bound is a conservative upper bound for the
previously used normalized eta_D; it is not an exact spectral backward error.
Only genuine observations and metadata-certified analytic initial states are
shown. The numerical run and the original Neumann figures are never modified.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter, NullLocator

PRIMARY_METRIC = "transformed_relative_residual"
PRIMARY_DEFINITION = "||A(b-Ax)||_2/||Ab||_2"
SECONDARY_METRIC = "backward_error_upper_bound"
SECONDARY_INTERPRETATION = ("Conservative upper bound for eta_D=||A(b-Ax)||_2/"
    "(||A||_2^2||x||_2+||Ab||_2), formed with a proved lower bound L<=||A||_2 "
    "in the denominator. Not an exact spectral-norm backward error.")
SKILL_SCRIPTS = Path(__file__).resolve().parents[1]
if SKILL_SCRIPTS.is_dir() and str(SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment

METHODS = ("kr_fixed", "otts_fixed", "kr_adaptive", "otts_adaptive")


STYLES = {
    "kr_fixed": ("KR (fixed)", "#333333", "o", "-"),
    "otts_fixed": ("TTStack (fixed)", "#2667A0", "s", "-"),
    "kr_adaptive": ("KR (adaptive)", "#8A733F", "D", (0, (5, 2))),
    "otts_adaptive": ("TTStack (adaptive)", "#B33C3C", "^", (0, (5, 2, 1.2, 2))),
}


SHORT_LABELS = {
    "kr_fixed": "KR\nfixed", "otts_fixed": "TTStack\nfixed",
    "kr_adaptive": "KR\nadaptive", "otts_adaptive": "TTStack\nadaptive",
}


STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "stix", "font.size": 9.2, "axes.labelsize": 10.2,
    "xtick.labelsize": 9.0, "ytick.labelsize": 9.0, "legend.fontsize": 9.0,
    "axes.linewidth": .7, "axes.spines.top": True, "axes.spines.right": True,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
    "ytick.right": True, "xtick.major.size": 3.2, "ytick.major.size": 3.2,
    "xtick.major.width": .65, "ytick.major.width": .65,
    "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "figure.facecolor": "white", "savefig.facecolor": "white",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite_source_value": repr(value)}
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(safe(value), ensure_ascii=False, indent=2,
                                   allow_nan=False)+"\n", encoding="utf-8")


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(value):
    return (not isinstance(value, (bool, str)) and isinstance(value, (int, float, np.number))
            and math.isfinite(float(value)))


def require_monotone(records, key, context):
    previous = -math.inf
    for row in records:
        value = row.get(key)
        if finite(value):
            if value < 0 or value < previous:
                raise ValueError("Negative/non-monotone %s in %s" % (key, context))
            previous = value


def panel_letter(ax, letter):
    ax.annotate("(%s)" % letter, xy=(0, 1), xycoords="axes fraction",
                xytext=(0, 7), textcoords="offset points", ha="left", va="bottom",
                fontweight="bold", fontsize=10)


def time_axis(ax, maximum):
    ax.set_xscale("symlog", linthresh=1.0, linscale=1.0, base=10)
    transform = ax.xaxis.get_transform()
    maximum = max(float(maximum), .01)
    upper = float(transform.inverted().transform(float(transform.transform(maximum))*1.07))
    ax.set_xlim(0, upper)
    if upper >= 1:
        ticks = [0.0]+[10.0**j for j in range(int(math.floor(math.log10(upper)))+1)]
        ax.set_xticks([t for t in ticks if t <= upper])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: "%g" % x))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    ax.xaxis.set_minor_locator(NullLocator())


def sparse_marks(xs, ys, transform, count=6):
    valid = np.flatnonzero(np.isfinite(xs) & np.isfinite(ys))
    if len(valid) <= count:
        return valid.tolist()
    positions = np.asarray([transform.transform((float(x), 1.0))[0]
                            for x in xs[valid]], dtype=float)
    targets = np.linspace(positions[0], positions[-1], count+2)[1:-1]
    return sorted({int(valid[np.argmin(abs(positions-t))]) for t in targets})


def write_csv(path, records, first_fields):
    fields = list(first_fields)+sorted({key for row in records for key in row}-set(first_fields))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({k:json.dumps(safe(v), ensure_ascii=False) if isinstance(v, (dict,list,tuple)) else v
                             for k,v in row.items()})


def plot_run(run_root, output_dir=None, reference_seed=None):
    """Render the predeclared seed and every arm's recorded outcome."""
    root = Path(run_root).resolve()
    config = read_json(root / "config.json")
    completed = read_json(root / "completed.json")
    if not completed.get("completed"):
        raise ValueError("The batch has not finished")
    summaries = read_json(root / "summary.json")
    trajectory = read_json(root / "trajectory.json")
    if reference_seed is None:
        reference_seed = int(config["seeds"][0])
    if reference_seed not in config["seeds"]:
        raise ValueError("The reference seed is outside the frozen plan")
    out = Path(output_dir).resolve() if output_dir else root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    items = {(int(s["seed"]), s["method"]): s for s in summaries}
    source_hash = {name: file_hash(root / name)
                   for name in ("config.json", "summary.json", "trajectory.json")}
    metadata = read_json(root / "input" / "problem.json")
    analytic_initial = bool(metadata.get("zero_initial_guess") and
                            metadata.get("transformed_rhs_nonzero"))
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.05, 3.08), sharey=True)
        axes[1].set_xscale("symlog", linthresh=1.0, linscale=1.0, base=10)
        maxima = [0.0, 0.0]
        observed = []
        for method in METHODS:
            summary = items.get((reference_seed, method))
            if summary is None:
                continue
            label, color, marker, linestyle = STYLES[method]
            rows = [r for r in trajectory if int(r["seed"]) == reference_seed and
                    r["method"] == method and finite(r.get(PRIMARY_METRIC)) and
                    float(r[PRIMARY_METRIC]) > 0]
            rows.sort(key=lambda r: (int(r["iteration"]), float(r.get("wall_seconds", 0))))
            if not rows:
                continue
            xk = [float(r["iteration"]) for r in rows]
            xt = [float(r["wall_seconds"]) for r in rows]
            y = [float(r[PRIMARY_METRIC]) for r in rows]
            if analytic_initial:
                xk, xt, y = [0.0] + xk, [0.0] + xt, [1.0] + y
            for ax, xx in zip(axes, (xk, xt)):
                ax.plot(xx, y, color=color, ls=linestyle, lw=1.35, label=label,
                        marker=marker, markevery=sparse_marks(np.array(xx),
                            np.array(y), ax.transData, 5), markersize=3.25,
                        markerfacecolor="white", markeredgewidth=.8)
                if not summary.get("target_met"):
                    ax.plot(xx[-1], y[-1], "x", color=color, ms=6, mew=1.25)
            maxima[0] = max(maxima[0], xk[-1])
            maxima[1] = max(maxima[1], xt[-1])
            observed += y
        if not observed:
            for ax in axes:
                ax.text(.5, .5, "No verified checkpoints", ha="center", va="center",
                        transform=ax.transAxes, fontsize=10)
            observed = [1.0]
        for ax, letter in zip(axes, "ab"):
            ax.axhline(float(config["target"]), color="#777777", lw=.8, ls=(0, (3, 2)))
            ax.set_yscale("log")
            ax.grid(which="major", alpha=.17, lw=.35)
            ax.set_ylim(max(min(min(observed), float(config["target"]))*0.45, 1e-16),
                        max(1.35, max(observed)*1.25))
            panel_letter(ax, letter)
        axes[0].set_xlim(0, max(8.0, maxima[0]*1.04))
        time_axis(axes[1], maxima[1])
        axes[0].set_xlabel(r"Krylov iteration $k$")
        axes[1].set_xlabel("Elapsed solver time (s)")
        axes[0].set_ylabel(r"Actual transformed relative residual $\rho_D$")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
                   ncol=4, frameon=False, bbox_to_anchor=(.5, .995),
                   columnspacing=1.3, handlelength=2.1)
        fig.subplots_adjust(left=.105, right=.985, bottom=.19, top=.78, wspace=.14)
        caption = ("Overflow queues, n=%d, d=%d. Dashed: %.0e target; x: target not reached."
                   % (config["n"], config["d"], config["target"]))
        fig.text(.105, .04, caption, ha="left", fontsize=7.5, color="#555555")
        require_matplotlib_panel_alignment(fig,
            json_out=out / "overflow_queue_convergence.alignment.json",
            tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
        fig.savefig(out / "overflow_queue_convergence.pdf")
        fig.savefig(out / "overflow_queue_convergence.svg")
        fig.savefig(out / "overflow_queue_convergence.png", dpi=600)
        plt.close(fig)
    paired = []
    for seed in config["seeds"]:
        for baseline, candidate in itertools.combinations(METHODS, 2):
            a, b = items.get((seed, baseline)), items.get((seed, candidate))
            ok = bool(a and b and a.get("target_met") and b.get("target_met") and
                      a.get("input_problem_sha256") == b.get("input_problem_sha256") and
                      finite(a.get("total_seconds")) and finite(b.get("total_seconds")))
            paired.append(dict(seed=seed, baseline=baseline, candidate=candidate,
                               eligible=ok, speedup=(a["total_seconds"] / b["total_seconds"])
                               if ok else None))
    write_json(out / "paired_speedups.json", paired)
    write_csv(out / "source_data.csv", trajectory,
              ("seed", "method", "iteration", "wall_seconds", PRIMARY_METRIC,
               SECONDARY_METRIC))
    write_json(out / "figure_manifest.json", dict(case="overflow_queue",
        reference_seed=reference_seed, primary_metric=PRIMARY_METRIC,
        primary_definition=PRIMARY_DEFINITION,
        secondary_metric=SECONDARY_METRIC,
        secondary_interpretation=SECONDARY_INTERPRETATION,
        analytic_initial_shown=analytic_initial, inputs_sha256=source_hash,
        runs=len(summaries), trajectory_points=len(trajectory),
        success=sum(bool(s.get("target_met")) for s in summaries),
        resource_stops=sum(s.get("status") == "resource_limit" for s in summaries)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference-seed", type=int)
    args = parser.parse_args()
    print(plot_run(args.run_root, args.output, args.reference_seed))


if __name__ == "__main__":
    main()
