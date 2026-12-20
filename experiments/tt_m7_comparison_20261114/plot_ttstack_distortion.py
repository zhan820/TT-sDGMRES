"""Summarize the 400 measured fixed-subspace sketches from space.json.

Run from the project root with
    python -B experiments/tt_m7_comparison_20261114/plot_ttstack_distortion.py

The two panels compare how tensor order affects squared-norm distortion
on Ab and on the entire 12-dimensional transformed residual space. Symbols
are medians and whiskers are the 25th and 75th percentiles across 20 seeds.
Quantiles are computed on the original scale, independently per panel,
order and sketch. Both panels use the same categorical offsets and marks.
No solver or random generator is called.
"""
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "output" / "experiments" / HERE.name / "ttstack_study"
AUDIT = Path(__file__).resolve().parents[1]
ORDERS = (3, 5, 7, 9)
RANKS = (1, 2, 4, 8, 16)
SEEDS = range(20261145, 20261165)
METRICS = ("ab_distortion", "delta", "ab_ratio", "sigma_min", "sigma_max")


def observations(doc):
    if (doc["gpu"], doc["dtype"], doc["n"], doc["s"], doc["k"], doc["trials"]) != (
            "NVIDIA L4", "float64", 12, 480, 11, 20):
        raise ValueError("Incompatible device, precision or study parameters")
    spaces = {s["d"]: s for s in doc["spaces"]}
    if sorted(spaces) != list(ORDERS) or len(doc["spaces"]) != len(spaces):
        raise ValueError("Expected one fixed residual space at each order")
    by_key = {(r["d"], r["R"], r["seed"]): r for r in doc["rows"]}
    keys = [(d, rank, seed) for d in ORDERS for rank in RANKS for seed in SEEDS]
    if len(keys) != len(doc["rows"]) or set(keys) != set(by_key):
        raise ValueError("Expected one observation per order, sketch and seed")
    rows = []
    for d, rank, seed in keys:
        space = spaces[d]
        if (space["N"] != 12**d or space["dim"] != 12
                or not all(0 <= space[key] <= 1e-9 for key in ("orth_V", "orth_Q"))):
            raise ValueError(f"Invalid residual space at d={d}")
        r = by_key[d, rank, seed]
        if r["method"] != ("KRP" if rank == 1 else "TTStack"):
            raise ValueError("Sketch label disagrees with rank")
        ab, delta, ratio, lo, hi = (r[k] for k in METRICS)
        if not (all(math.isfinite(r[k]) for k in METRICS)
                and 0 < lo <= hi and lo - 1e-12 <= ratio <= hi + 1e-12
                and math.isclose(ab, abs(ratio*ratio - 1), abs_tol=1e-12)
                and math.isclose(delta, max(abs(1-lo*lo), abs(hi*hi-1)), abs_tol=1e-12)
                and 0 <= ab <= delta + 1e-10):
            raise ValueError(f"Inconsistent singular values at d={d}, rank={rank}, seed={seed}")
        rows.append(dict(d=d, N=12**d, s=480, dim=space["dim"],
                         variant="KRP" if rank == 1 else f"R{rank}",
                         method=r["method"], R=rank, seed=seed,
                         **{k: r[k] for k in METRICS}, orth_Q=space["orth_Q"],
                         orth_V=space["orth_V"], gpu=doc["gpu"]))
    return rows


def summaries(rows):
    result = []
    for d in ORDERS:
        for rank in RANKS:
            g = [r for r in rows if r["d"] == d and r["R"] == rank]
            fields = ("d", "N", "s", "dim", "variant", "method", "R")
            summary = {k: g[0][k] for k in fields}
            summary["runs"] = len(g)
            for metric in METRICS:
                values = [r[metric] for r in g]
                quartiles = np.percentile(values, [0, 25, 50, 75, 100])
                for name, q in zip(("min", "q25", "median", "q75", "max"), quartiles):
                    summary[f"{metric}_{name}"] = float(q)
            result.append(summary)
    return result


def set_scale(ax, summary, metric):
    low = min(g[metric + "_q25"] for g in summary)
    high = max(g[metric + "_q75"] for g in summary)
    if low > 0 and high / low >= 8:
        pad = (high / low)**.105
        low, high = low / pad, high * pad
        ticks = [factor * 10.**k
                 for k in range(math.floor(math.log10(low)), math.ceil(math.log10(high)) + 1)
                 for factor in (1, 2, 5) if low <= factor * 10.**k <= high]
        ax.set_yscale("log")
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylim(low, high)
    else:
        pad = max(.1*(high-low), .03*high, 1e-6)
        ax.set_ylim(max(0., low-pad), high+pad)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))


def draw(summary, out):
    sys.path.insert(0, str(AUDIT))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    # Match the type, tick lengths and aspect ratio of the Neumann storage panels.
    mpl.rcParams.update({
        "font.family": ["cmr10", "DejaVu Serif", "Arial"], "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True, "font.size": 9.3, "axes.linewidth": .36,
        "pdf.fonttype": 42, "svg.fonttype": "none", "legend.fancybox": False,
        "legend.framealpha": 1., "legend.edgecolor": "black", "legend.fontsize": 7.7,
        "xtick.direction": "in", "ytick.direction": "in", "lines.scale_dashes": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.205, 2.65))
    fig.subplots_adjust(left=.082, right=.992, bottom=.152, top=.842, wspace=.25)
    # Match the red KRP squares and blue TTStack triangles in the Neumann plots.
    # Symbol shapes identify the ranks in greyscale, even at close medians.
    styles = {
        1:  ("red",     "s", 3.0),
        2:  ("#008080", "o", 3.1),
        4:  ("black",   "d", 3.5),
        8:  ("blue",    "^", 3.6),
        16: ("#862C96", "v", 3.4),
    }
    for ax, metric, ylabel in zip(axes, ("ab_distortion", "delta"),
                                  (r"Distortion of $Ab$", r"Subspace distortion $\delta$")):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=".75", lw=.36, ls=(0, (2.65, 2.65)))
        ax.tick_params(top=True, right=True, length=3.1, width=.24, color=".5", pad=2.5)
        ax.set_xlim(-.29, len(ORDERS) - .71)
        ax.set_xticks(range(len(ORDERS)), [str(d) for d in ORDERS])
        ax.set_xlabel(r"Tensor order $d$", labelpad=3)
        ax.set_ylabel(ylabel, labelpad=3)
        set_scale(ax, summary, metric)
        for idx, rank in enumerate(RANKS):
            color, marker, size = styles[rank]
            label = "KRP" if rank == 1 else rf"TTStack ($R={rank}$)"
            g = [item for item in summary if item["R"] == rank]
            # Dodge within the four discrete order groups so the IQRs remain distinct.
            x = np.arange(len(ORDERS)) + (idx - 2) * .077
            q1, md, q3 = np.array([[r[metric + suffix] for r in g]
                                  for suffix in ("_q25", "_median", "_q75")])
            whisker = .46 + .54 * np.array(mpl.colors.to_rgb(color))
            ax.errorbar(x, md, yerr=[md-q1, q3-md], fmt="none", ecolor=whisker,
                        capsize=1.3, elinewidth=.48, capthick=.48, zorder=1)
            ax.plot(x, md, color=color, lw=.72, solid_joinstyle="round", label=label,
                    marker=marker, ms=size, mew=.30, mfc=color, zorder=2)
    handles, labels = axes[0].get_legend_handles_labels()
    box = fig.legend(handles, labels, ncol=len(handles), loc="upper center",
                     bbox_to_anchor=(.537, .979), borderaxespad=0, borderpad=.36,
                     handlelength=2., handletextpad=.40, columnspacing=1.18)
    box.get_frame().set_linewidth(.36)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, axes=axes, panel_ids=["a", "b"], strict=True,
                                       json_out=out / "distortion.alignment.json")
    fig.savefig(out / "distortion.pdf")
    fig.savefig(out / "distortion.svg")
    fig.savefig(out / "distortion.png", dpi=600)
    plt.close(fig)


def report(folder=DATA):
    folder = Path(folder)
    rows = observations(json.loads((folder / "space.json").read_bytes()))
    summary = summaries(rows)
    draw(summary, folder)
    for filename, data in (("distortion_runs.csv", rows), ("distortion_summary.csv", summary)):
        with (folder / filename).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    for g in summary:
        print(g["d"], g["variant"], f'Ab {g["ab_distortion_median"]:.4g}, '
                                   f'space {g["delta_median"]:.4g}')
    for script, args in (("validate_figure.py", [Path(__file__)]),
                         ("audit_pdf_text.py", [folder / "distortion.pdf"]),
                         ("audit_figure_collisions.py", [folder / "distortion.pdf", "--json-out",
                                                        folder / "distortion.collision-audit.json"])):
        subprocess.run([sys.executable, "-B", "-X", "utf8", str(AUDIT / script),
                        *map(str, args)], check=True)


if __name__ == "__main__":
    report()
