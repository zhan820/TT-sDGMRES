"""Convection–diffusion and overflow queue convergence from measured residuals.

Run this script after exporting records.json. No arguments are needed in the
project tree, or pass the directory containing the three exported records.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, MaxNLocator, NullLocator, StrMethodFormatter
import numpy as np


DEFAULT = (Path(__file__).resolve().parents[2] / "output" / "experiments" /
           "tt_m7_comparison_20261114" / "convection_sketches_12pow7")
LABELS = {"dgmres": "DGMRES", "krp16": "TT-sDGMRES (KRP)",
          "two16": "TT-sDGMRES (TTStack)"}
STYLE = {
    "dgmres": dict(color="#262626", lw=.72, dashes=(3.7, 2.2), marker="o",
                   ms=2.65, mew=.60, mfc="white", zorder=4),
    "krp16": dict(color="#c44432", lw=.90, zorder=2),
    "two16": dict(color="#185e9e", lw=.90, zorder=3),
}
SHAPES = {"convection": [12] * 7, "overflow": [12] * 5}


def curves(records):
    """Return step, online seconds and true residual. Keep all available points."""
    if len(records) != 3 or {r["method"] for r in records} != LABELS.keys():
        raise ValueError("Expected one record each for DGMRES, KRP and TTStack.")
    ref = records[0]
    result = {}
    for r in records:
        method = r["method"]
        if (r["case"] not in SHAPES or r["case"] != ref["case"] or
                r["problem"]["shape"] != SHAPES[r["case"]] or
                r["problem"] != ref["problem"] or r["env"]["gpu"] != ref["env"]["gpu"]):
            raise ValueError("Need matching 12^7 convection or 12^5 overflow runs on one GPU.")
        # DGMRES stores online checks. For convection only, the TT runs also
        # include probes evaluated after the solve, paired with online times.
        rows = r["trace"] if method == "dgmres" else r["points"]
        k, time, rho = np.array([(p["step"], p["seconds"], p["residual"])
                                 for p in rows], dtype=float).T
        if not (np.isfinite([k, time, rho]).all() and np.all(rho > 0)
                and (k[0], time[0], rho[0]) == (0, 0, 1)
                and np.all(np.diff(k) > 0) and np.all(np.diff(time) >= 0)
                and k[-1] == r["steps"] and math.isclose(time[-1], r["online"])
                and math.isclose(rho[-1], r["dense_check"], rel_tol=1e-5, abs_tol=2e-10)):
            raise ValueError(f"Invalid or incomplete series for {method}.")
        result[method] = k, time, rho
    return result


def time_ticks(duration):
    """Choose a round upper tick without changing the linear seconds scale."""
    base = 10. ** math.floor(math.log10(duration))
    for factor, intervals in ((1, 4), (1.2, 4), (1.5, 3), (2, 4), (2.5, 5),
                              (3, 3), (4, 4), (5, 5), (6, 3), (8, 4), (10, 4)):
        if base * factor >= duration:
            return np.linspace(0, base * factor, intervals + 1)
    raise ValueError("Invalid time range")


def time_axis(ax, ticks, caption):
    ax.set_xlim(-.04 * ticks[-1], 1.05 * ticks[-1])
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(caption)


def draw(series, root, submission=False):
    root = Path(root)
    mpl.rcParams.update({
        "font.family": ["STIXGeneral", "Times New Roman", "Arial", "DejaVu Serif"],
        "font.size": 9, "mathtext.fontset": "cm", "pdf.fonttype": 42,
        "svg.fonttype": "none", "axes.linewidth": .45, "legend.frameon": False,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
        "ytick.right": True, "path.simplify": False, "lines.scale_dashes": False,
    })
    # A separate linear view includes the entire faster run (or faster pair).
    times = sorted(data[1][-1] for data in series.values())
    zoom = times[-1] > 5 * times[0]
    columns = 3 if zoom else 2
    fig, axs = plt.subplots(1, columns, figsize=(7.205, 2.48 if zoom else 2.68), sharey=True)
    fig.subplots_adjust(left=.086, right=.982, bottom=.19, top=.835, wspace=.117)
    y = np.concatenate([data[2] for data in series.values()])
    log_min, log_max = math.log10(min(y.min(), 1e-8)), math.log10(y.max())
    pad = max(.23, .04 * (log_max - log_min))
    end = max(data[0][-1] for data in series.values())
    axs[0].set_xlim(-.035 * end, 1.04 * end)
    axs[0].xaxis.set_major_locator(MaxNLocator(nbins=5 if zoom else 7, integer=True,
                                              steps=[1, 2, 2.5, 5, 10]))
    axs[0].set_xlabel("(a) Iteration")
    axs[0].set_ylabel(r"$\|A(b-Ax_k)\|_2 \,/\, \|Ab\|_2$", labelpad=4)
    time_axis(axs[1], time_ticks(times[-1]), "(b) Elapsed time (s)")
    if zoom:
        # If DGMRES finishes before either TT solver's first online check,
        # include those checks when this still leaves room for the fast run.
        short = times[1] if times[1] <= times[-1] / 3 else times[0]
        first_checks = max(t[1] for _, t, _ in series.values() if len(t) > 1)
        ticks = time_ticks(max(short, min(first_checks, 2.5 * times[0])))
        time_axis(axs[2], ticks, f"(c) First {ticks[-1]:g} s")
    for i, ax in enumerate(axs):
        ax.set_yscale("log")
        ax.set_yticks(10. ** np.arange(2 * math.ceil(log_min / 2), log_max + .01, 2))
        ax.set_ylim(10 ** (log_min - pad), 10 ** (log_max + pad))
        ax.yaxis.set_major_formatter(LogFormatterMathtext())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(which="major", length=2.7, width=.4, color=".40", pad=3.5)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, lw=.4, color=".80", ls=(0, (2.5, 2.5)))
        for key, label in LABELS.items():
            x, rho = series[key][min(i, 1)], series[key][2]
            # The close-up ends at the last measured point in its interval.
            # Do not fabricate a value at the crop boundary.
            stop = len(x) if i != 2 else np.searchsorted(x, ticks[-1], side="right")
            style = STYLE[key].copy()
            if key != "dgmres" and len(x) <= 40:
                style.update(marker="^" if key == "krp16" else "s",
                             ms=2.45, mew=.50, mfc="white")
            if key == "dgmres" and zoom and i == 1:
                # Retain all vertices. Thin only the hollow symbols in the
                # crowded initial region, shown in detail in the close-up.
                style["markevery"] = np.flatnonzero(x > ticks[-1]).tolist()
            ax.plot(x[:stop], rho[:stop], label=label, **style)
            if stop == len(x):
                ax.plot(x[-1], rho[-1], marker="o", ms=3.1, mew=0,
                        color=style["color"], zorder=5)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.534, 1), fontsize=9, ncol=3, handlelength=2.8,
               columnspacing=2.2, handletextpad=.55)
    fig.canvas.draw()
    audit = Path(__file__).resolve().parents[2]
    if (audit / "audit_panel_alignment.py").is_file():
        sys.path.insert(0, str(audit))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, json_out=str(root / "convergence.alignment.json"),
                                           strict=True)
    fig.savefig(root / "convergence.pdf")
    fig.savefig(root / "convergence.png", dpi=360)
    if submission:
        fig.savefig(root / "convergence.svg")
        fig.savefig(root / "convergence.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=DEFAULT)
    parser.add_argument("--submission", action="store_true", help="Also export SVG and 600 dpi TIFF.")
    args = parser.parse_args()
    draw(curves(json.loads((args.directory / "records.json").read_text(encoding="utf8"))),
         args.directory, args.submission)
