"""Plot the Chan TT-sDGMRES(30) reconstruction and refinement comparison.

Run python -B plot_overflow_refine.py after exporting all four new L4 runs.
The original 1e-6 result is read from overflow_restart_12pow7. In the IR
run the trace reports the retained iterate after each acceptance decision.
Each curve stops at the last measured correction, including time-limited runs.
"""
import json
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, MaxNLocator, NullLocator, StrMethodFormatter
import numpy as np


HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "output" / "experiments" / HERE.name / "overflow_refine_12pow7"
BASE = OUT.parent / "overflow_restart_12pow7" / "chan30.json"
TARGET = 1e-8
# File, exponent of the reconstruction tolerance, color, marker, dash pattern.
SERIES = (
    (BASE, 6, "black", "o", (0, (4.2, 2.1))),
    (OUT / "sol8.json", 8, "#d23318", "s", (0, (4.4, 1.7, 1.0, 1.7))),
    (OUT / "sol10.json", 10, "#007e62", "D", (0, (1.1, 1.4))),
    (OUT / "sol12.json", 12, "#8042a0", "v", (0, (6.0, 2.0))),
    (OUT / "ir12.json", 12, "#154fce", "^", "-"),
)


def read(path, exponent):
    run = json.loads(path.read_text(encoding="utf-8-sig"))
    cfg, problem = run["config"], run["problem"]
    identity = (problem["operator_hash"], problem["rhs_hash"], run["env"]["gpu"])
    if (not all(identity) or "L4" not in identity[-1] or problem["shape"] != [12] * 7
            or problem["index"] != 1 or cfg["restart"] != 30 or cfg["tol"] != TARGET
            or not math.isclose(cfg["solution_eps"], 10. ** -exponent, rel_tol=1e-12)):
        raise ValueError(f"Check the GPU, problem and solver settings in {path}")
    trace = run["trace"]
    if len(trace) < 2:
        raise ValueError(f"No measurements after the initial point in {path}")
    k, t, rho = np.array(
        [(row["step"], row["seconds"], row["residual"]) for row in trace], dtype=float
    ).T
    if not (np.isfinite([k, t, rho]).all() and (rho > 0).all()
            and k[0] == t[0] == 0 and math.isclose(rho[0], 1., rel_tol=1e-12)
            and (k == np.floor(k)).all() and (np.diff(k) > 0).all() and (np.diff(t) > 0).all()):
        raise ValueError(f"Invalid initial point, steps, times or residuals in {path}")
    if not (k[-1] == run["steps"] and t[-1] <= run["online"] + 1e-8
            and math.isclose(rho[-1], run["residual"], rel_tol=1e-10, abs_tol=1e-14)
            and math.isclose(rho[-1], run["dense_check"], rel_tol=1e-8, abs_tol=5e-10)):
        raise ValueError(f"Final measurement does not match the verified result in {path}")
    return identity, (k, t, rho)


def matched_runs():
    results = [read(path, power) for path, power, *_ in SERIES]
    if any(identity != results[0][0] for identity, _ in results[1:]):
        raise ValueError("Expected a common operator, right-hand side and GPU model")
    return [data for _, data in results]


def draw(runs):
    mpl.rcParams.update({
        "font.family": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
        "font.size": 9.3, "axes.formatter.use_mathtext": True, "pdf.fonttype": 42,
        "axes.linewidth": .36, "legend.fancybox": False, "legend.framealpha": 1.,
        "legend.edgecolor": "black", "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True, "path.simplify": False,
        "lines.scale_dashes": False,
    })
    fig, (axes, details) = plt.subplots(2, 2, figsize=(7.205, 5.08), sharey='row',
                                      gridspec_kw={'height_ratios':[1., .92]})
    fig.subplots_adjust(left=.101, right=.982, bottom=.095, top=.91, wspace=.115, hspace=.395)
    axes[0].set_ylabel(r"$\frac{\|A(b-Ax_k)\|_2}{\|Ab\|_2}$", fontsize=12, labelpad=3)
    low = min(math.log10(TARGET), math.log10(min(r[2].min() for r in runs)))
    high = max(0., math.log10(max(r[2].max() for r in runs)))
    pad = .04 * (high - low)
    threshold = dict(color=".38", lw=.68, ls=(0, (5., 2., 1., 2.)))
    keys = []
    for panel, ax in enumerate(axes):
        end = max(r[panel][-1] for r in runs)
        ticks = MaxNLocator(nbins=6 if panel == 0 else 5, integer=panel == 0,
                            steps=[1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]).tick_values(0, end)
        ax.set_xticks(ticks[(ticks >= 0) & (ticks <= 1.025 * end)])
        ax.set_xlim(-.023 * end, 1.035 * end)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.set_xlabel(("(a) Correction step", "(b) Net solve time (s)")[panel])
        ax.set_yscale("log")
        ax.set_yticks(10. ** np.arange(2 * math.floor(low / 2), 2 * math.ceil(high / 2) + 1, 2))
        ax.set_ylim(10. ** (low - pad), 10. ** (high + pad))
        ax.yaxis.set_major_formatter(LogFormatterMathtext())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(which="major", length=3.1, width=.24, color=".5", pad=2.5)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, lw=.36, color=".75", ls=(0, (2.65, 2.65)))
        ax.axhline(TARGET, zorder=1, **threshold)
        zoom=details[panel]
        zoom.set_axisbelow(True)
        zoom.set_xlim((150., 304.) if panel==0 else (290., 610.))
        zoom.set_xticks([150,180,210,240,270,300] if panel==0 else [300,360,420,480,540,600])
        zoom.set_ylim(1.,8.55)
        zoom.set_yticks([2,4,6,8])
        zoom.tick_params(which="major", length=3.1, width=.24, color=".5", pad=2.5)
        zoom.yaxis.grid(True, lw=.36, color=".75", ls=(0, (2.65, 2.65)))
        zoom.set_xlabel(("(c) Correction step (detail)", "(d) Net solve time (s, detail)")[panel])
        if panel==0:zoom.set_ylabel(r"Relative residual ($\times 10^{-5}$)")
        for j, ((path, power, color, symbol, dash), data) in enumerate(zip(SERIES, runs)):
            x, y = data[panel], data[2]
            line = dict(color=color, lw=.87, ls=dash)
            marker = dict(marker=symbol, ms=3.4 if symbol in "^v" else 3.05,
                          color=color, mfc="white", mew=.64)
            # Stagger markers on shared stretches while keeping every measured vertex.
            idx = list(range(j + 1, len(x) - 1, len(SERIES)+2))
            if idx and x[-1] - x[idx[-1]] < .035 * end:
                idx.pop()
            idx.append(len(x) - 1)
            ax.plot(x, y, zorder=2 + (len(SERIES) - j) / 10, **line)
            ax.plot(x[idx], y[idx], ls="none", zorder=3, **marker)
            zoom.plot(x,y*1e5,zorder=2+(len(SERIES)-j)/10,**line)
            take=[k for k in range(j+1,len(x)-2,len(SERIES)) if x[k]>zoom.get_xlim()[0]]+[len(x)-1]
            zoom.plot(x[take],y[take]*1e5,ls='none',zorder=3,**marker)
            if panel == 0:
                label = rf"$\varepsilon_x=10^{{-{power}}}$"
                if path.stem == "ir12":
                    label = f"IR ({label})"
                keys.append(Line2D([], [], label=label, **{**line, **marker}))
        # All runs start at the measured zero iterate with unit relative residual.
        ax.plot(runs[0][panel][0], runs[0][2][0], "o", color="black", ms=3.05,
                mew=.64, mfc="white", zorder=4, clip_on=False)
    keys.append(Line2D([], [], label=r"$10^{-8}$ target", **threshold))
    key = fig.legend(handles=keys, loc="upper center", bbox_to_anchor=(.515, .985),
                     fontsize=8.2, ncol=len(keys), handlelength=2.1, borderaxespad=0,
                     borderpad=.49, columnspacing=1.05, handletextpad=.46)
    key.get_frame().set_linewidth(.36)
    fig.savefig(OUT / "convergence.pdf")
    fig.savefig(OUT / "convergence.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    series = matched_runs()
    draw(series)
    for (path, *_), (steps, times, rho) in zip(SERIES, series):
        print(path.stem, "last measured step", int(steps[-1]), "net seconds", times[-1],
              "residual", rho[-1])
