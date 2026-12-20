"""Plot exported 12**7 overflow histories for the three restarted solvers.

Run python -B plot_overflow_restart.py after all three JSON exports exist.
Time is the recorded cumulative net solve time at each residual measurement.
All measured vertices are retained, with only the symbols thinned for print.
"""
import json
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, MaxNLocator, NullLocator, StrMethodFormatter
import numpy as np


HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "output" / "experiments" / HERE.name / "overflow_restart_12pow7"
STYLES = {
    "sdgmres30": dict(label=r"sDGMRES(30) (TTStack, $q=4$)", color="black",
                      marker="o", ms=3.2, dashes=(3.3, 2.1), zorder=4),
    "kr30": dict(label=r"TT-sDGMRES(30) (KR, $\ell=1$)", color="red",
                 marker="s", ms=2.95, linestyle="-", zorder=2),
    "chan30": dict(label=r"TT-sDGMRES(30) + Chan (KR, $\ell=1$)", color="blue",
                   marker="^", ms=3.65, linestyle="-", zorder=3),
}


def read(path):
    run = json.loads(path.read_text(encoding="utf-8-sig"))
    problem = run["problem"]
    identity = problem["operator_hash"], problem["rhs_hash"], run["env"]["gpu"]
    if not all(identity):
        raise ValueError(f"Missing problem or GPU identifiers in {path}")
    if (problem.get("shape", [12] * 7) != [12] * 7 or problem.get("N", 12**7) != 12**7
            or problem.get("index", 1) != 1 or run.get("config", {}).get("restart", 30) != 30):
        raise ValueError(f"Expected the index-one 12**7 case with restart length 30 in {path}")
    trace = run["trace"]
    if len(trace) < 2:
        raise ValueError(f"No measured corrections in {path}")
    steps, times, rho = np.array(
        [(row["step"], row["seconds"], row["residual"]) for row in trace], dtype=float
    ).T
    if not (np.isfinite([steps, times, rho]).all() and np.all(rho > 0)
            and steps[0] == times[0] == 0 and math.isclose(rho[0], 1., rel_tol=1e-12)
            and np.all(steps == np.floor(steps)) and np.all(np.diff(steps) > 0)
            and np.all(np.diff(times) > 0)):
        raise ValueError(f"Invalid initial point or cumulative history in {path}")
    if not (steps[-1] == run["steps"] and math.isfinite(run["online"])
            and times[-1] <= run["online"] + 1e-8
            and math.isclose(rho[-1], run["residual"], rel_tol=1e-10, abs_tol=1e-14)
            and math.isclose(rho[-1], run["dense_check"], rel_tol=1e-8, abs_tol=5e-10)):
        raise ValueError(f"Last recorded measurement disagrees with the solve or dense check in {path}")
    return identity, (steps, times, rho)


def matched_runs():
    measurements = [read(OUT / f"{key}.json") for key in STYLES]
    if any(identity != measurements[0][0] for identity, _ in measurements[1:]):
        raise ValueError("All three runs must use the same operator, right-hand side and GPU model")
    return [data for _, data in measurements]


def symbols(x, xmax, series):
    # Stagger coincident traces by changing symbol placement, never coordinates.
    gap = xmax / 10
    threshold = (series + 1) * gap / 3
    result = []
    for k in range(1, len(x) - 1):
        if x[k] >= threshold and x[-1] - x[k] >= .7 * gap:
            result.append(k)
            threshold = x[k] + gap
    result.append(len(x) - 1)
    return result


def draw(runs):
    mpl.rcParams.update({
        "font.family": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
        "font.size": 9.3, "axes.formatter.use_mathtext": True, "pdf.fonttype": 42,
        "axes.linewidth": .36, "legend.fancybox": False, "legend.framealpha": 1.,
        "legend.edgecolor": "black", "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True, "path.simplify": False,
        "lines.scale_dashes": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.205, 2.73), sharey=True)
    fig.subplots_adjust(left=.101, right=.982, bottom=.17, top=.837, wspace=.115)
    axes[0].set_ylabel(r"$\frac{\|A(b-Ax_k)\|_2}{\|Ab\|_2}$", fontsize=12, labelpad=3)
    log_rho = np.log10(np.concatenate([r[2] for r in runs]))
    low = min(-1, math.floor(log_rho.min() + .12))
    high = max(0, math.ceil(log_rho.max() - .12))
    pad = max(.13, .04 * (high - low))
    for i, ax in enumerate(axes):
        end = max(r[i][-1] for r in runs)
        ticks = MaxNLocator(nbins=6 if i == 0 else 5, integer=i == 0,
                            steps=[1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]).tick_values(0, end)
        ax.set_xticks(ticks[ticks <= 1.025 * end])
        ax.set_xlim(-.04 * end, 1.05 * end)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.set_xlabel(("(a) Correction step", "(b) Net solve time (s)")[i])
        ax.set_yscale("log")
        ax.set_yticks(10. ** np.arange(high, low - .1, -1 if high - low <= 5 else -2))
        ax.set_ylim(10. ** (min(low, log_rho.min()) - pad),
                    10. ** (max(high, log_rho.max()) + pad))
        ax.yaxis.set_major_formatter(LogFormatterMathtext())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(which="major", length=3.1, width=.24, color=".5", pad=2.5)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, lw=.36, color=".75", ls=(0, (2.65, 2.65)))
        for j, (data, style) in enumerate(zip(runs, STYLES.values())):
            x, rho = data[i], data[2]
            ax.plot(x, rho, markevery=symbols(x, end, j), mfc="white", mew=.62,
                    lw=.84, solid_joinstyle="round", **style)
        ax.plot(0., 1., "o", color="black", ms=3.2, mew=.62, mfc="white", zorder=5)
    key = fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
                     bbox_to_anchor=(.515, .985), fontsize=8.25, ncol=3, handlelength=2.1,
                     borderaxespad=0, borderpad=.49, columnspacing=1.2, handletextpad=.5)
    key.get_frame().set_linewidth(.36)
    fig.savefig(OUT / "convergence.pdf")
    fig.savefig(OUT / "convergence.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    series = matched_runs()
    draw(series)
    for name, (k, t, rho) in zip(STYLES, series):
        print(name, "last measured step", int(k[-1]), "net seconds", t[-1], "residual", rho[-1])
