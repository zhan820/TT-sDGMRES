"""Plot the matched 12**7 overflow runs after exporting the Chan notebook.

Run python -B plot_overflow_chan.py. The timing coordinate is the recorded
online solve time, including construction and application of the right map.
The stationary correction and reference computation take place after the solve.
"""
import json
import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, NullLocator, StrMethodFormatter
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "output" / "experiments" / HERE.name
BASE = ROOT / "overflow_kr_12pow7"
OUT = ROOT / "overflow_chan_12pow7"
CHAN = "Chan_II_free_generator_group_inverse"
STYLES = (
    dict(label="TT-sDGMRES (unpreconditioned)", color="black",
         marker="o", ms=3.2, dashes=(3.3, 2.1), zorder=3),
    dict(label="TT-sDGMRES (Chan preconditioner)", color="blue",
         marker="^", ms=3.7, linestyle="-", zorder=2),
)


def read(folder):
    path = folder / "record.json"
    run = json.loads(path.read_text(encoding="utf-8-sig"))
    cfg, stats, env = run["config"], run["stats"], run["env"]
    if not (run["case"] == "overflow" and run["method"] == "tt_sdgmres"
            and run["window"] == 1 and run["sketch"] == "gaussian_rowwise_kr"
            and run["problem"]["shape"] == [12] * 7 and run["problem"]["index"] == 1
            and run["problem"]["N"] == 12**7 and cfg["initial_guess"] == "zero"
            and cfg["rows"] == 480 and cfg["restart"] is None and cfg["maxit"] == 300
            and cfg["seconds"] == 1000 and cfg["rank_cap"] == 200 and cfg["solution_cap"] == 384
            and cfg["round_eps"] == cfg["solution_eps"] == 1e-6 and cfg["tol"] == 1e-8
            and env["dtype"] == "torch.float64" and "L4" in env["gpu"]
            and run["seed"] == 20261114 and stats["failure"] is None
            and run["status"] in ("iteration_limit", "time_limit", "converged")):
        raise ValueError(f"Unexpected solver, problem, or termination in {path}")

    trace = run["trace"]
    if len(trace) < 2:
        raise ValueError(f"No measured correction in {path}")
    step, sec, rho = np.array([(p["step"], p["seconds"], p["residual"])
                               for p in trace], dtype=float).T
    if not (np.isfinite([step, sec, rho]).all() and np.all(rho > 0)
            and (step[0], sec[0], rho[0]) == (0., 0., 1.)
            and np.all(step == np.floor(step)) and np.all(np.diff(step) > 0)
            and np.all(np.diff(sec) > 0) and step[-1] == run["steps"] <= cfg["maxit"]
            and rho[-1] == run["residual"] and abs(rho[-1] - run["dense_check"]) < 5e-10):
        raise ValueError(f"Invalid true-residual history in {path}")
    # A time limit may fall between checks. Never extend a trace beyond
    # the last iterate with an actual residual measurement.
    if not (sec[-1] <= run["online"] + 1e-8
            and math.isclose(run["online"], stats["online_seconds"], abs_tol=1e-8)
            and math.isclose(run["wall"], run["online"] + run["extra"], abs_tol=.01)
            and (run["status"] == "time_limit" or math.isclose(sec[-1], run["online"]))):
        raise ValueError(f"Inconsistent online times in {path}")
    return run, (step, sec, rho)


def matched_runs():
    old, plain = read(BASE)
    new, chan = read(OUT)
    if not (old.get("preconditioner") is None and new["preconditioner"] == CHAN
            and old["config"] == new["config"] and old["env"]["gpu"] == new["env"]["gpu"]
            and all(old["problem"][k] == new["problem"][k]
                    for k in ("operator_hash", "rhs_hash"))):
        raise ValueError("Unmatched baseline and Chan runs")
    ps = new["stats"]["chan"]
    pre = np.array([p["chan_seconds"] for p in new["trace"][1:]], dtype=float)
    if not (ps["terms"] == 20 and ps["sampled_multiplier_error"] < 5e-9
            and 0 < pre[0] and np.all(np.diff(pre) >= 0)
            and np.all(pre <= chan[1][1:] + 1e-8)
            and pre[-1] <= ps["setup_seconds"] + ps["seconds"] <= new["online"] + 1e-8
            and math.isclose(new["seconds_with_center"],
                             new["online"] + new["precision"]["center_seconds"])):
        raise ValueError("Inconsistent preconditioner or correction timing")
    return plain, chan


def time_ticks(end):
    base = 10. ** math.floor(math.log10(end))
    for factor, intervals in ((1, 4), (1.2, 4), (1.5, 3), (2, 4), (2.5, 5),
                              (3, 3), (4, 4), (5, 5), (6, 3), (8, 4), (10, 4)):
        if base * factor >= end:
            return np.linspace(0, base * factor, intervals + 1)
    raise ValueError("Invalid time range")


def draw(runs):
    mpl.rcParams.update({
        "font.family": ["cmr10", "DejaVu Serif", "Arial"], "mathtext.fontset": "cm",
        "font.size": 9.3, "axes.formatter.use_mathtext": True, "pdf.fonttype": 42,
        "axes.linewidth": .36, "legend.fancybox": False, "legend.framealpha": 1.,
        "legend.edgecolor": "black", "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True, "path.simplify": False,
        "lines.scale_dashes": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.205, 2.65), sharey=True)
    fig.subplots_adjust(left=.101, right=.982, bottom=.17, top=.837, wspace=.115)
    axes[0].set_ylabel(r"$\frac{\|A(b-Ax_k)\|_2}{\|Ab\|_2}$", fontsize=12, labelpad=3)
    log_rho = np.log10(np.concatenate([r[2] for r in runs]))
    low, high = np.floor(log_rho.min() + .12), np.ceil(log_rho.max() - .12)
    pad = max(.16, .04 * (high - low))
    ticks = (np.arange(0, 301, 50), time_ticks(max(r[1][-1] for r in runs)))
    for i, ax in enumerate(axes):
        ax.set_xlabel(("(a) Correction step", "(b) Net solve time (s)")[i])
        ax.set_xticks(ticks[i])
        ax.set_xlim(-.04 * ticks[i][-1], 1.05 * ticks[i][-1])
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.set_yscale("log")
        ax.set_yticks(10. ** np.arange(high, low - .1, -1 if high - low <= 5 else -2))
        ax.set_ylim(10. ** (min(low, log_rho.min()) - pad),
                    10. ** (max(high, log_rho.max()) + pad))
        ax.yaxis.set_major_formatter(LogFormatterMathtext())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(which="major", length=3.1, width=.24, color=".5", pad=2.5)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, lw=.36, color=".75", ls=(0, (2.65, 2.65)))
        for j, (data, style) in enumerate(zip(runs, STYLES)):
            x, rho = data[i], data[2]
            # Thin symbols only. Keep each measured vertex even on the shorter run.
            gap = .055 * ticks[i][-1]
            markers = []
            previous = -gap * .5 if j == 0 else 0.
            for k in range(1, len(x) - 1):
                if x[k] - previous >= gap and x[-1] - x[k] >= gap:
                    markers.append(k)
                    previous = x[k]
            markers.append(len(x) - 1)
            ax.plot(x, rho, markevery=markers, mfc="white", mew=.62,
                    lw=.84, solid_joinstyle="round", **style)
        ax.plot(0., 1., "o", color="black", ms=3.2, mew=.62, mfc="white", zorder=5)
    key = fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
                     bbox_to_anchor=(.542, .985), fontsize=8.5, ncol=2, handlelength=2.4,
                     borderaxespad=0, borderpad=.46, columnspacing=1.6, handletextpad=.55)
    key.get_frame().set_linewidth(.36)
    fig.savefig(OUT / "convergence.pdf")
    fig.savefig(OUT / "convergence.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    series = matched_runs()
    draw(series)
    for style, (k, t, rho) in zip(STYLES, series):
        print(style["label"], "last measured step", int(k[-1]),
              "net seconds", t[-1], "residual", rho[-1])
