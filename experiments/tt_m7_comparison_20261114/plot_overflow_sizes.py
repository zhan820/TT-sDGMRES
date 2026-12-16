"""Compare the measured 7^7 and 12^7 overflow queue runs by transfer probability.

    python -B -X utf8 experiments/tt_m7_comparison_20261114/plot_overflow_sizes.py

The coupling figures use direct TT-sDGMRES at the same rank cap for both sizes.
The method figures and CSVs also include all matched baselines and caps. A terminal
value is independently checked on the full vector. Statistics of the recorded
trajectory exclude the common initial residual, including for short runs.
"""
import argparse
import json
import logging
import tempfile
from pathlib import Path
from statistics import median

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

if __package__:
    from .plot_overflow_weak import ROOT, NAMES, STYLES, read_runs, residual_scale, save_csv, trace
else:
    from plot_overflow_weak import ROOT, NAMES, STYLES, read_runs, residual_scale, save_csv, trace


SIDES = (7, 12)
THETAS = (1., .05, .01, .001)
PLOT_KEY = ("direct", 343)
THETA_STYLES = dict(zip(THETAS, [
    STYLES["baseline", None], STYLES["direct", 200], STYLES["direct", 343],
    dict(color="#007d6b", ls=(0, (1.25, 1.35)), marker="^", lw=1., ms=4.1,
         mew=.62, mfc="white")
]))
RESIDUAL_LABEL = r"$\frac{\|A(b-Ax_k)\|_2}{\|Ab\|_2}$"


def paired_runs(root):
    """Select the measured methods, keeping the same settings across the two sizes."""
    weak, strong = read_runs(root)
    small = {1.: strong, **weak}
    large = {t: {} for t in THETAS}
    path = root / "overflow_sizes" / "records.json"
    for r in json.loads(path.read_text(encoding="utf-8-sig")):
        p = r["problem"]
        params = p["params"]
        t = params["theta"]
        method = r.get("construction", "baseline" if r["method"] == "dgmres" else "direct")
        key = method, r["rank_cap"]
        if key not in STYLES:
            continue
        if t not in THETAS or r.get("theta", t) != t or key in large[t]:
            raise ValueError(f"Invalid or duplicate run for {key}, theta={t}")
        ref = small[t][key]
        expected = ref["problem"]["params"]
        if (p["shape"] != [12]*7 or p["index"] != 1 or params["capacity"] != 11
                or r["case"] != "overflow" or r["method"] != ref["method"]
                or r["env"]["dtype"] != ref["env"]["dtype"]
                or any(params[k] != expected[k] for k in ("arrival_rates", "service_rates"))):
            raise ValueError(f"Unmatched problem or method for {key}, theta={t}")
        for field in ("maxit", "restart", "seconds", "tol", "period", "rows", "round_eps",
                      "solution_eps", "initial_guess", "seeds"):
            if r["config"][field] != ref["config"][field]:
                raise ValueError(f"Changed {field} for {key}, theta={t}")
        if method == "direct":
            attempted = r["stats"]["attempted_iterations"]
            reserve = r["config"]["period"] - 1 if r["status"] == "time_limit" else 0
            if (r["stats"]["A_fused_layers"] != 2*attempted
                    or not 0 <= attempted-r["trace"][-1]["step"] <= reserve):
                raise ValueError(f"Check direct construction and observations for {key}, theta={t}")
        large[t][key] = r
    keys = [key for key in STYLES if any(key in g for g in large.values())]
    if set(keys) != set(STYLES) or any(set(g) != set(keys) for g in large.values()):
        raise ValueError("A matched run is missing from the four transfer probabilities.")
    if len({r["problem"]["rhs_hash"] for g in large.values() for r in g.values()}) != 1:
        raise ValueError("The 12^7 right-hand side must be fixed.")
    operators = [{r["problem"]["operator_hash"] for r in g.values()} for g in large.values()]
    if any(len(op) != 1 for op in operators) or len(set.union(*operators)) != len(THETAS):
        raise ValueError("Check operator hashes across methods and transfer probabilities.")
    for n, groups in zip(SIDES, (small, large)):
        for t in THETAS:
            for key in keys:
                yield n, t, key, groups[t][key]


def tables(dest, runs):
    summary, checkpoints = [], []
    curves = {n: {t: {} for t in THETAS} for n in SIDES}
    for n, t, key, r in runs:
        method, cap = key
        tt = method == "direct"
        pts = trace(r)
        info = dict(n=n, d=7, N=n**7, theta=t, construction=method, rank_cap=cap,
                    gpu=r["env"]["gpu"])
        if tt:
            ranks = [p["basis_max_rank"] for p in pts[1:]]
            if not all(x is not None and 0 < x <= cap for x in ranks) or sorted(ranks) != ranks:
                raise ValueError(f"Check peak basis ranks for n={n}, theta={t}, cap={cap}")
        for p in pts:
            checkpoints.append(dict(**info, **p, passed_true=p["residual"] <= r["config"]["tol"]))
        observed = pts[1:]
        best = min(observed, key=lambda p: p["residual"])
        tail = observed[-10:]
        end = observed[-1]
        stats = r.get("stats", {})
        summary.append(dict(
            **info, status=r["status"], steps=end["step"],
            attempted_iterations=stats["attempted_iterations"] if tt else None,
            last_observed_seconds=end["seconds"],
            online_seconds=r["online"], wall_seconds=r.get("wall"), extra_seconds=r.get("extra"),
            peak_allocated_MiB=r["peak_allocated_bytes"]/2**20,
            peak_basis_MiB=r["peak_basis_bytes"]/2**20, peak_rank=end["basis_max_rank"],
            peak_solution_rank=max(p["solution_rank"] or 0 for p in observed) if tt else None,
            verified_residual=r["dense_check"], last_residual=end["residual"],
            last_sketch_residual=end["sketch_residual"], best_k=best["step"],
            best_seconds=best["seconds"], best_residual=best["residual"],
            tail_count=len(tail), tail_start_k=tail[0]["step"],
            last10_median=median(p["residual"] for p in tail),
            forced_basis_rounds=stats["local_round_stats"]["forced_calls"] if tt else None,
            forced_solution_rounds=stats["final_round_stats"]["forced_calls"] if tt else None,
        ))
        # Use only measurements, even if the residual subsequently rises.
        for exp in range(2, 9):
            hit = next((p for p in observed if p["residual"] <= 10.**-exp), {})
            summary[-1][f"first_k_1e-{exp}"] = hit.get("step")
            summary[-1][f"first_seconds_1e-{exp}"] = hit.get("seconds")
        curves[n][t][key] = pts
    save_csv(dest / "summary.csv", summary)
    save_csv(dest / "checkpoints.csv", checkpoints)
    return curves


def axes_style(ax, n, panel):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=".78", lw=.36, ls=(0, (2.65, 2.65)))
    ax.tick_params(top=True, right=True, length=3.1, width=.35, color=".4", pad=2.4)
    ax.set_title(f"({panel})", loc="left", fontsize=9.6, pad=4)
    ax.set_title(rf"$N={n}^7$", fontsize=10, pad=4)


def plot_curves(ax, group, x, y, inset=False):
    for i, (key, pts) in enumerate(group.items()):
        series = pts if y == "residual" else pts[1:]
        if key in STYLES:
            style, label = STYLES[key].copy(), NAMES[key]
        else:
            style, label = THETA_STYLES[key].copy(), rf"$\theta={key:g}$"
        if inset:
            style.update(lw=.63, ms=style["ms"]*.62, mew=.49)
        # Stagger measured symbols where the rank curves share a plateau.
        first = i+1 if y == "residual" else i
        marks = list(range(first, len(series), len(group))) or [len(series)-1]
        ax.plot([p[x] for p in series], [p[y] for p in series], label=label,
                markevery=marks, solid_joinstyle="round", **style)
    if y == "residual":
        ax.plot(0, 1, marker="o", ms=2 if inset else 2.65, mew=0, color="#202020", zorder=5)


def save(fig, dest, name):
    try:
        methods = name.startswith("overflow_methods")
        handles, labels = fig.axes[0].get_legend_handles_labels()
        legend = fig.legend(handles, labels, loc="upper center", fontsize=8.8 if methods else 9.3,
                            ncol=len(labels), bbox_to_anchor=(.534, .999), frameon=False,
                            handlelength=2.7, columnspacing=1.6, handletextpad=.55)
        fig.canvas.draw()
        for item in [*fig.axes, legend]:
            box = item.get_tightbbox(fig.canvas.get_renderer())
            if not all(fig.bbox.contains(*c) for c in box.get_points()):
                raise ValueError(f"Clipped labels in {name}")
        title = ("Overflow queues, DGMRES and direct TT-sDGMRES" if methods else
                 f"Overflow queues, direct TT-sDGMRES, rank cap {PLOT_KEY[1]}")
        fig.savefig(dest / f"{name}.pdf", metadata={"Title": title})
        fig.savefig(dest / f"{name}.png", dpi=600)
    finally:
        plt.close(fig)


def steps_figure(dest, curves, residuals):
    fig, axes = plt.subplots(2, 2, figsize=(7.205, 5.07), sharey="col", sharex=True)
    fig.subplots_adjust(left=.104, right=.982, top=.875, bottom=.091, wspace=.29, hspace=.25)
    residual_scale(axes[0, 0], residuals)
    axes[0, 1].set_ylim(0, 370)
    axes[0, 1].set_yticks([0, 100, 200, 300, 343])
    axes[0, 0].set_xlim(-8, 310)
    axes[0, 0].set_xticks(range(0, 301, 50))
    for i, n in enumerate(SIDES):
        for j, y in enumerate(("residual", "basis_max_rank")):
            ax = axes[i, j]
            axes_style(ax, n, "abcd"[2*i+j])
            plot_curves(ax, curves[n], "step", y)
            if i == 1:
                ax.set_xlabel("Correction step")
        axes[i, 0].set_ylabel(RESIDUAL_LABEL, fontsize=12, labelpad=4)
        axes[i, 1].set_ylabel("Peak TT rank of the basis", labelpad=3)
    save(fig, dest, "overflow_sizes")


def early_time(ax, group, span):
    """Magnify short trajectories only if the inset covers no measured lines."""
    ends = sorted(pts[-1]["seconds"] for pts in group.values())
    if ends[0] > .29*span:
        return
    target = max(t for t in ends if t <= .36*span)
    ticks = MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]).tick_values(0, target)
    bounds = [p["residual"] for pts in group.values() for i, p in enumerate(pts)
              if pts[min(i+1, len(pts)-1)]["seconds"] >= .365*span]
    low, high = ax.get_ylim()
    if max(bounds) < low*(high/low)**.51:
        bottom, height = .635, .316
    elif min(bounds) > low*(high/low)**.45:
        bottom, height = .115, .286
    else:
        return
    inset = ax.inset_axes([.505, bottom, .45, height])
    inset.set_yscale("log")
    visible = [p["residual"] for pts in group.values() for i, p in enumerate(pts)
               if i == 0 or pts[i-1]["seconds"] <= 1.035*ticks[-1]]
    lower = max(low, min(visible)*.28)
    inset.set_ylim(lower, high)
    inset.set_xlim(-.04*ticks[-1], 1.035*ticks[-1])
    inset.set_xticks(ticks, labels=[f"{t:g}" for t in ticks[:-1]]+[f"{ticks[-1]:g} s"])
    tick_stride = 2 if lower > 1e-4 else 4
    inset.set_yticks([10.**(-e) for e in range(0, 12, tick_stride)
                      if lower <= 10.**(-e) <= high])
    inset.tick_params(which="major", length=1.8, width=.32, pad=1.7, labelsize=6.6)
    inset.minorticks_off()
    plot_curves(inset, group, "seconds", "residual", inset=True)


def time_figure(dest, curves, residuals):
    fig, axes = plt.subplots(1, 2, figsize=(7.205, 2.91), sharey=True)
    fig.subplots_adjust(left=.103, right=.981, top=.79, bottom=.165, wspace=.105)
    residual_scale(axes[0], residuals)
    for n, ax, panel in zip(SIDES, axes, "ab"):
        group = curves[n]
        axes_style(ax, n, panel)
        span = max(pts[-1]["seconds"] for pts in group.values())
        ax.set_xlim(-.031*span, 1.036*span)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 4, 5, 10]))
        ax.set_xlabel("Net solve time (s)")
        plot_curves(ax, group, "seconds", "residual")
        early_time(ax, group, span)
    axes[0].set_ylabel(RESIDUAL_LABEL, fontsize=12, labelpad=4)
    save(fig, dest, "overflow_sizes_time")


def methods_figure(dest, curves, x):
    timed = x == "seconds"
    fig, axes = plt.subplots(len(THETAS), 2, figsize=(7.205, 9.36),
                             sharey=True, sharex=not timed)
    fig.subplots_adjust(left=.104, right=.98, top=.938, bottom=.052, wspace=.115,
                        hspace=.39 if timed else .24)
    residual_scale(axes[0, 0], [p["residual"] for data in curves.values() for group in data.values()
                                for pts in group.values() for p in pts])
    for i, t in enumerate(THETAS):
        for j, n in enumerate(SIDES):
            ax = axes[i, j]
            group = curves[n][t]
            axes_style(ax, n, chr(97+2*i+j))
            ax.set_title(rf"$N={n}^7,\quad \theta={t:g}$", fontsize=9.8, pad=4)
            plot_curves(ax, group, x, "residual")
            if timed:
                span = max(pts[-1]["seconds"] for pts in group.values())
                ax.set_xlim(-.031*span, 1.036*span)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 4, 5, 10]))
                early_time(ax, group, span)
            else:
                ax.set_xlim(-8, 310)
                ax.set_xticks(range(0, 301, 50))
        axes[i, 0].set_ylabel(RESIDUAL_LABEL, fontsize=12, labelpad=3)
    for ax in axes[-1]:
        ax.set_xlabel("Net solve time (s)" if timed else "Correction step")
    save(fig, dest, "overflow_methods_time" if timed else "overflow_methods")


def main(root):
    dest = root / "overflow_sizes"
    logging.getLogger("fontTools.ttLib.tables._h_e_a_d").setLevel(logging.ERROR)
    style = {"font.family": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
             "axes.formatter.use_mathtext": True, "font.size": 9.3, "axes.linewidth": .4,
             "pdf.fonttype": 42, "xtick.direction": "in", "ytick.direction": "in",
             "axes.unicode_minus": False, "path.simplify": False}
    with tempfile.TemporaryDirectory(dir=dest) as tmp, mpl.rc_context(style):
        scratch = Path(tmp)
        groups = tables(scratch, paired_runs(root))
        fixed = {n: {t: g[PLOT_KEY] for t, g in data.items()} for n, data in groups.items()}
        residuals = [p["residual"] for g in fixed.values() for pts in g.values() for p in pts]
        steps_figure(scratch, fixed, residuals)
        time_figure(scratch, fixed, residuals)
        methods_figure(scratch, groups, "step")
        methods_figure(scratch, groups, "seconds")
        for path in scratch.iterdir():
            path.replace(dest / path.name)
    print(dest / "summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Parent of the result folders")
    main(parser.parse_args().root)
