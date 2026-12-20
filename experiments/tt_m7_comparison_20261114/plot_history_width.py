"""Compare historical and fixed sampling widths for the L4 experiment.

    python -B experiments/tt_m7_comparison_20261114/plot_history_width.py

Read only the 50 recorded solves. No solver is run. Panel (a) tests how
the initial width affects expansion counts through q_60. Panel (b) tests
whether the corresponding procedures reach tolerance sooner. Its raw points
are ratios of paired online times; a value above one favors History.
The CSV contains individual runs and the plotted pointwise medians.
"""
import csv
import json
import math
import subprocess
import sys
from io import BytesIO
from itertools import accumulate
from pathlib import Path
from statistics import median
from xml.etree import ElementTree

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from history_width import ARMS, OUT, validate_batch

BASE = OUT / "history_comparison"
AUDIT = Path(__file__).resolve().parents[1]
REPEATS = range(10)
END = 60
FIXED = ARMS[:-1]
KEYS = [f"cumulative_expansions_q{j}" for j in range(1, END + 1)]
BLUE = "#1656a1"


def counts(record):
    """Call i forms q_(i+1). Count appended blocks and exclude validation-only retries."""
    events = record["split_log"]["basis"]
    calls = record["stats"]["local_round_stats"]["calls"]
    if not any(p["step"] == END for p in record["trace"]):
        return None
    if calls < END - 1:
        raise ValueError("Missing basis calls before step 60")
    per_call = [0] * END
    sites = set()
    for call, mu, _, _, rank, _, expands, *_ in events:
        if call >= END:
            continue
        if not 1 <= call < END or not 1 <= mu <= 6 or (call, mu) in sites:
            raise ValueError("Invalid or duplicate TT split")
        if record["basis_ranks"][call][mu - 1] != rank or type(expands) is not int or expands < 0:
            raise ValueError("Invalid TT rank or expansion count")
        sites.add((call, mu))
        per_call[call] += expands
    if len(sites) != 6 * (END - 1):
        raise ValueError("Incomplete split log")
    return list(accumulate(per_call))


def observations(records):
    by_id = {(r["variant"], r["repeat"]): r for r in records}
    if len(records) != 50 or set(by_id) != {(a, i) for a in ARMS for i in REPEATS}:
        raise ValueError("Expected ten complete paired rounds")
    if len({r["source_hash"] for r in records}) != 1:
        raise ValueError("Cannot combine different source bundles")
    for i in REPEATS:
        batch = [by_id[a, i] for a in ARMS]
        validate_batch(batch)
        for r in batch:
            if (r["env"]["gpu"] != "NVIDIA L4" or r["case"] != "poisson"
                    or r["config"]["n"] != 12 or r["config"]["d"] != 7):
                raise ValueError("Expected the L4 seven-mode Neumann experiment")
            if not (math.isfinite(r["online"]) and r["online"] > 0):
                raise ValueError("Need a finite positive solve time")
    rows = []
    centers, pairs = {}, {}
    for a in ARMS:
        group = []
        valid = []
        for i in REPEATS:
            r, hist = by_id[a, i], by_id["History", i]
            trace = counts(r)
            if trace is not None:
                group.append(trace)
            ratio = None
            if a in FIXED and r["status"] == hist["status"] == "converged":
                ratio = r["online"] / hist["online"]
                valid.append((i, ratio))
            row = dict(kind="run", strategy=a, repeat=i, seed=r["seed"], status=r["status"],
                       history_status=hist["status"], steps=r["steps"], net_s=r["online"],
                       history_net_s=hist["online"], fixed_over_history=ratio, pairs=None,
                       runs_to60=None)
            row.update(zip(KEYS, trace if trace is not None else [None]*END))
            rows.append(row)
        if not group:
            raise ValueError(f"No runs of {a} reached step {END}")
        centers[a] = [median(column) for column in zip(*group)]
        pairs[a] = valid
        med = median(x for _, x in valid) if valid else None
        stat = dict(kind="median", strategy=a, runs_to60=len(group),
                    pairs=len(valid) if a in FIXED else None, fixed_over_history=med)
        stat.update(zip(KEYS, centers[a]))
        rows.append(stat)
        print(f"{a}: {len(group)} runs at step {END}, median expansions {centers[a][-1]}, "
              f"{len(valid)} pairs, median time ratio {med}")
    sizes = [row["runs_to60"] for row in rows if row["kind"] == "median"]
    return rows, centers, sizes, pairs


def left_panel(ax, centers, sizes):
    """Raw cumulative counts on a scale that includes zero, with no displaced traces."""
    # Identical pointwise medians share a single trace and legend entry.
    groups = {}
    for a in ARMS:
        groups.setdefault(tuple(centers[a]), []).append(a)
    styles = {
        "F32": ("#242424", "-", "o", 2),
        "F64": ("#a64418", (0, (4, 1.8)), "s", 4),
        "F96": ("#396d57", (0, (2.2, 1.4)), "^", 6),
        "F128": ("#795c87", (0, (5, 1.5, 1, 1.5)), "D", 8),
        "History": (BLUE, "-", "v", 10),
    }
    for y, arms in groups.items():
        c, ls, mark, start = styles[arms[-1]]
        label = ", ".join(arms)
        if min(sizes) != max(sizes):
            label = ", ".join(f"{a} (n = {sizes[ARMS.index(a)]})" for a in arms)
        history = "History" in arms
        ax.step(range(1, END + 1), y, where="post", label=label, color=c,
                lw=1.2 if history else .9, ls=ls, marker=mark, ms=3.1, mec=c,
                mfc=c if history else "white", mew=.72, markevery=(start, 11),
                zorder=3 if history else 2)
    ymax = max(y[-1] for y in centers.values())
    if ymax >= 12:
        ticks = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
        ticks = [v for v in ticks if v <= ymax * 1.08]
        ax.set_yscale("function", functions=(np.log1p, np.expm1))
        ax.set_yticks(ticks, [str(t) for t in ticks])
        ax.set_ylim(-.19, np.expm1(np.log1p(ymax) + .28))
    else:
        ax.set_ylim(-.07 * max(1,ymax), 1.15 * max(1,ymax))
        ax.set_yticks(range(0, max(1, math.ceil(ymax)) + 1, 2 if ymax > 7 else 1))
    ax.set_xlim(.2, END + .8)
    ax.set_xticks([1, *range(10, END + 1, 10)])
    ax.set_xlabel(r"Basis vector index $j$", labelpad=3.5)
    ax.set_ylabel("Median cumulative expansions", labelpad=3)
    suffix = f" ({sizes[0]} runs)" if min(sizes) == max(sizes) else ""
    ax.set_title("(a) Basis construction" + suffix, fontsize=10.1, pad=7)
    ax.legend(loc="upper left", borderaxespad=.47, borderpad=.28,
              handlelength=2.05, handletextpad=.55, labelspacing=.37)


def right_panel(ax, pairs):
    """All paired ratios and a separately placed horizontal median mark."""
    values = [x for a in FIXED for _, x in pairs[a]]
    if not values or not all(math.isfinite(x) and x > 0 for x in values):
        raise ValueError("No usable pairs with positive time ratios")
    lo, hi = min(*values, 1.), max(*values, 1.)
    if hi / lo >= 4:
        ax.set_yscale("log")
        low, high = math.log(lo), math.log(hi)
        pad = max(.18, .08 * (high-low))
        ax.set_ylim(math.exp(low - pad), math.exp(high + 3 * pad))
        multipliers = (1, 2, 5) if hi/lo > 10 else (1, 1.5, 2, 3, 5, 7)
        ticks = [q * 10**p for p in range(-5, 6) for q in multipliers
                 if low - .5*pad <= math.log(q * 10**p) <= high + pad]
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.yaxis.set_minor_locator(NullLocator())
    else:
        gap = max(.1, hi - lo)
        ax.set_ylim(max(0.,lo - .08*gap), hi + .25*gap)
    ax.axhline(1., color=".47", ls=(0, (3.3, 2.5)), lw=.65, zorder=1)
    style = dict(marker="o", ls="none", color=BLUE, markeredgewidth=.35, ms=3.45)
    bar = dict(color="#151515", lw=1.35, solid_capstyle="butt")
    for ix, a in enumerate(FIXED):
        if not pairs[a]:
            continue
        offsets = np.linspace(ix - .335, ix + .15, len(pairs[a])) if len(pairs[a])>1 else [ix-.09]
        data = [v for _, v in pairs[a]]
        ax.plot(offsets, data, **style)
        med = median(data)
        ax.plot([ix + .265, ix + .422], [med, med], **bar)
    ax.set_xticks(range(4), [f"{a[1:]} ({len(pairs[a])})" for a in FIXED])
    ax.set_xlim(-.5, 3.5)
    ax.set_xlabel("Fixed width (converged pairs)",labelpad=3.5)
    ax.set_ylabel(r"Solve time ratio $T_{\mathrm{fixed}}/T_{\mathrm{History}}$",labelpad=3.)
    ax.set_title("(b) Time to convergence", fontsize=10.1, pad=7)
    ax.legend(handles=[Line2D([], [], label="Paired run", **style),
                       Line2D([], [], label="Median", **bar)],
              loc="upper center", ncol=2, handlelength=1.5, handletextpad=.52,
              borderpad=.16, borderaxespad=.5, columnspacing=1.5)


def draw(centers, sizes, pairs):
    sys.path.insert(0, str(AUDIT))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    mpl.rcParams.update({
        "font.family": ["cmr10", "DejaVu Serif", "Arial"], "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True, "font.size": 9.3, "axes.linewidth": .4,
        "pdf.fonttype": 42, "svg.fonttype": "none", "legend.fontsize": 8.1,
        "legend.frameon": False, "xtick.direction": "in", "ytick.direction": "in",
        "lines.scale_dashes": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.205, 2.68))
    fig.subplots_adjust(left=.081, right=.988, bottom=.185, top=.881, wspace=.275)
    for ax in axes:
        ax.tick_params(top=True, right=True, length=3, width=.32, color=".4", pad=2.5)
        ax.set_axisbelow(True)
    left_panel(axes[0], centers, sizes)
    right_panel(axes[1], pairs)
    fig.canvas.draw()
    alignment = require_matplotlib_panel_alignment(fig, axes=axes, panel_ids=["a", "b"],
                                                    strict=True)
    # The journal output is a PDF. Verify label editability in a vector round trip.
    with BytesIO() as svg:
        svg.name = "history_comparison.svg"
        fig.savefig(svg, format="svg")
        texts = "".join(ElementTree.fromstring(svg.getvalue()).itertext())
        if not all(k in texts for k in (*ARMS, "Paired run", "Median cumulative expansions")):
            raise ValueError("Incomplete vector labels")
    fig.savefig(BASE.with_suffix(".pdf"), metadata={
        "Title":"Initial sampling widths in randomized TT rounding",
        "Subject":json.dumps(alignment, separators=(",", ":")),
    })
    fig.savefig(BASE.with_suffix(".png"), dpi=600)
    plt.close(fig)
    print("Panel alignment", alignment["verdict"])


def main():
    rows, centers, sizes, pairs = observations(json.loads((OUT/"records.json").read_bytes()))
    draw(centers,sizes,pairs)
    with BASE.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for script,target in (("validate_figure.py", Path(__file__)),
                          ("audit_pdf_text.py", BASE.with_suffix(".pdf")),
                          ("audit_figure_collisions.py", BASE.with_suffix(".pdf"))):
        subprocess.run([sys.executable, "-B", "-X", "utf8", str(AUDIT/script), str(target)],
                       check=True)


if __name__ == "__main__":
    main()
