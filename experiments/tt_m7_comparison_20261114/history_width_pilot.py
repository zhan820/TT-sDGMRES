"""Plot observed Neumann–Poisson TT ranks from the five TTStack R=8 runs.

    python -B experiments/tt_m7_comparison_20261114/history_width_pilot.py

Can rank vary across a solve yet be locally predictable? Panel (a) shows
the pointwise median and range of the five maximum ranks for j=1,...,80.
Panel (b) pools absolute changes at a fixed split across all five solves
to their individual end points K. The changes are descriptive observations
within runs, not independent replicates. Neither plot measures a speedup.

The CSV has one row per basis vector, including the initial vector. Empty
change fields exclude the initial q_1 and terminal q_K as left endpoints.
Empty five-run summaries mark rows outside the first 80 basis vectors.
No solver, replay, or new random draw is used.
"""
import csv
import json
import subprocess
import sys
from bisect import bisect_left
from io import BytesIO
from pathlib import Path
from statistics import median
from xml.etree import ElementTree

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "output" / "experiments" / HERE.name
SOURCE = DATA / "ttstack_study" / "solver.json"
OUT = DATA / "history_width"
AUDIT = Path(__file__).resolve().parents[1]
FIRST = 80
SPLITS = range(2, 6)
BOUNDS = (0, 1, 5, 16)
LABELS = ("0", "1", "2–5", "6–16", r"$>16$")


def observations(records):
    runs = sorted((r for r in records if r["variant"] == "R8"), key=lambda r: r["repeat"])
    if [r["repeat"] for r in runs] != list(range(5)):
        raise ValueError("Expected one R8 measurement for each repeat 0 through 4")
    for r in runs:
        k = r["steps"]
        cfg = r["config"]
        ranks = r["basis_ranks"]
        stats = r["stats"]["local_round_stats"]
        if not (r["case"] == "poisson" and cfg["n"] == 12 and cfg["d"] == 7
                and r["block_rank"] == 8 and r["main_rows"] == r["aux_rows"] == 480
                and r["sketch_seed"] == 20261145 + r["repeat"]
                and r["aux_seed"] == 20261173 + r["repeat"]
                and r["rounding"] == "predictive" and r["status"] == "converged"
                and k == len(ranks) and k >= FIRST and stats["calls"] == k - 1
                and stats["predicted_splits"] == (k - 2) * 6):
            raise ValueError(f"Inconsistent R8 record at repeat {r['repeat']}")
        for vector in ranks:
            if len(vector) != 6 or not all(type(x) is int and 1 <= x <= r["rank_cap"]
                                         for x in vector):
                raise ValueError("Expected six positive TT ranks per basis vector")

    summary = []
    for i in range(FIRST):
        maxima = [max(r["basis_ranks"][i]) for r in runs]
        summary.append((min(maxima), median(maxima), max(maxima)))
    rows, counts = [], [0] * len(LABELS)
    for r in runs:
        ranks = r["basis_ranks"]
        for j, vector in enumerate(ranks, start=1):
            row = dict(variant=r["variant"], repeat=r["repeat"], sketch_seed=r["sketch_seed"],
                       aux_seed=r["aux_seed"], K=len(ranks), j=j, max_rank=max(vector))
            row.update({f"r{mu}": x for mu, x in enumerate(vector, start=1)})
            limits = summary[j - 1] if j <= FIRST else (None,) * 3
            row.update(zip(("five_run_min", "five_run_median", "five_run_max"), limits))
            for mu in SPLITS:
                change = None
                if 2 <= j < len(ranks):
                    change = abs(ranks[j][mu - 1] - vector[mu - 1])
                    counts[bisect_left(BOUNDS, change)] += 1
                row[f"abs_delta_to_next_r{mu}"] = change
            rows.append(row)
    expected = len(SPLITS) * sum(r["steps"] - 2 for r in runs)
    if sum(counts) != expected:
        raise ValueError("Missing or duplicated adjacent ranks")
    return rows, summary, counts


def draw(summary, counts):
    sys.path.insert(0, str(AUDIT))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    mpl.rcParams.update({
        "font.family": ["cmr10", "DejaVu Serif", "Arial"], "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True, "font.size": 9.3, "axes.linewidth": .4,
        "pdf.fonttype": 42, "svg.fonttype": "none", "legend.fontsize": 8.1,
        "legend.frameon": False, "xtick.direction": "in", "ytick.direction": "in",
        "lines.scale_dashes": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.205, 2.54))
    fig.subplots_adjust(left=.078, right=.988, bottom=.187, top=.876, wspace=.255)
    blue = "#1656a1"
    left, right = axes
    for ax, title in zip(axes, ("(a) First 80 basis vectors", "(b) All five runs to convergence")):
        ax.set_title(title, pad=7, fontsize=10.1)
        ax.tick_params(top=True, right=True, length=3, width=.32, color=".4", pad=2.5)
        ax.set_axisbelow(True)

    x = range(1, FIRST + 1)
    low, center, high = zip(*summary)
    band = left.fill_between(x, low, high, facecolor="#d9e0e8", lw=0,
                             label="Range over five runs")
    line, = left.plot(x, center, color=blue, lw=1.25, label="Median")
    left.set_xlim(.2, FIRST + .8)
    left.set_ylim(0, max(high) * 1.07)
    left.set_yticks([0, 32, 64, 96, 128])
    left.set_xticks([1, *range(10, FIRST + 1, 10)])
    left.set_xlabel(r"Basis vector index $j$", labelpad=3.5)
    left.set_ylabel(r"Maximum TT rank of $q_j$", labelpad=3)
    for y in (32, 64):
        left.axhline(y, color=".52", lw=.5, ls=(0, (3, 2.5)), zorder=1.5)
    left.legend(handles=[line, band], loc="upper left", borderaxespad=.5,
                handlelength=1.75, handletextpad=.55, labelspacing=.45)

    total = sum(counts)
    percentages = [100 * n / total for n in counts]
    positions = list(range(len(counts)))
    right.bar(positions, percentages, width=.63, color=blue, linewidth=0)
    # cmr10 lacks the en dash used in the interval labels.
    right.set_xticks(positions, LABELS, fontfamily=["Times New Roman", "DejaVu Serif"],
                     fontsize=9.8)
    right.set_xlim(-.6, len(counts) - .4)
    right.set_ylim(0, 50)
    right.set_yticks(range(0, 51, 10))
    right.set_ylabel("Share of observations (%)", labelpad=3)
    right.set_xlabel(r"Absolute rank change $|r_\mu(q_{j+1})-r_\mu(q_j)|$", labelpad=3.5)
    for i, pct in enumerate(percentages):
        right.annotate(f"{pct:.1f}%", xy=(i, pct), xytext=(0, 3), textcoords="offset points",
                       ha="center", va="bottom", fontsize=8.5)
    right.text(.94, .91, f"{total:,} observations" + "\n" +
               r"$\mu=2,3,4,5$" + "\n" + r"$2\leq j < K$",
               transform=right.transAxes, ha="right", va="top", fontsize=8.5, linespacing=1.35)
    fig.canvas.draw()
    alignment = require_matplotlib_panel_alignment(fig, axes=axes, panel_ids=["a", "b"],
                                                    strict=True)
    # Check the two interval delimiters as editable text in an in-memory SVG.
    with BytesIO() as preview:
        preview.name = "pilot.svg"
        fig.savefig(preview, format="svg")
        text = "".join(ElementTree.fromstring(preview.getvalue()).itertext())
        if not all(label in text for label in LABELS[2:4]):
            raise ValueError("Missing interval labels in vector output")
    # Embed the measured panel geometry in the PDF without a separate QA file.
    fig.savefig(OUT / "pilot.pdf", metadata={
        "Title": "Neumann–Poisson TT ranks across five TTStack runs (R=8)",
        "Subject": json.dumps(alignment, separators=(",", ":")),
    })
    fig.savefig(OUT / "pilot.png", dpi=600)
    plt.close(fig)
    print("Panel alignment", alignment["verdict"])


def main():
    rows, summary, counts = observations(json.loads(SOURCE.read_bytes()))
    print("Observed bins", counts, "N", sum(counts), "<=1", sum(counts[:2]), "<=5", sum(counts[:3]))
    OUT.mkdir(parents=True, exist_ok=True)
    draw(summary, counts)
    with (OUT / "pilot.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for script, target in (("validate_figure.py", Path(__file__)),
                           ("audit_pdf_text.py", OUT / "pilot.pdf"),
                           ("audit_figure_collisions.py", OUT / "pilot.pdf")):
        subprocess.run([sys.executable, "-B", "-X", "utf8", str(AUDIT / script), str(target)],
                       check=True)


if __name__ == "__main__":
    main()
