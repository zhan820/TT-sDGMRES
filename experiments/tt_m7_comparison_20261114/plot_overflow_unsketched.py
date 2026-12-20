"""Compare TT coefficients from sketched and unsketched least squares.

Run python -B plot_overflow_unsketched.py PATH with PATH/trace.csv containing
method, step, seconds, residual. For each of two rank caps r, the methods are
sketch<r> and plain<r>. Both retain the auxiliary sketch for orthogonalization.

The paired panels compare true transformed residuals under tighter and looser
rank limits. One figure compares correction steps, the other net solve time.
Every vertex and marker is a measured checkpoint from one run. The lines just
join those checkpoints. No fitted, resampled or interpolated points are added.
"""

import argparse
import csv
from pathlib import Path
import re
import subprocess
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, MaxNLocator, NullLocator
import numpy as np


AUDIT = Path(__file__).resolve().parents[1]
STYLES = {
    "plain": dict(label="Unsketched least squares", color="#181818",
                  marker="o", ms=1.85, lw=.91),
    "sketch": dict(label="Sketched least squares", color="#1035ec",
                   marker="^", ms=1.84, lw=.79),
}


def read_runs(path):
    grouped = {}
    with path.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        if not {"method", "step", "seconds", "residual"} <= set(reader.fieldnames or ()):
            raise ValueError("Expected method,step,seconds,residual in trace.csv")
        for row in reader:
            match = re.fullmatch(r"(plain|sketch)([1-9]\d*)", row["method"].strip())
            if not match:
                raise ValueError(f"Unexpected method in row {reader.line_num}")
            key = (int(match[2]), match[1])
            grouped.setdefault(key, []).append(
                (int(row["step"]), float(row["seconds"]), float(row["residual"])))
    caps = sorted({cap for cap, _ in grouped})
    if len(caps) != 2 or len(grouped) != 4:
        raise ValueError("Require both plain and sketch at each of two rank caps")
    runs = {}
    for key, points in grouped.items():
        k, t, rho = np.array(sorted(points), dtype=float).T
        if (len(k) < 2 or k[0] != 0 or t[0] != 0 or rho[0] != 1
                or not np.isfinite([k, t, rho]).all() or np.any(rho <= 0)
                or np.any(np.diff(k) <= 0) or np.any(np.diff(t) <= 0)):
            raise ValueError(f"Invalid or repeated checkpoints for {key}")
        runs[key] = (k, t, rho)
    return caps, runs


def format_axes(axes, caps, runs, by_time):
    end = max(run[int(by_time)][-1] for run in runs.values())
    ticks = MaxNLocator(nbins=6, integer=not by_time,
                        steps=[1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]).tick_values(0, end)
    ticks = ticks[(ticks >= 0) & (ticks <= 1.025 * end)]
    exps = np.log10(np.concatenate([run[2] for run in runs.values()]))
    low, high = int(np.floor(exps.min()+.08)), int(np.ceil(exps.max()-.08))
    low = min(low, high-1)
    pad = max(.10, .041 * (high-low))
    stride = max(1, int(np.ceil((high-low)/8)))
    for i, (ax, cap) in enumerate(zip(axes, caps)):
        ax.set_title(rf"({chr(97+i)})  $r_{{\max}}={cap}$", fontsize=10, pad=5.2)
        ax.set_xlim(-.03 * end, 1.046 * end)
        ax.set_xticks(ticks)
        ax.set_xticklabels(["$%g$" % v for v in ticks])
        if by_time or ticks[1] >= 2:
            ax.set_xticks((ticks[:-1] + ticks[1:]) / 2, minor=True)
        ax.set_xlabel("Net solve time (s)" if by_time else "Iteration", labelpad=2.2)
        ax.set_yscale("log")
        ax.set_ylim(10.**(min(low, exps.min())-pad), 10.**(max(high, exps.max())+pad))
        ax.set_yticks(10.**np.arange(high, low-1, -stride))
        ax.yaxis.set_major_formatter(LogFormatterMathtext())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(width=.4, length=2.85, pad=3.1, color=".55", labelsize=9.15)
        ax.tick_params(which="minor", length=1.65, width=.32, color=".65")
        ax.set_axisbelow(True)
        ax.grid(which="major", color="#c6cdd4", ls=(0, (3.5, 3.5)), lw=.38)
        ax.xaxis.grid(True, which="minor", color="#d8dce0", ls=(0, (2, 3)), lw=.32)
    axes[0].set_ylabel(r"$\Vert A(b-Ax_k)\Vert_2\,/\,\Vert Ab\Vert_2$", labelpad=4.)


def plot(directory, caps, runs, by_time, submission=False):
    stem = directory / ("time" if by_time else "comparison")
    fig, axes = plt.subplots(1, 2, figsize=(7.20, 3.16), sharey=True)
    try:
        fig.subplots_adjust(left=.091, right=.979, top=.777, bottom=.169, wspace=.108)
        format_axes(axes, caps, runs, by_time)
        for ax, cap in zip(axes, caps):
            for method, style in STYLES.items():
                data = runs[cap, method]
                ax.plot(data[int(by_time)], data[2], **style, ls="-", markeredgewidth=0,
                        solid_joinstyle="round", solid_capstyle="round")
        legend = fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
                            bbox_to_anchor=(.535, .995), ncol=2, fontsize=9.1,
                            handlelength=2.6, handletextpad=.65, columnspacing=2.2,
                            edgecolor="#343434", facecolor="white", framealpha=1.,
                            fancybox=False, borderpad=.49)
        legend.get_frame().set_linewidth(.40)
        fig.canvas.draw()
        if (AUDIT / "audit_panel_alignment.py").is_file():
            from audit_panel_alignment import require_matplotlib_panel_alignment
            require_matplotlib_panel_alignment(fig, json_out=stem.with_suffix(".alignment.json"),
                                               strict=True)
        else:
            print("External alignment audit unavailable", file=sys.stderr)
        fig.savefig(stem.with_suffix(".pdf"))
        fig.savefig(stem.with_suffix(".png"), dpi=330)
        if submission:
            fig.savefig(stem.with_suffix(".svg"))
            fig.savefig(stem.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    finally:
        plt.close(fig)
    if (AUDIT / "audit_figure_collisions.py").is_file():
        for name, opts in [("audit_pdf_text.py", []), ("audit_figure_collisions.py",
                           ["--json-out", stem.with_suffix(".collisions.json")])]:
            subprocess.run([sys.executable, "-B", "-X", "utf8", AUDIT / name,
                            stem.with_suffix(".pdf"), *opts], check=True)
    else:
        print("External PDF audits unavailable", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing trace.csv")
    parser.add_argument("--submission", action="store_true", help="Also export SVG and TIFF")
    args = parser.parse_args()
    caps, runs = read_runs(args.directory / "trace.csv")
    if AUDIT.is_dir():
        sys.path.insert(0, str(AUDIT))
    mpl.rcParams.update({
        "font.family": ["Times New Roman", "Arial", "DejaVu Serif"],
        "mathtext.fontset": "cm", "font.size": 10., "pdf.fonttype": 42, "svg.fonttype": "none",
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "axes.linewidth": .45, "path.simplify": False, "agg.path.chunksize": 0,
    })
    print("Measured checkpoints", {f"{method}{cap}": len(run[0])
                                   for (cap, method), run in runs.items()}, flush=True)
    for by_time in (False, True):
        plot(args.directory, caps, runs, by_time, args.submission)


if __name__ == "__main__":
    main()
