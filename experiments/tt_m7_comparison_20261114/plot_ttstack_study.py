"""Render the fixed-480-row Neumann study from its 25 measured L4 runs.

    python -B experiments/tt_m7_comparison_20261114/plot_ttstack_study.py

Does changing the sketch reduce steps and also reduce net time? Panel (a)
reports correction steps to termination, panel (b) reports net solve time.
Each group reads from left to right in repeat order, followed by a separate
short bar at the median of all five runs. Unsuccessful runs remain visible.
Ratios to KRP use only pairs where both methods met the two stopping tests.
No solver, replay or timing measurement is invoked by this file.
"""
import csv
import json
import math
from pathlib import Path
from statistics import mean, median, stdev
import subprocess
import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "output" / "experiments" / HERE.name / "ttstack_study"
AUDIT = Path(__file__).resolve().parents[1]
VARIANTS = ("KRP", "R2", "R4", "R8", "R16")
REPEATS = range(5)
TIMINGS = ("main_map_s", "aux_map_s", "selector_s", "main_ls_s", "reconstruction_s", "check_s")


def observations(records):
    """Keep the original residual fields and distinguish times from offline audits."""
    by_key = {(r["variant"], r["repeat"]): r for r in records}
    keys = [(v, i) for v in VARIANTS for i in REPEATS]
    if len(records) != len(keys) or set(by_key) != set(keys):
        raise ValueError("Expected exactly one result per variant and repeat 0 through 4")
    seeds = [by_key["KRP", i]["sketch_seed"] for i in REPEATS]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Five distinct main sketch seeds are required")
    rows = []
    for v, i in keys:
        r = by_key[v, i]
        cfg = r.get("config", {})
        if (r["env"]["gpu"] != "NVIDIA L4" or r["sketch_seed"] != seeds[i]
                or r["main_rows"] != 480 or r["aux_rows"] != 480
                or cfg.get("N", 12**7) != 12**7 or cfg.get("tol", 1e-8) != 1e-8):
            raise ValueError(f"Unexpected device, seed or configuration at {v}, repeat {i}")
        if not (r["steps"] > 0 and math.isfinite(r["online"]) and r["online"] > 0):
            raise ValueError(f"Missing step count or net time at {v}, repeat {i}")
        residuals = [r[k] for k in ("dense_check", "residual", "sketch_residual")]
        if not all(math.isfinite(y) and y >= 0 for y in residuals):
            raise ValueError(f"Invalid residual at {v}, repeat {i}")
        ok = r["status"] == "converged"
        if ok and max(residuals) > 1e-8:
            raise ValueError(f"Convergence inconsistent with residuals at {v}, repeat {i}")
        rank = None if v == "KRP" else int(v[1:])
        if r.get("block_rank", rank or 1) != (rank or 1):
            raise ValueError(f"Sketch label and block rank disagree for {v}")
        row = dict(variant=v, repeat=i, sketch_seed=r["sketch_seed"],
                   aux_seed=r.get("aux_seed"), candidate_seed=cfg.get("sample_seed"),
                   gpu=r["env"]["gpu"], main_rows=r["main_rows"], aux_rows=r["aux_rows"],
                   block_rank=rank, blocks=480 // rank if rank else None,
                   status=r["status"], converged=int(ok), steps=r["steps"], solve_s=r["online"],
                   true_residual=r["dense_check"], tt_residual=r["residual"],
                   sketch_residual=r["sketch_residual"], relative_solution_error=r.get("rel_error"),
                   peak_basis_MiB=r["peak_basis_bytes"] / 2**20,
                   peak_GPU_MiB=r["peak_allocated_bytes"] / 2**20,
                   both_sketches_MiB=r["sketch_bytes"] / 2**20 if "sketch_bytes" in r else None,
                   max_TT_rank=r.get("peak_rank"), online_checks=r["n_checks"],
                   offline_reconstruction_s=r.get("audit_s"),
                   verification_s=r.get("verification_seconds"))
        for metric in TIMINGS:
            row[metric] = r.get("stats", {}).get(metric, r.get(metric))
        baseline = by_key["KRP", i]
        paired = ok and baseline["status"] == "converged"
        row["paired_speedup_vs_KRP"] = baseline["online"] / r["online"] if paired else None
        row["paired_steps_saved_vs_KRP"] = baseline["steps"] - r["steps"] if paired else None
        rows.append(row)
    return rows


def summaries(rows):
    """No pooling across sketch types, no censoring of terminal costs."""
    result = []
    for v in VARIANTS:
        group = [r for r in rows if r["variant"] == v]
        record = {k: group[0][k] for k in ("variant", "main_rows", "aux_rows", "block_rank", "blocks")}
        record.update(runs=len(group), converged=sum(r["converged"] for r in group))
        for metric in ("steps", "solve_s", "true_residual", "peak_basis_MiB", "peak_GPU_MiB"):
            y = [r[metric] for r in group]
            for name, fn in (("median", median), ("min", min), ("max", max),
                             ("mean", mean), ("sample_sd", stdev)):
                record[metric + "_" + name] = fn(y)
        for metric in ("sketch_residual", "relative_solution_error", "max_TT_rank", "both_sketches_MiB",
                       "online_checks", *TIMINGS):
            y = [r[metric] for r in group]
            record[metric + "_median"] = median(y) if None not in y else None
        paired = [r["paired_speedup_vs_KRP"] for r in group if r["paired_speedup_vs_KRP"] is not None]
        record["paired_converged"] = len(paired)
        record["paired_faster_than_KRP"] = sum(t > 1.0 for t in paired)
        record["paired_speedup_vs_KRP_median"] = median(paired) if paired else None
        result.append(record)
    return result


def draw(rows, out):
    """Use rank as a categorical variable, keeping KRP outside the TTStack series."""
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
    fig, axes = plt.subplots(1, 2, figsize=(7.205, 2.23))
    fig.subplots_adjust(left=.082, right=.992, bottom=.133, top=.966, wspace=.25)
    labels = ["KRP"] + [rf"$R={v[1:]}$" for v in VARIANTS[1:]]
    # Same KRP and TTStack symbols as Fig. 5.2. The positions within each
    # category encode the five paired experiments, not a continuous variable.
    marks = {"KRP": dict(marker="s", color="red", mfc="red", ms=3., mew=.30),
             "TTStack": dict(marker="^", color="blue", mfc="blue", ms=3.6, mew=.30)}
    failed = dict(marker="x", color="black", ms=4.65, mew=.85)
    legend = [Line2D([], [], ls="none", label=key, **style) for key, style in marks.items()]
    legend.append(Line2D([], [], color="black", lw=1.05, label="Median"))
    if not all(r["converged"] for r in rows):
        legend.append(Line2D([], [], ls="none", label="Not converged", **failed))

    for ax, metric, ylabel in zip(axes, ("steps", "solve_s"), ("Correction steps", "Time (s)")):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=".75", lw=.36, ls=(0, (2.65, 2.65)))
        ax.tick_params(top=True, right=True, length=3.1, width=.24, color=".5", pad=2.5)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_xlim(-.50, len(labels) - .50)
        ax.set_ylabel(ylabel, labelpad=3)
        low, high = min(r[metric] for r in rows), max(r[metric] for r in rows)
        if low <= 0:
            raise ValueError("Log axes require positive step counts and times")
        ax.set_yscale("log")
        ticks = [80, 100, 120, 150, 200, 250, 300] if metric == "steps" else [3, 5, 10, 20, 40]
        ax.set_yticks(ticks, [str(t) for t in ticks])
        pad = (high / low) ** .075
        ax.set_ylim(min(ticks[0], low) / pad, max(ticks[-1], high) * pad)
        ax.yaxis.set_minor_locator(NullLocator())

        for pos, variant in enumerate(VARIANTS):
            group = [r for r in rows if r["variant"] == variant]
            style = marks["KRP" if variant == "KRP" else "TTStack"]
            for r in group:
                x = pos - .357 + .128 * r["repeat"]
                ax.plot(x, r[metric], ls="none", **(style if r["converged"] else failed))
            center = median(r[metric] for r in group)
            ax.plot([pos + .23, pos + .40], [center, center],
                    color="black", lw=1.05, solid_capstyle="butt")
        box = ax.legend(handles=legend, loc="upper right", borderaxespad=.68, borderpad=.38,
                        handlelength=1.65, handletextpad=.48, labelspacing=.33)
        box.get_frame().set_linewidth(.36)
    # Stop horizontal guides at the legend frame, including in the vector files.
    fig.canvas.draw()
    for ax in axes:
        unit = ax.transAxes.inverted()
        key = ax.get_legend().get_window_extent().transformed(unit)
        for y, line in zip(ax.get_yticks(), ax.get_ygridlines()):
            h = unit.transform(ax.transData.transform((0, y)))[1]
            if key.y0 <= h <= key.y1:
                line.set_xdata([0., key.x0, math.nan, key.x1, 1.])
                line.set_ydata([y] * 5)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, axes=axes, panel_ids=["a", "b"], strict=True,
                                       json_out=out / "rank_sweep.alignment.json")
    fig.savefig(out / "rank_sweep.pdf")
    fig.savefig(out / "rank_sweep.svg")
    fig.savefig(out / "rank_sweep.png", dpi=600)
    plt.close(fig)


def report(folder=DATA):
    folder = Path(folder)
    rows = observations(json.loads((folder / "solver.json").read_bytes()))
    summary = summaries(rows)
    draw(rows, folder)
    for name, data in (("rank_runs.csv", rows), ("rank_summary.csv", summary)):
        with (folder / name).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    for r in summary:
        print(r["variant"], f'{r["converged"]}/{r["runs"]}',
              f'median steps {r["steps_median"]}, {r["solve_s_median"]:.4f} s, '
              f'true residual {r["true_residual_median"]:.3e}')
    for script, args in (("validate_figure.py", [Path(__file__)]),
                         ("audit_pdf_text.py", [folder / "rank_sweep.pdf"]),
                         ("audit_figure_collisions.py", [folder / "rank_sweep.pdf", "--json-out",
                                                        folder / "rank_sweep.collision-audit.json"])):
        subprocess.run([sys.executable, "-B", "-X", "utf8", str(AUDIT / script),
                        *map(str, args)], check=True)


if __name__ == "__main__":
    report()
