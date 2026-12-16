"""Compare the two 7^7 overflow runs with the direct TT runs in Fig. 5.3.

Run after exporting overflow_recurrence/records.json. Time is the recorded
net solver time, with only the initial (zero correction) point at the origin.
"""
import argparse
import json
import logging
import math
import tempfile
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, MaxNLocator, NullLocator

if __package__:
    from .mac_oseen.report import STYLES
    from .plot_overflow_comparison import ROOT, save_csv
else:
    from mac_oseen.report import STYLES
    from plot_overflow_comparison import ROOT, save_csv


METHODS = {"direct": "overflow_comparison", "recurrence": "overflow_recurrence"}
STYLES_BY_METHOD = {"direct": STYLES["direct"], "recurrence": STYLES["w2"]}


def net_time(run):
    return run["online"] if "online" in run else run["online_seconds"]


def read_runs(root):
    pairs = {cap: {} for cap in (200, 343)}
    for method, directory in METHODS.items():
        path = root / directory / "records.json"
        runs = json.loads(path.read_text(encoding="utf-8-sig"))
        for cap, pair in pairs.items():
            run, = [r for r in runs if r["strategy"] == f"tt{cap}"]
            if (run["case"] != "overflow" or run["problem"]["shape"] != [7] * 7
                    or run["rank_cap"] != cap or run["env"]["gpu"] != "NVIDIA L4"):
                raise ValueError(f"Unexpected problem, rank or hardware in {path}")
            layers = run["stats"]["A_fused_layers"]
            if method == "direct" and layers != 2 * run["steps"]:
                raise ValueError(f"Missing direct contractions in {path}")
            if method == "recurrence" and (layers or run["stats"].get("construction") != method):
                raise ValueError(f"Expected a Hessenberg recurrence in {path}")
            pts = run["trace"]
            if (len(pts) < 2 or pts[0]["step"] != 0 or pts[0]["seconds"] < 0
                    or pts[0]["residual"] != 1 or pts[-1]["step"] != run["steps"]
                    or not math.isfinite(net_time(run))
                    or not 0 < pts[-1]["seconds"] <= net_time(run) + 1e-7
                    or not math.isclose(pts[-1]["residual"], run["dense_check"], abs_tol=5e-10)):
                raise ValueError(f"Invalid endpoints or failed audit in {path}, rank {cap}")
            for p in pts:
                if not (math.isfinite(p["residual"]) and p["residual"] > 0):
                    raise ValueError(f"Invalid residual at {p['step']} in {path}")
            for p, q in zip(pts, pts[1:]):
                if not (p["step"] < q["step"] and p["seconds"] < q["seconds"]):
                    raise ValueError(f"Unordered measurements in {path}, rank {cap}")
            pair[method] = run
    for cap, pair in pairs.items():
        direct, recurrence = pair["direct"], pair["recurrence"]
        for key in ("seed", "round_eps", "maxit", "seconds_limit"):
            if direct[key] != recurrence[key]:
                raise ValueError(f"Unpaired {key} at rank {cap}")
        for key in ("operator_hash", "rhs_hash", "index"):
            if direct["problem"][key] != recurrence["problem"][key]:
                raise ValueError(f"Unpaired problem.{key} at rank {cap}")
        for key in ("rows", "tol", "restart", "initial_guess", "period", "solution_eps"):
            if direct["config"][key] != recurrence["config"][key]:
                raise ValueError(f"Unpaired config.{key} at rank {cap}")
    return pairs


def tables(dest, pairs):
    summary, checkpoints = [], []
    for cap, pair in pairs.items():
        for method, run in pair.items():
            info = dict(rank_cap=cap, construction=method, gpu=run["env"]["gpu"])
            points = run["trace"]
            end = points[-1]
            best = min(points, key=lambda p: p["residual"])
            direct = pair["direct"]
            checks = points[1:]
            sketch_pass = [p for p in checks if p["sketch_residual"] <= run["config"]["tol"]]
            extra_checks = [p for p in checks if p["step"] % run["config"]["period"] != 0]
            milestones = {p["step"]: p for p in checks}
            summary.append(dict(
                **info, status=run["status"], steps=run["steps"],
                arnoldi_steps=len(run["stats"]["selected_indices"]),
                fused_layers=run["stats"]["A_fused_layers"], online_seconds=net_time(run),
                extra_seconds=run.get("extra"), verification_seconds=run.get("verification_seconds"),
                last_seconds=end["seconds"], last_residual=end["residual"],
                verified_residual=run["dense_check"], last_sketch_residual=end.get("sketch_residual"),
                best_k=best["step"], best_residual=best["residual"],
                peak_basis_MiB=run["peak_basis_bytes"] / 2**20,
                forced_basis_rounds=end.get("forced_calls"),
                reconstructions=len(checks), off_period_checks=len(extra_checks),
                first_sketch_pass=sketch_pass[0]["step"] if sketch_pass else None,
                first_sketch_pass_true_residual=sketch_pass[0]["residual"] if sketch_pass else None,
                seconds_100=milestones.get(100, {}).get("seconds"),
                seconds_200=milestones.get(200, {}).get("seconds"),
                seconds_300=milestones.get(300, {}).get("seconds"),
                direct_over_time_at_equal_steps=net_time(direct) / net_time(run)
                if direct["steps"] == run["steps"] else None,
                residual_over_direct=run["dense_check"] / direct["dense_check"],
            ))
            for p in points:
                checkpoints.append(dict(
                    **info, step=p["step"], seconds=p["seconds"] if p["step"] else 0.,
                    residual=p["residual"], sketch_residual=p.get("sketch_residual"),
                    basis_max_rank=p.get("rank"), solution_rank=p.get("solution_rank"),
                    kind=p.get("kind"), passed_sketch=p["sketch_residual"] <= run["config"]["tol"],
                    passed_true=p["residual"] <= run["config"]["tol"],
                ))
    save_csv(dest / "comparison.csv", summary)
    save_csv(dest / "checkpoints.csv", checkpoints)
    return checkpoints


def residual_scale(ax, values):
    low, high = math.log10(min(values)), math.log10(max(values))
    lower, upper = math.floor(low + .07), math.ceil(high - .07)
    stride = max(1, math.ceil((upper - lower) / 5))
    pad = max(.14, .055 * (upper - lower))
    ax.set_yscale("log")
    ax.set_yticks([10.**i for i in range(upper, lower - 1, -stride)])
    ax.set_ylim(10.**(min(low, lower) - pad), 10.**(max(high, upper) + pad))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_minor_locator(NullLocator())


def draw(dest, points):
    logging.getLogger("fontTools.ttLib.tables._h_e_a_d").setLevel(logging.ERROR)
    fig, axes = plt.subplots(2, 2, figsize=(7.205, 5.12), sharey="row")
    fig.subplots_adjust(left=.098, right=.983, top=.887, bottom=.086,
                        wspace=.102, hspace=.44)
    for i, cap in enumerate((200, 343)):
        group = [p for p in points if p["rank_cap"] == cap]
        for j, (field, xlabel) in enumerate((("step", "Correction step"),
                                              ("seconds", "Net solve time (s)"))):
            ax = axes[i, j]
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=".78", lw=.36, ls=(0, (2.65, 2.65)))
            ax.tick_params(top=True, right=True, length=3.1, width=.35, color=".4", pad=2.4)
            ax.set_title(f"({'abcd'[2*i+j]})", loc="left", fontsize=9.6, pad=4)
            ax.set_title(rf"$r_{{\max}}={cap}$", fontsize=10, pad=4)
            ax.set_xlabel(xlabel)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=field == "step",
                                                    steps=[1, 2, 2.5, 4, 5, 10]))
            ax.margins(x=.031)
            for method, style in STYLES_BY_METHOD.items():
                series = [p for p in group if p["construction"] == method]
                xs = [p[field] for p in series]
                ys = [p["residual"] for p in series]
                # Keep every measured vertex. Open squares allow coincident
                # black dots to remain visible, including at the endpoints.
                # Cadence changes after the first sketch pass. Distribute the
                # markers in axis units, while retaining all actual samples.
                marks=[0]
                for n in range(1, 9):
                    target=xs[-1]*(n-(.42 if method=="recurrence" else 0))/9
                    ix=min(range(len(xs)),key=lambda i:abs(xs[i]-target))
                    if min(xs[ix]-xs[marks[-1]],xs[-1]-xs[ix])>.06*xs[-1]:
                        marks.append(ix)
                marks.append(len(xs)-1)
                ax.plot(xs, ys, **style, markevery=marks)
        axes[i, 0].set_ylabel(r"$\frac{\|A(b-Ax_k)\|_2}{\|Ab\|_2}$", fontsize=12, labelpad=4)
        residual_scale(axes[i, 0], [p["residual"] for p in group])
    legend = [Line2D([], [], label=f"TT-sDGMRES ({method})", **style)
              for method, style in STYLES_BY_METHOD.items()]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.54, .999), ncol=2,
               frameon=False, handlelength=2.45, handletextpad=.57, columnspacing=2.4)
    try:
        fig.canvas.draw()
        for ax in axes.flat:
            box = ax.get_tightbbox(fig.canvas.get_renderer())
            if not all(fig.bbox.contains(*corner) for corner in box.get_points()):
                raise ValueError("An axis or label extends past the figure edge")
        fig.savefig(dest / "overflow_recurrence.pdf",
                    metadata={"Title": "Overflow queues: direct and recurrent TT-sDGMRES"})
        fig.savefig(dest / "overflow_recurrence.png", dpi=600)
    finally:
        plt.close(fig)


def render(root):
    pairs = read_runs(root)
    dest = root / METHODS["recurrence"]
    style = {"font.family": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
             "axes.formatter.use_mathtext": True, "font.size": 9.3, "axes.linewidth": .4,
             "pdf.fonttype": 42, "xtick.direction": "in", "ytick.direction": "in",
             "axes.unicode_minus": False, "path.simplify": False}
    with tempfile.TemporaryDirectory(dir=dest) as tmp, mpl.rc_context(style):
        scratch = Path(tmp)
        draw(scratch, tables(scratch, pairs))
        for path in list(scratch.iterdir()):
            path.replace(dest / path.name)
    print((dest / "comparison.csv").read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Parent of both result folders")
    render(parser.parse_args().root)
