"""Plot DGMRES and two direct 7^7 TT-sDGMRES runs for each transfer probability.

Run from the project root:
    python -B -X utf8 experiments/tt_m7_comparison_20261114/plot_overflow_weak.py

The net times include online acceptance tests. Only the initial point is set
to time zero. First passes are first observed values, without interpolation.
"""
import argparse
import json
import logging
import math
import tempfile
from itertools import product
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

if __package__:
    from .plot_overflow_comparison import ROOT, save_csv
    from .plot_overflow_recurrence import residual_scale
else:
    from plot_overflow_comparison import ROOT, save_csv
    from plot_overflow_recurrence import residual_scale


NAMES = {
    ("baseline", None): "DGMRES(40)",
    ("direct", 200): r"TT-sDGMRES ($r_{\max}=200$)",
    ("direct", 343): r"TT-sDGMRES ($r_{\max}=343$)",
}
STYLES = {
    ("baseline", None): dict(color="#202020", ls=(0, (3.2, 2.15)), marker="D",
                     lw=.85, ms=3.45, mew=.72, mfc="white"),
    ("direct", 200): dict(color="#cc2728", ls="-", marker="o", lw=.87, ms=3.0, mew=.4),
    ("direct", 343): dict(color="#1656a1", ls=(0, (4, 1.7, .9, 1.7)), marker="s",
                       lw=.92, ms=4.3, mew=.76, mfc="none"),
}
ORDER = tuple(NAMES)


def read_runs(root):
    def select(folder):
        levels = {}
        records = json.loads((root / folder / "records.json").read_text(encoding="utf-8-sig"))
        for r in records:
            method = r.get("construction", "baseline" if r["method"] == "dgmres" else "direct")
            key = method, r["rank_cap"]
            if key not in ORDER:
                continue
            theta = r["problem"]["params"]["theta"]
            selected = levels.setdefault(theta, {})
            if key in selected:
                raise ValueError(f"Duplicate {key} at theta={theta} in {folder}")
            if method == "direct" and r["stats"]["A_fused_layers"] != 2 * r["steps"]:
                raise ValueError(f"Unexpected direct contractions for {key} in {folder}")
            selected[key] = r
        for theta, selected in levels.items():
            if set(selected) != set(ORDER):
                raise ValueError(f"Missing {set(ORDER)-set(selected)} at theta={theta} in {folder}")
        return dict(sorted(levels.items(), reverse=True))

    weak, strong = select("overflow_weak"), select("overflow_comparison")[1.]
    if not weak or any(not 0 <= theta < 1 for theta in weak):
        raise ValueError("Expected weak-overflow records with 0 <= theta < 1.")
    operators = {g["baseline", None]["problem"]["operator_hash"] for g in weak.values()}
    if len(operators) != len(weak):
        raise ValueError("Distinct transfer probabilities have identical operators.")
    for theta, key in product(weak, ORDER):
        r, ref = weak[theta][key], strong[key]
        p, p0 = r["problem"], ref["problem"]
        if (r["theta"] != theta
                or p0["params"]["theta"] != 1 or p["index"] != 1
                or p["shape"] != [7] * 7 or p["rhs_hash"] != p0["rhs_hash"]
                or p["operator_hash"] == p0["operator_hash"]
                or p["operator_hash"] != weak[theta]["baseline", None]["problem"]["operator_hash"]):
            raise ValueError(f"Unmatched 7^7 overflow problem for {key} at theta={theta}")
        for field in ("arrival_rates", "service_rates", "capacity"):
            if p["params"][field] != p0["params"][field]:
                raise ValueError(f"Changed {field} for {key}")
        if (r["env"]["gpu"] != ref["env"]["gpu"] or r["env"]["gpu"] != "NVIDIA L4"
                or r["strategy"] != ref["strategy"] or r["method"] != ref["method"]):
            raise ValueError(f"Unexpected method or GPU for {key}")
        for field in ("restart", "tol", "maxit", "period", "seconds", "initial_guess",
                      "rows", "solution_eps", "round_eps", "seeds"):
            if r["config"][field] != ref["config"][field]:
                raise ValueError(f"Changed config.{field} for {key}")
    return weak, strong


def trace(r):
    ordinary = r["method"] == "dgmres"
    rows = []
    for point in r["trace"]:
        k = point["step"] - (point["cycle"] if ordinary else 0)
        t = point["seconds"] if k else 0.
        rho = point["residual"]
        if (rho <= 0 or not math.isfinite(rho) or not math.isfinite(t) or
                (rows and (rows[-1]["step"] >= k or rows[-1]["seconds"] >= t))):
            raise ValueError(f"Invalid checkpoint at correction {k}.")
        rows.append(dict(step=k, seconds=t, residual=rho, kind=point["kind"],
                         sketch_residual=point.get("sketch_residual"),
                         basis_max_rank=point.get("rank"), solution_rank=point.get("solution_rank"),
                         peak_basis_MiB=point["basis_bytes"]/2**20 if "basis_bytes" in point else None,
                         forced_basis_rounds=point.get("forced_calls"),
                         forced_solution_rounds=point.get("final_forced_calls")))
    if (len(rows) < 2 or rows[0]["step"] != 0 or rows[0]["residual"] != 1
            or rows[-1]["step"] != r.get("correction_directions", r["steps"])
            or not math.isclose(rows[-1]["residual"], r["dense_check"], abs_tol=5e-10)
            or not 0 < rows[-1]["seconds"] <= r["online"] + 1e-7):
        raise ValueError("Check the initial and terminal data against the independent audit.")
    return rows


def tables(dest, weak, strong):
    summary, checkpoints, curves = [], [], {theta: {} for theta in weak}
    for theta, key in product(weak, ORDER):
        method, cap = key
        r, old = weak[theta][key], strong[key]
        pts, prev = trace(r), trace(old)
        curves[theta][key] = pts
        tt = method != "baseline"
        info = dict(construction=method, rank_cap=cap, theta=r["theta"], gpu=r["env"]["gpu"])
        tol = r["config"]["tol"]
        for p in pts:
            checkpoints.append(dict(**info, **p, passed_true=p["residual"] <= tol,
                                    passed_sketch=p["sketch_residual"] <= tol if tt else None))
        best = min(pts, key=lambda q: q["residual"])
        stats = r.get("stats", {})
        hit = next((p for p in pts if tt and p["sketch_residual"] <= tol), {})
        row = dict(
            **info, status=r["status"], steps=pts[-1]["step"],
            arnoldi_steps=len(stats["selected_indices"]) if tt else r["steps"],
            online_seconds=r["online"], extra_seconds=r.get("extra"), wall_seconds=r.get("wall"),
            verification_seconds=r.get("verification_seconds"), last_seconds=pts[-1]["seconds"],
            last_residual=pts[-1]["residual"], verified_residual=r["dense_check"],
            last_sketch_residual=pts[-1]["sketch_residual"],
            best_k=best["step"], best_residual=best["residual"],
            peak_basis_MiB=r["peak_basis_bytes"]/2**20, peak_rank=r["peak_rank"] if tt else None,
            forced_basis_rounds=pts[-1]["forced_basis_rounds"],
            forced_solution_rounds=pts[-1]["forced_solution_rounds"],
            reconstructions=stats["final_round_stats"]["calls"] if tt else None,
            residual_checks=len(pts)-1,
            off_period_checks=sum(p["step"] % r["config"]["period"] != 0 for p in pts),
            first_sketch_pass=hit.get("step"), first_sketch_pass_true_residual=hit.get("residual"),
            strong_steps=prev[-1]["step"], strong_verified_residual=old["dense_check"],
            strong_online_seconds=old["online"],
            strong_peak_basis_MiB=old["peak_basis_bytes"]/2**20,
            strong_peak_rank=old["peak_rank"] if tt else None,
            weak_over_strong_residual=r["dense_check"]/old["dense_check"],
            weak_over_strong_seconds=r["online"]/old["online"],
        )
        for exp in range(2, 9):
            reached = next((p for p in pts if p["residual"] <= 10.**-exp), {})
            row[f"first_k_1e-{exp}"] = reached.get("step")
            row[f"first_seconds_1e-{exp}"] = reached.get("seconds")
        summary.append(row)
    save_csv(dest / "summary.csv", summary)
    save_csv(dest / "checkpoints.csv", checkpoints)
    return curves


def lines(ax, group, field, span, zoom=False):
    """Stagger sparse symbols in axis units without dropping any measured vertices."""
    gap = span / (4 if zoom else 8)
    for offset, (method, pts) in enumerate(group.items()):
        xs = [p[field] for p in pts]
        ys = [p["residual"] for p in pts]
        style = STYLES[method].copy()
        if zoom:
            style.update(ms=style["ms"]*.65, lw=.64, mew=.5)
        marks = []
        for i in range(9):
            target = gap * (i + (.8, .48, .2)[offset])
            ix = min(range(len(xs)), key=lambda j: abs(xs[j]-target))
            if .045*span < xs[ix] < min(xs[-1]-.045*span, span) and (
                    not marks or xs[ix] - xs[marks[-1]] > gap*.58):
                marks.append(ix)
        ax.plot(xs, ys, **style, markevery=marks, solid_joinstyle="round")
        if not zoom or xs[-1] <= span:
            ax.plot(xs[-1], ys[-1], color=style["color"], marker=style["marker"],
                    ms=style["ms"]+.4, mew=.38, zorder=4)
    ax.plot(0, 1, "o", color="black", ms=2 if zoom else 2.7, mew=0, zorder=5)


def early_time(ax, group, span):
    """Show the first second on a common scale without hiding any data."""
    end = 1.
    if end > .18 * span:
        return
    # Bound every segment entering the right half, including its prior endpoint.
    right = [p["residual"] for pts in group.values() for i, p in enumerate(pts)
             if pts[min(i+1, len(pts)-1)]["seconds"] >= .36*span]
    low, high = ax.get_ylim()
    if not right or max(right) < low*(high/low)**.555:
        y = .645
    elif min(right) > low*(high/low)**.5:
        y = .13
    else:
        return
    inset = ax.inset_axes([.51, y, .438, .307])
    inset.set_yscale("log")
    inset.set_ylim(low, high)
    inset.set_xlim(-.044*end, 1.04*end)
    inset.set_xticks([0., .5, 1.], labels=["0", "0.5", "1 s"])
    inset.set_yticks([1, 1e-4, 1e-8])
    inset.tick_params(which="major", length=1.8, width=.32, pad=1.8, labelsize=6.7)
    inset.minorticks_off()
    lines(inset, group, "seconds", end, zoom=True)


def draw(dest, curves):
    nrows = len(curves)
    height = 2.92 + (nrows - 1) * 2.25
    fig, axes = plt.subplots(nrows, 2, figsize=(7.205, height), sharey=True,
                             sharex="col", squeeze=False)
    fig.subplots_adjust(left=.101, right=.984, top=1-.605/height, bottom=.48/height,
                        wspace=.105, hspace=.225)
    series = [pts for group in curves.values() for pts in group.values()]
    residual_scale(axes[0,0], [p["residual"] for pts in series for p in pts])
    spans = {field: max(pts[-1][field] for pts in series) for field in ("step", "seconds")}
    for i, (theta, group) in enumerate(curves.items()):
        for j, (field, span) in enumerate(spans.items()):
            ax = axes[i,j]
            ax.set_xlim(-.031*span, 1.036*span)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=".78", lw=.36, ls=(0, (2.65, 2.65)))
            ax.tick_params(top=True, right=True, length=3.1, width=.35, color=".4", pad=2.4)
            ax.set_title(f"({chr(97+2*i+j)})", loc="left", fontsize=9.6, pad=4)
            ax.set_title(rf"$\theta={theta:g}$", fontsize=10, pad=4)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=field == "step",
                                                   steps=[1, 2, 2.5, 4, 5, 10]))
            lines(ax, group, field, span)
            if field == "seconds":
                early_time(ax, group, span)
        axes[i,0].set_ylabel(r"$\frac{\|A(b-Ax_k)\|_2}{\|Ab\|_2}$", fontsize=12, labelpad=3)
    axes[-1,0].set_xlabel("Correction step")
    axes[-1,1].set_xlabel("Net solve time (s)")
    legend = [Line2D([], [], label=label, **STYLES[k]) for k, label in NAMES.items()]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.535, .997), ncol=3,
               fontsize=8.8, frameon=False, handlelength=2.52, handletextpad=.54, columnspacing=1.72)
    try:
        fig.canvas.draw()
        for ax in axes.flat:
            box = ax.get_tightbbox(fig.canvas.get_renderer())
            if not all(fig.bbox.contains(*corner) for corner in box.get_points()):
                raise ValueError("A label extends past the figure edge.")
        fig.savefig(dest / "overflow_weak.pdf",
                    metadata={"Title": "Weak overflow: DGMRES and direct TT-sDGMRES"})
        fig.savefig(dest / "overflow_weak.png", dpi=600)
    finally:
        plt.close(fig)


def compare_theta(dest, weak, strong):
    """Use each direct run's own checkpoints, ending at its observed stopping step."""
    key = ("direct", 343)
    runs = [(1., trace(strong[key]))] + [(t, trace(g[key])) for t, g in weak.items()]
    save_csv(dest/"coupling_checkpoints.csv",
             [dict(theta=theta, rank_cap=343, construction="direct", **p)
              for theta, pts in runs for p in pts])
    fig, (res, rank) = plt.subplots(1, 2, figsize=(7.205, 2.77))
    fig.subplots_adjust(left=.105, right=.982, top=.778, bottom=.166, wspace=.29)
    residual_scale(res, [p["residual"] for _, pts in runs for p in pts])
    res.set_ylabel(r"$\frac{\|A(b-Ax_k)\|_2}{\|Ab\|_2}$", fontsize=12, labelpad=4)
    rank.set_ylabel("Peak TT rank of the basis", labelpad=3)
    rank.set_ylim(0, 370)
    rank.set_yticks([0, 100, 200, 300, 343])
    for ax, title in [(res, "(a)"), (rank, "(b)")]:
        ax.set_xlim(-8, 310)
        ax.set_xticks(range(0,301,50))
        ax.set_title(title, loc="left", fontsize=9.6, pad=4)
        ax.set_xlabel("Correction step")
        ax.grid(axis="y", color=".78", lw=.36, ls=(0,(2.65,2.65)))
        ax.tick_params(top=True, right=True, length=3.1, width=.35, color=".4", pad=2.4)
        ax.set_axisbelow(True)
    styles = [*STYLES.values(),
              dict(color="#007d6b", ls=(0,(1.25,1.35)), marker="^", lw=1., ms=4.1,
                   mew=.62, mfc="white")]
    for i, (theta, pts) in enumerate(runs):
        kw = dict(styles[i % len(styles)], solid_joinstyle="round")
        marks = list(range(i+1, len(pts), len(runs)))
        res.plot([p["step"] for p in pts], [p["residual"] for p in pts],
                 markevery=marks, label=rf"$\theta={theta:g}$", **kw)
        rank.plot([p["step"] for p in pts[1:]], [p["basis_max_rank"] for p in pts[1:]],
                  markevery=[m-1 for m in marks], **kw)
    fig.legend(*res.get_legend_handles_labels(), loc="upper center", ncol=len(runs),
               bbox_to_anchor=(.537,1), frameon=False, handlelength=2.7, columnspacing=1.6)
    try:
        fig.canvas.draw()
        for ax in (res,rank):
            bb=ax.get_tightbbox(fig.canvas.get_renderer())
            assert all(fig.bbox.contains(*corner) for corner in bb.get_points())
        fig.savefig(dest/"overflow_coupling.pdf",
                    metadata={"Title":"Overflow: direct TT-sDGMRES, rank cap 343"})
        fig.savefig(dest/"overflow_coupling.png", dpi=600)
    finally:
        plt.close(fig)


def main(root):
    weak, strong = read_runs(root)
    dest = root / "overflow_weak"
    logging.getLogger("fontTools.ttLib.tables._h_e_a_d").setLevel(logging.ERROR)
    style = {"font.family": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
             "axes.formatter.use_mathtext": True, "font.size": 9.3, "axes.linewidth": .4,
             "pdf.fonttype": 42, "xtick.direction": "in", "ytick.direction": "in",
             "axes.unicode_minus": False, "path.simplify": False}
    with tempfile.TemporaryDirectory(dir=dest) as tmp, mpl.rc_context(style):
        scratch = Path(tmp)
        draw(scratch, tables(scratch, weak, strong))
        compare_theta(scratch, weak, strong)
        for part in list(scratch.iterdir()):
            part.replace(dest / part.name)
    print((dest / "summary.csv").read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Parent of the result folders")
    main(parser.parse_args().root)
