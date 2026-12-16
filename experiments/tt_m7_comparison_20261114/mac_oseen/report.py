"""Plot a paired MAC/Oseen run. Usage: python -B report.py RESULTS_DIR

Only measured online residuals enter the curves. The independent endpoint
audit and its timing are reported separately in summary.csv.
"""
import argparse
import csv
import json
import logging
import math
import tempfile
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator


METHODS = {"direct": "Direct", "w2": "Recurrence"}
STYLES = {
    "direct": dict(color="#202020", ls="-", lw=.91, marker="o", ms=3.1, mew=.45),
    "w2": dict(color="#1656a1", ls=(0, (4.1, 2.45)), lw=1.05,
               marker="s", ms=5.25, mew=.83, mfc="none"),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_pair(folder):
    pair = []
    for arm in METHODS:
        path = folder / f"run_{arm}.json"
        run = json.loads(path.read_text(encoding="utf-8-sig"))
        check(run["arm"] == arm, f"{path.name}: unexpected arm")
        check(type(run["smoke"]) is bool and run["gpu"], f"{arm}: invalid mode/device")
        check(run["nu"] > 0 and math.isfinite(run["nu"]), f"{arm}: invalid viscosity")
        check(math.prod(run["shape"]) == 3 * run["n"] ** 2, f"{arm}: MAC dimensions disagree")
        points = run["trace"]
        check(len(points) >= 2, f"{arm}: missing checkpoints")
        first = points[0]
        check(first["step"] == first["seconds"] == 0 and first["residual"] == 1,
              f"{arm}: expected the measured initial point (0, 1)")
        for p in points:
            for field in ("step", "seconds", "residual", "sketch_residual"):
                check(math.isfinite(p[field]) and p[field] >= 0, f"{arm}: invalid {field}")
        for q, p in zip(points, points[1:]):
            check(p["step"] > q["step"] and p["seconds"] >= q["seconds"],
                  f"{arm}: unordered checkpoints")
        check(points[-1]["step"] == run["steps"] and run["online"] > 0,
              f"{arm}: missing terminal checkpoint")
        for field in ("residual", "error2", "error_inf"):
            v = run["audit"][field]
            check(math.isfinite(v) and v >= 0, f"{arm}: invalid audit.{field}")
        pair.append(run)
    a, b = pair
    for key in ("n", "shape", "nu", "gpu", "smoke", "seed", "rows", "m", "rank_cap",
                "eps_b", "eps_x", "tol", "maxit", "seconds"):
        check(a[key] == b[key], f"Unpaired {key}: {a[key]} vs {b[key]}")
    for key in ("case", "repeat", "source_hash", "model_info"):
        check(a.get(key) == b.get(key), f"Unpaired {key}")
    for p, q in zip(a["trace"], b["trace"]):
        check(p.get("seed") == q.get("seed"), "Unpaired cycle seeds")
    return pair


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def tables(dest, pair):
    summary, points = [], []
    for run in pair:
        info = dict(arm=run["arm"], method=METHODS[run["arm"]], n=run["n"],
                    shape="x".join(map(str, run["shape"])), nu=run["nu"],
                    gpu=run["gpu"], smoke=run["smoke"])
        end = run["trace"][-1]
        row = dict(info, status=run["status"], steps=run["steps"], online=run["online"],
                   terminal_residual=end["residual"], terminal_sketch_residual=end["sketch_residual"])
        for key in ("residual", "augmented_residual"):
            if key in end and key in run["audit"]:
                row["abs_terminal_minus_audit_" + key] = abs(end[key] - run["audit"][key])
        row.update({k: v for k, v in run.items() if not isinstance(v, (list, dict))})
        for group, prefix in (("audit", "audit_"), ("split_seconds", "time_")):
            for key, value in (run.get(group) or {}).items():
                if not isinstance(value, (list, dict)):
                    row[prefix + key] = value
        summary.append(row)
        for p in run["trace"]:
            points.append({**info, "run_seed": run["seed"], **p})
    write_csv(dest / "summary.csv", summary)
    write_csv(dest / "checkpoints.csv", points)


def residual_scale(ax, values):
    lo, hi = min(values), max(values)
    if lo == 0:
        ax.set_yscale("symlog", linthresh=min(v for v in values if v > 0))
        return
    ax.set_yscale("log")
    a, b = math.log10(lo), math.log10(hi)
    pad = max(.065*(b-a), (.7-b+a)/2)
    a, b = a-pad, b+pad
    factors = (1, 2, 3, 5, 7) if b-a < 1.4 else (1, 2, 5) if b-a < 2.5 else (1,)
    stride = max(1, math.ceil((b-a)/6))
    ticks = [f*10.**k for k in range(math.floor(a), math.ceil(b)+1)
             for f in factors if k % stride == 0 and a < k+math.log10(f) < b]
    ax.set_yticks(ticks, [mpl.ticker.LogFormatterSciNotation(labelOnlyBase=False)(v)
                          for v in ticks])
    ax.set_ylim(10.**a, 10.**b)
    ax.yaxis.set_minor_locator(NullLocator())


def plot(dest, pair):
    logging.getLogger("fontTools.ttLib.tables._h_e_a_d").setLevel(logging.ERROR)
    fig, axes = plt.subplots(1, 2, figsize=(7.205, 2.88), sharey=True)
    fig.subplots_adjust(left=.097, right=.982, bottom=.171, top=.83, wspace=.105)
    values = [p["residual"] for run in pair for p in run["trace"]]
    for ax, field, xlabel in zip(axes, ("step", "seconds"),
                                 ("(a) Correction step", "(b) Net solve time (s)")):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=".78", lw=.36, ls=(0, (2.65, 2.65)))
        ax.tick_params(top=True, right=True, length=3.1, width=.35, color=".4", pad=2.4)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=field == "step",
                                              steps=[1, 2, 3, 4, 5, 6, 8, 10], min_n_ticks=2))
        ax.set_xlabel(xlabel)
        ax.margins(x=.029)
        for run in pair:
            xs = [p[field] for p in run["trace"]]
            ys = [p["residual"] for p in run["trace"]]
            style = STYLES[run["arm"]]
            ax.plot(xs, ys, color=style["color"], ls=style["ls"], lw=style["lw"])
            # Concentric markers keep coincident checkpoints visible without
            # shifting the observations or interpolating additional samples.
            ax.plot(xs, ys, **{**style, "ls": "none"}, zorder=4)
    residual_scale(axes[0], values)
    threshold=pair[0]["tol"]
    min_step=min(r["trace"][-2]["step"] for r in pair)
    stop=max(r["steps"] for r in pair)
    if not pair[0]["smoke"] and min_step >= .9*stop and all(
        len(r["trace"]) >= 3 and
        all(.8*threshold <= p["residual"] <= 1.5*threshold for p in r["trace"][-2:]) for r in pair
    ):
        stride=math.ceil(stop/20)*5
        axes[0].set_xticks([x for x in range(0,stop,stride) if stop-x>stride/2]+[stop])
        interval=5*max(1,round(max(r['online'] for r in pair)/25))
        axes[1].set_xticks(list(range(0,math.ceil(max(r["online"] for r in pair)),interval)))
        for ax in axes:
            ax.axhline(threshold,ls=(0,(4.,3.)),lw=.69,color='.5',zorder=1)
        # The inset shows each run's two final measurements at their actual steps.
        inset=axes[0].inset_axes([.585,.54,.35,.39])
        inset.set_xlim(min_step-.28,stop+.28)
        inset.set_ylim(.78,1.55)
        inset.set_xticks(sorted({p['step'] for r in pair for p in r['trace'][-2:]}))
        inset.set_yticks([1,1.4])
        inset.tick_params(direction="in",width=.4,length=2.25,labelsize=7.1,pad=2.25)
        inset.text(.02,1.025,rf"$\times10^{{{round(math.log10(threshold))}}}$",
                   transform=inset.transAxes,fontsize=7.1)
        inset.axhline(1.,ls=(0,(3.,2.)),lw=.58,color='.5')
        for r in pair:
            last=r["trace"][-2:]
            fmt=dict(STYLES[r["arm"]])
            fmt.update(ms=fmt["ms"]*.79,lw=.84)
            inset.plot([p["step"] for p in last],[p["residual"]/threshold for p in last],**fmt)
    axes[0].set_ylabel("Relative transformed residual")
    handles = [Line2D([], [], label=f"TT-sDGMRES ({name.lower()})", **STYLES[arm])
               for arm, name in METHODS.items()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.54, .997),
               ncol=2, frameon=False, handlelength=2.25, handletextpad=.62, columnspacing=2.4)
    if pair[0]["smoke"]:
        fig.text(.54, .5, "SMOKE TEST", color=".45", alpha=.45, fontsize=22, ha="center")
    try:
        fig.savefig(dest / "mac_oseen.pdf", metadata={"Title": "MAC/Oseen: TT-sDGMRES"})
        fig.savefig(dest / "mac_oseen.png", dpi=180 if pair[0]["smoke"] else 600)
    finally:
        plt.close(fig)


def render(folder):
    folder = Path(folder)
    pair = read_pair(folder)
    style = {"font.family": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
             "axes.formatter.use_mathtext": True, "font.size": 9.3, "axes.linewidth": .4,
             "pdf.fonttype": 42, "xtick.direction": "in", "ytick.direction": "in",
             "axes.unicode_minus": False, "path.simplify": False}
    with tempfile.TemporaryDirectory(dir=folder) as scratch, mpl.rc_context(style):
        dest = Path(scratch)
        tables(dest, pair)
        plot(dest, pair)
        for f in list(dest.iterdir()):
            f.replace(folder / f.name)
    for r in pair:
        print(f"{r['arm']}: {r['status']}, steps={r['steps']}, time={r['online']:.3f}s, "
              f"residual={r['audit']['residual']:.6g}, error2={r['audit']['error2']:.6g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder)
