"""Offline figures 5.8 through 5.12. Usage: python -B report.py RESULTS_DIR

Read exactly one measurement per run_*.json file. A full experiment has
55 performance solves and 42 diagnostic traces. A smoke check contains one
round of each kind and renders to a temporary directory only.

All observed costs are costs at termination. Paired time comparisons require
two converged runs. Diagnostic medians are pointwise, with missing bounds left
blank. The counts behind each median are in diagnostics.csv.
"""
import argparse
import csv
import json
import logging
import math
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np


ORTH = ("full", "w1", "w2", "w4", "w8", "pick4")
ROWS = ("s128", "s256", "w2", "s768", "s1024")
ARMS = ("direct", *ORTH, *(v for v in ROWS if v != "w2"))
CASES = {"poisson": "Neumann-Poisson", "convection": "Convection-diffusion", "jordan": "Jordan"}
BASE = 1e-12
EPS = (BASE, 1e-8, 1e-5, 1e-3)
CONFIGS = [(e, BASE) for e in EPS] + [(BASE, e) for e in EPS[1:]]
RULE = {"gap_qr": "qr_ok", "gap_column": "qr_ok", "gap_sigma": "qr_ok",
        "true_bound": "true_bound_ok", "decay_bound": "decay_ok",
        "decay_polynomial": "decay_ok", "decay_truncation": "decay_ok"}
FIELDS = ("gap", "gap_basis", "gap_reconstruction", "gap_combined",
          "true_residual", "delta", *RULE)
BLUE, RUST, GREEN, BLACK = "#1656a1", "#a64418", "#396d57", "#202020"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def observed(values):
    values = [v for v in values if v is not None]
    return median(values) if values else None


def load(folder, convection_only=False, diag_only=False):
    perf, diag, metadata = {}, {}, []
    for path in sorted(folder.glob("run_d*.json" if diag_only else "run_*.json")):
        try:
            r = json.loads(path.read_text(encoding="utf-8-sig"))
            key = r["repeat"]
            check(type(key) is int and type(r["smoke"]) is bool, "invalid repeat or smoke flag")
            metadata.append((r["smoke"], r["gpu"], r.get("source_hash"),r["kind"]))
            if r["kind"] == "perf":
                target, key = perf, (r["arm"], key)
                for f in ("steps", "online", "residual", "rounds", "projections", "peak_rank", "rows"):
                    check(math.isfinite(r[f]) and r[f] >= 0, f"invalid {f}")
                check(r["online"] > 0 and r["trace"][0]["step"] == 0, "missing start time or initial point")
                check(r["trace"][-1]["step"] == r["steps"], "terminal checkpoint missing")
                if not r["smoke"]:
                    rows = int(r["arm"][1:]) if r["arm"] in ROWS and r["arm"] != "w2" else 480
                    check(r["rows"] == rows, f"expected {rows} sketch rows")
            else:
                check(r["kind"] == "diag", "unknown run type")
                target, key = diag, (r["case"], r["eps_b"], r["eps_x"], key)
                seq = [p["step"] for p in r["trace"]]
                check(seq and seq == list(range(1, len(seq)+1)), "incomplete correction trace")
                check(r["smoke"] or len(seq) == 16, "expected 16 diagnostic steps")
                for point in r["trace"]:
                    for metric in ("gap", "true_residual", "gap_qr", "gap_column",
                                   "gap_sigma", "true_bound", "decay_bound"):
                        if metric not in RULE or point.get(RULE[metric], point["embedding_ok"]):
                            val = point[metric]
                            check(val is not None and math.isfinite(val) and val >= 0,
                                  f"invalid {metric} at step {point['step']}")
            check(key not in target, f"duplicate run {key}")
            target[key] = r
        except (KeyError, ValueError, IndexError, TypeError) as err:
            raise ValueError(f"{path.name}: {err}") from err
    check(metadata, f"No run_*.json files in {folder}")
    check(len({(s,g) for s,g,_,_ in metadata}) == 1, "Mixed experiment modes or devices")
    for kind in ("perf","diag"):
        check(len({h for s,g,h,t in metadata if t==kind})<=1,"Mixed source bundles in "+kind)
    smoke, gpu = metadata[0][:2]
    cases = {"convection"} if convection_only else {"convection", "jordan"}
    if not convection_only and {c for c, *_ in diag} == {"poisson", "jordan"}:
        cases = {"poisson", "jordan"}
    for name, actual, expected in (
        ("perf", perf, {(a, i) for a in ARMS for i in range(1 if smoke else 5)}),
        ("diag", diag, {(c, b, x, i) for c in cases for b, x in CONFIGS
                        for i in range(1 if smoke else 3)})):
        if diag_only and name=="perf":
            continue
        missing, extra = sorted(expected - actual.keys()), sorted(actual.keys() - expected)
        check(not missing and not extra,
              f"{name}: missing {len(missing)} {missing[:6]}, unexpected {len(extra)} {extra[:6]}")
    print(f"{gpu}, {len(perf)} performance runs, {len(diag)} diagnostic runs")
    return smoke, perf, diag


def write_csv(path, data):
    keys = list(dict.fromkeys(k for row in data for k in row))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(data)


def scalars(record):
    return {k: v for k, v in record.items() if not isinstance(v, (dict, list))}


def tables(dest, perf, diag):
    runs, checkpoints, summary, curves = [], [], [], {}
    groups = defaultdict(list)
    for (arm, i), r in sorted(perf.items()):
        ref = perf["w2", i]
        check(r.get("seed") == ref.get("seed"), f"Unpaired seed at {arm}, repeat {i}")
        paired = ref["status"] == r["status"] == "converged"
        row = dict(scalars(r), time_over_w2=r["online"]/ref["online"] if paired else None)
        row.update({"time_" + key: val for key,val in (r.get("split_seconds") or {}).items()})
        groups[arm].append(row)
        runs.append(row)
        for pt in r["trace"]:
            checkpoints.append(dict(kind="perf", arm=arm, repeat=i, **scalars(pt)))
    for arm in (ARMS if perf else []):
        g = groups[arm]
        ok = [r for r in g if r["status"] == "converged"]
        ratios = [r["time_over_w2"] for r in g if r["time_over_w2"] is not None]
        stat = dict(kind="perf", arm=arm, gpu=g[0]["gpu"], rows=g[0]["rows"],
                    runs=len(g), converged=len(ok), paired_with_w2=len(ratios),
                    med_paired_time_over_w2=observed(ratios),
                    med_s_to_convergence=observed(r["online"] for r in ok),
                    med_steps_to_convergence=observed(r["steps"] for r in ok))
        for field in ("steps", "residual", "online", "rounds", "projections", "peak_rank",
                      "time_columns", "time_arnoldi", "time_ls", "time_reconstruction", "time_true_check"):
            stat["med_terminal_" + field] = observed(r.get(field) for r in g)
        summary.append(stat)
    points = defaultdict(list)
    for (case, b, x, i), r in sorted(diag.items()):
        runs.append(scalars(r))
        for pt in r["trace"]:
            checkpoints.append(dict(kind="diag", case=case, repeat=i, eps_b=b, eps_x=x, **scalars(pt)))
            points[case, b, x, pt["step"]].append(pt)
    for (case, b, x, step), data in sorted(points.items()):
        stat = dict(kind="diag", gpu=next(iter(diag.values()))["gpu"], case=case, eps_b=b,
                    eps_x=x, step=step, runs=len(data))
        for flag in ("embedding_ok", "qr_ok", "decay_ok"):
            stat["n_" + flag] = sum(bool(pt[flag]) for pt in data)
        stat["n_gap_resolved"] = sum(bool(pt.get("gap_resolved")) for pt in data)
        for metric in FIELDS:
            vals = [pt[metric] for pt in data if pt.get(metric) is not None and
                    (metric not in RULE or pt.get(RULE[metric], pt["embedding_ok"]))]
            stat[metric] = observed(vals)
            stat["n_" + metric] = len(vals)
        curves[case, b, x, step] = stat
    final_step = min(len(r["trace"]) for r in diag.values())
    summary.extend(v for k, v in curves.items() if k[-1] == final_step)
    write_csv(dest/"runs.csv", runs)
    write_csv(dest/"checkpoints.csv", checkpoints)
    write_csv(dest/"diagnostics.csv", list(curves.values()))
    write_csv(dest/"summary.csv", summary)
    return groups, curves, final_step


def panels(rows=1):
    fig, grid = plt.subplots(rows, 2, squeeze=False, figsize=(7.205, 2.93*rows))
    fig.subplots_adjust(left=.096, right=.982, bottom=.164/rows, top=1-.194/rows,
                        wspace=.315, hspace=.55)
    for ax in grid.flat:
        ax.tick_params(top=True, right=True, length=3.1, width=.32, color=".4", pad=2.4)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=".78", lw=.36, ls=(0, (2.65, 2.65)))
    return fig, grid.ravel()


def scale(ax, vals, *, residual=False, integer=False):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return
    lo, hi = min(vals), max(vals)
    if residual or (lo > 0 and hi/lo > 8):
        if lo == 0:
            floor = min((y for y in vals if y > 0), default=1e-16)
            ax.set_yscale("symlog", linthresh=floor)
        else:
            ax.set_yscale("log")
            a, b = math.log10(lo), math.log10(hi)
            pad = max(.09*(b-a), (.73-b+a)/2)
            a, b = a-pad, b+pad
            if b-a < 2.6:
                factors = (1,2,3,5,7) if b-a < 1.5 else (1,2,5)
                ticks = [(v, p) for p in range(math.floor(a), math.ceil(b)+1)
                         for v in factors if a+.015 < p+math.log10(v) < b-.015]
            else:
                stride = max(1, math.ceil((b-a)/6))
                ticks = [(1,p) for p in range(math.floor((a+.015)/stride)*stride, math.ceil(b), stride)
                         if a+.015 < p < b-.015]
            def label(v, p):
                if -1 <= p <= 3:
                    return f"{v*10.**p:g}"
                prefix = "" if v == 1 else rf"{v}\cdot"
                return "$" + prefix + rf"10^{{{p}}}$"
            ax.set_yticks([v*10.**p for v,p in ticks], [label(v,p) for v,p in ticks])
            ax.set_ylim(10.**a, 10.**b)
        ax.yaxis.set_minor_locator(NullLocator())
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=integer))
        ax.margins(y=.1)


def legend(fig, labels, top=.999):
    fig.legend(handles=labels, loc="upper center", bbox_to_anchor=(.54, top),
               ncol=len(labels), borderaxespad=.15, handlelength=2, columnspacing=1.6,
               handletextpad=.55)


def save(fig, dest, number, smoke):
    if smoke:
        fig.text(.5, .5, "SMOKE TEST", transform=fig.transFigure, rotation=18,
                 fontsize=30, alpha=.25, color=RUST, ha="center", va="center")
    fig.canvas.draw()
    fig.savefig(dest / f"fig5.{number}.pdf", metadata={"Title": f"TT-sDGMRES, Figure 5.{number}"})
    fig.savefig(dest / f"fig5.{number}.png", dpi=150 if smoke else 600)
    plt.close(fig)


def construction(dest, perf, smoke):
    """Show paired data only. The first seed is fixed by the experiment plan."""
    pairs=[(perf["direct",i],perf["w2",i]) for i in range(5)
           if ("direct",i) in perf and ("w2",i) in perf]
    check(pairs and pairs[0][0]["repeat"]==0,"The first pair is not complete")
    for a,b in pairs:
        check(a["seed"]==b["seed"] and a["gpu"]==b["gpu"]
              and a["source_hash"]==b["source_hash"] and a["rows"]==b["rows"]
              and a["model_info"]==b["model_info"],"Invalid pairing")
    fig,axes=panels(2)
    styles=[dict(color=BLACK,marker="o",ms=3.7,lw=.93,mew=.6),
            dict(color=BLUE,marker="s",ms=3.65,lw=.96,mew=.74,mfc="white")]
    for i,(ax,field,xlab) in enumerate(zip(axes[:2],("step","seconds"),("Correction step","Net time (s)"))):
        vals=[]
        for j,r in enumerate(pairs[0]):
            pts=r["trace"]
            xs=[t[field] for t in pts]
            ys=[t["residual"] for t in pts]
            vals.extend(ys)
            ax.plot(xs,ys,ls=("-","--")[j],**styles[j])
        scale(ax,vals,residual=True)
        ax.set_xlabel(xlab)
        ax.set_ylabel("Relative transformed residual")
        ax.set_title(f"({'ab'[i]}) True residual, first pair")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=not i))
    for i,(ax,field,label) in enumerate(zip(axes[2:],("online","residual"),
                                          ("Net time (s)","Relative transformed residual"))):
        vals=[]
        for j,pair in enumerate(pairs):
            x=pair[0]["repeat"]+1
            end=[r[field] for r in pair]
            vals.extend(end)
            ax.plot([x-.13,x+.13],end,lw=.7,color=".48")
            for pos,v,style in zip((x-.13,x+.13),end,styles):
                ax.plot(pos,v,ls="none",**style)
        scale(ax,vals,residual=bool(i))
        ax.set_title(("(c) Net time at termination","(d) Residual at termination")[i])
        ax.set_ylabel(label)
        ax.set_xlabel("Paired run")
        xt=[pair[0]["repeat"]+1 for pair in pairs]
        ax.set_xticks(xt)
        ax.set_xlim(min(xt)-.62,max(xt)+.62)
    names=("Direct","Recurrence")
    legend(fig,[Line2D([],[],ls=("-","--")[j],label=(
        f"{name} ({sum(p[j]['status']=='converged' for p in pairs)}/{len(pairs)} converged)"),**styles[j])
        for j,name in enumerate(names)])
    if len(pairs)<5 and not smoke:
        fig.text(.54,.49,f"Interim results   /   {len(pairs)} of 5 pairs complete",ha="center",fontsize=8.6)
    save(fig,dest,8,smoke)


def performance(dest, groups, smoke, number):
    fig, axes = panels()
    arms, ticks, xlabel, metrics = {
        8: (("direct", "w2"), [], "Paired run", ("online", "residual")),
        9: (ORTH, ["Full", "1", "2", "4", "8", "4 of 16"],
            r"Orthogonalization (window $\ell$)", ("online", "projections")),
        12: (ROWS, [str(groups[a][0]["rows"]) for a in ROWS],
             r"TTStack rows $s$", ("steps", "residual")),
    }[number]
    titles = {"online": "Net time to termination", "residual": "Terminal residual",
              "projections": "Orthogonalization cost", "steps": "Steps to termination"}
    unique_steps = {r["steps"] for arm in arms for r in groups[arm]}
    if number == 12 and len(unique_steps) == 1:
        metrics = ("online", "residual")
        titles["online"] = f"Net time at {next(iter(unique_steps))} steps"
    labels = {"online": "Time (s)", "residual": "Relative transformed residual",
              "projections": "Number of projections", "steps": "Correction steps"}
    direct = dict(marker="s", color=RUST, mfc="white", ms=4.3, mew=.83)
    regular = dict(marker="o", color=BLUE, ms=3.55, mew=.32)
    stop = dict(marker="x", color=BLACK, ms=4.6, mew=.85)
    med = dict(color=BLACK, lw=1.3, solid_capstyle="butt")
    outcomes = [r["status"] == "converged" for a in arms for r in groups[a]]
    if number == 8:
        keys = []
        for arm, name, style in (("direct","Direct",direct),("w2","Recurrence",regular)):
            solved = sum(r["status"]=="converged" for r in groups[arm])
            keys.append(Line2D([], [], ls="none", label=f"{name} ({solved}/{len(groups[arm])})", **style))
    else:
        keys = [Line2D([], [], label="Median at termination", **med)]
        if any(outcomes):
            keys.insert(0, Line2D([], [], ls="none", label="Converged", **regular))
    if not all(outcomes) and (number != 8 or any(outcomes)):
        keys.append(Line2D([], [], ls="none", label="Not converged", **stop))
    if "residual" in metrics:
        keys.append(Line2D([], [], color=".38", ls="--", lw=.7, label="Tolerance"))
    legend(fig, keys)
    if number == 8:
        messages = []
        for arm in arms:
            steps = [r["steps"] for r in groups[arm]]
            messages.append(str(min(steps)) if min(steps)==max(steps) else f"{min(steps)} to {max(steps)}")
        counts = "Converged runs in parentheses. "
        if messages[0] == messages[1]:
            counts += "Both methods stopped at " + messages[0] + " steps."
        else:
            counts += f"Direct took {messages[0]} steps and recurrence took {messages[1]}."
        fig.text(.54,.897,counts,ha="center",va="center",fontsize=8.15)
        fig.subplots_adjust(top=.774)
    for panel, ax, field in zip("ab", axes, metrics):
        values = [r[field] for a in arms for r in groups[a]]
        if field == "residual":
            values.append(1e-8)
            ax.axhline(1e-8, color=".38", ls="--", lw=.7)
        scale(ax, values, residual=field == "residual", integer=field in ("steps", "projections"))
        if number == 8:
            ticks = [str(i+1) for i in range(len(groups["direct"]))]
            for i, pair in enumerate(zip(groups["direct"], groups["w2"])):
                xs = [i-.14, i+.14]
                ax.plot(xs, [r[field] for r in pair], color=".48", lw=.72)
                for x, r, style in zip(xs, pair, (direct, regular)):
                    if r["status"] != "converged" and any(outcomes):
                        style = dict(stop, color=style["color"])
                    ax.plot(x, r[field], ls="none", **style)
        else:
            for i, arm in enumerate(arms):
                g = groups[arm]
                for x, r in zip(np.linspace(i-.39, i+.17, len(g)), g):
                    ax.plot(x, r[field], ls="none", **(regular if r["status"]=="converged" else stop))
                center = median(r[field] for r in g)
                ax.plot([i+.27, i+.43], [center, center], **med)
        ax.set_xticks(range(len(ticks)), ticks)
        ax.set_xlim(-.52, len(ticks)-.48)
        ax.set_xlabel(xlabel, labelpad=3)
        ax.set_ylabel(labels[field], labelpad=3)
        ax.set_title(f"({panel}) {titles[field]}", pad=6)
    save(fig, dest, number, smoke)


def lines(ax, ticks, series, *, steps=True):
    styles = [(BLACK, "-", "o"), (BLUE, (0,(4,1.8)), "s"),
              (RUST, (0,(5,1.7,1,1.7)), "^"), (GREEN, (0,(1.6,1.7)), "D")]
    handles = []
    for (label, values), (color, ls, marker) in zip(series, styles):
        ys = [v if v is not None else np.nan for v in values]
        h, = ax.plot(ticks, ys, label=label, color=color, ls=ls, lw=.96, marker=marker,
                     ms=3.15, mew=.68, mfc=color if color == BLACK else "white")
        handles.append(h)
    scale(ax, [v for _, vals in series for v in vals], residual=True)
    if steps:
        end = ticks[-1]
        ax.set_xticks([1, 4, 8, 12, 16] if end == 16 else ticks)
        ax.set_xlabel(r"Correction step $k$", labelpad=3)
    else:
        ax.set_xscale("log")
        ax.set_xticks(ticks, [rf"$10^{{{round(math.log10(v))}}}$" for v in EPS])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Varied truncation tolerance", labelpad=3)
    return handles


def diagnostics(dest, curves, end, smoke):
    steps = range(1, end+1)
    cases = [c for c in CASES if any(k[0] == c for k in curves)]
    fig, axes = panels(2)
    for i, case in enumerate(cases):
        name = CASES[case]
        traces = [curves[case, 1e-5, BASE, k] for k in steps]
        upper = lines(axes[i], steps, [(label, [p[key] for p in traces]) for label, key in (
            ("Measured gap", "gap"), ("QR bound", "gap_qr"), ("Column bound", "gap_column"),
            ("Singular value bound", "gap_sigma"))])
        axes[i].set_title(f"({'ab'[i]}) {name}" + r" $(\varepsilon_b=10^{-5},\,\varepsilon_x=10^{-12})$", pad=6)
        axes[i].set_ylabel("Relative residual gap")
        lower = lines(axes[i+2], EPS, [
            (r"Vary $\varepsilon_b$, fix $\varepsilon_x=10^{-12}$",
             [curves[case, e, BASE, end]["gap"] for e in EPS]),
            (r"Vary $\varepsilon_x$, fix $\varepsilon_b=10^{-12}$",
             [curves[case, BASE, e, end]["gap"] for e in EPS])], steps=False)
        axes[i+2].set_title(f"({'bcd'[i+len(cases)-1]}) {name}" + rf" $(k={end})$", pad=6)
        axes[i+2].set_ylabel("Relative residual gap")
    if len(cases) == 1:
        for ax in (axes[1], axes[3]):
            fig.delaxes(ax)
        for ax in (axes[0], axes[2]):
            box = ax.get_position()
            ax.set_position([.25, box.y0, .58, box.height])
    legend(fig, upper)
    legend(fig, lower, top=.505)
    save(fig, dest, 10, smoke)
    fig, axes = panels()
    displayed = {}
    for i, case in enumerate(cases):
        name = CASES[case]
        traces = [curves[case, BASE, BASE, k] for k in steps]
        terms = [("True residual", "true_residual"), ("Upper bound (4.21)", "true_bound"),
                 ("Decay bound (4.27)", "decay_bound")]
        handles = lines(axes[i], steps, [(label, [p[key] for p in traces]) for label, key in terms])
        for handle, (label, key) in zip(handles, terms):
            if any(p[key] is not None for p in traces):
                displayed[label] = handle
        axes[i].set_title(f"({'ab'[i]}) {name}" + r" $(\varepsilon_b=\varepsilon_x=10^{-12})$", pad=6)
        axes[i].set_ylabel("Relative transformed residual")
        print(f"{case}: usable (4.27) bounds per step", [p["n_decay_bound"] for p in traces])
    if len(cases)==1:
        fig.delaxes(axes[1])
        box=axes[0].get_position()
        axes[0].set_position([.22, box.y0, .62, box.height])
    decay_cases = [CASES[c] for c in cases if any(curves[c, BASE, BASE, k]["decay_bound"] is not None
                                                 for k in steps)]
    if len(decay_cases)==1 and len(cases)>1:
        displayed["Decay bound (4.27)"].set_label(f"Decay bound (4.27), {decay_cases[0]} only")
    legend(fig, list(displayed.values()))
    save(fig, dest, 11, smoke)


def style_setup():
    # Old CM fonts carry an invalid Macintosh creation date in their tables.
    logging.getLogger("fontTools.ttLib.tables._h_e_a_d").setLevel(logging.ERROR)
    mpl.rcParams.update({
        "font.family": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True, "font.size": 9.3, "axes.linewidth": .4,
        "axes.titlesize": 10, "pdf.fonttype": 42, "legend.fontsize": 8.2,
        "legend.frameon": False, "xtick.direction": "in", "ytick.direction": "in",
        "lines.scale_dashes": False, "axes.unicode_minus": False,
    })
def render(dest, perf, diag, smoke):
    style_setup()
    groups, curves, end = tables(dest, perf, diag)
    if perf:
        construction(dest,perf,smoke)
    for number in ((9, 12) if perf else ()):
        performance(dest, groups, smoke, number)
    diagnostics(dest, curves, end, smoke)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--paired",action="store_true",help="Render only the complete direct/recurrence pairs")
    parser.add_argument("--diag-only", action="store_true",
                        help="Render the two completed bound studies while the other solves run")
    parser.add_argument("--convection-only", action="store_true",
                        help="For a study designed without the Jordan diagnostic group")
    args = parser.parse_args()
    if args.paired:
        style_setup()
        rows=[json.loads(f.read_bytes()) for f in args.folder.glob("run_p*.json")]
        check(all(not r["smoke"] and r["kind"]=="perf" for r in rows),"unexpected input")
        construction(args.folder,{(r["arm"],r["repeat"]):r for r in rows},False)
        return
    smoke, perf, diag = load(args.folder, args.convection_only, args.diag_only)
    if args.diag_only and not smoke and any(args.folder.glob("fig5.8.pdf")):
        raise ValueError("Use the full report after the performance study has finished")
    if smoke:
        with tempfile.TemporaryDirectory(prefix="tt_check_figures_") as tmp:
            render(Path(tmp), perf, diag, smoke=True)
            print("Smoke check complete. Temporary figures will be discarded.")
    else:
        render(args.folder, perf, diag, smoke=False)
        print("Saved figures", "5.10 and 5.11" if args.diag_only else "5.8 through 5.12", "and tables in", args.folder)


if __name__ == "__main__":
    main()
