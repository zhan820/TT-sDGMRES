"""Draw the first paired seed of the high-dimensional TT-sDGMRES experiment.

Without arguments this reads highdim/a100. Use --root with the sibling
preconditioned directory to draw the Markov and convection cases. Use
--all-cases for a residual-only overview of both batches. Does not launch
an experiment.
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
from matplotlib.ticker import MaxNLocator, NullLocator, FuncFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "output" / "experiments" / HERE.name / "highdim" / "a100"
CASES = {"neumann": "Neumann–Poisson", "repair": "Machine repair"}
PC_CASES = {"markov": "Coupled Markov chain (PC)", "convection": "Convection–diffusion (PC)"}
TITLES = {**CASES, **PC_CASES}
RESIDUAL_LABEL = (r"$\frac{\|\mathcal{A}(b-\mathcal{A} x_k)\|_F}"
                  r"{\|\mathcal{A}b\|_F}$")
# Filled symbols mean rank prediction. Hollow symbols mean fixed starting width.
STYLES = {
    "recent_fixed": (r"$\ell=1$, fixed", "#202328", (0, (3.9, 2.2)), "o", 4.05),
    "recent_history": (r"$\ell=1$, history", "#008178", "-", "^", 3.10),
    "select_fixed": ("Select, fixed", "#c33921", (0, (4.8, 1.65, 1.2, 1.65)), "s", 3.55),
    "select_history": ("Select, history", "#124eaa", "-", "D", 2.55),
}
RC = {"font.family": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
      "axes.formatter.use_mathtext": True, "font.size": 9.6, "axes.linewidth": .51,
      "pdf.fonttype": 42, "xtick.direction": "in", "ytick.direction": "in",
      "axes.unicode_minus": False, "path.simplify": False, "lines.scale_dashes": False}


def load(root):
    for path in sorted(root.glob("*.json")):
        rec = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(rec, dict) and rec.get("case") in TITLES and "config" in rec:
            yield rec


def paired(records, seed=None, all_cases=False):
    """Choose seeds by record availability, independently of convergence."""
    index = {}
    for r in records:
        cfg = r["config"]
        variant = r.get("variant", cfg.get("variant"))
        if variant is None and cfg.get("smoke") and r["strategy"] == "two16":
            variant = "select_history"
        if variant not in STYLES:
            raise ValueError(f"Unexpected variant {variant!r}")
        key = (r["case"], variant, int(r["seed"]))
        if key in index:
            raise ValueError(f"Duplicate record {key}")
        index[key] = r
    if not index:
        raise ValueError("No per-run JSON records found")
    present = {c for c, _, _ in index}
    cases = TITLES if all_cases else (PC_CASES if present <= PC_CASES.keys() else CASES)
    if present != cases.keys():
        raise ValueError(f"Expected {list(cases)}, found {sorted(present)}")
    methods = [v for v in STYLES if any(m == v for _, m, _ in index)]
    if all_cases and len(methods) != len(STYLES):
        raise ValueError("The overview needs all four variants")
    seeds = {}
    for case in cases:
        batch = [case] if all_cases else cases
        common = set.intersection(*[{s for c, m, s in index if c == name and v == m}
                                    for name in batch for v in methods])
        if not common or (seed is not None and seed not in common):
            raise ValueError(f"No matching paired seed for {list(batch)}. Found {sorted(common)}")
        seeds[case] = min(common) if seed is None else seed
    groups = {c: {v: index[c, v, seeds[c]] for v in methods} for c in cases}
    keys = ("n", "d", "rank_cap", "tol", "smoke")
    setups = {(r["hardware"], *(r["config"].get(key) for key in keys))
              for runs in groups.values() for r in runs.values()}
    if len(setups) != 1:
        raise ValueError("Incompatible experiment settings")
    for c, runs in groups.items():
        keys = ("round_eps", "solution_eps", "period", "invariant_filter", "preconditioner")
        if len({tuple(r["config"].get(k) for k in keys) for r in runs.values()}) != 1:
            raise ValueError(f"Incompatible settings for {c}")
    return groups, seeds


def measurements(r):
    """Use per-vector ranks across all bonds. trace.rank is a running maximum."""
    pts = {p["step"]: p for p in r["trace"]}
    for p in r.get("points", []):
        # Online checks take precedence if also present in the offline replay.
        pts[p["step"]] = {**p, **pts.get(p["step"], {})}
    ordered = [pts[k] for k in sorted(pts)]
    t = [(p["seconds"], p["residual"]) for p in ordered]
    if (ordered[0]["step"] != 0 or t[0] != (0, 1) or ordered[-1]["step"] != r["steps"]
            or any(time < 0 or y <= 0 or not math.isfinite(time+y) for time, y in t)
            or any(b[0] < a[0] for a, b in zip(t, t[1:]))
            or not math.isclose(t[-1][1], r["residual"], rel_tol=1.e-8, abs_tol=1.e-15)):
        raise ValueError(f"Invalid residual trace for {r['case']}, seed {r['seed']}")
    # The first basis direction has index 1. Do not invent a rank at step 0.
    basis = [(i, max(ranks)) for i, ranks in enumerate(r["basis_ranks"], 1)]
    solution = [(p["step"], p["solution_rank"]) for p in ordered
                if p["step"] and p.get("solution_rank") is not None]
    if len(basis) != r["steps"] or not solution or solution[-1][0] != r["steps"]:
        raise ValueError("Missing basis or reconstructed solution ranks")
    for p in ordered[1:]:
        if p.get("solution_ranks") and max(p["solution_ranks"]) != p["solution_rank"]:
            raise ValueError(f"Solution rank mismatch at {p['step']}")
    if any(not 0 < v <= r["config"]["rank_cap"] for _, v in basis + solution):
        raise ValueError("Invalid TT rank")
    return t, basis, solution


def style(v):
    label, color, dash, marker, size = STYLES[v]
    return dict(color=color, ls=dash, lw=1.00, marker=marker, ms=size,
                markerfacecolor=color if v.endswith("history") else "white",
                markeredgewidth=.25 if v.endswith("history") else .73,
                label=label, solid_joinstyle="round")


def series(ax, data, row, scale=1.):
    """Mark every recorded step without interpolating or offsetting the data."""
    if row and len(data)>1 and len({tuple(t) for t in data.values()}) == 1:
        xs, ys = zip(*next(iter(data.values())))
        ax.plot(xs, ys, "-o", color="#272a30", lw=1.04, ms=3.25, mew=.4)
        ax.text(.045,.89,"All variants coincide",transform=ax.transAxes,
                ha="left",va="center",fontsize=8.4, fontfamily="STIXGeneral",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        return
    for v, trace in data.items():
        xs, ys = zip(*trace)
        s = style(v)
        ax.plot(xs, ys, color=s["color"], ls=s["ls"], lw=s["lw"]*scale,
                solid_joinstyle="round", zorder=2.1 if v.endswith("fixed") else 2.)
        # Larger open markers behind filled markers keep close pairs visible.
        start = int(row == 0)
        ax.plot(xs[start:], ys[start:], ls="none", color=s["color"], marker=s["marker"],
                ms=s["ms"]*scale, mew=s["markeredgewidth"]*scale, mfc=s["markerfacecolor"],
                zorder=3 if v.endswith("fixed") else 4)
    if row == 0:
        ax.plot(0, 1, "o", color="#202328", ms=3.5*scale, mew=0, zorder=5)


def early_time_inset(ax, data):
    """Enlarge the early steps, using exactly the same points and log scale."""
    right = max(trace[-2][0] for trace in data.values()) * 1.06
    if not right or right > ax.get_xlim()[1] * .33:
        return
    sub = ax.inset_axes([.50,.54,.455,.402], zorder=7)
    sub.set_yscale("log")
    sub.set_xlim(-.035*right,right)
    sub.set_ylim(5e-6,1.65)
    sub.set_yticks([1,1e-2,1e-4])
    sub.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1,2,5,10]))
    sub.yaxis.set_minor_locator(NullLocator())
    sub.tick_params(labelsize=7.05, pad=1.75, width=.4, length=2, top=True, right=True)
    sub.grid(which="major",color="#d8dde2",linewidth=.32,ls=(0,(2.3,2.6)))
    sub.set_axisbelow(True)
    for spine in sub.spines.values():
        spine.set_linewidth(.43)
        spine.set_color(".30")
    series(sub, data, 0, scale=.78)


def draw_panel(ax, data, row, tol, case):
    vals = [y for trace in data.values() for x, y in trace]
    xmax = max(trace[-1][0] for trace in data.values())
    if row == 0:
        lo, hi = math.log10(min(min(vals), tol)), math.log10(max(vals))
        stride = max(1, math.ceil((hi - lo) / 7))
        exps = range(math.floor(hi/stride)*stride, math.ceil(lo/stride)*stride-1, -stride)
        ax.set_yscale("log")
        ax.set_yticks([10.**e for e in exps], [rf"$10^{{{e}}}$" for e in exps])
        margin = max(.21, .043*(hi-lo))
        ax.set_ylim(10**(lo-margin), 10**(hi+margin))
        ax.axhline(tol, color=".36", lw=.72, ls=(0, (4.1, 2.5)), zorder=1.6)
    else:
        ax.set_ylim(0, max(vals)*1.09)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, steps=[1, 2, 2.5, 4, 5, 10]))
    if row and xmax<=9:
        ax.set_xticks(range(1, int(xmax)+1))
        ax.set_xlim(.78, xmax+.22)
    else:
        ax.set_xlim(-.026*xmax, 1.033*xmax)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=bool(row), steps=[1, 2, 2.5, 4, 5, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.set_axisbelow(True)
    ax.grid(axis="both", color="#c9d0d7", lw=.37, ls=(0, (2.65, 2.65)))
    ax.tick_params(top=True, right=True, length=3.0, width=.43, color=".25", pad=2.5, labelsize=8.9)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())

    series(ax, data, row)
    if case == "markov" and row == 0:
        early_time_inset(ax, data)


def draw(records, out, seed=None, all_cases=False):
    groups, seeds = paired(records, seed, all_cases)
    methods = next(iter(groups.values()))
    first = next(iter(methods.values()))
    cfg = first["config"]
    n, d, cap = cfg["n"], cfg["d"], cfg["rank_cap"]
    print(f"Paired seeds {seeds}, hardware {first['hardware']}, grid {n}^{d}, cap {cap}")
    pc_note = ""
    if "markov" in groups:
        pc = {c: next(iter(groups[c].values()))["config"].get("preconditioner") for c in PC_CASES}
        if any(not name or name == "none" for name in pc.values()):
            raise ValueError("Expected preconditioner names for both PC cases")
        if pc == {"markov": "independent-chain exponential sum", "convection": "separable exponential sum"}:
            pc_note = "Markov: independent-chain PC, including centering time.   Convection: finite-time heat integral."
        else:
            pc_note = f"Markov PC: {pc['markov']}.   Convection PC: {pc['convection']}."
    stem = "highdim_all_cases" if all_cases else "highdim_curves"
    dest = Path(out)
    dest.mkdir(parents=True, exist_ok=True)
    logging.getLogger("fontTools.ttLib.tables._h_e_a_d").setLevel(logging.ERROR)
    with mpl.rc_context(RC), tempfile.TemporaryDirectory(dir=dest) as tmp:
        if all_cases:
            fig, axes = plt.subplots(2, 2, figsize=(7.28, 5.45), dpi=150)
            fig.subplots_adjust(left=.106, right=.978, top=.865, bottom=.105,
                                wspace=.202, hspace=.47)
        else:
            fig, axes = plt.subplots(3, 2, figsize=(7.28, 6.66), dpi=150,
                                     gridspec_kw={"height_ratios": [1.43, 1, 1]})
            fig.subplots_adjust(left=.106, right=.978, top=.889, bottom=.085,
                                wspace=.202, hspace=.39)
        try:
            for i, (case, group) in enumerate(groups.items()):
                values = {v: measurements(r) for v, r in group.items() if r["status"] != "failed"}
                if not values:
                    raise ValueError(f"No measured traces for {case}")
                title = TITLES[case]
                if case == "repair" and all(r["config"].get("invariant_filter") not in (None, "none")
                                            for r in group.values()):
                    title += " (projected)"
                omitted = [STYLES[v][0] for v in group if v not in values]
                if omitted:
                    print(case, "no trace after solver failure", omitted)
                    title += " (failed: " + " / ".join(omitted) + ")"
                panels = [axes.flat[i]] if all_cases else axes[:, i]
                for row, ax in enumerate(panels):
                    draw_panel(ax, {v: curves[row] for v, curves in values.items()}, row, cfg["tol"], case)
                    if row == 0:
                        ax.set_title(f"({chr(97+i)})  {title}", pad=5, fontsize=9.2 if omitted else 10.7,
                                     fontfamily="STIXGeneral")
                        ax.set_xlabel("Cumulative solve time (s)", labelpad=2.5)
                        if i % 2 == 0:
                            ax.set_ylabel(RESIDUAL_LABEL, fontsize=12, labelpad=5)
                    if row == 2:
                        ax.set_xlabel(r"Correction step $k$", labelpad=3)
            if not all_cases:
                axes[1, 0].set_ylabel(r"Max. TT rank of $v_k$", labelpad=5)
                axes[2, 0].set_ylabel(r"Max. TT rank of $x_k$", labelpad=5)
            handles = [Line2D([], [], **style(v)) for v in methods]
            legend = fig.legend(handles=handles, loc="upper center", fontsize=9, ncol=len(handles),
                                bbox_to_anchor=(.54, .996), frameon=True, handlelength=2.65,
                                edgecolor=".25", fancybox=False, framealpha=1., borderpad=.5,
                                columnspacing=1.5, handletextpad=.55)
            legend.get_frame().set_linewidth(.48)
            note = "CPU check" if cfg.get("smoke") else first["hardware"]
            seed_note = (f"seed {first['seed']}" if len(set(seeds.values())) == 1 else
                         "seeds (a)-(d) " + ", ".join(str(s) for s in seeds.values()))
            info = (rf"TT-sDGMRES (BTTS), $N={n}^{{{d}}}$, rank cap {cap}, "
                    rf"{seed_note}, {note}")
            if pc_note:
                info += "\n" + pc_note
            fig.align_ylabels(axes[:, 0])
            fig.canvas.draw()
            for item in [*fig.axes, legend]:
                bbox = item.get_tightbbox(fig.canvas.get_renderer())
                if not all(fig.bbox.contains(*p) for p in bbox.get_points()):
                    raise ValueError(f"Clipped labels in {stem}")
            base = Path(tmp)/stem
            fig.savefig(base.with_suffix(".pdf"), metadata={"Title": info.replace("$", "")})
            fig.savefig(base.with_suffix(".png"), dpi=420, metadata={"Description": info})
            for path in base.parent.iterdir():
                path.replace(dest / path.name)
            return dest / f"{stem}.pdf"
        finally:
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--all-cases", action="store_true",
                        help="Use the first paired seed of each case from a100 and preconditioned")
    args = parser.parse_args()
    if args.all_cases:
        root = args.root.parent if args.root.name in ("a100", "preconditioned") else args.root
        data = [*load(root / "a100"), *load(root / "preconditioned")]
        print(draw(data, args.out or root / "a100", args.seed, all_cases=True))
    else:
        print(draw(list(load(args.root)), args.out or args.root, args.seed))
