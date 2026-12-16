"""Offline figures for the two direct validation problems. No solves or sampling."""
from collections import defaultdict
import math
from statistics import median

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator


CASES = {"poisson": ("Neumann–Poisson", 1), "jordan": ("Jordan", 3)}
BASE = 1e-12
THRESHOLD = 0.6
BLUE, RUST, GREEN, BLACK = "#1656a1", "#a64418", "#396d57", "#202020"
STYLES = [
    (BLACK, "o", "-"), (BLUE, "s", (0, (4, 1.8))),
    (RUST, "^", (0, (5, 1.7, 1, 1.7))), (GREEN, "D", (0, (1.6, 1.7))),
    ("#79508f", "v", (0, (6, 1.7, 1.3, 1.7, 1.3, 1.7))),
]
BOUNDS = {
    "true_residual": "True residual", "bound_412": "Bound (4.12)",
    "bound_429": "Norm bound (4.29)", "bound_421": "Polynomial bound (4.21)",
}
STYLE = {
    "font.family": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "font.size": 9.3, "axes.linewidth": .4,
    "axes.unicode_minus": False, "pdf.fonttype": 42, "legend.fontsize": 8.2,
    "legend.frameon": False, "xtick.direction": "in", "ytick.direction": "in",
    "lines.scale_dashes": False, "lines.linewidth": .96, "lines.markeredgewidth": .72,
}


def _panels(rows, data):
    fig = Figure(figsize=(7.205, 2.95 * rows))
    FigureCanvasAgg(fig)
    axes = fig.subplots(rows, 2, squeeze=False)
    fig.subplots_adjust(left=.11, right=.98, bottom=.163 / rows, top=1-.186 / rows,
                        wspace=.31, hspace=.54)
    for col, (case, (name, index)) in enumerate(CASES.items()):
        sizes = {(r["n"], r["d"]) for r in data if r["case"] == case}
        if len(sizes) != 1:
            raise ValueError(f"Expected one tensor size for {case}, got {sizes}")
        n, d = sizes.pop()
        for row, ax in enumerate(axes[:, col]):
            label = "abcd"[2 * row + col]
            # The CM font distributed with older Matplotlib lacks the en dash.
            ax.set_title(rf"({label}) {name} ($a={index}$, $N={n}^{{{d}}}$)",
                         fontfamily="DejaVu Serif", fontsize=9.2, pad=6)
            ax.tick_params(top=True, right=True, length=3.1, width=.32, color=".4", pad=2.4)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=".78", lw=.36, ls=(0, (2.65, 2.65)))
    return fig, axes


def _legend(fig, handles, row=0):
    compact = len(handles) >= 7
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.533, .997-.5*row),
               ncol=len(handles), borderaxespad=0, handlelength=1.5 if compact else 2,
               handletextpad=.37 if compact else .52, columnspacing=.8 if compact else 1.43,
               fontsize=7.8 if compact else 8.2)


def _save(fig, out, number, smoke):
    if smoke:
        fig.text(.5, .5, "CHECK ONLY", rotation=18, fontsize=34, alpha=.32,
                 color=RUST, ha="center", va="center", zorder=20)
    stem = f"fig5.{number}"
    fig.savefig(out / f"{stem}.pdf", metadata={"Title": f"TT-sDGMRES, Figure 5.{number}"})
    fig.savefig(out / f"{stem}.png", dpi=150 if smoke else 600)


def _scale(ax, values):
    """Use log ticks for relative quantities, preserving exact zeros visibly."""
    positive = [y for y in values if math.isfinite(y) and y > 0]
    if not positive:
        ax.set_ylim(-.05, 1.05)
        return
    low, high = min(positive), max(positive)
    a, b = math.log10(low), math.log10(high)
    pad = max(.08 * (b - a), (.9 - b + a) / 2)
    a, b = a - pad, b + pad
    if 0 in values:
        ax.set_yscale("symlog", linthresh=low)
        ax.set_ylim(-.12 * low, 10**b)
    else:
        ax.set_yscale("log")
        ax.set_ylim(10**a, 10**b)
    factors = (1, 2, 5) if b-a < 2 else (1,)
    stride = max(1, math.ceil((b-a) / 6))
    ticks = {}
    if 0 in values:
        ticks[0] = "0"
    for p in range(math.floor(a), math.ceil(b) + 1):
        for m in factors:
            if p % stride == 0 and a+.01 < p+math.log10(m) < b-.01:
                prefix = "" if m == 1 else rf"{m}\cdot"
                ticks[m * 10.**p] = f"{m * 10.**p:g}" if -1 <= p <= 3 else rf"${prefix}10^{{{p}}}$"
    ax.set_yticks(list(ticks), list(ticks.values()))
    ax.yaxis.set_minor_locator(NullLocator())


def _embedding(out, data, smoke):
    fig, axes = _panels(2, data)
    # Leave room for both 768 and 1024 on the logarithmic row axis.
    fig.subplots_adjust(left=.086, wspace=.235)
    methods = {
        "KRP": (1, RUST, "s", 4.8, (0, (5, 2, 1, 2))),
        "Gaussian TTStack": (8, BLUE, "^", 4.3, (0, (4, 2))),
        "BTTS": (8, GREEN, "o", 3.1, "-"),
    }
    upper_keys, lower_keys = [], []
    for col, case in enumerate(CASES):
        upper, lower = axes[:, col]
        rows = [r for r in data if r["case"] == case and r["R"] == methods[r["method"]][0]]
        ticks = sorted({r["s"] for r in rows})
        levels = [THRESHOLD]
        for method, (rank, color, marker, size, ls) in methods.items():
            group = sorted((r for r in rows if r["method"] == method), key=lambda r: r["s"])
            if not group or len({r["s"] for r in group}) != len(group):
                raise ValueError(f"Expected unique row counts for {case} {method} at R={rank}")
            x = [r["s"] for r in group]
            delta = [r["delta_median"] for r in group]
            rates = [r["failure_rate"] for r in group]
            levels.extend(delta)
            style = dict(color=color, ls=ls, marker=marker, ms=size,
                         mfc=color if method == "BTTS" else "none")
            handle, = upper.plot(x, delta, label=rf"{method} ($R={rank}$)", **style)
            if col == 0:
                upper_keys.append(handle)
            lower.plot(x, rates, **style)
            lower.errorbar(
                x, rates, fmt="none", ecolor=color, capsize=1.45, elinewidth=.58,
                capthick=.58, zorder=1,
                yerr=[[max(0, r["failure_rate"] - r["ci_low"]) for r in group],
                      [max(0, r["ci_high"] - r["failure_rate"]) for r in group]])
            if method == "BTTS":
                # Draw only the largest available s. Smaller bounds are often 1.
                valid = [r for r in group if r.get("bound_moment") is not None]
                if valid:
                    point = valid[-1]
                    key, = lower.plot(point["s"], point["bound_moment"], ls="none", marker="x",
                                      ms=6, mew=1.15, color=BLACK,
                                      label="BTTS theoretical upper bound (candidate moments)")
                    if not lower_keys:
                        lower_keys.append(key)
        ref = upper.axhline(THRESHOLD, color=".32", lw=.8, ls="--", label=r"Threshold $\delta=0.6$")
        if col == 0:
            upper_keys.append(ref)
        for ax in (upper, lower):
            ax.set_xscale("log")
            ax.set_xticks(ticks, [str(t) for t in ticks], fontsize=7.6)
            ax.xaxis.set_minor_locator(NullLocator())
            ax.margins(x=.037)
            ax.set_xlabel(r"Sketch rows $s$", labelpad=3)
        upper.set_ylabel(r"Median distortion $\delta$")
        _scale(upper, levels)
        lower.set_ylabel(r"Failure rate ($\delta>0.6$)")
        lower.set_ylim(-.07, 1.07)
        lower.set_yticks([0, .2, .4, .6, .8, 1.])
    intervals = axes[1, 0].errorbar([], [], yerr=[], fmt="none", ecolor=BLACK, capsize=1.45,
                                    elinewidth=.58, label="95% Clopper-Pearson interval")
    _legend(fig, upper_keys)
    _legend(fig, [intervals, *lower_keys], row=1)
    _save(fig, out, 12, smoke)


def _series(data):
    """Median of observed repeats per step. Missing steps break plotted lines."""
    grouped = defaultdict(dict)
    for row in data:
        key = row["case"], row["eps_b"], row["eps_x"], row["step"]
        if row["repeat"] in grouped[key]:
            raise ValueError(f"Duplicate diagnostic at {key}, repeat {row['repeat']}")
        grouped[key][row["repeat"]] = row
    steps = range(1, max(r["step"] for r in data) + 1)

    def values(case, b, x, metric):
        result = []
        for k in steps:
            rows = grouped.get((case, b, x, k), {}).values()
            samples = [r[metric] for r in rows if r[metric] is not None]
            result.append(median(samples) if samples else math.nan)
        return result
    return steps, values


def _steps(ax, steps, levels, fixed):
    _scale(ax, levels)
    if len(steps) <= 8:
        ax.set_xticks(list(steps))
    elif len(steps) == 16:
        ax.set_xticks([1, 4, 8, 12, 16])
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.set_xlabel(r"Correction step $k$" + rf"  (${fixed}=10^{{-12}}$)", labelpad=3)


def _tolerances(out, data, steps, values, smoke):
    fig, axes = _panels(2, data)
    for row, (var, fixed) in enumerate((("x", "b"), ("b", "x"))):
        eps = sorted({r["eps_" + var] for r in data if r["eps_" + fixed] == BASE})
        if len(eps) > len(STYLES):
            raise ValueError(f"Too many tolerances for the figure: {eps}")
        keys = []
        for col, case in enumerate(CASES):
            ax = axes[row, col]
            levels = []
            for j, (e, (color, marker, ls)) in enumerate(zip(eps, STYLES)):
                b, x = (e, BASE) if row else (BASE, e)
                ys = values(case, b, x, "tau" if row else "gap")
                levels.extend(ys)
                power = round(math.log10(e))
                value = rf"10^{{{power}}}" if e == 10.**power else f"{e:g}"
                label = rf"$\varepsilon_{var}={value}$"
                if row:
                    ax.plot(steps, ys, color=color, ls=ls, marker=marker, ms=3.6, mfc="none",
                            markevery=(j, len(eps)) if len(steps) >= len(eps) else 1)
                else:
                    term = values(case, b, x, "recon_term")
                    levels.extend(term)
                    ax.plot(steps, ys, color=color, ls="-")
                    ax.plot(steps, term, color=color, ls="none", marker=marker,
                            mfc="none", ms=4.1, zorder=3)
                if col == 0:
                    keys.append(Line2D([], [], color=color, ls=ls if row else "-", label=label,
                                       marker=marker, mfc="white", ms=3.8))
            _steps(ax, steps, levels, rf"\varepsilon_{fixed}")
            ax.set_ylabel(r"Best relative residual $\tau_k$" if row else "Relative residual gap")
        if row == 0:
            keys.extend([Line2D([], [], color=BLACK, label="Gap"),
                         Line2D([], [], color=BLACK, ls="none", marker="o", mfc="none",
                                ms=4.1, label="Reconstruction term")])
        _legend(fig, keys, row)
    _save(fig, out, 13, smoke)


def _bounds(out, data, steps, values, smoke):
    fig, axes = _panels(1, data)
    shown = {}
    for col, case in enumerate(CASES):
        ax = axes[0, col]
        levels = []
        for (key, label), (color, marker, ls) in zip(BOUNDS.items(), STYLES):
            ys = values(case, BASE, BASE, key)
            if not any(map(math.isfinite, ys)):
                continue
            levels.extend(ys)
            actual = key == "true_residual"
            shown[key], = ax.plot(steps, ys, label=label, color=color, marker=marker,
                                  ms=2.45 if actual else 4.2, ls=ls,
                                  mfc=color if actual else "none")
        _steps(ax, steps, levels, r"\varepsilon_b=\varepsilon_x")
        ax.set_ylabel("Relative transformed residual")
    _legend(fig, [shown[k] for k in BOUNDS if k in shown])
    _save(fig, out, 14, smoke)


def plot(out, embedding, diagnostics, smoke=False):
    """Render aggregated sketch statistics and/or per-repeat correction traces."""
    if not (embedding or diagnostics):
        return
    out.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        if embedding:
            _embedding(out, embedding, smoke)
        if diagnostics:
            steps, values = _series(diagnostics)
            _tolerances(out, diagnostics, steps, values, smoke)
            _bounds(out, diagnostics, steps, values, smoke)
