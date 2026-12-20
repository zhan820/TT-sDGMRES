"""Portable plotting helpers for the exploratory runs.

Saved figures and measured curves remain the reference for the historical runs.
"""
from pathlib import Path
import json
import string

COLORS = ("#222222", "#c63333", "#1757a8", "#008271", "#78458b", "#ab6910")


def apply(plt):
    plt.rcParams.update({
        "font.size": 9,
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "Noto Serif CJK SC",
                       "SimSun", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.65,
        "lines.linewidth": 1.1,
        "pdf.fonttype": 42,
        "legend.fontsize": 8,
        "savefig.facecolor": "white",
    })


def legend(ax, **kwargs):
    opts = dict(frameon=True, fancybox=False, framealpha=1, edgecolor="0.4")
    opts.update(kwargs)
    leg = ax.legend(**opts)
    leg.get_frame().set_linewidth(0.55)
    return leg


def axes(ax, grid="y"):
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.set_axisbelow(True)
    if grid in ("x", "y", "both"):
        ax.grid(True, axis=grid, linewidth=0.5, linestyle="--", color="0.8")


def caption(ax, i, text, offset=38):
    label = string.ascii_lowercase[i] if isinstance(i, int) else str(i)
    return ax.annotate(f"({label})  {text}", (0.5, 0), xycoords="axes fraction",
                       xytext=(0, -offset), textcoords="offset points",
                       ha="center", va="top", annotation_clip=False)


def save(fig, stem, audit=False, src=None):
    """Write portable plots and a record of the checks actually performed."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    sizes = {}
    for ext in (".pdf", ".png", ".svg"):
        dest = stem.with_suffix(ext)
        fig.savefig(dest, dpi=300, bbox_inches="tight", pad_inches=0.04)
        sizes[ext] = dest.stat().st_size
        if not sizes[ext]:
            raise OSError(f"Empty plot file {dest}")
    details = {"export_bytes": sizes, "axes_count": len(fig.axes),
               "checks": ["render", "nonempty files"]}
    if audit:
        details["scope"] = "Local output checks only. Historical layout checks are not reproduced."
    stem.with_suffix(".qa.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf8")
    return details
