"""Publication plots for the matched window-one Neumann comparison.

The iteration panel compares approximation quality at the same correction
dimension. The time panel includes reconstruction and independent validation.
Repeated runs, when available, provide median checkpoint times only. Residuals
come from the primary run, with every recorded checkpoint retained.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, MaxNLocator


ROOT = Path(__file__).resolve().parents[2]
METHODS = ("coordinate", "kr")
LABELS = {"coordinate": "Incomplete TT-DGMRES", "kr": "Incomplete + KR sketch"}
COLORS = {"coordinate": "#1b50d4", "kr": "#e33d3d"}
MARKERS = {"coordinate": "o", "kr": "s"}
PHASE_GROUPS = (
    ("Iteration arithmetic", ("initialization", "matvec", "orthogonalization",
                               "rounding", "normalization"), "#596f85"),
    ("Sketch", ("sketch",), "#c35851"),
    ("Least squares", ("least_squares",), "#c8a55c"),
    ("Recovery", ("recovery",), "#81a9c7"),
    ("Validation", ("validation",), "#8fa27b"),
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def load_series(root, method):
    primary_path = root / method / "result.json"
    primary = read_json(primary_path)
    runs = [primary]
    sources = [str(primary_path.resolve())]
    for number in (2, 3):
        path = root / f"timing_repeat_{number}" / method / "result.json"
        if path.is_file():
            repeat = read_json(path)
            parameters = {key: value for key, value in repeat["config"].items()
                          if key != "method_order"}
            if parameters != primary["config"]:
                raise ValueError(f"Timing-repeat parameters differ for {method}, repeat {number}.")
            runs.append(repeat)
            sources.append(str(path.resolve()))
    indices = [row["iteration"] for row in primary["history"]]
    if indices[0] != 0 or np.any(np.diff(indices) <= 0):
        raise ValueError(f"Checkpoints must start at zero and increase for {method}.")
    all_times = []
    residual = np.array([row["true_relative_residual"] for row in primary["history"]])
    if not np.all(np.isfinite(residual)) or np.any(residual <= 0):
        raise ValueError("Log-scale residual observations must be positive and finite.")
    for run in runs:
        if [row["iteration"] for row in run["history"]] != indices:
            raise ValueError(f"Timing-repeat checkpoints differ for {method}.")
        times = [row["elapsed_seconds"] for row in run["history"]]
        if times[0] != 0 or np.any(np.diff(times) < 0):
            raise ValueError(f"Elapsed time must start at zero and increase for {method}.")
        all_times.append(times)
    times = np.median(np.array(all_times), axis=0)
    phase_medians = {
        name: float(np.median([run["phase_seconds"][name] for run in runs]))
        for _, group, _ in PHASE_GROUPS for name in group
    }
    return dict(primary=primary, iteration=np.array(indices), residual=residual,
                times=times, phase_medians=phase_medians, repetitions=len(runs),
                sources=sources)


def configure_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.25,
        "lines.markersize": 4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def export_and_audit(fig, stem, scripts, panel_count):
    sys.path.insert(0, str(scripts))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig, json_out=stem.with_suffix(".alignment.json"),
        require_panel_labels=panel_count > 1,
    )
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)
    reports = {}
    for name, command in (
        ("pdf_text", ["audit_pdf_text.py", str(stem.with_suffix(".pdf")), "--min-pt", "5", "--json"]),
        ("collisions", ["audit_figure_collisions.py", str(stem.with_suffix(".pdf")), "--json"]),
    ):
        completed = subprocess.run(
            [sys.executable, str(scripts / command[0]), *command[1:]],
            capture_output=True, text=True, encoding="utf-8", check=False,
        )
        report = json.loads(completed.stdout)
        write_json(stem.with_suffix(f".{name}.json"), report)
        reports[name] = report
        if completed.returncode:
            raise RuntimeError(f"{name} audit failed for {stem.name}. Inspect the saved JSON report.")
    return reports


def plot_convergence(series, target, output, scripts):
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.2), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.20, top=0.80, wspace=0.22)
    handles = []
    for name in METHODS:
        data = series[name]
        for axis, abscissa in zip(axes, (data["iteration"], data["times"])):
            line, = axis.plot(
                abscissa, data["residual"], color=COLORS[name],
                linestyle="-", marker=MARKERS[name], markerfacecolor="white",
                markeredgewidth=0.95, label=LABELS[name], zorder=3,
            )
            if axis is axes[0]:
                handles.append(line)
    observations = np.concatenate([series[name]["residual"] for name in METHODS])
    lower = min(target * 0.6, float(observations.min()) * 0.6)
    upper = max(1.4, float(observations.max()) * 1.3)
    for label, axis in zip(("a", "b"), axes):
        axis.set_yscale("log")
        axis.set_ylim(lower, upper)
        axis.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
        axis.yaxis.set_minor_formatter(NullFormatter())
        axis.grid(axis="y", which="major", color="#d6d6d6", linewidth=0.55,
                  linestyle=(0, (4, 4)), zorder=0)
        axis.axhline(target, color="#808080", linewidth=0.9,
                     linestyle=(0, (4, 4)), zorder=1)
        axis.tick_params(direction="in", top=True, right=True, length=3, width=0.65)
        axis.tick_params(which="minor", direction="in", length=1.6, width=0.5)
        axis.text(0, 1.055, label, transform=axis.transAxes, fontsize=10, fontweight="bold",
                  ha="left", va="bottom")
    axes[0].set_xlim(0, max(series[name]["iteration"][-1] for name in METHODS) * 1.025)
    axes[1].set_xlim(0, max(series[name]["times"][-1] for name in METHODS) * 1.035)
    axes[0].xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    axes[1].xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
    axes[0].set_xlabel(r"Correction dimension $k$")
    axes[1].set_xlabel("Time (s)")
    axes[0].set_ylabel(r"$\|A(b-Ax_k)\|\,/\,\|Ab\|$")
    fig.legend(handles, [LABELS[name] for name in METHODS], loc="upper center",
               bbox_to_anchor=(0.54, 0.995), ncol=2, frameon=False,
               handlelength=2.2, columnspacing=2.1)
    return export_and_audit(fig, output / "convergence", scripts, panel_count=2)


def plot_timing(series, output, scripts):
    fig, axis = plt.subplots(figsize=(7.15, 2.6))
    fig.subplots_adjust(left=0.27, right=0.98, bottom=0.25, top=0.70)
    positions = np.arange(len(METHODS))
    left = np.zeros(len(METHODS))
    for label, phases, color in PHASE_GROUPS:
        values = np.array([
            sum(series[name]["phase_medians"][key] for key in phases)
            for name in METHODS
        ])
        axis.barh(positions, values, left=left, height=0.44, color=color,
                  edgecolor="white", linewidth=0.4, label=label, zorder=3)
        left += values
    axis.set_yticks(positions)
    axis.set_yticklabels([LABELS[name] for name in METHODS])
    axis.invert_yaxis()
    axis.set_ylim(1.52, -0.52)
    axis.set_xlim(0, left.max() * 1.04)
    axis.set_xlabel("Measured phase time (s)")
    axis.xaxis.set_major_locator(MaxNLocator(nbins=6))
    axis.tick_params(axis="y", length=0, pad=7)
    axis.tick_params(axis="x", direction="in", top=False, length=3, width=0.65)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis="x", color="#e1e1e1", linewidth=0.55, zorder=0)
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.53, 0.99),
               ncol=3, frameon=False, handlelength=1.6, columnspacing=1.9,
               labelspacing=0.7)
    return export_and_audit(fig, output / "timing_breakdown", scripts, panel_count=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=ROOT / "output/experiments/incomplete_vs_sketch")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--qa-scripts", type=Path,
                        default=Path(os.environ.get("NATURE_FIGURE_SCRIPTS",
                                    str(Path(__file__).resolve().parents[1]))))
    args = parser.parse_args()
    output = args.output or args.input / "figures"
    output.mkdir(parents=True, exist_ok=True)
    summary = read_json(args.input / "summary.json")
    series = {name: load_series(args.input, name) for name in METHODS}
    if any(series[name]["primary"]["config"] != summary["config"] for name in METHODS):
        raise ValueError("Summary and method parameters differ.")
    contract = dict(
        question="How does residual sketching affect accuracy and runtime at fixed incomplete orthogonalization?",
        archetype="quantitative grid", backend="python", residual_metric="norm(A(b-Ax))/norm(Ab)",
        panel_roles=dict(a="Accuracy at matched correction dimension", b="Accuracy versus elapsed time"),
        elapsed_time_includes="Initialization, iteration, sketches, least squares, recovery and validation",
        time_statistic="Median at each matching checkpoint across available repeated runs",
        phase_statistic="Median of each recorded phase across repeated runs, summed within displayed groups",
        residual_statistic="Primary-run observations, without smoothing or interpolation beyond connecting lines",
        timing_repeat_counts={name: series[name]["repetitions"] for name in METHODS},
        source_files={name: series[name]["sources"] for name in METHODS},
        excluded_observations=0, stopping_target=float(summary["config"]["target"]),
        target_line="Gray dashed line", dimensions_inches=dict(convergence=[7.15, 3.2], timing=[7.15, 2.6]),
        experiment_config=summary["config"], common_basis_bitwise_identical=summary["common_basis_bitwise_identical"],
    )
    write_json(output / "figure_contract.json", contract)
    configure_style()
    reports = {
        "convergence": plot_convergence(series, contract["stopping_target"], output, args.qa_scripts),
        "timing_breakdown": plot_timing(series, output, args.qa_scripts),
    }
    preflight = subprocess.run(
        [sys.executable, str(args.qa_scripts / "validate_figure.py"), str(Path(__file__)),
         "--backend", "python", "--json"],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )
    preflight_report = json.loads(preflight.stdout)
    exceptions = {
        "FONT-FAMILY": "The requested mathematical-paper style uses Times New Roman and STIX serif fonts.",
        "EXPORT-VECTOR": "The requested vector deliverable is PDF; PNG is the requested preview format.",
    }
    failures = [entry for entry in preflight_report["findings"]
                if entry["level"] == "FAIL" and entry["check_id"] not in exceptions]
    preflight_report["request_specific_exceptions"] = exceptions
    preflight_report["effective_ready"] = not failures
    write_json(output / "source_preflight.json", preflight_report)
    if failures:
        raise RuntimeError("Plotting-source preflight failed; inspect source_preflight.json.")
    print(json.dumps(dict(output=str(output.resolve()),
                          timing_repetitions=contract["timing_repeat_counts"],
                          automated_qa="passed", visual_review="pending")))


if __name__ == "__main__":
    main()
