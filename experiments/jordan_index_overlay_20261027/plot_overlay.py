"""Plot measured Jordan--Neumann histories for Drazin indices 1, 2 and 3.

This module only reads saved runs. It never imports a solver or starts numerical
experiments. The transformed backward-error definition depends on each run's a.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter, NullLocator


SKILL_SCRIPTS = Path(__file__).resolve().parents[1]
METRIC = "spectral_backward_error"
METHODS = ("dgmres", "tt_dgmres", "sdgmres")
METHOD_STYLE = {
    "dgmres": ("DGMRES", "#333333", "o"),
    "tt_dgmres": ("TT-DGMRES", "#2667A0", "s"),
    "sdgmres": (r"TT-sDGMRES ($\ell=1$)", "#B33C3C", "^"),
}
INDEX_STYLE = {1: "-", 2: (0, (5, 2.2)), 3: (0, (5, 1.8, 1.1, 1.8))}
METRIC_DEFINITION = "||A^a(b-Ax)||_2 / (||A||_2^(a+1) ||x||_2 + ||A^a b||_2)"
MATCHED_KEYS = (
    "case", "n", "d", "methods", "maxit", "target", "round_eps", "update_round_eps",
    "rank_cap", "rows", "block_rank", "seed", "ell", "model_tol", "max_seconds",
    "workspace_mib", "basis_mib", "memory_reserve_mib", "basis_headroom_mib",
    "sketch_workspace_mib", "checkpoint_every", "checkpoints", "native_monitor_gap",
    "problem_seed", "reference_terms", "null_component", "diffusion", "jordan_strength",
    "tail_min", "tail_max", "dense_basis_storage",
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                          encoding="utf-8")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(value):
    return (not isinstance(value, (bool, str)) and isinstance(value, (int, float, np.number))
            and math.isfinite(float(value)))


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite_source_value": repr(value)}
    return value


def initial_state(run, method, observations):
    """Return an exact analytic anchor, separately from measured checkpoints."""
    if any(r.get("iteration") == 0 for r in observations):
        return None
    beta = run["summaries"][method].get("initial_true_beta")
    if not finite(beta) or beta <= 0:
        for row in observations:
            norm = row.get("transformed_residual_norm")
            relative = row.get("transformed_relative_residual")
            if finite(norm) and finite(relative) and norm > 0 and relative > 0:
                beta = float(norm)/float(relative)
                break
    if not finite(beta) or beta <= 0:
        raise ValueError("Cannot justify the initial anchor for a=%s, %s" % (run["index"], method))
    return dict(method=method, index=run["index"], iteration=0, wall_seconds=0.0,
                spectral_backward_error=1.0, transformed_relative_residual=1.0,
                transformed_residual_norm=float(beta), solution_norm=0.0,
                provenance="analytic_initial_condition", measured_checkpoint=False,
                definition="x0=0; eta_D,a(0)=||A^a b||/||A^a b||=1, ||A^a b||>0")


def prepare_runs_from_records(records, allow_partial=False):
    """Normalize embedded records without requiring any external data files.

    Each record contains config, summary (list or method-keyed dict), trajectory,
    and optional manifest/root/run_name/hashes. This is the portable Notebook API.
    """
    runs = []
    for record in records:
        config = record["config"]
        manifest = record.get("manifest", {"config": config})
        root = record.get("root", "embedded")
        a = int(config.get("index", config["jordan_index"]))
        if config["case"] != "jordan" or a not in INDEX_STYLE:
            raise ValueError("Only Jordan-family runs with indices 1, 2 and 3 are accepted")
        if int(config["jordan_index"]) != a:
            raise ValueError("Solver and construction indices disagree")
        observations = record["trajectory"]
        summaries = record.get("summary", record.get("summaries"))
        if isinstance(observations, dict):
            observations = observations["trajectory"]
        if not isinstance(summaries, dict):
            summaries = {row["method"]: row for row in summaries}
        if set(summaries) != set(METHODS) or set(config["methods"]) != set(METHODS):
            raise ValueError("Each run must contain exactly the three requested algorithms")
        if any(row.get("method") not in METHODS for row in observations):
            raise ValueError("Unexpected method in saved trajectory")
        groups = {method: [r for r in observations if r["method"] == method] for method in METHODS}
        for method, rows in groups.items():
            if not rows:
                raise ValueError("No measured checkpoints for a=%s, %s" % (a, method))
            for key in ("iteration", "wall_seconds"):
                previous = -float("inf")
                for row in rows:
                    value = row.get(key)
                    if finite(value):
                        if value < 0 or value < previous:
                            raise ValueError("Non-monotone/negative %s for a=%s %s" % (key, a, method))
                        previous = value
        run = dict(root=str(root), run_name=record.get("run_name", "embedded_a%d" % a), index=a, config=config,
                   manifest=manifest, hashes=record.get("hashes", {}), trajectory=observations,
                   summaries=summaries, grouped=groups)
        run["initial_states"] = {method: initial_state(run, method, groups[method]) for method in METHODS}
        runs.append(run)
    runs.sort(key=lambda run: run["index"])
    indices = [run["index"] for run in runs]
    if len(set(indices)) != len(indices):
        raise ValueError("Do not overlay duplicate index runs")
    if not allow_partial and indices != [1, 2, 3]:
        raise ValueError("The final overlay requires actual data for all three indices")
    if not runs:
        raise ValueError("No saved runs supplied")
    differing = {}
    for key in MATCHED_KEYS:
        values = [run["config"].get(key) for run in runs]
        if any(value != values[0] for value in values[1:]):
            differing[key] = values
    if differing:
        raise ValueError("Mismatched comparison settings: "+repr(differing))
    return runs


def load_runs(paths, allow_partial=False):
    records = []
    for path in paths:
        root = Path(path).resolve()
        manifest = read_json(root/"manifest.json")
        paths_to_hash = [root/name for name in ("manifest.json", "trajectory.json", "summary.json")]
        records.append(dict(config=manifest["config"], manifest=manifest,
            trajectory=read_json(root/"trajectory.json"), summary=read_json(root/"summary.json"),
            root=str(root), run_name=root.name, hashes={p.name: sha256(p) for p in paths_to_hash}))
    return prepare_runs_from_records(records, allow_partial=allow_partial)


def sparse_markers(xs, ys, ax, time_axis, ordinal):
    """Select display symbols only; retain every checkpoint in the polyline."""
    valid = np.flatnonzero(np.isfinite(xs) & np.isfinite(ys))
    if len(valid) <= 6:
        return valid.tolist()
    positions = ax.xaxis.get_transform().transform(xs[valid]) if time_axis else xs[valid]
    # Stagger marks among the three index curves to reduce symbol collisions.
    fractions = np.linspace(.12, .88, 4) + (ordinal-1)*.025
    targets = positions[0]+fractions*(positions[-1]-positions[0])
    return sorted({int(valid[np.argmin(abs(positions-value))]) for value in targets})


def math_number(value):
    exponent = math.floor(math.log10(value))
    mantissa = value/10**exponent
    return (r"10^{%d}" % exponent if abs(mantissa-1) < 1e-12 else
            r"%.3g\times10^{%d}" % (mantissa, exponent))


def draw_overlay(runs):
    target = float(runs[0]["config"]["target"])
    if not math.isfinite(target) or target <= 0:
        raise ValueError("A positive finite target is required")
    series = []
    for run in runs:
        for method in METHODS:
            initial = run["initial_states"][method]
            points = ([initial] if initial else [])+run["grouped"][method]
            series.append(dict(index=run["index"], method=method, points=points,
                               status=run["summaries"][method]["status"], run_name=run["run_name"]))
    all_errors = [float(row[METRIC]) for group in series for row in group["points"]
                  if finite(row.get(METRIC)) and row[METRIC] > 0]
    lower = min(all_errors+[target]) / 3.6
    upper = max(all_errors+[1.0])*1.8
    style = {
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10, "mathtext.fontset": "stix", "axes.labelsize": 11,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9.3,
        "axes.linewidth": .7, "axes.spines.top": True, "axes.spines.right": True,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
        "ytick.right": True, "xtick.major.size": 3.2, "ytick.major.size": 3.2,
        "xtick.major.width": .65, "ytick.major.width": .65,
        "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "savefig.facecolor": "white",
    }
    omissions, marker_rows = [], []
    with mpl.rc_context(style):
        width_mm, height_mm = 183.0, 100.0
        fig, axes = plt.subplots(1, 2, figsize=(width_mm/25.4, height_mm/25.4), sharey=True)
        fig.subplots_adjust(left=.108, right=.978, bottom=.25, top=.77, wspace=.16)
        for panel, (ax, key) in enumerate(zip(axes, ("iteration", "wall_seconds"))):
            time_axis = key == "wall_seconds"
            ax.set_yscale("log")
            ax.set_ylim(lower, upper)
            bottom_exp, top_exp = math.ceil(math.log10(lower)), math.floor(math.log10(upper))
            stride = max(1, math.ceil((top_exp-bottom_exp)/5))
            ax.set_yticks(10.0**np.arange(top_exp, bottom_exp-1, -stride))
            ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5)))
            ax.yaxis.set_minor_formatter(NullFormatter())
            if time_axis:
                ax.set_xscale("symlog", linthresh=1.0, linscale=1.0, base=10)
                ax.xaxis.set_minor_locator(NullLocator())
            else:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, min_n_ticks=4))
            ax.grid(False, which="both")
            ax.axhline(target, color="#929292", linestyle=(0, (2.5, 2.5)), linewidth=.7, zorder=1)
            # Avoid annotations within the nine-curve field; tolerance is in the footer.
            coordinates = []
            for group in series:
                a, method = group["index"], group["method"]
                _, color, marker = METHOD_STYLE[method]
                xs, ys = [], []
                for number, row in enumerate(group["points"]):
                    x, y = row.get(key), row.get(METRIC)
                    valid = finite(x) and x >= 0 and finite(y) and y > 0
                    if not valid:
                        omissions.append(dict(index=a, method=method, panel=panel,
                            displayed_row=number, reason="nonfinite/missing/negative x or nonpositive y on log axis"))
                    xs.append(float(x) if valid else float("nan"))
                    ys.append(float(y) if valid else float("nan"))
                xs, ys = np.asarray(xs), np.asarray(ys)
                marks = sparse_markers(xs, ys, ax, time_axis, a-1)
                marker_rows.append(dict(index=a, method=method, panel=panel, displayed_rows=marks))
                ax.plot(xs, ys, color=color, linestyle=INDEX_STYLE[a], linewidth=1.05,
                        marker=marker, markersize=3.4, markerfacecolor="white", markeredgewidth=.75,
                        markevery=marks, zorder=3)
                coordinates.extend(xs[np.isfinite(xs)].tolist())
                valid_indices = np.flatnonzero(np.isfinite(xs) & np.isfinite(ys))
                if len(valid_indices) and valid_indices[-1] == len(xs)-1:
                    if ys[-1] <= target:
                        ax.plot(xs[-1], ys[-1], linestyle="none", marker=marker,
                                markersize=4.0, color=color, markerfacecolor=color,
                                markeredgewidth=.75, zorder=5)
                    else:
                        ax.plot(xs[-1], ys[-1], linestyle="none", marker="x", color=color,
                                markersize=4.8, markeredgewidth=.95, zorder=5)
            largest_x = max(coordinates, default=1.0) or 1.0
            if time_axis:
                transform = ax.xaxis.get_transform()
                right = float(transform.inverted().transform(
                    float(transform.transform(largest_x))*1.06))
            else:
                right = largest_x*1.06
            ax.set_xlim(0, right)
            if time_axis:
                if right >= 1:
                    ticks = [0.0]+[10.0**j for j in range(int(math.floor(math.log10(right)))+1)]
                    ax.set_xticks([tick for tick in ticks if tick <= right])
                else:
                    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda value, position: "%g" % value))
            ax.set_xlabel("Elapsed time (s)" if time_axis else r"Correction dimension $k$", labelpad=6)
            ax.annotate("(%s)" % "ab"[panel], xy=(0, 1), xycoords="axes fraction",
                        xytext=(0, 7), textcoords="offset points", ha="left", va="bottom",
                        fontweight="bold", fontsize=10)
        axes[0].set_ylabel(r"Transformed backward error $\eta_{D,a}$", labelpad=7)
        method_handles = [Line2D([], [], color=color, marker=marker, linestyle="-",
                          linewidth=1.1, markersize=3.8, markerfacecolor="white",
                          markeredgewidth=.8, label=label)
                          for label, color, marker in (METHOD_STYLE[m] for m in METHODS)]
        index_handles = [Line2D([], [], color="#555555", linewidth=1.1,
                         linestyle=INDEX_STYLE[run["index"]], label=r"$a=%d$" % run["index"])
                         for run in runs]
        fig.legend(handles=method_handles, loc="upper center", bbox_to_anchor=(.55, .974),
                   ncol=3, frameon=False, handlelength=2.5, columnspacing=1.5,
                   handletextpad=.65, borderaxespad=0)
        fig.legend(handles=index_handles, loc="upper center", bbox_to_anchor=(.55, .902),
                   ncol=3, frameon=False, handlelength=3.3, columnspacing=2.0,
                   handletextpad=.8, borderaxespad=0)
        fig.text(.55, .096, r"Dashed horizontal line: $%s$ target.  Filled endpoint: target met; cross: stopped." % math_number(target),
                 ha="center", va="bottom", fontsize=8.3, color="#555555")
        fig.text(.55, .045, "Time axis: linear on [0, 1] s, logarithmic thereafter.",
                 ha="center", va="bottom", fontsize=8.3, color="#555555")
        fig._overlay_meta = dict(dimensions_mm=[width_mm, height_mm], omissions=omissions,
                                 marker_rows=marker_rows, target=target)
        return fig


def caption(runs):
    cfg = runs[0]["config"]
    indices = ", ".join(str(run["index"]) for run in runs)
    memory_stops = [(run["index"], method) for run in runs for method in METHODS
                    if run["summaries"][method]["status"] == "resource_limit"]
    memory_note = ""
    if (3, "tt_dgmres") in memory_stops and (3, "sdgmres") in memory_stops:
        memory_note = ("Both TT methods at a=3 stopped because the available-memory guard prevented "
                       "a subsequent actual-residual evaluation. Their curves end at the last verified "
                       "checkpoints; these resource stops are not evidence of mathematical nonconvergence. ")
    return (
        f"Jordan-Neumann comparison at N={cfg['n']}^{cfg['d']} for Drazin indices a={indices}. "
        "(a) Actual transformed backward error versus correction dimension k. "
        "(b) The same metric versus independently measured elapsed time. "
        "For each run, eta_D,a=||A^a(b-Ax)||_2/(||A||_2^(a+1)||x||_2+||A^a b||_2). "
        "Color and marker identify the algorithm; line pattern identifies a. "
        f"The horizontal line marks the {cfg['target']:g} target. Filled endpoints attain this target; "
        "crosses are final measured checkpoints of runs stopped above target. "
        "When a run falls back to a verified checkpoint, its plotted endpoint retains "
        "that checkpoint's iteration and measurement time, not the later failure time. "
        "All observed checkpoints are retained without smoothing. The exact x0=0 initial "
        "state is shown at k=t=0 and eta=1; this analytic anchor is not a measured checkpoint. "
        "The time axis is linear on [0,1] s and logarithmic thereafter, with no time shifts. "
        "Each curve is one run; no variability or statistical uncertainty is claimed. "
        "DGMRES retains complete vectors on disk and all disk I/O is included in time. "
        "TT-sDGMRES uses ell=1. Other solver settings are matched across the three indices. "
        "The operator, RHS and transformed metric change with a within the same construction "
        "family, so this is not an isolated intervention on a or a comparison of forward "
        "solution accuracy. A small transformed backward error need not imply a small "
        "relative Drazin solution error.\n"
    )+memory_note+"\n"


def export(fig, runs, output_dir, allow_partial=False):
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    stem = output/"jordan_indices_overlay"
    source_path = Path(__file__).resolve() if "__file__" in globals() else None
    plot_source_sha256 = sha256(source_path) if source_path and source_path.is_file() else None
    if source_path and source_path.is_file() and source_path != output/"plot_overlay.py":
        (output/"plot_overlay.py").write_bytes(source_path.read_bytes())
    if not SKILL_SCRIPTS.is_dir():
        raise FileNotFoundError("The required panel-alignment audit helper is unavailable")
    sys.path.insert(0, str(SKILL_SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    fig.canvas.draw()
    alignment = require_matplotlib_panel_alignment(
        fig, json_out=str(stem)+".alignment.json", overlay_svg=str(stem)+".alignment.svg",
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    with mpl.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"}):
        fig.savefig(str(stem)+".pdf", facecolor="white")
        fig.savefig(str(stem)+".svg", facecolor="white")
        fig.savefig(str(stem)+".png", facecolor="white", dpi=600)
        fig.savefig(str(stem)+".preview.png", facecolor="white", dpi=200)
    records, initials, sources, terminal = [], [], [], []
    for run in runs:
        sources.append(dict(run_name=run["run_name"], root=run["root"], index=run["index"],
                            source_sha256=run["hashes"], config=run["config"],
                            summaries=run["summaries"], manifest=run["manifest"]))
        provenance = dict(source_run=run["run_name"],
            source_trajectory_sha256=run["hashes"].get("trajectory.json"),
            source_summary_sha256=run["hashes"].get("summary.json"),
            source_manifest_sha256=run["hashes"].get("manifest.json"))
        for row in run["trajectory"]:
            records.append(dict(row, index=run["index"], **provenance,
                                run_status=run["summaries"][row["method"]]["status"],
                                provenance="measured_checkpoint", measured_checkpoint=True))
        initials += [dict(row, **provenance, run_status=run["summaries"][row["method"]]["status"])
                     for row in run["initial_states"].values() if row is not None]
        for method in METHODS:
            summary, last = run["summaries"][method], run["grouped"][method][-1]
            terminal.append(dict(index=run["index"], method=method, status=summary["status"],
                correction_dimension=summary.get("returned_correction_dimension"),
                algorithm_seconds=summary.get("algorithm_seconds"),
                last_checkpoint_iteration=last.get("iteration"),
                last_checkpoint_seconds=last.get("wall_seconds"),
                last_checkpoint_error=last.get(METRIC), run_name=run["run_name"]))
    payload = dict(schema_version=1, kind="measured_multi_index_overlay",
        complete_indices=[run["index"] for run in runs], partial_layout_preview=bool(allow_partial),
        sources=sources, trajectory=records, analytic_initial_states=initials,
        terminal_statuses=terminal, metric=METRIC, metric_definition=METRIC_DEFINITION,
        metric_depends_on_index=True, original_sources_unchanged=True,
        measured_count=len(records), analytic_initial_count=len(initials),
        all_selected_observations_in_polylines=True, scope_excluded_rows=[],
        summary_values_never_substituted_for_measured_trajectory=True,
        checkpoint_fallback_policy="Retain the last verified checkpoint's iteration and time; never extend to failed attempts or total failed-run time",
        sparse_display_markers_only=True, curves_per_panel=3*len(runs),
        time_axis="symlog", time_linthresh_seconds=1.0, time_linscale=1.0,
        measured_times_shifted=False, iteration_axis="linear", smoothing=False,
        synthetic_measured_points=False, uncertainty="none; one measured run per curve",
        line_encoding="index", color_and_marker_encoding="method",
        plot_source_sha256=plot_source_sha256,
        axis_limits=[dict(x=list(ax.get_xlim()), y=list(ax.get_ylim()),
                          xscale=ax.get_xscale(), yscale=ax.get_yscale()) for ax in fig.axes],
        comparison_scope="same construction family; operator, RHS and transformed metric vary with a",
        matched_configuration_keys=list(MATCHED_KEYS), rendered_alignment=alignment,
        **fig._overlay_meta)
    write_json(str(stem)+".source_data.json", json_safe(payload))
    fields = ["index", "source_run", "method", "provenance", "measured_checkpoint",
              "iteration", "wall_seconds", METRIC]
    fields += sorted({key for row in records+initials for key in row}-set(fields))
    with Path(str(stem)+".trajectory.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in initials+records:
            writer.writerow({key: json.dumps(json_safe(value), ensure_ascii=False)
                             if isinstance(value, (dict, list, tuple)) else value for key, value in row.items()})
    Path(str(stem)+".caption.txt").write_text(caption(runs), encoding="utf-8")
    return stem, payload


def run_qa(stem, payload):
    """Run source, font and collision checks on the authoritative exported PDF."""
    commands = {
        "source": [sys.executable, str(SKILL_SCRIPTS/"validate_figure.py"), str(Path(__file__))],
        "font": [sys.executable, str(SKILL_SCRIPTS/"audit_pdf_text.py"), str(stem)+".pdf", "--min-pt", "5", "--json"],
        "collision": [sys.executable, str(SKILL_SCRIPTS/"audit_figure_collisions.py"), str(stem)+".pdf",
                      "--json-out", str(stem)+".collision.json", "--overlay-pdf", str(stem)+".collision.pdf"],
    }
    reports = {}
    for name, command in commands.items():
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
        reports[name] = dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        Path(str(stem)+"."+name+".log").write_text(result.stdout+result.stderr, encoding="utf-8")
    notes = dict(backend="Python/Matplotlib", physical_size_mm=payload["dimensions_mm"],
        adaptation="style-only inheritance; multi-index data mapping implemented anew",
        mapping=dict(index="config.index (checked against jordan_index)",
                     method="trajectory.method", x_iteration="trajectory.iteration",
                     x_time="trajectory.wall_seconds", y=METRIC),
        input_measured_rows=payload["measured_count"], output_measured_rows=payload["measured_count"],
        scope_exclusions=[], unrenderable_coordinates=payload["omissions"],
        transformations="log y; symlog time with linthresh=1; raw numeric values unmodified",
        sanctioned_style_exceptions=[
            "Serif typography and boxed axes follow the established mathematical-paper style",
            "The 200 dpi preview is not a submission raster; the companion PNG is exported at 600 dpi and PDF/SVG are vector",
            "Physical width is explicitly 183 mm; the static detector does not resolve width_mm/25.4 variables",
            "TIFF is not required for these vector mathematical plots; PDF/SVG and a 600 dpi PNG are supplied"],
        uncertainty="Not applicable: individual deterministic/seeded runs; no replicate aggregate",
        statistical_claims="none", checks=reports,
        visual_inspection="pending independent final-size inspection")
    write_json(str(stem)+".qa_notes.json", notes)
    if reports["font"]["returncode"] or reports["collision"]["returncode"]:
        raise RuntimeError("Rendered PDF QA requires attention; see saved reports")
    return notes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, help="Completed run directories, one per index")
    parser.add_argument("--run-manifest", type=Path, help="JSON with a runs mapping from index to directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true", help="Layout preview from available actual runs only")
    parser.add_argument("--skip-qa", action="store_true", help="Defer external font/collision checks; alignment is always checked")
    args = parser.parse_args()
    if bool(args.runs) == bool(args.run_manifest):
        parser.error("Choose --runs or --run-manifest")
    paths = args.runs or list(read_json(args.run_manifest)["runs"].values())
    runs = load_runs(paths, allow_partial=args.allow_partial)
    fig = draw_overlay(runs)
    stem, payload = export(fig, runs, args.output_dir, allow_partial=args.allow_partial)
    plt.close(fig)
    if not args.skip_qa:
        run_qa(stem, payload)
    print(json.dumps(dict(figure=str(stem)+".pdf", indices=[run["index"] for run in runs],
                         measured_count=payload["measured_count"],
                         analytic_initial_count=payload["analytic_initial_count"],
                         partial=args.allow_partial), ensure_ascii=True))


if __name__ == "__main__":
    main()
