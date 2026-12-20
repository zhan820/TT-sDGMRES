"""Plot saved fixed/adaptive KR and orthogonal TTStack experiments only.

The script never imports the numerical solvers. All timestamps and measured
errors remain unchanged. Missing coordinates and restricted display scopes
are recorded explicitly in the exported source-data and QA files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter, NullLocator


METHODS = ("kr_fixed", "otts_fixed", "kr_adaptive", "otts_adaptive")
STYLES = {
    "kr_fixed": ("KR (fixed)", "#333333", "o", "-"),
    "otts_fixed": ("TTStack (fixed)", "#2667A0", "s", "-"),
    "kr_adaptive": ("KR (adaptive)", "#8A733F", "D", (0, (5, 2))),
    "otts_adaptive": ("TTStack (adaptive)", "#B33C3C", "^", (0, (5, 2, 1.2, 2))),
}
SHORT_LABELS = {
    "kr_fixed": "KR\nfixed", "otts_fixed": "TTStack\nfixed",
    "kr_adaptive": "KR\nadaptive", "otts_adaptive": "TTStack\nadaptive",
}
SEED_LINES = ("-", (0, (5, 2)), (0, (5, 1.8, 1, 1.8)), (0, (1, 1.5)))
METRIC = "spectral_backward_error"
METRIC_DEFINITION = "||A(b-Ax)||_2/(||A||_2^2||x||_2+||Ab||_2)"
SKILL_SCRIPTS = Path(__file__).resolve().parents[1]
STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9.2, "axes.labelsize": 10.2,
    "xtick.labelsize": 9.0, "ytick.labelsize": 9.0, "legend.fontsize": 9.0,
    "axes.linewidth": .7, "axes.spines.top": True, "axes.spines.right": True,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
    "ytick.right": True, "xtick.major.size": 3.2, "ytick.major.size": 3.2,
    "xtick.major.width": .65, "ytick.major.width": .65,
    "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "figure.facecolor": "white", "savefig.facecolor": "white",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite_source_value": repr(value)}
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(safe(value), ensure_ascii=False, indent=2,
                                   allow_nan=False)+"\n", encoding="utf-8")


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(value):
    return (not isinstance(value, (bool, str)) and isinstance(value, (int, float, np.number))
            and math.isfinite(float(value)))


def require_monotone(records, key, context):
    previous = -math.inf
    for row in records:
        value = row.get(key)
        if finite(value):
            if value < 0 or value < previous:
                raise ValueError("Negative/non-monotone %s in %s" % (key, context))
            previous = value


def load_run(root, reference_seed=0, allow_incomplete=False):
    root = Path(root).resolve()
    cfg = read_json(root/"config.json")
    done_path = root/"completed.json"
    done = read_json(done_path) if done_path.is_file() else {}
    if not allow_incomplete and not done.get("completed", False):
        raise ValueError("Wait until all timed jobs finish before rendering this run")
    if done.get("sources_unchanged") is False:
        raise ValueError("The run reports a changed numerical source snapshot")
    methods = [m for m in METHODS if m in cfg["methods"]]
    if set(methods) != set(cfg["methods"]) or not methods:
        raise ValueError("Unknown or empty method selection")
    seeds = list(cfg["seeds"])
    if reference_seed not in seeds:
        raise ValueError("The predeclared representative seed is absent")
    summaries = read_json(root/"summary.json")
    if isinstance(summaries, dict):
        summaries = summaries.get("summary", [summaries])
    by_key = {}
    for row in summaries:
        key = (int(row["seed"]), row["method"])
        if key in by_key:
            raise ValueError("Duplicate worker summary: %r" % (key,))
        by_key[key] = row
    expected = {(seed, method) for seed in seeds for method in methods}
    if set(by_key) != expected:
        raise ValueError("The summaries do not cover the declared seed/arm grid")
    trajectory = read_json(root/"trajectory.json")
    if isinstance(trajectory, dict):
        trajectory = trajectory["trajectory"]
    grouped = {key: [] for key in expected}
    for row in trajectory:
        key = (int(row["seed"]), row["method"])
        if key not in grouped:
            raise ValueError("An undeclared seed/arm appears in the trajectory")
        grouped[key].append(row)
    histories, source_hashes = {}, {}
    for name in ("config.json", "summary.json", "trajectory.json", "completed.json", "manifest.json"):
        path = root/name
        if path.is_file():
            source_hashes[name] = file_hash(path)
    for key in sorted(expected):
        seed, method = key
        context = "seed=%s, %s" % key
        for column in ("iteration", "wall_seconds"):
            require_monotone(grouped[key], column, context)
        path = root/("seed_%04d" % seed)/method/"history.json"
        history = read_json(path) if path.is_file() else []
        if isinstance(history, dict):
            history = history["history"]
        require_monotone(history, "iteration", context+" native history")
        histories[key] = history
        if path.is_file():
            source_hashes[str(path.relative_to(root)).replace("\\", "/")] = file_hash(path)
    identities = {r.get("input_problem_sha256") for r in summaries if r.get("input_problem_sha256")}
    if len(identities) > 1:
        raise ValueError("Paired arms do not share the same mathematical input")
    return dict(root=root, config=cfg, completed=done, methods=methods, seeds=seeds,
                summaries=summaries, by_key=by_key, trajectory=trajectory,
                grouped=grouped, histories=histories, source_hashes=source_hashes,
                reference_seed=int(reference_seed), allow_incomplete=bool(allow_incomplete))


def initial_state(records, seed, method):
    if not records or any(r.get("iteration") == 0 for r in records):
        return None
    beta = None
    for row in records:
        norm, relative = row.get("transformed_residual_norm"), row.get("transformed_relative_residual")
        if finite(norm) and finite(relative) and norm > 0 and relative > 0:
            beta = float(norm)/float(relative)
            break
    if beta is None:
        raise ValueError("Cannot verify nonzero transformed RHS for the analytic zero-time anchor")
    return dict(seed=seed, method=method, iteration=0, wall_seconds=0.0,
                spectral_backward_error=1.0, transformed_residual_norm=beta,
                transformed_relative_residual=1.0, solution_norm=0.0,
                measured_checkpoint=False, provenance="analytic_initial_condition",
                definition="Zero initial guess and nonzero Ab imply eta_D(0)=1 exactly")


def panel_letter(ax, letter):
    ax.annotate("(%s)" % letter, xy=(0, 1), xycoords="axes fraction",
                xytext=(0, 7), textcoords="offset points", ha="left", va="bottom",
                fontweight="bold", fontsize=10)


def time_axis(ax, maximum):
    ax.set_xscale("symlog", linthresh=1.0, linscale=1.0, base=10)
    transform = ax.xaxis.get_transform()
    maximum = max(float(maximum), .01)
    upper = float(transform.inverted().transform(float(transform.transform(maximum))*1.07))
    ax.set_xlim(0, upper)
    if upper >= 1:
        ticks = [0.0]+[10.0**j for j in range(int(math.floor(math.log10(upper)))+1)]
        ax.set_xticks([t for t in ticks if t <= upper])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: "%g" % x))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    ax.xaxis.set_minor_locator(NullLocator())


def sparse_marks(xs, ys, transform, count=6):
    valid = np.flatnonzero(np.isfinite(xs) & np.isfinite(ys))
    if len(valid) <= count:
        return valid.tolist()
    positions = np.asarray(transform.transform(xs[valid]), dtype=float)
    targets = np.linspace(positions[0], positions[-1], count+2)[1:-1]
    return sorted({int(valid[np.argmin(abs(positions-t))]) for t in targets})


def draw_main(data):
    cfg, methods, seeds = data["config"], data["methods"], data["seeds"]
    representative = data["reference_seed"]
    target = float(cfg["target"])
    if not math.isfinite(target) or target <= 0:
        raise ValueError("A positive finite common target is required")
    omissions, initials, plotted, stats, untimed = [], [], [], [], []
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(183/25.4, 100/25.4))
        fig.subplots_adjust(left=.105, right=.978, bottom=.245, top=.765, wspace=.40)
        error_ax, time_ax = axes
        error_ax.set_yscale("log")
        error_ax.set_xscale("symlog", linthresh=1.0, linscale=1.0, base=10)
        errors, seconds = [target, 1.0], []
        absent = []
        for method in methods:
            observed = data["grouped"][(representative, method)]
            initial = initial_state(observed, representative, method)
            if initial:
                initials.append(initial)
            points = ([initial] if initial else [])+observed
            if not observed:
                absent.append(method)
                continue
            xs, ys = [], []
            for number, row in enumerate(points):
                x, y = row.get("wall_seconds"), row.get(METRIC)
                valid = finite(x) and x >= 0 and finite(y) and y > 0
                if not valid:
                    omissions.append(dict(panel="a", seed=representative, method=method,
                        row=number, reason="missing/nonfinite/negative time or nonpositive log error"))
                xs.append(float(x) if valid else math.nan)
                ys.append(float(y) if valid else math.nan)
            xs, ys = np.asarray(xs), np.asarray(ys)
            label, color, marker, line = STYLES[method]
            error_ax.plot(xs, ys, color=color, linestyle=line, linewidth=1.1,
                          marker=marker, markersize=3.6, markerfacecolor="white",
                          markeredgewidth=.8, markevery=sparse_marks(xs, ys, error_ax.xaxis.get_transform()))
            valid = np.flatnonzero(np.isfinite(xs) & np.isfinite(ys))
            if len(valid) and valid[-1] == len(xs)-1:
                reached = ys[-1] <= target
                error_ax.plot(xs[-1], ys[-1], linestyle="none", color=color,
                    marker=marker if reached else "x", markersize=4.4,
                    markerfacecolor=color if reached else "none", markeredgewidth=.9)
            errors.extend(ys[np.isfinite(ys)].tolist())
            seconds.extend(xs[np.isfinite(xs)].tolist())
            plotted.append(dict(method=method, seed=representative, points=points,
                                status=data["by_key"][(representative, method)]["status"]))
        error_ax.set_ylim(min(errors)/3.4, max(errors)*1.7)
        error_ax.set_yticks([1.0, 1e-2, 1e-4, 1e-6, 1e-8])
        error_ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5)))
        error_ax.yaxis.set_minor_formatter(NullFormatter())
        time_axis(error_ax, max(seconds, default=1.0))
        error_ax.axhline(target, color="#999999", linewidth=.7,
                         linestyle=(0, (2.5, 2.5)), zorder=1)
        error_ax.set_xlabel("Solver time (s)", labelpad=6)
        error_ax.set_ylabel(r"Transformed backward error $\eta_D$", labelpad=6)
        panel_letter(error_ax, "a")
        offsets = {seed: (position-(len(seeds)-1)/2)*min(.055, .20/max(1, len(seeds)-1))
                   for position, seed in enumerate(seeds)}
        finite_times = []
        for seed in seeds:
            xp, yp = [], []
            for position, method in enumerate(methods):
                row = data["by_key"][(seed, method)]
                value = row.get("total_seconds")
                valid = finite(value) and value >= 0
                xp.append(position+offsets[seed])
                yp.append(float(value) if valid else math.nan)
                if not valid:
                    omission = dict(panel="b", seed=seed, method=method,
                                    reason="missing/nonfinite/negative total time", status=row["status"])
                    omissions.append(omission)
                    untimed.append(omission)
                    continue
                finite_times.append(float(value))
                _, color, _, _ = STYLES[method]
                success = bool(row.get("target_met", False))
                time_ax.plot(xp[-1], yp[-1], color=color, linestyle="none",
                             marker="o" if success else "x", markersize=4.2,
                             markerfacecolor=color if success else "none", markeredgewidth=.9, zorder=4)
            time_ax.plot(xp, yp, color="#B8B8B8", linewidth=.65, zorder=1)
        labels = []
        for position, method in enumerate(methods):
            rows = [data["by_key"][(seed, method)] for seed in seeds]
            successful = [r for r in rows if r.get("target_met") and finite(r.get("total_seconds"))]
            successes = sum(bool(r.get("target_met")) for r in rows)
            median = statistics.median(float(r["total_seconds"]) for r in successful) if successful else None
            if median is not None:
                time_ax.plot([position-.18, position+.18], [median, median],
                             color="#111111", linewidth=1.6, solid_capstyle="butt", zorder=5)
            stats.append(dict(method=method, requested=len(rows), successes=successes,
                              timed=len(rows)-sum(not (finite(r.get("total_seconds")) and r["total_seconds"] >= 0) for r in rows),
                              median_success_total_seconds=median))
            labels.append(SHORT_LABELS[method]+"\n(%d/%d)" % (successes, len(rows)))
        time_ax.set_xticks(range(len(methods)))
        time_ax.set_xticklabels(labels, fontsize=8.4)
        time_ax.tick_params(axis="x", which="both", length=0)
        time_ax.set_xlim(-.45, len(methods)-.55)
        time_ax.set_ylim(0, max(finite_times+[1.0])*1.13)
        time_ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10], min_n_ticks=4))
        time_ax.set_ylabel("Total measured time (s)", labelpad=6)
        panel_letter(time_ax, "b")
        for ax in axes:
            ax.grid(False, which="both")
        handles = [Line2D([], [], color=STYLES[m][1], marker=STYLES[m][2],
                    linestyle=STYLES[m][3], linewidth=1.1, markersize=3.7,
                    markerfacecolor="white", markeredgewidth=.8, label=STYLES[m][0]) for m in methods]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.55, .975),
                   ncol=2, frameon=False, handlelength=2.7, columnspacing=2.5,
                   handletextpad=.7, borderaxespad=0)
        exponent = int(round(math.log10(target)))
        target_text = (r"$10^{%d}$" % exponent if math.isclose(target, 10.0**exponent, rel_tol=1e-12)
                       else "%g" % target)
        footer = ("(a) Seed %s; horizontal line: %s; time linear on [0, 1] s, then log.  " % (representative, target_text)
                  + "(b) Successes / runs.")
        fig.text(.55, .096, footer, ha="center", va="bottom", fontsize=7.5, color="#555555")
        note = "Filled endpoint / dot: target met; cross: target not met.  Bar: median of successful runs."
        if absent or untimed:
            note += "  %d curve(s) unavailable; %d untimed run(s)." % (len(absent), len(untimed))
        fig.text(.55, .045, note, ha="center", va="bottom", fontsize=7.5, color="#555555")
        fig._study_meta = dict(kind="accuracy_and_paired_runtime", dimensions_mm=[183, 100],
            omissions=omissions, analytic_initial_states=initials, reference_seed=representative,
            plotted_accuracy_series=plotted, runtime_statistics=stats,
            paired_seed_lines=seeds, unavailable_accuracy_arms=absent,
            accuracy_scope_excluded_rows=sum(len(data["grouped"][(s, m)]) for s in seeds if s != representative for m in methods),
            uncertainty="All individual paired seeds; no CI or significance test; median conditional on success")
        return fig


def controller_summary(summary):
    return summary.get("adaptive_outer") or summary.get("solver_report", {}).get("adaptive_outer") or {}


def draw_rows(data):
    methods = [m for m in data["methods"] if m.endswith("_adaptive")]
    if not methods:
        return None
    cfg, seeds = data["config"], data["seeds"]
    observations, initials, omissions = [], [], []
    with mpl.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(183/25.4, 72/25.4))
        fig.subplots_adjust(left=.10, right=.978, bottom=.22, top=.70)
        max_iteration, values = 1, [int(cfg["rows"])]
        for method in methods:
            for number, seed in enumerate(seeds):
                summary = data["by_key"][(seed, method)]
                native = data["histories"][(seed, method)]
                if not native:
                    omissions.append(dict(method=method, seed=seed, reason="No completed native history"))
                    continue
                ctrl = controller_summary(summary)
                start = int(ctrl.get("initial_rows", cfg["initial_rows"]))
                initial = dict(iteration=0, sketch_rows=start, seed=seed, method=method,
                               provenance="configured_initial_rows", measured_native_iteration=False)
                initials.append(initial)
                xs, ys = [0.0], [float(start)]
                for row_number, row in enumerate(native):
                    k, rows = row.get("iteration"), row.get("sketch_rows")
                    valid = finite(k) and k >= 0 and finite(rows) and rows > 0
                    if not valid:
                        omissions.append(dict(method=method, seed=seed, row=row_number,
                                              reason="Native iteration/row count unavailable"))
                    xs.append(float(k) if valid else math.nan)
                    ys.append(float(rows) if valid else math.nan)
                    observations.append(dict(row, seed=seed, method=method))
                color = STYLES[method][1]
                ax.step(xs, ys, where="post", color=color, linewidth=1.05,
                        linestyle=SEED_LINES[number % len(SEED_LINES)], zorder=3)
                if finite(xs[-1]) and finite(ys[-1]):
                    ax.plot(xs[-1], ys[-1], color=color, linestyle="none", marker="o",
                            markersize=3.5, markerfacecolor="white", markeredgewidth=.8)
                values.extend(y for y in ys if math.isfinite(y))
                max_iteration = max(max_iteration, max(x for x in xs if math.isfinite(x)))
        ax.set_xlim(0, max_iteration*1.06)
        ax.set_ylim(min(values)*.85, max(values)*1.12)
        ax.set_yticks(sorted(set(values)))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True, min_n_ticks=4))
        ax.set_xlabel(r"Basis iteration $k$", labelpad=6)
        ax.set_ylabel(r"Active sketch rows $s$", labelpad=6)
        ax.grid(False, which="both")
        method_handles = [Line2D([], [], color=STYLES[m][1], linewidth=1.2, label=STYLES[m][0]) for m in methods]
        seed_handles = [Line2D([], [], color="#555555", linewidth=1.1,
                        linestyle=SEED_LINES[i % len(SEED_LINES)], label="Seed %s" % seed) for i, seed in enumerate(seeds)]
        fig.legend(handles=method_handles, loc="upper center", bbox_to_anchor=(.55, .98),
                   ncol=len(methods), frameon=False, handlelength=3.0, columnspacing=2.5, borderaxespad=0)
        fig.legend(handles=seed_handles, loc="upper center", bbox_to_anchor=(.55, .855),
                   ncol=min(5, len(seeds)), frameon=False, handlelength=3.0, columnspacing=2.2, borderaxespad=0)
        fig.text(.55, .04, "Steps show the recorded active budget; capacity growth and all historical backfill are timed.",
                 ha="center", va="bottom", fontsize=7.8, color="#555555")
        fig._study_meta = dict(kind="adaptive_row_schedule", dimensions_mm=[183, 72],
            omissions=omissions, native_observations=observations, configured_initial_states=initials,
            displayed_methods=methods, displayed_seeds=seeds,
            scope_excluded_native_rows=sum(len(data["histories"][(s,m)]) for s in seeds for m in data["methods"] if m not in methods),
            interpretation="Step function of recorded active row budgets, not interpolated measurements; completed native history may extend beyond final verified solution")
        return fig


def caption(data, kind):
    cfg = data["config"]
    common = ("Neumann TT-sDGMRES comparison at N=%s^%s, ell=1 and common target %g. "
              % (cfg["n"], cfg["d"], cfg["target"]))
    resource_failures = [row for row in data["summaries"] if row.get("status") == "resource_limit"]
    if resource_failures:
        failures = ", ".join("seed %s / %s" % (row["seed"], row["method"]) for row in resource_failures)
        monitor_memory = all("MemoryError" in str(row.get("error", "")) and
                             "actual_backward_TT_monitor" in str(row.get("error", ""))
                             for row in resource_failures)
        common += ("This batch was affected by resource-limit interruptions (%s). " % failures
                   + ("The recorded failures occurred during actual-error monitoring under insufficient memory budgets. " if monitor_memory else "")
                   + "Interrupted runs are retained and do not establish numerical divergence. "
                   + "Elapsed times of interrupted runs are not times to the accuracy target. Success-only medians use different seed subsets across arms and are descriptive, not paired speedup estimates. ")
    if kind == "adaptive_row_schedule":
        selected = [{"seed":seed, "method":method,
                     "R":controller_summary(data["by_key"][(seed,method)]).get("selected_R")}
                    for seed in data["seeds"] for method in data["methods"] if method.endswith("_adaptive")]
        return common+("Active sketch rows versus completed native basis iteration for every declared seed in both adaptive arms. "
            "Line colour identifies the arm and line pattern identifies the seed. The configuration at k=0 is recorded separately from native observations. "
            "Each step is the actual active row budget, without smoothing. Identical capacity schedules naturally overlap; all seed records remain in the source data. Native iteration histories can extend beyond the final verified solution checkpoint when a later residual evaluation fails. "
            "Open endpoint markers indicate the last recorded native iteration, not target success. "
            "Rank R and block count P satisfy s=P R; only row growth occurs after the pilot rank selection. The block-energy diagnostic is empirical, not a subspace-embedding certificate. "
            "Pilot-selected ranks: "+json.dumps(selected)+".\n")
    return common+("(a) Actual transformed backward error "+METRIC_DEFINITION+
        " versus unchanged solver-clock time for predeclared seed %s. " % data["reference_seed"]+
        "The exact zero initial guess is shown analytically at (0,1), separately from measured checkpoints. The time axis is linear on [0,1] seconds and logarithmic thereafter. "
        "The horizontal line marks the target; filled endpoints achieve it, while crosses end above it. A failed run ends at its last verified checkpoint rather than its later failure time. "
        "(b) Every declared seed/arm total time is shown; thin lines connect the same outer seed. Filled dots mark target success and crosses mark target failure. "
        "Short horizontal bars give medians of successful runs only; category labels report successes/requested runs. No unsuccessful runtime is interpreted as time-to-target. "
        "Total time includes representation setup plus the solver clock; interpreter imports and common input construction are excluded. The solver clock includes pilot selection, sketch generation, growth/backfill, historical TT I/O, least squares, fixed STTA recovery and actual-error evaluation. "
        "Paired seeds are "+str(data["seeds"])+". STTA randomness is fixed across the comparison. All individual repeats are shown; no confidence interval or significance test is claimed. "
        "Fixed TTStack and adaptive TTStack both use orthogonal TT blocks, whereas KR uses Gaussian row-wise Khatri-Rao factors. The figure compares whole methods; different active row counts do not establish a contraction-kernel speed advantage.\n")


def write_csv(path, records, first_fields):
    fields = list(first_fields)+sorted({key for row in records for key in row}-set(first_fields))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({k:json.dumps(safe(v), ensure_ascii=False) if isinstance(v, (dict,list,tuple)) else v
                             for k,v in row.items()})


def export_figure(fig, data, output_dir, name):
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    stem = output/name
    if not SKILL_SCRIPTS.is_dir():
        raise FileNotFoundError("The required figure alignment utility is unavailable")
    sys.path.insert(0, str(SKILL_SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    fig.canvas.draw()
    alignment = require_matplotlib_panel_alignment(
        fig, json_out=str(stem)+".alignment.json", overlay_svg=str(stem)+".alignment.svg",
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    with mpl.rc_context({"pdf.fonttype":42, "ps.fonttype":42, "svg.fonttype":"none"}):
        fig.savefig(str(stem)+".pdf", facecolor="white")
        fig.savefig(str(stem)+".svg", facecolor="white")
        fig.savefig(str(stem)+".png", dpi=600, facecolor="white")
        fig.savefig(str(stem)+".preview.png", dpi=200, facecolor="white")
    meta = fig._study_meta
    histories = [dict(row, seed=seed, method=method) for (seed,method),rows in data["histories"].items() for row in rows]
    payload = dict(schema_version=1, run_name=data["root"].name, source_root=str(data["root"]),
        source_sha256=data["source_hashes"], plot_source_sha256=file_hash(Path(__file__)),
        config=data["config"], completed=data["completed"], summaries=data["summaries"],
        all_measured_trajectory=data["trajectory"], all_native_history=histories,
        measured_trajectory_count=len(data["trajectory"]), native_history_count=len(histories),
        metric=METRIC, metric_definition=METRIC_DEFINITION,
        measured_times_shifted=False, smoothing=False, synthetic_measured_points=False,
        sparse_markers_only=True, source_values_unmodified=True,
        axis_limits=[dict(x=list(ax.get_xlim()), y=list(ax.get_ylim()),
                          xscale=ax.get_xscale(), yscale=ax.get_yscale()) for ax in fig.axes],
        rendered_alignment=alignment, **meta)
    write_json(str(stem)+".source_data.json", payload)
    write_csv(str(stem)+".trajectory.csv", data["trajectory"],
              ["seed","method","iteration","wall_seconds",METRIC,"target_met"])
    write_csv(str(stem)+".summary.csv", data["summaries"],
              ["seed","method","status","target_met","total_seconds","algorithm_seconds"])
    if meta["kind"] == "adaptive_row_schedule":
        write_csv(str(stem)+".native_rows.csv", meta["configured_initial_states"]+meta["native_observations"],
                  ["seed","method","iteration","sketch_rows","sketch_R","sketch_P"])
    Path(str(stem)+".caption.txt").write_text(caption(data, meta["kind"]), encoding="utf-8")
    return stem, payload


def run_qa(stem, payload):
    commands = {
        "source": [sys.executable, str(SKILL_SCRIPTS/"validate_figure.py"), str(Path(__file__))],
        "font": [sys.executable, str(SKILL_SCRIPTS/"audit_pdf_text.py"), str(stem)+".pdf", "--min-pt", "5", "--json"],
        "collision": [sys.executable, str(SKILL_SCRIPTS/"audit_figure_collisions.py"), str(stem)+".pdf",
                      "--json-out", str(stem)+".collision.json", "--overlay-pdf", str(stem)+".collision.pdf"],
    }
    results = {}
    for key, command in commands.items():
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
        results[key] = dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        Path(str(stem)+"."+key+".log").write_text(result.stdout+result.stderr, encoding="utf-8")
    notes = dict(backend="Python/Matplotlib", kind=payload["kind"], physical_size_mm=payload["dimensions_mm"],
        adaptation="Style-only; the paired-runtime and adaptive-budget data mapping is implemented anew",
        all_source_rows_preserved=True, omissions=payload["omissions"],
        scope="Accuracy uses the predeclared representative seed; runtime uses all seeds/arms; capacity uses all adaptive seeds",
        uncertainty="Individual paired repeats; conditional-success median; no CI or statistical test",
        style_exceptions=["Established mathematical-paper serif font and boxed axes override a generic sans-serif default",
                          "The 200 dpi preview is display-only; the separate PNG is 600 dpi and PDF/SVG are vector",
                          "Physical width is 183 mm even when a static detector cannot resolve arithmetic",
                          "TIFF is unnecessary for these vector line figures"],
        transformed_time_coordinates="Only axis mapping uses symlog; observed timestamps and zeros are unchanged",
        rendered_alignment=payload["rendered_alignment"], checks=results,
        visual_inspection="Pending final-size panel-by-panel review")
    write_json(str(stem)+".qa_notes.json", notes)
    if results["font"]["returncode"] or results["collision"]["returncode"]:
        raise RuntimeError("Rendered PDF requires correction; inspect the saved QA reports")
    return notes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--reference-seed", type=int, default=0)
    parser.add_argument("--allow-incomplete", action="store_true", help="Use only available real records for layout review")
    parser.add_argument("--skip-qa", action="store_true", help="Defer font/collision checks; alignment remains mandatory")
    args = parser.parse_args()
    data = load_run(args.run_root, args.reference_seed, args.allow_incomplete)
    output = args.output_dir or args.run_root/"figures"
    output.mkdir(parents=True, exist_ok=True)
    products = []
    figures = [("adaptive_sketch_comparison", draw_main(data)),
               ("adaptive_sketch_rows", draw_rows(data))]
    for name, fig in figures:
        if fig is None:
            continue
        stem, payload = export_figure(fig, data, output, name)
        plt.close(fig)
        if not args.skip_qa:
            run_qa(stem, payload)
        products.append(dict(stem=str(stem), kind=payload["kind"],
                             measured_records=payload["measured_trajectory_count"]))
    write_json(output/"plot_products.json", dict(products=products, source_root=str(data["root"]),
                                                source_sha256=data["source_hashes"]))
    print(json.dumps(products, ensure_ascii=True))


if __name__ == "__main__":
    main()
