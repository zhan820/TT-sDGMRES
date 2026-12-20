"""Portable experiment 3 figures from in-memory, measured records.

Only Python standard-library modules, NumPy and Matplotlib are required.
No solver, Torch, local skill, run directory, network or notebook is imported.
Importing this module does not change the plotting backend or environment.

The entry point is ``plot_experiment3(payload, output_dir=None, display=True,
reference_seed=None)``. The representative seed defaults to the first seed in
the declared configuration; callers may explicitly specify a predeclared seed.
The payload contains ``config``, ``summary``, ``trajectory`` and ``history``;
optional aggregate/provenance records are retained in exports. A flat history
list has ``seed`` and ``method`` on every row. Nested seed/method dictionaries
are accepted as well. Measured coordinates are never shifted or smoothed.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import statistics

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


def _history_records(value):
    """Normalize supported in-memory history layouts without file access."""
    if isinstance(value, list):
        return value
    if not isinstance(value, dict):
        raise ValueError("history must be a record list or a seed/method mapping")
    if "history" in value:
        return _history_records(value["history"])
    records = []
    for key, entry in value.items():
        if isinstance(key, tuple) and len(key) == 2:
            pairs = [(key[0], key[1], entry)]
        elif isinstance(entry, dict) and "seed" in entry and "method" in entry:
            pairs = [(entry["seed"], entry["method"], entry.get("history", []))]
        elif isinstance(entry, dict):
            seed = int(str(key).removeprefix("seed_"))
            pairs = [(seed, method, rows) for method, rows in entry.items()]
        else:
            pieces = str(key).replace("\\", "/").split("/")
            if len(pieces) != 2:
                raise ValueError("History mapping keys must identify seed and method")
            pairs = [(int(pieces[0].removeprefix("seed_")), pieces[1], entry)]
        for seed, method, rows in pairs:
            if isinstance(rows, dict):
                rows = rows["history"]
            if not isinstance(rows, list):
                raise ValueError("Each native history must be a list")
            records.extend(dict(row, seed=int(seed), method=method) for row in rows)
    return records


def _prepare_payload(payload, reference_seed=None):
    """Validate a complete declared arm grid while retaining failure records."""
    if not isinstance(payload, dict):
        raise TypeError("payload must be a dictionary of in-memory records")
    cfg = payload["config"]
    methods = [method for method in METHODS if method in cfg["methods"]]
    if not methods or set(methods) != set(cfg["methods"]):
        raise ValueError("The configuration contains unknown or empty methods")
    seeds = [int(seed) for seed in cfg["seeds"]]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("At least one unique paired seed is required")
    representative = seeds[0] if reference_seed is None else int(reference_seed)
    if representative not in seeds:
        raise ValueError("The predeclared representative seed is absent from config.seeds")
    summaries = payload.get("summary", payload.get("summaries"))
    if not isinstance(summaries, list):
        raise ValueError("summary must be a list of worker summaries")
    by_key = {}
    for row in summaries:
        key = (int(row["seed"]), row["method"])
        if key in by_key:
            raise ValueError("Duplicate worker summary: %r" % (key,))
        by_key[key] = row
    expected = {(seed, method) for seed in seeds for method in methods}
    if set(by_key) != expected:
        raise ValueError("Summaries must cover the declared seed/arm grid, including failures")
    trajectory = payload["trajectory"]
    if not isinstance(trajectory, list):
        raise ValueError("trajectory must be a list of actual measured checkpoints")
    grouped = {key: [] for key in expected}
    histories = {key: [] for key in expected}
    for row in trajectory:
        key = (int(row["seed"]), row["method"])
        if key not in grouped:
            raise ValueError("An undeclared seed/arm appears in trajectory")
        grouped[key].append(row)
    history = _history_records(payload.get("history", payload.get("histories", [])))
    for row in history:
        key = (int(row["seed"]), row["method"])
        if key not in histories:
            raise ValueError("An undeclared seed/arm appears in native history")
        histories[key].append(row)
    for key in sorted(expected):
        for column in ("iteration", "wall_seconds"):
            require_monotone(grouped[key], column, repr(key))
        require_monotone(histories[key], "iteration", repr(key)+" native history")
    identities = {row.get("input_problem_sha256") for row in summaries
                  if row.get("input_problem_sha256")}
    if len(identities) > 1:
        raise ValueError("Paired arms do not share the same mathematical input")
    return dict(config=cfg, methods=methods, seeds=seeds, summaries=summaries,
                by_key=by_key, trajectory=trajectory, grouped=grouped,
                histories=histories, history=history, reference_seed=representative)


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


def plot_experiment3(payload, output_dir=None, display=True, reference_seed=None):
    """Draw experiment 3 from records, without consulting the original run.

    Parameters
    ----------
    payload : dict
        Required keys are config, summary, trajectory and history. Summary
        includes every declared seed/arm, including failed runs. Accuracy is
        shown for the predeclared representative seed; runtime and row
        schedules use all seeds.
        The analytic (time,error)=(0,1) anchor assumes the documented zero
        initial guess and verifies a nonzero transformed RHS from checkpoints.
    output_dir : path-like or None
        Optional export directory. None performs no filesystem I/O. When
        supplied, export PDF/SVG, 600 dpi PNG, 200 dpi display preview, exact
        source-data JSON and a caption for each figure.
    display : bool
        If True, call Matplotlib's show(); the active notebook backend is
        preserved. If False, return open figures for the caller to display or
        close. No solver or Torch import is performed in either mode.
    reference_seed : int or None
        Predeclared seed for the accuracy panel. None uses config.seeds[0],
        retaining seed 0 for the original [0, 1, 2] experiment. Explicitly pass
        3 for the validation run [3, 4, 5, 6]. This does not select a seed by
        its observed convergence or runtime.

    Returns
    -------
    dict
        figures maps comparison and rows to Figure objects (rows can be None
        if no adaptive arm is declared). paths maps these names to exports;
        source_data and captions contain the same in-memory provenance used
        for optional exports. The input payload is never modified.
    """
    data = _prepare_payload(payload, reference_seed)
    figures = {"comparison": draw_main(data), "rows": draw_rows(data)}
    paths, sources, captions = {}, {}, {}
    output = None if output_dir is None else Path(output_dir)
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
    names = {"comparison": "adaptive_sketch_comparison", "rows": "adaptive_sketch_rows"}
    for key, fig in figures.items():
        if fig is None:
            continue
        meta = fig._study_meta
        sources[key] = copy.deepcopy(dict(
            schema_version=1,
            config=data["config"], summaries=data["summaries"],
            all_measured_trajectory=data["trajectory"], all_native_history=data["history"],
            measured_trajectory_count=len(data["trajectory"]),
            native_history_count=len(data["history"]),
            metric=METRIC, metric_definition=METRIC_DEFINITION,
            measured_times_shifted=False, smoothing=False,
            synthetic_measured_points=False, sparse_markers_only=True,
            source_values_unmodified=True,
            axis_limits=[dict(x=list(ax.get_xlim()), y=list(ax.get_ylim()),
                              xscale=ax.get_xscale(), yscale=ax.get_yscale()) for ax in fig.axes],
            provenance={name: payload[name] for name in
                        ("aggregate", "manifest", "SOURCE_SHA256", "integrity_audit", "equal_rows_kernel")
                        if name in payload},
            **meta))
        captions[key] = caption(data, meta["kind"])
        if output is not None:
            stem = output/names[key]
            paths[key] = {}
            fig.canvas.draw()
            with mpl.rc_context({"pdf.fonttype":42, "ps.fonttype":42, "svg.fonttype":"none"}):
                for suffix, options in (("pdf", {}), ("svg", {}), ("png", {"dpi":600}),
                                        ("preview.png", {"dpi":200})):
                    path = Path(str(stem)+"."+suffix)
                    fig.savefig(path, facecolor="white", **options)
                    paths[key][suffix] = str(path)
            path = Path(str(stem)+".source_data.json")
            write_json(path, sources[key])
            paths[key]["source_data"] = str(path)
            path = Path(str(stem)+".caption.txt")
            path.write_text(captions[key], encoding="utf-8")
            paths[key]["caption"] = str(path)
    if display:
        plt.show()
    return dict(figures=figures, paths=paths, source_data=sources, captions=captions)


__all__ = ["plot_experiment3"]
