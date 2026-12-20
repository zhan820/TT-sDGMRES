"""Publication figures from saved, unmodified solver checkpoints.

The main figure asks whether restarting plus exact operator-power reuse changes
accuracy versus work. Every saved seed is drawn separately, without smoothing,
resampling, synthetic origin points or interpolated time-to-target estimates.
The supplementary ablation separates the two components and retains failures.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

SKILL = Path(__file__).resolve().parents[2]
METHODS = ("plain", "reuse_only", "restart_only", "restart_reuse")
LABELS = {"plain": "Baseline", "reuse_only": "Reuse only",
          "restart_only": "Restart only", "restart_reuse": "Restart + reuse"}
COLORS = {"plain": "#333333", "reuse_only": "#2667A0",
          "restart_only": "#8A733F", "restart_reuse": "#B33C3C"}
MARKERS = {"plain": "o", "reuse_only": "s", "restart_only": "D", "restart_reuse": "^"}
DASHES = ("-", (0, (5, 2.2)), (0, (5, 1.8, 1.1, 1.8)), ":")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load_runs(runroot):
    runroot = Path(runroot)
    config = read_json(runroot/"config.json")
    planned = [(method, seed) for seed in config["seeds"] for method in config["methods"]]
    records = []
    for method, seed in planned:
        result_path = runroot/f"{method}_seed{seed}"/"result.json"
        if result_path.exists():
            item = read_json(result_path)
            records.append(dict(method=method, seed=seed, source=str(result_path.relative_to(runroot)),
                                sha256=hashlib.sha256(result_path.read_bytes()).hexdigest(), **item))
        else:
            records.append(dict(method=method, seed=seed, source=None, sha256=None,
                                summary=dict(status="missing_result", actual_accuracy_target_met=False), history=[]))
    return config, records


def numeric(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def checkpoints(record):
    rows = []
    for row in record["history"]:
        eta, seconds, step = (row.get("backward_error"), row.get("algorithm_seconds"), row.get("iteration"))
        if numeric(eta) and numeric(seconds) and numeric(step):
            if eta <= 0:
                raise ValueError("A log plot requires strictly positive measured errors; no clipping is applied")
            if seconds < 0 or step < 0:
                raise ValueError("Negative elapsed time or iteration")
            rows.append(row)
    if rows:
        if rows[0]["iteration"] != 0 or rows[0]["algorithm_seconds"] != 0:
            raise ValueError("The solver must supply a genuine iteration-zero, time-zero observation")
        if any(b["iteration"] <= a["iteration"] or b["algorithm_seconds"] < a["algorithm_seconds"]
               for a, b in zip(rows, rows[1:])):
            raise ValueError("Measured checkpoint times and steps must be monotone")
    return rows


def export_source_data(runroot, config, records):
    fields = ("method", "seed", "iteration", "algorithm_seconds", "backward_error",
              "transformed_relative_residual", "basis_condition", "completed_restarts",
              "cycle", "cycle_iteration", "basis_rank", "rank", "events", "source")
    counts = {}
    with (runroot/"figures/source_data.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            rows = checkpoints(record)
            counts[f"{record['method']}_seed{record['seed']}"] = dict(
                raw_history_rows=len(record["history"]), plotted_diagnostic_rows=len(rows),
                rule="All rows with measured finite positive eta and finite time/step; unmeasured per-step eta remains in original history")
            for row in rows:
                out = {key: row.get(key) for key in fields}
                out.update(method=record["method"], seed=record["seed"], source=record["source"])
                out["events"] = json.dumps(out["events"], ensure_ascii=False)
                writer.writerow(out)
    table = []
    for record in records:
        summary = record["summary"]
        final = summary.get("final_metrics") or {}
        table.append(dict(method=record["method"], seed=record["seed"], status=summary.get("status"),
                          target_met=bool(summary.get("actual_accuracy_target_met", False)),
                          iterations=summary.get("iterations"), returned_iteration=summary.get("returned_iteration"),
                          algorithm_seconds=summary.get("algorithm_seconds"),
                          worker_wall_seconds=summary.get("worker_wall_seconds"),
                          backward_error=final.get("backward_error"),
                          transformed_relative_residual=final.get("transformed_relative_residual"),
                          completed_restarts=summary.get("completed_restarts"),
                          cache_used=summary.get("operator_reuse_enabled"),
                          power_setup_seconds=summary.get("power_setup_seconds"),
                          power_cache_probe_seconds=summary.get("power_cache_probe_seconds"),
                          acceptance_seconds=summary.get("acceptance_seconds"),
                          peak_basis_rank=summary.get("peak_basis_rank"),
                          generalized_nullspace_component=final.get("generalized_nullspace_component")))
    with (runroot/"figures/run_table.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]) if table else ["method"])
        writer.writeheader()
        writer.writerows(table)
    return counts, table


def figure_contract(config):
    return dict(
        question="Does condition-triggered restarting plus exact operator-power reuse improve accuracy versus work on this fixed Jordan--Neumann problem?",
        claim="The saved paired runs determine the direction and size of the effect; no faster-method claim is assumed.",
        archetype="quantitative grid", backend="Python/matplotlib",
        panel_roles=dict(a="Accuracy versus cumulative Krylov steps; effect on convergence",
                         b="Accuracy versus timed algorithm work; net computational effect"),
        secondary_figure="Four-arm component ablation; every seed, failed runs marked explicitly",
        export=dict(width_mm=183, height_mm=100, editable_pdf_svg=True, minimum_glyph_pt=5, png_dpi=600),
        uncertainty="Individual trajectories and paired outcomes for all prespecified sketch seeds; no aggregate uncertainty or significance test",
        target=config["target"], extrapolation=False, synthetic_data=False)


def _setup_plotting():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 10,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9.3,
        "axes.spines.right": True, "axes.spines.top": True, "axes.linewidth": .7,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 3.2, "ytick.major.size": 3.2,
        "xtick.major.width": .65, "ytick.major.width": .65,
        "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
        "lines.linewidth": 1.05, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "mathtext.fontset": "stix", "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white"})
    if str(SKILL) not in sys.path:
        sys.path.insert(0, str(SKILL))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    return plt, Line2D, require_matplotlib_panel_alignment


def _save(fig, path, require_matplotlib_panel_alignment):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=str(path.with_suffix(".alignment.json")),
              overlay_svg=str(path.with_suffix(".alignment.svg")), tolerance_pt=1.5,
              gutter_tolerance_pt=1.5, strict=True)
    for extension in ("pdf", "svg"):
        fig.savefig(path.with_suffix("."+extension))
    fig.savefig(path.with_suffix(".png"), dpi=600)


def draw_main(config, records, runroot):
    plt, Line2D, alignment = _setup_plotting()
    selected = [record for record in records if record["method"] in ("plain", "restart_reuse")]
    available = [(record, checkpoints(record)) for record in selected]
    available = [(record, rows) for record, rows in available if rows]
    if not available:
        raise ValueError("No measured checkpoints for the primary comparison")
    from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter
    fig, axes = plt.subplots(1, 2, figsize=(183/25.4, 100/25.4), sharey=True)
    fig.subplots_adjust(left=.108, right=.978, bottom=.25, top=.77, wspace=.16)
    positive_times = [row["algorithm_seconds"] for _, rows in available for row in rows if row["algorithm_seconds"] > 0]
    linthresh = .1
    seeds = sorted(config["seeds"])
    seed_style = {seed: DASHES[i % len(DASHES)] for i, seed in enumerate(seeds)}
    minimum = min(row["backward_error"] for _, rows in available for row in rows)
    maximum = max(row["backward_error"] for _, rows in available for row in rows)
    for record, rows in available:
        method, seed = record["method"], record["seed"]
        eta = [row["backward_error"] for row in rows]
        for ax, key in zip(axes, ("iteration", "algorithm_seconds")):
            x = [row[key] for row in rows]
            stride = max(1, math.ceil(len(rows)/7))
            marks = list(range(1+seeds.index(seed)%stride, len(rows)-1, stride))
            ax.plot(x, eta, color=COLORS[method], linestyle=seed_style[seed], linewidth=1.05,
                    marker=MARKERS[method], markersize=3.4, markerfacecolor="white",
                    markeredgewidth=.75, markevery=marks, zorder=3)
            if record["summary"].get("actual_accuracy_target_met", False):
                ax.plot(x[-1], eta[-1], marker=MARKERS[method], color=COLORS[method],
                        markerfacecolor=COLORS[method], markersize=4.0,
                        markeredgewidth=.75, linestyle="none", zorder=5)
            else:
                ax.plot(x[-1], eta[-1], marker="x", color=COLORS[method], markersize=4, markeredgewidth=.9)
    for ax in axes:
        ax.set_yscale("log")
        ax.axhline(config["target"], color="#9B9B9B", linestyle=(0, (3, 3)), linewidth=.7, zorder=0)
        ax.set_ylim(min(minimum/3.6, config["target"]/3.6), max(1.8, maximum*1.8))
        ax.set_yticks([10.**exponent for exponent in (0, -2, -4, -6, -8)])
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5)))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(direction="in", length=3.2, width=.65, top=True, right=True)
        ax.grid(False, which="both")
    axes[0].set_xlim(left=0)
    axes[0].xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, min_n_ticks=4))
    axes[0].set_xlabel(r"Cumulative Krylov iteration $k$", labelpad=6)
    axes[0].set_ylabel(r"Transformed backward error $\eta_D$", labelpad=7)
    axes[1].set_xscale("symlog", linthresh=linthresh, linscale=.8)
    axes[1].set_xlim(left=0)
    # Separate the true origin label from the first logarithmic decade.
    largest_time = max(positive_times) if positive_times else 1.
    transform = axes[1].xaxis.get_transform()
    axes[1].set_xlim(0, float(transform.inverted().transform(float(transform.transform(largest_time))*1.06)))
    first_decade = math.ceil(math.log10(linthresh))
    last_decade = math.floor(math.log10(largest_time))
    time_ticks = [0.]+[10.**power for power in range(first_decade, last_decade+1)]
    if largest_time >= 5*10.**last_decade:
        time_ticks.append(5*10.**last_decade)
    axes[1].set_xticks(time_ticks, [format(value, "g") for value in time_ticks])
    axes[1].set_xlabel("Elapsed time (s)", labelpad=6)
    for ax, letter in zip(axes, ("a", "b")):
        ax.annotate("(%s)" % letter, xy=(0, 1), xycoords="axes fraction",
                    xytext=(0, 7), textcoords="offset points", ha="left", va="bottom",
                    fontweight="bold", fontsize=10)
    method_handles = [Line2D([], [], color=COLORS[m], linewidth=1.1,
        marker=MARKERS[m], markersize=3.8, markerfacecolor="white", markeredgewidth=.8,
        label=LABELS[m]) for m in ("plain", "restart_reuse")]
    seed_handles = [Line2D([], [], color="#555555", linestyle=seed_style[seed], linewidth=1.1,
                          label=f"Seed {seed}") for seed in seeds]
    fig.legend(handles=method_handles, loc="upper center", bbox_to_anchor=(.55, .974),
               ncol=2, frameon=False, handlelength=2.5, columnspacing=2., handletextpad=.65, borderaxespad=0)
    fig.legend(handles=seed_handles, loc="upper center", bbox_to_anchor=(.55, .902),
               ncol=len(seeds), frameon=False, handlelength=3.3, columnspacing=2., handletextpad=.8, borderaxespad=0)
    fig.text(.55, .096, r"Dashed horizontal line: $10^{-8}$ target.  Filled endpoint: target met.",
             ha="center", va="bottom", fontsize=8.3, color="#555555")
    fig.text(.55, .045, "Time axis: linear on [0, 0.1] s, logarithmic thereafter.",
             ha="center", va="bottom", fontsize=8.3, color="#555555")
    _save(fig, runroot/"figures/restart_reuse_convergence", alignment)
    plt.close(fig)
    return dict(time_axis="symlog", linear_threshold_seconds=linthresh, plotted_methods=["plain", "restart_reuse"],
                plotted_seeds=seeds, trajectories=len(available))


def draw_ablation(config, records, runroot):
    plt, Line2D, alignment = _setup_plotting()
    fig, ax = plt.subplots(figsize=(183/25.4, 78/25.4))
    fig.subplots_adjust(left=.108, right=.978, bottom=.25, top=.86)
    present = [method for method in METHODS if method in config["methods"]]
    positions = {method: i for i, method in enumerate(present)}
    offsets = {seed: (i-(len(config["seeds"])-1)/2)*.075 for i, seed in enumerate(sorted(config["seeds"]))}
    for seed in sorted(config["seeds"]):
        successful = []
        for record in records:
            if record["seed"] != seed:
                continue
            s, method = record["summary"], record["method"]
            seconds = s.get("algorithm_seconds")
            if not numeric(seconds):
                continue
            x = positions[method]+offsets[seed]
            success = bool(s.get("actual_accuracy_target_met", False))
            if success:
                successful.append((positions[method], x, seconds))
            ax.scatter([x], [seconds], color=COLORS[method], marker=MARKERS[method] if success else "x",
                       s=28, linewidths=.9, zorder=3)
        if len(successful) > 1:
            successful.sort()
            ax.plot([item[1] for item in successful], [item[2] for item in successful],
                    color="#BFC3C8", linewidth=.65, zorder=1)
    ax.set_xticks(range(len(present)), [LABELS[method] for method in present])
    ax.set_xlim(-.45, len(present)-.55)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Elapsed time (s)", labelpad=7)
    ax.tick_params(direction="in", length=3.2, width=.65, top=True, right=True)
    ax.grid(False, which="both")
    failures = any(not r["summary"].get("actual_accuracy_target_met", False) for r in records)
    note = "Connected points share the same seed. Filled symbols: target attained."
    if failures:
        note += " Cross: target not attained."
    fig.text(.55, .085, note, ha="center", va="bottom", fontsize=8.3, color="#555555")
    _save(fig, runroot/"figures/restart_reuse_ablation", alignment)
    plt.close(fig)


def qa(runroot):
    reports = {}
    for stem in ("restart_reuse_convergence", "restart_reuse_ablation"):
        pdf = runroot/"figures"/(stem+".pdf")
        text = subprocess.run([sys.executable, str(SKILL/"scripts/audit_pdf_text.py"), str(pdf), "--min-pt", "5", "--json"], capture_output=True, text=True, encoding="utf-8")
        (pdf.with_suffix(".text-audit.json")).write_text(text.stdout, encoding="utf-8")
        collision = subprocess.run([sys.executable, str(SKILL/"scripts/audit_figure_collisions.py"), str(pdf),
                    "--json-out", str(pdf.with_suffix(".collision-audit.json")),
                    "--overlay-pdf", str(pdf.with_suffix(".collision-audit.pdf"))], capture_output=True, text=True, encoding="utf-8")
        reports[stem] = dict(text_exit=text.returncode, collision_exit=collision.returncode,
                             collision_console=collision.stdout+collision.stderr)
        if text.returncode != 0 or collision.returncode not in (0,):
            write_json(runroot/"figures/qa_reports.json", reports)
            raise RuntimeError(f"Figure QA failed for {stem}; inspect the saved audits")
    preflight = subprocess.run([sys.executable, str(SKILL/"scripts/validate_figure.py"), str(Path(__file__).resolve()), "--json"], capture_output=True, text=True, encoding="utf-8")
    (runroot/"figures/source_preflight.json").write_text(preflight.stdout, encoding="utf-8")
    reports["source_preflight_exit"] = preflight.returncode
    source_report = json.loads(preflight.stdout)
    failures = [finding for finding in source_report.get("findings", []) if finding["level"] == "FAIL"]
    # The requested mathematical-paper style deliberately uses Times/STIX.
    # Preserve the raw Nature-oriented validator result; its sans-serif-only
    # preference is overridden by the user's explicit earlier-figure match.
    allowed_serif_override = bool(failures) and all(f["check_id"] == "FONT-FAMILY" for f in failures)
    if allowed_serif_override:
        reports["style_contract_override"] = dict(
            check_id="FONT-FAMILY", raw_level="FAIL", disposition="user_requested_serif_style",
            reason="Match preceding mathematical-paper figures: Times New Roman/DejaVu Serif with STIX mathematics; the generic source validator only accepts sans-serif families.",
            rendered_pdf_font_size_and_collision_audits_passed=True)
    write_json(runroot/"figures/qa_reports.json", reports)
    if preflight.returncode != 0 and not allowed_serif_override:
        raise RuntimeError("Figure source preflight reported a blocking issue")
    return reports


def main(runroot, run_qa=True):
    runroot = Path(runroot).resolve()
    (runroot/"figures").mkdir(exist_ok=True)
    config, records = load_runs(runroot)
    write_json(runroot/"figures/figure_contract.json", figure_contract(config))
    counts, table = export_source_data(runroot, config, records)
    geometry = draw_main(config, records, runroot)
    draw_ablation(config, records, runroot)
    p = config["problem"]
    caption = (
        f"Jordan--Neumann problem, n={p['n']}, d={p['d']}, N={p['n']**p['d']:,}, Drazin index a={p['jordan_index']}. "
        f"The main figure compares the baseline ell=1 method with condition-triggered restarting plus exact operator-power reuse. "
        f"All {len(config['seeds'])} prespecified seeds are drawn as individual trajectories; line style identifies the seed, and color and marker shape identify the method. "
        "Panel a shows measured transformed backward error versus cumulative Krylov steps; panel b shows the same observations versus algorithm time. "
        f"The dashed horizontal line is the common actual-error target {config['target']:.0e}. "
        "The time axis uses a linear neighbourhood of zero and logarithmic scaling thereafter; every origin is the solver's measured initial observation. "
        "The error is eta_D=||A^a(b-Ax)||_2/(||A||_2^(a+1)||x||_2+||A^a b||_2), following the established experimental scaling. "
        "It is not a Drazin forward-error estimate. All arms use identical ordinary TT-round tolerances, rank caps, sketches and global acceptance checkpoints, and no whitening or extra direction selection. "
        "Cache preparation/probes, auxiliary monitoring, restart work, acceptance checks and required solution assembly are charged to algorithm time; observer-only diagnostics are excluded. "
        "No averaging, smoothing, synthetic data or interpolated crossing times is used. Sparse hollow markers are visual identifiers only; every checkpoint remains in the plotted line. Filled endpoints denote actual-target attainment. "
        "The ablation displays each run's total algorithm time: filled method-specific symbols denote actual-target attainment and crosses denote the end of an unsuccessful run; unsuccessful times are not time-to-target values. "
        "Connected symbols share the same seed. Raw histories, all failures and both actual-error diagnostics are retained in the source data and run table. "
        "Typography, boxed axes, inward ticks, marker conventions and black/blue/red/ochre palette follow the preceding mathematical-paper figures."
    )
    if config.get("stage") == "heldout_j2" and p["n"] == 8 and p["d"] == 4:
        caption += (" The favourable paired result is limited to this 8^4 test: separate 12^6 scale checks "
                    "with rank caps 64 and 128 did not attain the target and are reported separately. "
                    "The ablation does not support a claim that restarting alone is faster.")
    (runroot/"figures/caption.txt").write_text(caption+"\n", encoding="utf-8")
    manifest = dict(config=config, observations=counts, primary=geometry,
                    sources=[{k: record.get(k) for k in ("method", "seed", "source", "sha256")} for record in records],
                    missing_results=[dict(method=r["method"], seed=r["seed"]) for r in records if r["source"] is None],
                    policy="All planned seeds retained; unmeasured eta rows omitted only from eta curves, not original histories",
                    run_table_rows=len(table),
                    style=dict(font="Times New Roman/DejaVu Serif", math_font="STIX",
                        boxed_axes=True, inward_ticks=True, grid=False, colors=COLORS, markers=MARKERS,
                        adaptation="style-only inheritance from preceding experiment figures"))
    if run_qa and (SKILL / "scripts/validate_figure.py").is_file():
        manifest["qa"] = qa(runroot)
    manifest["exports"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in (runroot/"figures").glob("*") if path.suffix in (".png", ".pdf", ".svg", ".csv")}
    write_json(runroot/"figures/figure_manifest.json", manifest)
    return manifest


def build_notebook_cells(runroot):
    """Return portable saved Markdown cells; never execute or alter a notebook."""
    runroot = Path(runroot).resolve()
    config, records = load_runs(runroot)
    p = config["problem"]
    header = (f"### 重启与算子幂复用对照：Jordan–Neumann，{p['n']}^{p['d']}，a={p['jordan_index']}\n\n"
              "所有方案均为 ℓ=1，采用相同普通 TT 截断；不使用白化或额外方向筛选。"
              "图中展示全部预定随机种子，实际误差目标为 10⁻⁸。\n\n"
              "| 方法 | 种子 | 步数 | 算法时间/s | 实际 η_D | 达标 | 重启数 |\n"
              "|---|---:|---:|---:|---:|---|---:|\n")
    def fmt(value, spec):
        return format(value, spec) if numeric(value) else "—"
    for record in records:
        summary = record["summary"]
        final = summary.get("final_metrics") or {}
        header += (f"| {LABELS[record['method']]} | {record['seed']} | {summary.get('iterations', '—')} | "
                   f"{fmt(summary.get('algorithm_seconds'), '.3f')} | {fmt(final.get('backward_error'), '.2e')} | "
                   f"{'是' if summary.get('actual_accuracy_target_met') else '否'} | {summary.get('completed_restarts', '—')} |\n")
    metadata = dict(tags=["saved-restart-reuse-summary"], config=config,
                    source_data_csv=(runroot/"figures/source_data.csv").read_text(encoding="utf-8-sig"),
                    run_table_csv=(runroot/"figures/run_table.csv").read_text(encoding="utf-8-sig"),
                    caption=(runroot/"figures/caption.txt").read_text(encoding="utf-8"),
                    figure_manifest=read_json(runroot/"figures/figure_manifest.json"))
    cells = [dict(cell_type="markdown", metadata=metadata, source=header)]
    for stem, tag in (("restart_reuse_convergence", "saved-restart-reuse-figure"),
                      ("restart_reuse_ablation", "saved-restart-reuse-ablation")):
        png = (runroot/"figures"/(stem+".png")).read_bytes()
        name = stem+".png"
        cells.append(dict(cell_type="markdown", metadata=dict(tags=[tag, "experiment-gallery-figure"],
                    png_sha256=hashlib.sha256(png).hexdigest()), source=f"![{stem}](attachment:{name})",
                    attachments={name: {"image/png": base64.b64encode(png).decode("ascii")}}))
    return cells


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runroot")
    parser.add_argument("--skip-qa", action="store_true")
    args = parser.parse_args()
    print(json.dumps(main(args.runroot, run_qa=not args.skip_qa), ensure_ascii=False, indent=2))
