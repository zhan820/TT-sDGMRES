"""Source-preserving compact figures for the existing Neumann observations.

Figure contract: describe measured residual reduction and observed computational
cost, including unsuccessful returned solutions. These single-run diagnostics
do not establish an equal-accuracy speedup or reproduce the paper's Figure 5.
The primary time view shows independent candidate costs without joining them;
the auxiliary native-clock view joins only contiguous Krylov observations.
Krylov steps and solver sweeps have separate iteration panels. All recorded
observations remain in source_data.csv, including unavailable ordinates.
Python/matplotlib only; 180 mm width, editable PDF/SVG, 600 dpi PNG.
No smoothing, interpolation, sorting, envelope, synthetic points or imputation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, MaxNLocator, NullLocator
import numpy as np

SKILL_SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment

METRIC = "transformed_relative_residual"
REFERENCE = 1e-8
STYLES = {
    "ours": ("#C65D19", "-", "^", "TT-sDGMRES (ℓ=1)"),
    "paper_sgmres": ("#2879A6", "--", "s", "TT-sGMRES (G)"),
    "tt_dgmres": ("#545454", "-.", "v", "TT-DGMRES"),
    "amen": ("#258775", "-", "o", "AMEn (G)"),
    "mals": ("#A55D91", ":", "D", "MALS (G)"),
}
KRYLOV = {"ours", "paper_sgmres", "tt_dgmres"}
METRICS = (METRIC, "relative_solution_error", "relative_nullspace_component")
RC = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": .65, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False,
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600,
    "mathtext.fontset": "dejavusans",
}


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(value):
    return value is not None and math.isfinite(float(value))


def candidate_cost(row):
    value = row.get("algorithm_seconds")
    if not finite(value):
        return None
    value = float(value)
    if row.get("reconstruction_charged_to_algorithm") is False:
        recovery = row.get("reconstruction_seconds")
        if not finite(recovery) or recovery < 0:
            raise ValueError("Missing or invalid uncharged recovery cost")
        value += float(recovery)
    return value


def load_data(directory):
    raw_path = directory / "results.json"
    records = json.loads(raw_path.read_text(encoding="utf-8"))
    settings = json.loads((directory / "settings.json").read_text(encoding="utf-8"))
    inputs = {"results.json": digest(raw_path), "settings.json": digest(directory / "settings.json")}
    overlay, overlay_checks = {}, {"available": False}
    sidecar_path = directory / "streaming_terminal_diagnostics.json"
    if sidecar_path.exists():
        data = json.loads(sidecar_path.read_text(encoding="utf-8"))
        checks = {
            "source_results": data.get("source_results_sha256") == inputs["results.json"],
            "source_settings": data.get("source_settings_sha256") == inputs["settings.json"],
            "problem_parameters": data.get("problem_parameters") == settings.get("problem_parameters"),
            "no_solver_rerun": data.get("numerical_solver_rerun") is False,
        }
        if not all(checks.values()):
            raise ValueError("Terminal diagnostics provenance mismatch")
        inputs[sidecar_path.name] = digest(sidecar_path)
        overlay_checks = {"available": True, "global_checks": checks, "solution_checks": {}}
        for method, item in data["methods"].items():
            solution = directory / (method + "_solution.pt")
            value = digest(solution)
            matches = value == item.get("solution_file_sha256")
            overlay_checks["solution_checks"][method] = matches
            if not matches:
                raise ValueError("Terminal solution hash mismatch: " + method)
            inputs[solution.name] = value
            overlay[method] = item
    series = {}
    for rec in records:
        method = rec["method"]
        terminal = dict(rec["terminal"])
        metric_sources = {}
        for metric in METRICS:
            metric_sources[metric] = "raw_results"
            if not finite(terminal.get(metric)) and finite(overlay.get(method, {}).get(metric)):
                terminal[metric] = overlay[method][metric]
                metric_sources[metric] = "streaming_terminal_diagnostics"
        series[method] = {
            "history": rec["history"], "terminal": terminal,
            "status": rec["summary"]["status"], "metric_sources": metric_sources,
            "original_label": rec.get("label"), "summary": rec["summary"],
        }
    return series, settings, inputs, overlay_checks


def is_initial(row):
    return row.get("stage") == "initial" or row.get("iteration") == 0


def ordinate(row):
    value = row.get(METRIC)
    if not finite(value):
        return float("nan")
    if value <= 0:
        raise ValueError("Logarithmic residual display requires a positive measured value")
    return float(value)


def abscissa(row, mode, terminal=False):
    if mode == "candidate":
        value = row.get("algorithm_seconds") if terminal else candidate_cost(row)
    elif mode == "algorithm":
        value = row.get("algorithm_seconds")
    else:
        value = row.get("iteration")
    if not finite(value):
        return float("nan")
    if value < 0 or (mode in {"algorithm", "candidate"} and value == 0):
        raise ValueError("Nonpositive time or negative iteration")
    return float(value)


def plot_series(ax, method, data, mode):
    color, style, marker, label = STYLES[method]
    history = data["history"]
    xs = np.asarray([abscissa(row, mode) for row in history])
    ys = np.asarray([ordinate(row) for row in history])
    initial = np.asarray([is_initial(row) for row in history], dtype=bool)
    observed = np.isfinite(xs) & np.isfinite(ys)
    if mode != "candidate" and np.any(np.diff(xs[np.isfinite(xs)]) < 0):
        raise ValueError("Nonmonotone native clock or step count")
    # A missing row breaks the line. Initialization remains a separate point.
    connected = mode == "iteration" or (mode == "algorithm" and method in KRYLOV)
    if connected:
        line_y = ys.copy()
        line_y[initial] = np.nan
        ax.plot(xs, line_y, color=color, linestyle=style, linewidth=1.1, zorder=3)
        valid_indices = np.flatnonzero(observed & ~initial)
        # All real observations remain in the line; only repeated marker glyphs
        # are sparse, avoiding a visual band of overlapping symbols.
        marker_indices = valid_indices[::max(1, len(valid_indices) // 10)]
        if len(valid_indices):
            marker_indices = np.unique(np.r_[marker_indices, valid_indices[-1]])
    else:
        marker_indices = np.flatnonzero(observed & ~initial)
    ax.scatter(xs[marker_indices], ys[marker_indices], color=color, marker=marker,
               s=11, linewidths=.45, zorder=4)
    init_ids = np.flatnonzero(observed & initial)
    ax.scatter(xs[init_ids], ys[init_ids], facecolors="none", edgecolors=color,
               marker=marker, s=22, linewidths=.9, zorder=5)
    tx = abscissa(data["terminal"], mode, terminal=True)
    ty = ordinate(data["terminal"])
    if finite(tx) and finite(ty):
        if data["status"] in {"iteration_limit", "time_limit"}:
            ax.plot(tx, ty, marker="x", markersize=6.2, markeredgewidth=1.35,
                    linestyle="none", color=color, zorder=8)
        else:
            ax.plot(tx, ty, marker=marker, markersize=6.0,
                    markerfacecolor="none", markeredgecolor=color,
                    markeredgewidth=1.0, linestyle="none", zorder=8)
    return Line2D([], [], color=color, linestyle=style if connected else "none",
                  marker=marker, markersize=3.5, linewidth=1.1, label=label)


def configure_axis(ax, mode, ylabel=True):
    ax.set_yscale("log")
    ax.set_ylim(1e-13, 10)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.axhline(REFERENCE, color="#989898", linewidth=.7, linestyle=(0, (3, 3)), zorder=1)
    ax.grid(axis="y", which="major", color="#E7E7E7", linewidth=.5, zorder=0)
    ax.tick_params(axis="both", length=3, width=.65, pad=3)
    if mode in {"algorithm", "candidate"}:
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Candidate-available time (s)" if mode == "candidate" else "Algorithm time (s)")
        ax.margins(x=.07)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    if ylabel:
        ax.set_ylabel(r"$\rho_A(x)=\|Ab-A^2x\|_2/\|Ab\|_2$")


def save(fig, stem, outputs):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=str(stem) + ".alignment.json",
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, require_panel_labels=len(fig.axes) > 1,
        strict=True)
    fig.savefig(str(stem) + ".pdf")
    fig.savefig(str(stem) + ".svg")
    fig.savefig(str(stem) + ".png", dpi=600)
    # A separate lightweight preview is derived by the same plotting backend.
    fig.savefig(str(stem) + ".preview.png", dpi=300)
    plt.close(fig)
    outputs.append(stem)


def time_figure(series, out, n, d, mode, outputs):
    fig, ax = plt.subplots(figsize=(7.086614, 4.409449))
    fig.subplots_adjust(left=.115, right=.975, bottom=.145, top=.835)
    handles = [plot_series(ax, method, series[method], mode) for method in STYLES]
    configure_axis(ax, mode)
    fig.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(.55, .995),
               columnspacing=1.9, handlelength=2.2, handletextpad=.6,
               labelspacing=.65, borderaxespad=0)
    ax.set_title(rf"$N={n}^{{{d}}}$", loc="right", pad=5)
    save(fig, out / ("neumann_residual_" + mode + "_time"), outputs)


def iteration_figure(series, out, n, d, outputs):
    fig, axes = plt.subplots(1, 2, figsize=(7.086614, 4.330709), sharey=True)
    fig.subplots_adjust(left=.115, right=.975, bottom=.145, top=.82, wspace=.19)
    handles = []
    for method in STYLES:
        axis = axes[0] if method in KRYLOV else axes[1]
        handles.append(plot_series(axis, method, series[method], "iteration"))
    for i, ax in enumerate(axes):
        configure_axis(ax, "iteration", ylabel=i == 0)
        ax.annotate("ab"[i], xy=(0, 1), xycoords="axes fraction", xytext=(-10, 8),
                    textcoords="offset points", fontsize=9, fontweight="bold", va="bottom")
    axes[0].set_xlabel("Native Arnoldi step")
    axes[1].set_xlabel("Completed solver sweep")
    axes[0].set_title("Krylov methods", loc="left", pad=8)
    axes[1].set_title("Alternating solvers", loc="left", pad=8)
    axes[0].set_xlim(0, max(series[m]["terminal"]["iteration"] for m in KRYLOV) + 3)
    axes[1].set_xlim(-.25, max(series[m]["terminal"]["iteration"] for m in {"amen", "mals"}) + .4)
    fig.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(.55, .995),
               columnspacing=1.9, handlelength=2.2, handletextpad=.6,
               labelspacing=.65, borderaxespad=0)
    save(fig, out / "neumann_residual_work_counts", outputs)


def terminal_figure(series, out, n, d, outputs):
    fig, ax = plt.subplots(figsize=(7.086614, 3.937008))
    fig.subplots_adjust(left=.115, right=.975, bottom=.16, top=.91)
    configure_axis(ax, "algorithm")
    ax.grid(False)
    terminal_residuals = [ordinate(item["terminal"]) for item in series.values()]
    positive_residuals = [value for value in terminal_residuals if finite(value) and value > 0] + [REFERENCE]
    # Returned-only plot has its own range; initialization is not evidence here.
    lower = 10.0 ** (math.floor(math.log10(min(positive_residuals))) - 1)
    upper = 10.0 ** math.ceil(math.log10(max(positive_residuals)) + .4)
    ax.set_ylim(lower, upper)
    ax.set_xlabel("Time to returned solution (s)")
    ax.set_title(rf"$N={n}^{{{d}}}$", loc="right", pad=5)
    # Fixed point offsets separate close terminals; no data are moved.
    offsets = {"ours": (8, -20), "paper_sgmres": (8, 13),
               "tt_dgmres": (-8, 14), "amen": (-8, -10), "mals": (8, 12)}
    max_time = max(v["terminal"]["algorithm_seconds"] for v in series.values())
    ax.set_xlim(.13, max_time * 2.8)
    for method, data in series.items():
        color, _, marker, label = STYLES[method]
        row = data["terminal"]
        time, residual = row["algorithm_seconds"], ordinate(row)
        limited = data["status"] in {"iteration_limit", "time_limit"}
        ax.plot(time, residual, marker="x" if limited else marker,
                markersize=6, markeredgewidth=1.25, markerfacecolor="none", color=color, linestyle="none")
        status = {"iteration_limit": "step limit", "time_limit": "time limit",
                  "converged_local_residual": "local criterion", "iterate_change_tolerance_met": "iterate criterion"}.get(data["status"], data["status"])
        dx, dy = offsets[method]
        ax.annotate(label + "\n" + status, xy=(time, residual), xytext=(dx, dy),
                    textcoords="offset points", fontsize=7.5, color=color,
                    ha="left" if dx > 0 else "right", va="center", linespacing=1.35)
    save(fig, out / "neumann_returned_solution_accuracy", outputs)


def write_tables(series, out):
    rows, coverage, terminals = [], [], []
    for method in STYLES:
        data = series[method]
        hist = data["history"]
        missing = [row["iteration"] for row in hist if not finite(row.get(METRIC))]
        times = [candidate_cost(row) for row in hist]
        coverage.append({"method": method, "saved_history_rows": len(hist),
            "available_residual_rows": len(hist) - len(missing), "missing_iterations": missing,
            "candidate_clock_backsteps": sum(b < a for a, b in zip(times, times[1:])),
            "initialization_rows": sum(is_initial(row) for row in hist),
            "terminal_metric_source": data["metric_sources"][METRIC]})
        for i, row in enumerate(hist):
            rows.append({"method": method, "kind": "initial" if is_initial(row) else "history",
                "history_index": i, "iteration": row.get("iteration"),
                "algorithm_seconds": row.get("algorithm_seconds"),
                "candidate_available_seconds": candidate_cost(row),
                **{key: row.get(key) for key in METRICS},
                "metric_source": "raw_results", "diagnostic_status": row.get("diagnostic_status"),
                "native_status": data["status"]})
        row = data["terminal"]
        end = {"method": method, "kind": "terminal", "history_index": None,
            "iteration": row.get("iteration"), "algorithm_seconds": row.get("algorithm_seconds"),
            "candidate_available_seconds": row.get("algorithm_seconds"),
            **{key: row.get(key) for key in METRICS},
            "metric_source": data["metric_sources"][METRIC],
            "diagnostic_status": row.get("diagnostic_status"), "native_status": data["status"]}
        rows.append(end)
        terminals.append(end)
    for name, data in [("source_data.csv", rows), ("terminal_summary.csv", terminals)]:
        with (out / name).open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    dump(out / "diagnostic_coverage.json", coverage)
    return coverage, terminals


def write_captions(out, n, d, coverage, terminals):
    missing = sum(c["saved_history_rows"] - c["available_residual_rows"] for c in coverage)
    status = "Diagnostic comparison with incomplete residual histories" if missing else "Single-run diagnostic comparison"
    common = (
        f"The Neumann test has N={n}^{d} unknowns. The ordinate is the transformed relative residual "
        "rho_A(x)=||Ab-A^2x||_2/||Ab||_2, not a backward error and not ||b-Ax||_2/||b||_2. "
        "The dashed horizontal line is a 10^-8 reference, not a common stopping test. Colored crosses "
        "mark returned solutions stopped at an iteration or time limit; larger unfilled method symbols "
        "mark returns under each alternating solver's own stopping criterion. Unfilled initialization "
        "points are displayed separately and are not connected to the first sweep. Initial guesses "
        "differ between methods, and their zero-mean condition need not hold initially. All available "
        "observations are retained. One run per method is shown; no uncertainty estimates are available. "
        "TT-sGMRES (G), AMEn (G), and MALS (G) solve Gx=f with G=A+qq^T and f=b-q(q^Tb), where "
        "q is the normalized constant null vector. These are Python adaptations, not an execution of "
        "the MATLAB paper experiment. The residual does not detect nullspace error; terminal solution "
        "errors and nullspace components are supplied in the accompanying table."
    )
    captions = f"# {status}\n\n"
    captions += "**Candidate-time figure.** " + common + " Each point uses the accumulated algorithm time plus the cost of recovering that candidate if recovery was not already charged. Earlier unused diagnostic recoveries and residual evaluations are excluded. These independent stopping-cost estimates can decrease between successive steps, so no lines connect them.\n\n"
    captions += "**Native-clock figure (auxiliary).** " + common + " The clock excludes intermediate diagnostic candidate recovery and residual evaluation; final recovery is included. This figure describes internal progress, not the time to obtain every plotted approximate solution. Lines join only contiguous measured Krylov observations. Sparse AMEn and MALS sweep observations are markers only.\n\n"
    captions += "**Work-count figure.** " + common + " Panel a uses native Arnoldi steps; panel b uses completed solver sweeps. These horizontal units are not interchangeable. Ordinary TT-DGMRES first provides a regular candidate at Arnoldi step 2 because the index-one construction has one warmup step. Lines join measured integer work boundaries, without implying observations within a step or sweep.\n\n"
    captions += "**Returned-solution figure.** Each method contributes its actual returned solution and elapsed algorithm time, which includes final recovery. The displayed stopping labels reproduce native status, not a shared convergence decision. " + common + "\n\n"
    if missing:
        captions += ("**Incomplete history.** At N=12^10, residual observations are unavailable at TT-sDGMRES steps 26–60 "
                     "and TT-DGMRES steps 38–50 because the original diagnostic workspace limit was reached. "
                     "No lines bridge these intervals. Their final residuals were evaluated independently by a "
                     "streaming contraction of the saved returned tensors, after matching results, settings and "
                     "solution hashes. Final-only checks cannot reconstruct the missing histories.\n\n")
    captions += "| Method | Return time (s) | Final transformed relative residual | Final relative solution error | Native status |\n|---|---:|---:|---:|---|\n"
    for row in terminals:
        captions += f"| {STYLES[row['method']][3]} | {row['algorithm_seconds']:.6g} | {row[METRIC]:.6e} | {row['relative_solution_error']:.6e} | {row['native_status']} |\n"
    (out / "captions_en.md").write_text(captions, encoding="utf-8")
    review = (
        f"# Neumann {n}^{d} 图形审查\n\n"
        "本次只重绘已有实测结果，不重跑求解器、不改原始数值。新图采用180 mm宽、8–9 pt正文、矢量PDF/SVG和600 dpi PNG。\n\n"
        "原图的问题有两层。排版上，大标题、五行长图例和底部技术段落占用了太多面积；数学上，原生算法时钟未包含当前解恢复成本，不宜直接作为所有候选解可获得的时间。AMEn/MALS只有少量整轮观测，初始化到首轮之间的长线容易造成连续测量的错觉。\n\n"
        "主时间图改成含当前恢复成本的真实散点；该成本不是单调累计时钟，因此不连线。原生算法时钟保留在辅助图。迭代图将Arnoldi步和整轮sweep分面；普通TT-DGMRES从第2步起有候选解，保留原计数。初始点保留为空心标记且不接首轮。所有有限历史数据都保留，仅减少部分曲线上的重复marker，不删除曲线顶点。\n\n"
        "纵轴是变换相对残差||Ab−A²x||₂/||Ab||₂，不是后向误差。10⁻⁸仅为参考线。终点×表示迭代上限或时间上限；另两种原生停止原因及最终残差列于返回解图和表格，不能把达到程序停止条件写成达到共同精度。\n\n"
        "三种G系统适配方法求解G=A+qqᵀ、f=b−q(qᵀb)，与DGMRES原算法路径不同。初始向量也不同，初始时未必满足零均值条件。该残差看不见零空间误差，需同时查阅最终解误差与零空间分量。这里只有一次运行，不应据此作随机方法的稳定速度排名。\n\n"
    )
    if missing:
        review += "12^10仍应标为诊断图：我方35个历史残差、普通TT-DGMRES的13个历史残差缺测。图中不补点，不跨缺测区间连线。两条曲线的最终值来自保存解的独立流式收缩诊断，已核对原始结果、设置和解文件SHA-256；该终点不能补全此前轨迹。\n\n"
    review += "这些图的版式可以作为论文制图模板，但当前数据不能被称为论文图5的原样复现，也不能在算法没有共同达到指定精度时据总运行时间宣称提速。\n"
    (out / "review_zh.md").write_text(review, encoding="utf-8")


def audit(outputs, out):
    qa = out / "figure_qa"
    qa.mkdir(exist_ok=True)
    jobs = [("source_preflight", [str(SKILL_SCRIPTS / "validate_figure.py"), __file__, "--json"])]
    for stem in outputs:
        jobs += [(stem.name + ".fonts", [str(SKILL_SCRIPTS / "audit_pdf_text.py"), str(stem) + ".pdf", "--min-pt", "5", "--json"]),
                 (stem.name + ".collisions", [str(SKILL_SCRIPTS / "audit_figure_collisions.py"), str(stem) + ".pdf", "--json-out", str(qa / (stem.name + ".collision-details.json")), "--overlay-pdf", str(qa / (stem.name + ".collision-overlay.pdf")), "--json"])]
    reports = []
    for name, args in jobs:
        proc = subprocess.run([sys.executable, *args], capture_output=True, text=True,
            encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
        (qa / (name + ".json")).write_text(proc.stdout, encoding="utf-8")
        reports.append({"check": name, "exit_code": proc.returncode, "stderr": proc.stderr})
    dump(qa / "summary.json", reports)
    if any(r["exit_code"] for r in reports):
        raise RuntimeError("Figure QA requires repair; see figure_qa/summary.json")


def render(directory):
    directory = Path(directory).resolve()
    out = directory / "publication_review"
    out.mkdir(exist_ok=True)
    series, settings, inputs, checks = load_data(directory)
    n, d = (settings["problem_parameters"][key] for key in ("n", "d"))
    outputs = []
    with plt.rc_context(RC):
        time_figure(series, out, n, d, "candidate", outputs)
        time_figure(series, out, n, d, "algorithm", outputs)
        iteration_figure(series, out, n, d, outputs)
        terminal_figure(series, out, n, d, outputs)
    coverage, terminals = write_tables(series, out)
    write_captions(out, n, d, coverage, terminals)
    for name, expected in inputs.items():
        if digest(directory / name) != expected:
            raise RuntimeError("Source input changed while plotting: " + name)
    dump(out / "provenance.json", {"input_sha256": inputs, "plotting_source_sha256": digest(__file__),
        "original_inputs_unchanged": True, "solver_rerun": False,
        "terminal_overlay_checks": checks, "backend": "python/matplotlib",
        "interpolation": False, "smoothing": False, "sorting": False,
        "displayed_reference": REFERENCE, "reference_is_common_stopping_rule": False,
        "figure_contract": "Single-run residual and cost diagnostics; no equal-accuracy speedup claim",
        "outputs": [stem.name for stem in outputs]})
    shutil.copy2(__file__, out / Path(__file__).name)
    audit(outputs, out)
    print(str(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+")
    args = parser.parse_args()
    for directory in args.directories:
        render(directory)
