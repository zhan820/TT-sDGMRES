"""Plot measured paired sketch speed across larger TT system dimensions.

Figure contract: test whether increasing ambient dimension increases the
end-to-end benefit of an outer TTStack sketch when the randomized adaptive
Khatri-Rao truncation is held fixed.  Panel a is the primary setup-plus-solve
endpoint; panel b isolates the sketch-stage mechanism.  This quantitative grid
uses all prespecified runs.  A center/IQR is shown only for a complete set of
accurate completed pairs; inaccurate completed points and unpaired failures
remain visible and their counts are recorded.  No hypothesis tests are made.

Source observations are immutable; the plotting script only reads benchmark
JSON/JSONL and writes derived figure assets and their QA records.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "output/experiments/sketch_scaling_20261018"
DEFAULT_SKILL = Path(__file__).resolve().parents[1]
METHOD = "ttstack_r8"
COLOR = "#0072B2"


def read_jsonl(path):
    data = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    keys = [r["key"] for r in data]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate benchmark keys; derived figures require unique runs")
    return data


def finite_positive(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def run_good(row):
    return (row.get("status") == "completed" and bool(row.get("accuracy_met", False))
            and row.get("summary", {}).get("status") == "sketch_tolerance_met")


def resource_limited(row):
    return (row.get("status") != "completed"
            or row.get("summary", {}).get("status") in ("time_limit", "resource_limit", "memory_limit"))


def stage_seconds(row):
    return row.get("summary", {}).get("timings", {}).get("sketch")


def configure_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.1, "lines.markersize": 4,
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def collect_pairs(data, seeds, case_seeds):
    selected = [r for r in data if r["method"] in ("kr", METHOD)]
    cases = sorted({r["case"] for r in selected},
                   key=lambda case: next(r["problem"]["N"] for r in selected if r["case"] == case))
    pairs, status = [], []
    for case in cases:
        selected_seeds = case_seeds.get(case, seeds)
        for method in ("kr", METHOD):
            group = [r for r in selected if r["case"] == case and r["method"] == method]
            if len(group) != len(selected_seeds) or {r["seed"] for r in group} != set(selected_seeds):
                raise ValueError(f"Incomplete prespecified runs: {case} {method}")
            for row in group:
                status.append(dict(key=row["key"], case=case, method=method,
                                   seed=row["seed"], N=row["problem"]["N"],
                                   status=row.get("status"), accuracy_met=row.get("accuracy_met", False),
                                   solver_status=row.get("summary", {}).get("status", ""),
                                   total_seconds=row.get("total_seconds"),
                                   sketch_seconds=stage_seconds(row),
                                   error=row.get("error", "")))
        for seed in selected_seeds:
            base = next(r for r in selected if (r["case"], r["seed"], r["method"]) == (case, seed, "kr"))
            alt = next(r for r in selected if (r["case"], r["seed"], r["method"]) == (case, seed, METHOD))
            completed = (base.get("status") == alt.get("status") == "completed"
                         and not resource_limited(base) and not resource_limited(alt))
            values = {"total_ratio": None, "sketch_ratio": None}
            for name, a, b in (("total_ratio", alt.get("total_seconds"), base.get("total_seconds")),
                               ("sketch_ratio", stage_seconds(alt), stage_seconds(base))):
                if completed and finite_positive(a) and finite_positive(b):
                    values[name] = a / b
            pairs.append(dict(case=case, seed=seed, N=base["problem"]["N"],
                              n=base["problem"].get("n"), d=base["problem"].get("d"),
                              baseline_key=base["key"], ttstack_key=alt["key"],
                              pair_complete=completed, pair_accurate=run_good(base) and run_good(alt),
                              baseline_status=base.get("status"), ttstack_status=alt.get("status"),
                              baseline_accuracy=base.get("accuracy_met", False),
                              ttstack_accuracy=alt.get("accuracy_met", False), **values))
    return cases, pairs, status


def format_dimension(value):
    exponent = int(math.floor(math.log10(value)))
    mantissa = value / 10 ** exponent
    return f"{mantissa:.3g}e{exponent}"


def panel_ratios(ax, pairs, cases, seeds, case_seeds, metric, title):
    dimensions = [next(r["N"] for r in pairs if r["case"] == case) for case in cases]
    if np.any(np.asarray(dimensions, dtype=float) <= 0) or not np.isfinite(dimensions).all():
        raise ValueError("Ambient dimensions must be finite and strictly positive for a log axis")
    log_span = math.log10(max(dimensions) / min(dimensions)) if len(dimensions) > 1 else 1
    log_jitter = min(0.012 * max(log_span, 1), 0.025)
    summaries, failed = [], []
    for case in cases:
        selected_seeds = case_seeds.get(case, seeds)
        seed_jitter = dict(zip(sorted(selected_seeds), np.linspace(-log_jitter, log_jitter, len(selected_seeds))))
        group = [r for r in pairs if r["case"] == case]
        N = group[0]["N"]
        all_valid = all(r["pair_accurate"] and finite_positive(r.get(metric)) for r in group)
        for row in group:
            value = row.get(metric)
            x = N * 10 ** seed_jitter[row["seed"]]
            if finite_positive(value):
                good = row["pair_accurate"]
                ax.scatter(x, value, color=COLOR, alpha=0.50 if good else 0.95,
                           marker="o" if good else "x", s=15 if good else 25,
                           linewidths=0.65, zorder=3)
            else:
                # A failed pair has no comparable full-run ratio.  An explicit
                # marker in an axes-coordinate strip avoids inventing one.
                ax.plot(x, 0.985, marker="v", color="#B54745", markersize=4,
                        linestyle="none", transform=ax.get_xaxis_transform(), zorder=5)
                failed.append(dict(case=case, seed=row["seed"], reason="No complete timed pair"))
        if all_valid:
            values = np.asarray([r[metric] for r in group], dtype=float)
            q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75])
            ax.errorbar(N, median, yerr=[[median-q25], [q75-median]],
                        color=COLOR, fmt="s-", markeredgecolor="white", markeredgewidth=0.5,
                        markersize=5, capsize=3, elinewidth=1.6, zorder=4)
            summaries.append(dict(case=case, N=N, n=len(values), median=float(median),
                                  q25=float(q25), q75=float(q75)))
        else:
            summaries.append(dict(case=case, N=N, n=len(group), median=None,
                                  omitted_reason="At least one prespecified pair incomplete or inaccurate"))
    ax.axhline(1, color="#6B7280", linestyle=(0, (4, 2)), linewidth=0.85, zorder=1)
    ax.set_xscale("log")
    ax.set_xticks(dimensions)
    ax.set_xticklabels([f"{format_dimension(N)}\nn={len(case_seeds.get(case, seeds))}"
                        for case, N in zip(cases, dimensions)])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(min(dimensions)/1.3, max(dimensions)*1.3)
    ax.set_xlabel("Ambient dimension, N", labelpad=5)
    ax.set_ylabel("TTStack / Khatri–Rao time")
    ax.set_title(title, pad=12)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    return dict(metric=metric, summaries=summaries, failed_pairs=failed,
                center="median of seed-wise paired ratios", spread="seed IQR",
                summary_rule="Only shown if all prespecified pairs in this case completed and met the external accuracy criterion")


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def run_audit(script, arguments):
    result = subprocess.run([sys.executable, "-X", "utf8", str(script), *map(str, arguments)],
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    if result.returncode:
        raise RuntimeError(f"Figure QA failed: {script.name} (exit {result.returncode})")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--skill", type=Path, default=DEFAULT_SKILL)
    args = parser.parse_args()
    out = args.out.resolve()
    paths = {"protocol": out/"protocol.json", "solver": out/"solver.jsonl"}
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    data = read_jsonl(paths["solver"])
    seeds = protocol["seeds"]
    case_seeds = protocol.get("case_seeds", {})
    cases, pairs, status = collect_pairs(data, seeds, case_seeds)
    expected_methods = set(protocol["methods"])
    if expected_methods != {"kr", METHOD}:
        raise ValueError("This prespecified plot expects KR versus TTStack R=8")
    scripts = args.skill/"scripts"
    sys.path.insert(0, str(scripts))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    configure_style()
    # Fixed 183 x 94 mm canvas; no tight-bbox geometry rescaling on export.
    fig, axes = plt.subplots(1, 2, figsize=(7.204724409448819, 3.700787401574803))
    fig.subplots_adjust(left=0.089, right=0.984, bottom=0.270, top=0.790, wspace=0.31)
    panels = {
        "a": panel_ratios(axes[0], pairs, cases, seeds, case_seeds, "total_ratio", "Complete TT-DGMRES solve"),
        "b": panel_ratios(axes[1], pairs, cases, seeds, case_seeds, "sketch_ratio", "Outer sketch stage"),
    }
    for label, ax in zip("ab", axes):
        ax.annotate(label, xy=(0, 1), xycoords="axes fraction", xytext=(-26, 12),
                    textcoords="offset points", ha="left", va="bottom", fontsize=9,
                    fontweight="bold", annotation_clip=False)
    handles = [Line2D([], [], color=COLOR, marker="s", linewidth=0, markersize=4.5,
                      label="TTStack R=8; median and IQR"),
               Line2D([], [], color=COLOR, marker="o", linewidth=0, markersize=3,
                      alpha=0.5, label="Paired seed observation"),
               Line2D([], [], color="#6B7280", linestyle=(0, (4, 2)), linewidth=0.85,
                      label="Khatri–Rao reference")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.985),
               ncol=3, columnspacing=1.5, handlelength=1.4, frameon=False)
    errors = [r for r in status if r["status"] != "completed"
              or r["solver_status"] in ("time_limit", "resource_limit", "memory_limit")]
    inaccurate = [r for r in status if r not in errors
                  and (not r["accuracy_met"] or r["solver_status"] != "sketch_tolerance_met")]
    fig.text(0.5, 0.105,
             "Paired outer-sketch seeds; n shown per dimension. Below 1 favors TTStack.",
             ha="center", fontsize=7)
    fig.text(0.5, 0.065,
             "Same randomized adaptive Khatri–Rao truncation in both methods.",
             ha="center", fontsize=7)
    if not errors and not inaccurate:
        note = f"All {len(status)} runs completed and met the post-run accuracy criterion."
    else:
        note = f"All {len(status)} runs retained: {len(inaccurate)} inaccurate (×), {len(errors)} errors/timeouts (▼)."
    fig.text(0.5, 0.025, note, ha="center", fontsize=7)
    stem = out/"scaling"
    fig.canvas.draw()
    alignment = require_matplotlib_panel_alignment(
        fig, json_out=stem.with_suffix(".alignment.json"),
        overlay_svg=stem.with_suffix(".alignment.svg"), tolerance_pt=1.5,
        gutter_tolerance_pt=1.5, require_panel_labels=True, strict=True)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(stem.with_suffix("."+extension), dpi=600, facecolor="white")
    plt.close(fig)
    write_csv(out/"figure_source_data.csv", pairs)
    write_csv(out/"figure_run_status.csv", status)
    manifest = dict(
        figure_question="Does the outer TTStack speed benefit increase with larger TT system dimensions?",
        core_conclusion="Determined from measured paired ratios without presuming a speed ordering.",
        archetype="quantitative grid", canvas_mm=[183, 94], backend="Python matplotlib",
        panel_roles={"a": "Primary end-to-end setup-plus-solve speed comparison",
                     "b": "Mechanism: isolated outer sketch-stage time ratio"},
        input_sha256={key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()},
        methods=["kr", METHOD], seeds=seeds, case_seeds={case: case_seeds.get(case, seeds) for case in cases},
        cases=cases, observed_runs=len(status),
        paired_observations=len(pairs), errors=errors, inaccurate=inaccurate,
        source_rule="All prespecified runs retained; no scientific observation omitted from source data.",
        aggregate_rule="Case median/IQR is absent if any prescribed pair is incomplete or inaccurate.",
        timed_endpoint="Sketch construction plus solver; post-run diagnostic evaluation excluded.",
        timing_control="The caller must render only after timed benchmark computation has finished.",
        panels=panels, tests="No significance test; seed median and IQR are descriptive.",
        accuracy_criterion=protocol.get("solve_accuracy_evaluation", protocol.get("accuracy_evaluation")),
        alignment=alignment.get("verdict", alignment.get("status", "recorded")),
        adaptation="Style-only inheritance of typography and palette; paired-ratio scientific logic newly implemented.",
        field_mapping={"case": "Problem identifier", "problem.N": "Ambient dimension, positive integer",
                       "seed": "Matched outer-sketch random seed",
                       "total_seconds": "Sketch setup plus solver seconds, positive for timed pairs",
                       "summary.timings.sketch": "Outer sketch application seconds",
                       "accuracy_met": "Post-run evaluation only; does not control stopping"},
        transform_guards="N is finite and strictly positive; ratios require finite positive numerator and denominator.",
        source_preflight_warning_review="PNG is a 600-dpi preview; editable vector PDF/SVG are authoritative. No TIFF is needed for this computational benchmark report.",
        visual_review="Caller must inspect the final image and each panel after automated audits.")
    (out/"figure_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    run_audit(scripts/"validate_figure.py", [Path(__file__)])
    run_audit(scripts/"audit_pdf_text.py", [stem.with_suffix(".pdf"), "--min-pt", "7"])
    run_audit(scripts/"audit_figure_collisions.py", [stem.with_suffix(".pdf"),
              "--json-out", stem.with_suffix(".collision-audit.json"),
              "--overlay-pdf", stem.with_suffix(".collision-audit.pdf")])
    print("Saved measured scaling figure: scaling.pdf / .svg / .png")


if __name__ == "__main__":
    main()
